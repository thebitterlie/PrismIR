// SPDX-License-Identifier: GPL-3.0-or-later
//! RDNA 2 → `prism-ir` lifter.
//!
//! SSA construction follows Braun et al., "Simple and Efficient Construction
//! of Static Single Assignment Form" (CC 2013), with block parameters in place
//! of φ-nodes. Every 32-bit architectural register (and SCC) is an SSA variable.
//!
//! EXEC semantics are explicit:
//! * a VALU write to a VGPR becomes `lane_merge(exec…, new, old)`: lanes that
//!   are inactive keep their previous value;
//! * compares become `ballot(cond, exec…)`, `v_readfirstlane` takes EXEC;
//! * `s_cbranch_exec{z,nz}` become `br_if` tagged [`BranchKind::ExecZero`]/[`BranchKind::ExecNonZero`].
//!
//! After construction, `lane_merge` with the entry EXEC is folded away (lanes
//! inactive at entry can never become active again unless the program enters
//! whole-wave mode, which is detected and disables the fold).
//!
//! Instructions without a semantic lowering yet are lifted as opaque
//! [`Opcode::Machine`] operations with their exact register def/use, so
//! lifting is total.

use core::fmt;
use std::collections::BTreeMap;

use prism_ir::passes::{dead_code_elimination, fold_full_exec_lane_merges, simplify_block_params};
use prism_ir::{
    verify, BlockCall, BlockId, BranchKind, ConstValue, Diagnostic, EntityId, FloatCC, FloatFlags,
    Function, IntCC, MachineOp, Omod, Opcode, Origin, Severity, Terminator, Type, Uniformity,
    ValueId, VerifyError, WaveWidth,
};

use super::cfg::{BlockEnd, BranchCond, MachineCfg, MaskRegion};
use super::disasm::format_inst;
use super::inst::{Inst, InstKind};
use super::operand::Operand;
use super::regs::{alu_shape, def_use, mask_regs, operand_regs, AluShape, Reg};

/// Maximum recursion depth of variable lookup (work budget, `CONTRIBUTING.md` §9.1).
pub const MAX_LOOKUP_DEPTH: usize = 512;

/// Live-in registers allowed by the shader ABI; reads of other registers
/// before any write are reported as uninitialised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveInAbi {
    /// SGPRs `s0..sgprs` are initialised by hardware/driver.
    pub sgprs: u8,
    /// VGPRs `v0..vgprs` are initialised by hardware/driver.
    pub vgprs: u16,
}

/// Lifting options.
#[derive(Clone, Debug)]
pub struct LiftOptions {
    /// Function name.
    pub name: String,
    /// Wave width the code was compiled for.
    pub wave: WaveWidth,
    /// Optional ABI for uninitialised-register diagnostics.
    pub abi: Option<LiveInAbi>,
}

/// Lifting result.
#[derive(Clone, Debug)]
pub struct Lifted {
    /// The lifted function (verified).
    pub function: Function,
    /// Findings.
    pub diagnostics: Vec<Diagnostic>,
}

/// A lifting failure.
#[derive(Clone, Debug)]
pub enum LiftError {
    /// Variable lookup exceeded [`MAX_LOOKUP_DEPTH`].
    TooComplex,
    /// Internal invariant violated (a bug in the lifter).
    Internal(String),
    /// The produced IR failed verification (a bug in the lifter).
    Verify(Vec<VerifyError>),
}

impl fmt::Display for LiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooComplex => write!(
                f,
                "control flow exceeds the lifter's lookup budget ({MAX_LOOKUP_DEPTH})"
            ),
            Self::Internal(m) => write!(f, "internal lifter error: {m}"),
            Self::Verify(errs) => {
                write!(f, "lifted IR failed verification:")?;
                for e in errs {
                    write!(f, "\n  {e}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for LiftError {}

type R<T> = Result<T, LiftError>;

const fn canonical(reg: Reg) -> Type {
    if matches!(reg, Reg::Scc) {
        Type::BOOL
    } else {
        Type::U32
    }
}

const fn reg_uniformity(reg: Reg) -> Uniformity {
    if reg.is_vector() {
        Uniformity::Divergent
    } else {
        Uniformity::Uniform
    }
}

#[derive(Clone, Copy)]
enum Logic {
    And,
    Or,
    Xor,
    AndN2,
    OrN2,
    Nand,
    Nor,
    Xnor,
    AndN1,
    OrN1,
}

struct Lifter<'a> {
    f: Function,
    insts: &'a [Inst],
    cfg: &'a MachineCfg,
    wave: WaveWidth,
    abi: Option<LiveInAbi>,
    block_map: Vec<BlockId>,
    incoming: Vec<Vec<(BlockId, usize)>>,
    defs: Vec<BTreeMap<Reg, ValueId>>,
    incomplete: Vec<Vec<(Reg, ValueId)>>,
    sealed: Vec<bool>,
    filled: Vec<bool>,
    entry_params: BTreeMap<Reg, ValueId>,
    diags: Vec<Diagnostic>,
    depth: usize,
    cur: BlockId,
    origin: Option<Origin>,
    wwm: bool,
    suppress_uninit: bool,
}

/// Lifts a decoded program with its CFG into verified `prism-ir`.
///
/// # Errors
/// See [`LiftError`].
pub fn lift(insts: &[Inst], cfg: &MachineCfg, opts: &LiftOptions) -> Result<Lifted, LiftError> {
    let mut f = Function::new(opts.name.clone(), opts.wave);
    let entry = f.entry;
    let block_map: Vec<BlockId> = cfg.blocks.iter().map(|_| f.add_block()).collect();
    let n = f.blocks.len();
    let mut incoming = vec![Vec::new(); n];
    if let Some(&first) = block_map.first() {
        incoming[first.index()].push((entry, 0));
    }
    for (mb, block) in cfg.blocks.iter().enumerate() {
        for (slot, target) in block.term.edges().into_iter().enumerate() {
            incoming[block_map[target].index()].push((block_map[mb], slot));
        }
    }
    let mut lifter = Lifter {
        f,
        insts,
        cfg,
        wave: opts.wave,
        abi: opts.abi,
        block_map,
        incoming,
        defs: vec![BTreeMap::new(); n],
        incomplete: vec![Vec::new(); n],
        sealed: vec![false; n],
        filled: vec![false; n],
        entry_params: BTreeMap::new(),
        diags: Vec::new(),
        depth: 0,
        cur: entry,
        origin: None,
        wwm: detect_wwm(insts),
        suppress_uninit: false,
    };
    lifter.run()?;
    lifter.finish()
}

/// Whole-wave mode: EXEC set from a constant (e.g. `s_or_saveexec_b64 s[0:1], -1`).
fn detect_wwm(insts: &[Inst]) -> bool {
    insts.iter().any(|i| match i.kind {
        InstKind::Sop1 { op, sdst, ssrc0 } => {
            let to_exec = matches!(sdst, Operand::ExecLo | Operand::ExecHi)
                || matches!(op, 36..=43 | 55..=58 | 60..=71);
            to_exec
                && matches!(
                    ssrc0,
                    Operand::Int(_) | Operand::Literal | Operand::Float(_)
                )
        }
        _ => false,
    })
}

impl Lifter<'_> {
    // --- SSA construction ------------------------------------------------

    fn run(&mut self) -> R<()> {
        let entry = self.f.entry;
        let first = self.block_map.first().copied();
        match first {
            Some(b) => self
                .f
                .set_terminator(entry, Terminator::Br(BlockCall::new(b))),
            None => self.f.set_terminator(entry, Terminator::Return),
        }
        self.filled[entry.index()] = true;
        self.try_seal_all()?;
        for mb in 0..self.cfg.blocks.len() {
            self.cur = self.block_map[mb];
            self.try_seal_all()?;
            self.lift_block(mb)?;
            self.filled[self.cur.index()] = true;
            self.try_seal_all()?;
        }
        Ok(())
    }

    fn try_seal_all(&mut self) -> R<()> {
        loop {
            let ready = (0..self.f.blocks.len()).find(|&b| {
                !self.sealed[b] && self.incoming[b].iter().all(|(p, _)| self.filled[p.index()])
            });
            let Some(b) = ready else { return Ok(()) };
            self.seal(BlockId::from_index(b))?;
        }
    }

    fn seal(&mut self, b: BlockId) -> R<()> {
        self.sealed[b.index()] = true;
        let pending = core::mem::take(&mut self.incomplete[b.index()]);
        for (reg, _) in pending {
            self.add_param_args(b, reg)?;
        }
        Ok(())
    }

    fn read_var(&mut self, reg: Reg, block: BlockId) -> R<ValueId> {
        if let Some(&v) = self.defs[block.index()].get(&reg) {
            return Ok(v);
        }
        self.depth += 1;
        if self.depth > MAX_LOOKUP_DEPTH {
            return Err(LiftError::TooComplex);
        }
        let bi = block.index();
        let v = if !self.sealed[bi] {
            let p = self
                .f
                .add_block_param(block, canonical(reg), reg_uniformity(reg));
            self.incomplete[bi].push((reg, p));
            p
        } else if block == self.f.entry {
            self.entry_param(reg)
        } else if self.incoming[bi].is_empty() {
            let undef = self.f.create_inst(
                Opcode::Undef,
                Vec::new(),
                &[canonical(reg)],
                FloatFlags::NONE,
                None,
            );
            self.f.insert_inst(block, 0, undef);
            self.f.results(undef)[0]
        } else if self.incoming[bi].len() == 1 {
            let pred = self.incoming[bi][0].0;
            self.read_var(reg, pred)?
        } else {
            let p = self
                .f
                .add_block_param(block, canonical(reg), reg_uniformity(reg));
            self.defs[bi].insert(reg, p);
            self.add_param_args(block, reg)?;
            p
        };
        self.defs[bi].insert(reg, v);
        self.depth -= 1;
        Ok(v)
    }

    fn add_param_args(&mut self, block: BlockId, reg: Reg) -> R<()> {
        let edges = self.incoming[block.index()].clone();
        for (pred, slot) in edges {
            let v = self.read_var(reg, pred)?;
            let v = self.coerce_at_end(pred, v, canonical(reg))?;
            let dest = self.f.blocks[pred]
                .terminator
                .as_mut()
                .and_then(|t| t.dest_mut(slot))
                .ok_or_else(|| {
                    LiftError::Internal(format!("edge {pred}:{slot} has no destination"))
                })?;
            dest.args.push(v);
        }
        Ok(())
    }

    fn entry_param(&mut self, reg: Reg) -> ValueId {
        if let Some(&p) = self.entry_params.get(&reg) {
            return p;
        }
        let p = self
            .f
            .add_param(canonical(reg), reg_uniformity(reg), Some(&reg.name()));
        self.entry_params.insert(reg, p);
        if let (Some(abi), false) = (self.abi, self.suppress_uninit) {
            let uninit = match reg {
                Reg::Sgpr(n) => n >= abi.sgprs,
                Reg::Vgpr(n) => u16::from(n) >= abi.vgprs,
                _ => false,
            };
            if uninit {
                let code = if reg.is_vector() {
                    "E-UNINIT-VGPR"
                } else {
                    "E-UNINIT-SGPR"
                };
                self.diags.push(Diagnostic::new(
                    code,
                    Severity::Error,
                    None,
                    format!("{} is read before it is written on some path", reg.name()),
                ));
            }
        }
        p
    }

    fn coerce_at_end(&mut self, block: BlockId, v: ValueId, ty: Type) -> R<ValueId> {
        let have = self.f.value_type(v);
        if have == ty {
            return Ok(v);
        }
        if have.bits() != ty.bits() {
            return Err(LiftError::Internal(format!(
                "cannot reinterpret {have} as {ty}"
            )));
        }
        let origin = if block == self.cur {
            self.origin.clone()
        } else {
            None
        };
        let i = self
            .f
            .create_inst(Opcode::Bitcast, vec![v], &[ty], FloatFlags::NONE, origin);
        self.f.blocks[block].insts.push(i);
        Ok(self.f.results(i)[0])
    }

    // --- emission helpers ------------------------------------------------

    fn emit_flags(
        &mut self,
        op: Opcode,
        args: Vec<ValueId>,
        tys: &[Type],
        flags: FloatFlags,
    ) -> Vec<ValueId> {
        let i = self
            .f
            .create_inst(op, args, tys, flags, self.origin.clone());
        self.f.blocks[self.cur].insts.push(i);
        self.f.results(i).to_vec()
    }

    fn emit(&mut self, op: Opcode, args: Vec<ValueId>, ty: Type) -> ValueId {
        self.emit_flags(op, args, &[ty], FloatFlags::NONE)[0]
    }

    fn konst(&mut self, c: ConstValue) -> ValueId {
        self.emit(Opcode::Const(c), Vec::new(), c.ty())
    }

    fn read(&mut self, reg: Reg, ty: Type) -> R<ValueId> {
        let v = self.read_var(reg, self.cur)?;
        self.coerce_at_end(self.cur, v, ty)
    }

    fn write(&mut self, reg: Reg, v: ValueId) {
        self.defs[self.cur.index()].insert(reg, v);
    }

    fn exec_words(&mut self) -> R<Vec<ValueId>> {
        mask_regs(Reg::ExecLo, self.wave)
            .into_iter()
            .map(|r| self.read(r, Type::U32))
            .collect()
    }

    /// VALU write of one VGPR under the current EXEC.
    fn vwrite(&mut self, vgpr: u8, v: ValueId) -> R<()> {
        let ty = self.f.value_type(v);
        let mut args = self.exec_words()?;
        let full = !self.wwm
            && mask_regs(Reg::ExecLo, self.wave)
                .iter()
                .zip(&args)
                .all(|(r, a)| self.entry_params.get(r) == Some(a));
        if full {
            // EXEC is the entry mask: every lane that can ever be observed is active.
            self.write(Reg::Vgpr(vgpr), v);
            return Ok(());
        }
        // The previous value is an implicit input of predication, not a program read.
        self.suppress_uninit = true;
        let old = self.read(Reg::Vgpr(vgpr), ty);
        self.suppress_uninit = false;
        let old = old?;
        args.push(v);
        args.push(old);
        let merged = self.emit(Opcode::LaneMerge, args, ty);
        self.write(Reg::Vgpr(vgpr), merged);
        Ok(())
    }

    fn const_bits(ty: Type, bits: u32) -> ConstValue {
        if ty == Type::F32 {
            ConstValue::F32(bits)
        } else {
            ConstValue::U32(bits)
        }
    }

    /// `true` if the operand can be read as plain data by the semantic lowering.
    fn simple(op: Operand) -> bool {
        op.is_register()
            || matches!(
                op,
                Operand::Int(_)
                    | Operand::Float(_)
                    | Operand::Literal
                    | Operand::Null
                    | Operand::Scc
                    | Operand::Vccz
                    | Operand::Execz
            )
    }

    fn nonzero(&mut self, words: &[ValueId]) -> ValueId {
        let mut acc = words[0];
        for &w in &words[1..] {
            acc = self.emit(Opcode::Or, vec![acc, w], Type::U32);
        }
        let zero = self.konst(ConstValue::U32(0));
        self.emit(Opcode::ICmp(IntCC::Ne), vec![acc, zero], Type::BOOL)
    }

    fn bool_to(&mut self, c: ValueId, ty: Type) -> ValueId {
        if ty == Type::BOOL {
            return c;
        }
        let one = self.konst(Self::const_bits(
            ty,
            if ty == Type::F32 { 0x3F80_0000 } else { 1 },
        ));
        let zero = self.konst(Self::const_bits(ty, 0));
        self.emit(Opcode::Select, vec![c, one, zero], ty)
    }

    /// Reads a 32-bit source operand as `ty`.
    fn src(&mut self, op: Operand, ty: Type, literal: Option<u32>) -> R<ValueId> {
        match op {
            Operand::Int(i) => Ok(self.konst(Self::const_bits(
                ty,
                u32::from_le_bytes(i32::from(i).to_le_bytes()),
            ))),
            Operand::Float(f) => Ok(self.konst(Self::const_bits(ty, f.f32_bits()))),
            Operand::Literal => {
                let bits = literal
                    .ok_or_else(|| LiftError::Internal("literal operand without literal".into()))?;
                Ok(self.konst(Self::const_bits(ty, bits)))
            }
            Operand::Null => Ok(self.konst(Self::const_bits(ty, 0))),
            Operand::Scc => {
                let c = self.read(Reg::Scc, Type::BOOL)?;
                Ok(self.bool_to(c, ty))
            }
            Operand::Vccz | Operand::Execz => {
                let lo = if op == Operand::Vccz {
                    Reg::VccLo
                } else {
                    Reg::ExecLo
                };
                let words: Vec<ValueId> = mask_regs(lo, self.wave)
                    .into_iter()
                    .map(|r| self.read(r, Type::U32))
                    .collect::<R<_>>()?;
                let nz = self.nonzero(&words);
                let z = self.emit(Opcode::Not, vec![nz], Type::BOOL);
                Ok(self.bool_to(z, ty))
            }
            _ => {
                let regs = operand_regs(op, 1, self.wave);
                let reg = *regs.first().ok_or_else(|| {
                    LiftError::Internal(format!("operand {op:?} is not readable"))
                })?;
                self.read(reg, ty)
            }
        }
    }

    /// Reads a 64-bit scalar source as `(lo, hi)`, or `None` if it needs a 64-bit literal/float constant.
    fn src64(&mut self, op: Operand) -> R<Option<[ValueId; 2]>> {
        match op {
            Operand::Int(i) => {
                let lo = self.konst(ConstValue::U32(u32::from_le_bytes(
                    i32::from(i).to_le_bytes(),
                )));
                let hi = self.konst(ConstValue::U32(if i < 0 { u32::MAX } else { 0 }));
                Ok(Some([lo, hi]))
            }
            Operand::Null => {
                let z = self.konst(ConstValue::U32(0));
                Ok(Some([z, z]))
            }
            _ if op.is_register() => {
                let regs = operand_regs(op, 2, self.wave);
                if regs.len() != 2 {
                    return Ok(None);
                }
                Ok(Some([
                    self.read(regs[0], Type::U32)?,
                    self.read(regs[1], Type::U32)?,
                ]))
            }
            _ => Ok(None),
        }
    }

    fn swrite(&mut self, dst: Operand, values: &[ValueId]) {
        let regs = operand_regs(dst, u8::try_from(values.len()).unwrap_or(1), self.wave);
        for (r, &v) in regs.into_iter().zip(values) {
            self.write(r, v);
        }
    }

    fn logic(&mut self, kind: Logic, a: ValueId, b: ValueId) -> ValueId {
        let t = Type::U32;
        match kind {
            Logic::And => self.emit(Opcode::And, vec![a, b], t),
            Logic::Or => self.emit(Opcode::Or, vec![a, b], t),
            Logic::Xor => self.emit(Opcode::Xor, vec![a, b], t),
            Logic::AndN2 => {
                let nb = self.emit(Opcode::Not, vec![b], t);
                self.emit(Opcode::And, vec![a, nb], t)
            }
            Logic::OrN2 => {
                let nb = self.emit(Opcode::Not, vec![b], t);
                self.emit(Opcode::Or, vec![a, nb], t)
            }
            Logic::AndN1 => {
                let na = self.emit(Opcode::Not, vec![a], t);
                self.emit(Opcode::And, vec![na, b], t)
            }
            Logic::OrN1 => {
                let na = self.emit(Opcode::Not, vec![a], t);
                self.emit(Opcode::Or, vec![na, b], t)
            }
            Logic::Nand | Logic::Nor | Logic::Xnor => {
                let op = match kind {
                    Logic::Nand => Opcode::And,
                    Logic::Nor => Opcode::Or,
                    _ => Opcode::Xor,
                };
                let r = self.emit(op, vec![a, b], t);
                self.emit(Opcode::Not, vec![r], t)
            }
        }
    }

    // --- per-block lifting ---------------------------------------------------

    fn lift_block(&mut self, mb: usize) -> R<()> {
        let block = self.cfg.blocks[mb].clone();
        let annotations = self.annotations(mb);
        self.f.blocks[self.cur].annotations = annotations;
        let body_end = if block.has_term_inst {
            block.end - 1
        } else {
            block.end
        };
        for idx in block.start..body_end {
            let inst = &self.insts[idx];
            self.origin = Some(Origin {
                offset: inst.offset,
                text: format_inst(inst, self.wave).into(),
            });
            if !inst.is_known() {
                self.diags.push(Diagnostic::new(
                    "E-ISA-UNKNOWN-OPCODE",
                    Severity::Error,
                    Some(inst.offset),
                    format!("opcode {} is not in the RDNA 2 tables", inst.mnemonic()),
                ));
            }
            self.depth = 0;
            if !self.lift_semantic(inst)? {
                self.lift_opaque(inst)?;
            }
        }
        if block.has_term_inst {
            let t = &self.insts[block.end - 1];
            self.origin = Some(Origin {
                offset: t.offset,
                text: format_inst(t, self.wave).into(),
            });
        }
        self.depth = 0;
        let term = self.lift_terminator(block.term)?;
        self.f.set_terminator(self.cur, term);
        self.origin = None;
        Ok(())
    }

    fn annotations(&self, mb: usize) -> Vec<String> {
        let name = |b: usize| self.block_map[b].to_string();
        let mut out = Vec::new();
        for r in &self.cfg.regions {
            match *r {
                MaskRegion::IfThen {
                    cond,
                    then_entry,
                    merge,
                    save,
                } if cond == mb => out.push(format!(
                    "if.masked then={} merge={} save={}",
                    name(then_entry),
                    name(merge),
                    save.display(u8::try_from(self.wave.mask_words()).unwrap_or(2), None)
                )),
                MaskRegion::IfElse {
                    cond,
                    then_entry,
                    else_entry,
                    merge,
                    save,
                } if cond == mb => out.push(format!(
                    "if.masked then={} else={} merge={} save={}",
                    name(then_entry),
                    name(else_entry),
                    name(merge),
                    save.display(u8::try_from(self.wave.mask_words()).unwrap_or(2), None)
                )),
                MaskRegion::IfThen { merge, .. } | MaskRegion::IfElse { merge, .. }
                    if merge == mb =>
                {
                    out.push("reconverge (EXEC restored)".into())
                }
                MaskRegion::IfElse { else_entry, .. } if else_entry == mb => {
                    out.push("else.masked (EXEC flipped to the else lanes)".into())
                }
                _ => {}
            }
        }
        for l in &self.cfg.loops {
            if l.header == mb {
                let kind = match l.kind {
                    super::cfg::LoopKind::Uniform => "loop.uniform",
                    super::cfg::LoopKind::Divergent => "loop.divergent",
                };
                let latches: Vec<String> = l.latches.iter().map(|&b| name(b)).collect();
                let mut s = format!("{kind} latches=[{}]", latches.join(", "));
                if let Some(m) = l.break_mask {
                    s.push_str(&format!(
                        " break_mask={}",
                        m.display(u8::try_from(self.wave.mask_words()).unwrap_or(2), None)
                    ));
                }
                out.push(s);
            }
        }
        out
    }

    fn lift_terminator(&mut self, end: BlockEnd) -> R<Terminator> {
        Ok(match end {
            BlockEnd::Fallthrough(t) | BlockEnd::Jump(t) => {
                Terminator::Br(BlockCall::new(self.block_map[t]))
            }
            BlockEnd::EndProgram => Terminator::Return,
            BlockEnd::FallOffEnd => Terminator::Return,
            BlockEnd::Indirect => Terminator::Unreachable,
            BlockEnd::Branch {
                cond,
                taken,
                fallthrough,
            } => {
                let mask = |s: &mut Self, lo: Reg| -> R<ValueId> {
                    let words: Vec<ValueId> = mask_regs(lo, s.wave)
                        .into_iter()
                        .map(|r| s.read(r, Type::U32))
                        .collect::<R<_>>()?;
                    Ok(s.nonzero(&words))
                };
                let (c, kind) = match cond {
                    BranchCond::Scc1 => (self.read(Reg::Scc, Type::BOOL)?, BranchKind::Uniform),
                    BranchCond::Scc0 => {
                        let s = self.read(Reg::Scc, Type::BOOL)?;
                        (
                            self.emit(Opcode::Not, vec![s], Type::BOOL),
                            BranchKind::Uniform,
                        )
                    }
                    BranchCond::Vccnz => (mask(self, Reg::VccLo)?, BranchKind::Uniform),
                    BranchCond::Vccz => {
                        let nz = mask(self, Reg::VccLo)?;
                        (
                            self.emit(Opcode::Not, vec![nz], Type::BOOL),
                            BranchKind::Uniform,
                        )
                    }
                    BranchCond::Execnz => (mask(self, Reg::ExecLo)?, BranchKind::ExecNonZero),
                    BranchCond::Execz => {
                        let nz = mask(self, Reg::ExecLo)?;
                        (
                            self.emit(Opcode::Not, vec![nz], Type::BOOL),
                            BranchKind::ExecZero,
                        )
                    }
                    BranchCond::Debug(op) => {
                        let m = Opcode::Machine(MachineOp {
                            mnemonic: format!("s_cbranch_cdbg_{op}").into(),
                            side_effects: true,
                        });
                        (self.emit(m, Vec::new(), Type::BOOL), BranchKind::Uniform)
                    }
                };
                Terminator::BrIf {
                    cond: c,
                    then_dest: BlockCall::new(self.block_map[taken]),
                    else_dest: BlockCall::new(self.block_map[fallthrough]),
                    kind,
                }
            }
        })
    }

    // --- opaque fallback -----------------------------------------------------

    fn lift_opaque(&mut self, inst: &Inst) -> R<()> {
        if matches!(
            inst.kind,
            InstKind::Sopp {
                op: 0 | 31 | 32 | 33,
                ..
            }
        ) {
            return Ok(()); // s_nop, s_code_end, s_inst_prefetch, s_clause: scheduling hints only
        }
        let du = def_use(inst, self.wave);
        if du.indirect {
            self.diags.push(Diagnostic::new(
                "W-LIFT-INDIRECT",
                Severity::Warning,
                Some(inst.offset),
                "m0-relative register access is lifted as an opaque operation",
            ));
        }
        let mut reads = du.reads.clone();
        if du.vector {
            // Inactive lanes keep the old destination value: the opaque op consumes it.
            for &w in &du.writes {
                if w.is_vector() && !reads.contains(&w) {
                    reads.push(w);
                }
            }
            for r in mask_regs(Reg::ExecLo, self.wave) {
                if !reads.contains(&r) {
                    reads.push(r);
                }
            }
        }
        let args: Vec<ValueId> = reads
            .iter()
            .map(|&r| self.read(r, canonical(r)))
            .collect::<R<_>>()?;
        let tys: Vec<Type> = du.writes.iter().map(|&r| canonical(r)).collect();
        let op = Opcode::Machine(MachineOp {
            mnemonic: inst.mnemonic().into(),
            side_effects: du.side_effects || tys.is_empty(),
        });
        let results = self.emit_flags(op, args, &tys, FloatFlags::NONE);
        for (&r, &v) in du.writes.iter().zip(&results) {
            self.f.values[v].uniformity = reg_uniformity(r);
            self.f.values[v].name = Some(r.name().into());
            self.write(r, v);
        }
        Ok(())
    }

    // --- semantic lowering ---------------------------------------------------

    fn lift_semantic(&mut self, inst: &Inst) -> R<bool> {
        if let Some(done) = self.lift_memory(inst)? {
            return Ok(done);
        }
        let Some(shape) = alu_shape(inst, self.wave) else {
            return Ok(false);
        };
        if !shape.srcs.iter().all(|s| Self::simple(s.operand)) {
            return Ok(false);
        }
        let Some(name) = inst.base_mnemonic() else {
            return Ok(false);
        };
        match &inst.kind {
            InstKind::Sop1 { .. }
            | InstKind::Sop2 { .. }
            | InstKind::Sopc { .. }
            | InstKind::Sopk { .. } => self.lift_salu(inst),
            InstKind::Vop1 { ext: None, .. }
            | InstKind::Vop2 { ext: None, .. }
            | InstKind::Vopc { ext: None, .. } => {
                self.lift_valu(inst, &name, &shape, FloatFlags::NONE)
            }
            InstKind::Vop3(v) => {
                if v.opsel != 0 {
                    return Ok(false);
                }
                let flags = FloatFlags {
                    abs: v.abs,
                    neg: v.neg,
                    clamp: v.clamp,
                    omod: match v.omod {
                        1 => Omod::Mul2,
                        2 => Omod::Mul4,
                        3 => Omod::Div2,
                        _ => Omod::None,
                    },
                };
                self.lift_valu(inst, &name, &shape, flags)
            }
            _ => Ok(false),
        }
    }

    /// `ds_swizzle_b32` and `s_load_dword*`; `None` when `inst` is not one of them.
    fn lift_memory(&mut self, inst: &Inst) -> R<Option<bool>> {
        let u = Type::U32;
        match &inst.kind {
            InstKind::Ds(d) if d.op == 53 && !d.gds => {
                // ds_swizzle_b32 reads its source from the ADDR field.
                let src = self.read(Reg::Vgpr(d.addr), u)?;
                let pattern = u16::from(d.offset0) | (u16::from(d.offset1) << 8);
                let r = self.emit(Opcode::WaveSwizzle { pattern }, vec![src], u);
                self.vwrite(d.vdst, r)?;
                Ok(Some(true))
            }
            InstKind::Smem(sm) if sm.op <= 4 => {
                let dwords = [1u8, 2, 4, 8, 16][usize::from(sm.op)];
                let base = u16::from(sm.sbase) * 2;
                let dst = operand_regs(sm.sdata, dwords, self.wave);
                let (Ok(b0), Ok(b1)) = (u8::try_from(base), u8::try_from(base + 1)) else {
                    return Ok(Some(false));
                };
                if dst.len() != usize::from(dwords) || base + 1 > 105 {
                    return Ok(Some(false));
                }
                let mut args = vec![self.read(Reg::Sgpr(b0), u)?, self.read(Reg::Sgpr(b1), u)?];
                match sm.soffset {
                    Operand::Null => {}
                    o if o.is_register() => {
                        let r = operand_regs(o, 1, self.wave)[0];
                        args.push(self.read(r, u)?);
                    }
                    _ => return Ok(Some(false)),
                }
                let op = Opcode::ScalarLoad {
                    dwords,
                    offset: sm.offset,
                };
                let results =
                    self.emit_flags(op, args, &vec![u; usize::from(dwords)], FloatFlags::NONE);
                for (r, v) in dst.into_iter().zip(results) {
                    self.write(r, v);
                }
                Ok(Some(true))
            }
            _ => Ok(None),
        }
    }

    #[allow(clippy::too_many_lines)] // one arm per scalar opcode family
    fn lift_salu(&mut self, inst: &Inst) -> R<bool> {
        let lit = inst.literal;
        let u = Type::U32;
        match &inst.kind {
            InstKind::Sop1 { op, sdst, ssrc0 } => {
                let logic_of = |op: u8| -> Option<(Logic, bool, usize)> {
                    // (operation, is wrexec, width)
                    Some(match op {
                        36 => (Logic::And, false, 2),
                        37 => (Logic::Or, false, 2),
                        38 => (Logic::Xor, false, 2),
                        39 => (Logic::AndN2, false, 2),
                        40 => (Logic::OrN2, false, 2),
                        41 => (Logic::Nand, false, 2),
                        42 => (Logic::Nor, false, 2),
                        43 => (Logic::Xnor, false, 2),
                        55 => (Logic::AndN1, false, 2),
                        56 => (Logic::OrN1, false, 2),
                        57 => (Logic::AndN1, true, 2),
                        58 => (Logic::AndN2, true, 2),
                        60 => (Logic::And, false, 1),
                        61 => (Logic::Or, false, 1),
                        62 => (Logic::Xor, false, 1),
                        63 => (Logic::AndN2, false, 1),
                        64 => (Logic::OrN2, false, 1),
                        65 => (Logic::Nand, false, 1),
                        66 => (Logic::Nor, false, 1),
                        67 => (Logic::Xnor, false, 1),
                        68 => (Logic::AndN1, false, 1),
                        69 => (Logic::OrN1, false, 1),
                        70 => (Logic::AndN1, true, 1),
                        71 => (Logic::AndN2, true, 1),
                        _ => return None,
                    })
                };
                if let Some((kind, wrexec, width)) = logic_of(*op) {
                    // SPEC: RDNA2-ISA, §"S_AND_SAVEEXEC_B64": D = EXEC; EXEC = S0 & EXEC; SCC = EXEC != 0 (unverified section no.).
                    let srcs: Vec<ValueId> = if width == 2 {
                        match self.src64(*ssrc0)? {
                            Some(p) => p.to_vec(),
                            None => return Ok(false),
                        }
                    } else {
                        vec![self.src(*ssrc0, u, lit)?]
                    };
                    let exec_regs = [Reg::ExecLo, Reg::ExecHi];
                    let olds: Vec<ValueId> = exec_regs[..width]
                        .iter()
                        .map(|&r| self.read(r, u))
                        .collect::<R<_>>()?;
                    let news: Vec<ValueId> = (0..width)
                        .map(|i| self.logic(kind, srcs[i], olds[i]))
                        .collect();
                    let scc = self.nonzero(&news);
                    for (i, &r) in exec_regs[..width].iter().enumerate() {
                        self.write(r, news[i]);
                    }
                    self.swrite(*sdst, if wrexec { &news } else { &olds });
                    self.write(Reg::Scc, scc);
                    return Ok(true);
                }
                match op {
                    3 => {
                        let v = self.src(*ssrc0, u, lit)?;
                        self.swrite(*sdst, &[v]);
                    }
                    4 => {
                        let Some(p) = self.src64(*ssrc0)? else {
                            return Ok(false);
                        };
                        self.swrite(*sdst, &p);
                    }
                    7 => {
                        let a = self.src(*ssrc0, u, lit)?;
                        let r = self.emit(Opcode::Not, vec![a], u);
                        let scc = self.nonzero(&[r]);
                        self.swrite(*sdst, &[r]);
                        self.write(Reg::Scc, scc);
                    }
                    8 => {
                        let Some([lo, hi]) = self.src64(*ssrc0)? else {
                            return Ok(false);
                        };
                        let rl = self.emit(Opcode::Not, vec![lo], u);
                        let rh = self.emit(Opcode::Not, vec![hi], u);
                        let scc = self.nonzero(&[rl, rh]);
                        self.swrite(*sdst, &[rl, rh]);
                        self.write(Reg::Scc, scc);
                    }
                    9 | 10 => {
                        // SPEC: RDNA2-ISA, §"S_WQM_B64": per 4-bit nibble, any set bit sets the whole nibble; SCC = D != 0 (unverified section no.).
                        let words = if *op == 10 {
                            let Some(p) = self.src64(*ssrc0)? else {
                                return Ok(false);
                            };
                            p.to_vec()
                        } else {
                            vec![self.src(*ssrc0, u, lit)?]
                        };
                        let r: Vec<ValueId> = words
                            .into_iter()
                            .map(|w| self.emit(Opcode::Wqm, vec![w], u))
                            .collect();
                        let scc = self.nonzero(&r);
                        self.swrite(*sdst, &r);
                        self.write(Reg::Scc, scc);
                    }
                    _ => return Ok(false),
                }
                Ok(true)
            }
            InstKind::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
            } => {
                let op = *op;
                if (14..=29).contains(&op) {
                    let kind = [
                        Logic::And,
                        Logic::Or,
                        Logic::Xor,
                        Logic::AndN2,
                        Logic::OrN2,
                        Logic::Nand,
                        Logic::Nor,
                        Logic::Xnor,
                    ][usize::from((op - 14) / 2)];
                    let wide = op % 2 == 1;
                    let (a, b) = if wide {
                        match (self.src64(*ssrc0)?, self.src64(*ssrc1)?) {
                            (Some(a), Some(b)) => (a.to_vec(), b.to_vec()),
                            _ => return Ok(false),
                        }
                    } else {
                        (
                            vec![self.src(*ssrc0, u, lit)?],
                            vec![self.src(*ssrc1, u, lit)?],
                        )
                    };
                    let r: Vec<ValueId> = a
                        .iter()
                        .zip(&b)
                        .map(|(&x, &y)| self.logic(kind, x, y))
                        .collect();
                    let scc = self.nonzero(&r);
                    self.swrite(*sdst, &r);
                    self.write(Reg::Scc, scc);
                    return Ok(true);
                }
                if matches!(op, 11) {
                    let (Some(a), Some(b)) = (self.src64(*ssrc0)?, self.src64(*ssrc1)?) else {
                        return Ok(false);
                    };
                    let c = self.read(Reg::Scc, Type::BOOL)?;
                    let lo = self.emit(Opcode::Select, vec![c, a[0], b[0]], u);
                    let hi = self.emit(Opcode::Select, vec![c, a[1], b[1]], u);
                    self.swrite(*sdst, &[lo, hi]);
                    return Ok(true);
                }
                if !matches!(op, 0 | 1 | 4..=10 | 30 | 32 | 34 | 38 | 53 | 54) {
                    return Ok(false);
                }
                let a = self.src(*ssrc0, u, lit)?;
                let b = self.src(*ssrc1, u, lit)?;
                match op {
                    0 | 1 | 4 | 5 => {
                        let opc = if matches!(op, 0 | 4) {
                            Opcode::IAddCarry
                        } else {
                            Opcode::ISubBorrow
                        };
                        let mut args = vec![a, b];
                        if matches!(op, 4 | 5) {
                            args.push(self.read(Reg::Scc, Type::BOOL)?);
                        }
                        let r = self.emit_flags(opc, args, &[u, Type::BOOL], FloatFlags::NONE);
                        self.swrite(*sdst, &[r[0]]);
                        self.write(Reg::Scc, r[1]);
                    }
                    6..=9 => {
                        // SPEC: RDNA2-ISA, §"S_MIN_I32": D = (S0 < S1) ? S0 : S1; SCC = (S0 < S1) (unverified section no.).
                        let cc =
                            [IntCC::Slt, IntCC::Ult, IntCC::Sgt, IntCC::Ugt][usize::from(op - 6)];
                        let c = self.emit(Opcode::ICmp(cc), vec![a, b], Type::BOOL);
                        let r = self.emit(Opcode::Select, vec![c, a, b], u);
                        self.swrite(*sdst, &[r]);
                        self.write(Reg::Scc, c);
                    }
                    10 => {
                        let c = self.read(Reg::Scc, Type::BOOL)?;
                        let r = self.emit(Opcode::Select, vec![c, a, b], u);
                        self.swrite(*sdst, &[r]);
                    }
                    30 | 32 | 34 => {
                        let opc = match op {
                            30 => Opcode::Shl,
                            32 => Opcode::LShr,
                            _ => Opcode::AShr,
                        };
                        let r = self.emit(opc, vec![a, b], u);
                        let scc = self.nonzero(&[r]);
                        self.swrite(*sdst, &[r]);
                        self.write(Reg::Scc, scc);
                    }
                    38 => {
                        let r = self.emit(Opcode::IMul, vec![a, b], u);
                        self.swrite(*sdst, &[r]);
                    }
                    _ => {
                        let opc = if op == 53 {
                            Opcode::IMulHiU
                        } else {
                            Opcode::IMulHiS
                        };
                        let r = self.emit(opc, vec![a, b], u);
                        self.swrite(*sdst, &[r]);
                    }
                }
                Ok(true)
            }
            InstKind::Sopc { op, ssrc0, ssrc1 } => {
                let c = match op {
                    0..=11 => {
                        let cc = [
                            IntCC::Eq,
                            IntCC::Ne,
                            IntCC::Sgt,
                            IntCC::Sge,
                            IntCC::Slt,
                            IntCC::Sle,
                            IntCC::Eq,
                            IntCC::Ne,
                            IntCC::Ugt,
                            IntCC::Uge,
                            IntCC::Ult,
                            IntCC::Ule,
                        ][usize::from(*op)];
                        let a = self.src(*ssrc0, u, lit)?;
                        let b = self.src(*ssrc1, u, lit)?;
                        self.emit(Opcode::ICmp(cc), vec![a, b], Type::BOOL)
                    }
                    18 | 19 => {
                        let (Some(a), Some(b)) = (self.src64(*ssrc0)?, self.src64(*ssrc1)?) else {
                            return Ok(false);
                        };
                        let lo = self.emit(Opcode::ICmp(IntCC::Eq), vec![a[0], b[0]], Type::BOOL);
                        let hi = self.emit(Opcode::ICmp(IntCC::Eq), vec![a[1], b[1]], Type::BOOL);
                        let eq = self.emit(Opcode::And, vec![lo, hi], Type::BOOL);
                        if *op == 18 {
                            eq
                        } else {
                            self.emit(Opcode::Not, vec![eq], Type::BOOL)
                        }
                    }
                    _ => return Ok(false),
                };
                self.write(Reg::Scc, c);
                Ok(true)
            }
            InstKind::Sopk { op, sdst, simm16 } => {
                let sext = u32::from_le_bytes(
                    i32::from(i16::from_le_bytes(simm16.to_le_bytes())).to_le_bytes(),
                );
                match op {
                    0 => {
                        let k = self.konst(ConstValue::U32(sext));
                        self.swrite(*sdst, &[k]);
                    }
                    3..=14 => {
                        let signed = *op <= 8;
                        let cc = [
                            IntCC::Eq,
                            IntCC::Ne,
                            IntCC::Sgt,
                            IntCC::Sge,
                            IntCC::Slt,
                            IntCC::Sle,
                            IntCC::Eq,
                            IntCC::Ne,
                            IntCC::Ugt,
                            IntCC::Uge,
                            IntCC::Ult,
                            IntCC::Ule,
                        ][usize::from(*op - 3)];
                        let a = self.src(*sdst, u, None)?;
                        let k = self.konst(ConstValue::U32(if signed {
                            sext
                        } else {
                            u32::from(*simm16)
                        }));
                        let c = self.emit(Opcode::ICmp(cc), vec![a, k], Type::BOOL);
                        self.write(Reg::Scc, c);
                    }
                    16 => {
                        let a = self.src(*sdst, u, None)?;
                        let k = self.konst(ConstValue::U32(sext));
                        let r = self.emit(Opcode::IMul, vec![a, k], u);
                        self.swrite(*sdst, &[r]);
                    }
                    _ => return Ok(false),
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_lines)] // one arm per vector opcode family
    fn lift_valu(
        &mut self,
        inst: &Inst,
        name: &str,
        shape: &AluShape,
        flags: FloatFlags,
    ) -> R<bool> {
        let lit = inst.literal;
        let s = &shape.srcs;
        let f = Type::F32;
        let u = Type::U32;
        let Some(dst) = shape.dsts.first().copied() else {
            return Ok(false);
        };
        let vdst = match dst.operand {
            Operand::Vgpr(n) => Some(n),
            _ => None,
        };

        let float2 = |name: &str| -> Option<(Opcode, bool)> {
            Some(match name {
                "v_add_f32" => (Opcode::FAdd, false),
                "v_sub_f32" => (Opcode::FSub, false),
                "v_subrev_f32" => (Opcode::FSub, true),
                "v_mul_f32" => (Opcode::FMul, false),
                "v_mul_legacy_f32" => (Opcode::FMulLegacy, false),
                "v_min_f32" => (Opcode::FMin, false),
                "v_max_f32" => (Opcode::FMax, false),
                _ => return None,
            })
        };
        let float3 = |name: &str| -> Option<Opcode> {
            Some(match name {
                "v_fma_f32" | "v_fmamk_f32" | "v_fmaak_f32" => Opcode::Fma,
                "v_mad_f32" | "v_madmk_f32" | "v_madak_f32" => Opcode::FMad,
                "v_med3_f32" => Opcode::FMed3,
                _ => return None,
            })
        };
        let float1 = |name: &str| -> Option<Opcode> {
            Some(match name {
                "v_rcp_f32" => Opcode::FRcp,
                "v_rsq_f32" => Opcode::FRsq,
                "v_sqrt_f32" => Opcode::FSqrt,
                "v_exp_f32" => Opcode::FExp2,
                "v_log_f32" => Opcode::FLog2,
                "v_floor_f32" => Opcode::FFloor,
                "v_ceil_f32" => Opcode::FCeil,
                "v_trunc_f32" => Opcode::FTrunc,
                "v_fract_f32" => Opcode::FFract,
                "v_rndne_f32" => Opcode::FRoundEven,
                _ => return None,
            })
        };
        let int2 = |name: &str| -> Option<(Opcode, bool)> {
            Some(match name {
                "v_add_nc_u32" => (Opcode::IAdd, false),
                "v_sub_nc_u32" => (Opcode::ISub, false),
                "v_subrev_nc_u32" => (Opcode::ISub, true),
                "v_and_b32" => (Opcode::And, false),
                "v_or_b32" => (Opcode::Or, false),
                "v_xor_b32" => (Opcode::Xor, false),
                "v_lshlrev_b32" => (Opcode::Shl, true),
                "v_lshrrev_b32" => (Opcode::LShr, true),
                "v_ashrrev_i32" => (Opcode::AShr, true),
                "v_min_u32" => (Opcode::UMin, false),
                "v_max_u32" => (Opcode::UMax, false),
                "v_min_i32" => (Opcode::IMin, false),
                "v_max_i32" => (Opcode::IMax, false),
                "v_mul_lo_u32" => (Opcode::IMul, false),
                "v_mul_hi_u32" => (Opcode::IMulHiU, false),
                "v_mul_hi_i32" => (Opcode::IMulHiS, false),
                _ => return None,
            })
        };

        if let (Some((op, swap)), Some(d)) = (float2(name), vdst) {
            let a = self.src(s[0].operand, f, lit)?;
            let b = self.src(s[1].operand, f, lit)?;
            let (a, b, flags) = if swap {
                (b, a, swap_flags(flags))
            } else {
                (a, b, flags)
            };
            let r = self.emit_flags(op, vec![a, b], &[f], flags)[0];
            self.vwrite(d, r)?;
            return Ok(true);
        }
        if let (Some(op), Some(d)) = (float3(name), vdst) {
            if s.len() != 3 {
                return Ok(false);
            }
            let args = vec![
                self.src(s[0].operand, f, lit)?,
                self.src(s[1].operand, f, lit)?,
                self.src(s[2].operand, f, lit)?,
            ];
            let r = self.emit_flags(op, args, &[f], flags)[0];
            self.vwrite(d, r)?;
            return Ok(true);
        }
        if let (true, Some(d)) = (matches!(name, "v_fmac_f32" | "v_mac_f32"), vdst) {
            let op = if name == "v_fmac_f32" {
                Opcode::Fma
            } else {
                Opcode::FMad
            };
            let a = self.src(s[0].operand, f, lit)?;
            let b = self.src(s[1].operand, f, lit)?;
            let c = self.read(Reg::Vgpr(d), f)?;
            let r = self.emit_flags(op, vec![a, b, c], &[f], flags)[0];
            self.vwrite(d, r)?;
            return Ok(true);
        }
        if let (Some(op), Some(d)) = (float1(name), vdst) {
            let a = self.src(s[0].operand, f, lit)?;
            let r = self.emit_flags(op, vec![a], &[f], flags)[0];
            self.vwrite(d, r)?;
            return Ok(true);
        }
        if let Some(rest) = name
            .strip_prefix("v_cmp_")
            .or_else(|| name.strip_prefix("v_cmpx_"))
        {
            return self.lift_compare(name.starts_with("v_cmpx"), rest, shape, lit, flags);
        }

        // Everything below is integer/bitwise: modifiers are not representable.
        if !flags.is_none() {
            return Ok(false);
        }
        if let (Some((op, swap)), Some(d)) = (int2(name), vdst) {
            let a = self.src(s[0].operand, u, lit)?;
            let b = self.src(s[1].operand, u, lit)?;
            let (a, b) = if swap { (b, a) } else { (a, b) };
            let r = self.emit(op, vec![a, b], u);
            self.vwrite(d, r)?;
            return Ok(true);
        }
        match (name, vdst) {
            ("v_mov_b32", Some(d)) => {
                let v = match s[0].operand {
                    o if o.is_register() => {
                        let reg = operand_regs(o, 1, self.wave)[0];
                        self.read_var(reg, self.cur)?
                    }
                    o => self.src(o, u, lit)?,
                };
                self.vwrite(d, v)?;
            }
            ("v_not_b32" | "v_bfrev_b32", Some(d)) => {
                let a = self.src(s[0].operand, u, lit)?;
                let r = self.emit(
                    if name == "v_not_b32" {
                        Opcode::Not
                    } else {
                        Opcode::BitReverse
                    },
                    vec![a],
                    u,
                );
                self.vwrite(d, r)?;
            }
            ("v_bfe_u32" | "v_bfe_i32" | "v_bfi_b32", Some(d)) => {
                let args = vec![
                    self.src(s[0].operand, u, lit)?,
                    self.src(s[1].operand, u, lit)?,
                    self.src(s[2].operand, u, lit)?,
                ];
                let op = match name {
                    "v_bfe_u32" => Opcode::UBfe,
                    "v_bfe_i32" => Opcode::SBfe,
                    _ => Opcode::Bfi,
                };
                let r = self.emit(op, args, u);
                self.vwrite(d, r)?;
            }
            ("v_bcnt_u32_b32", Some(d)) => {
                let a = self.src(s[0].operand, u, lit)?;
                let b = self.src(s[1].operand, u, lit)?;
                let c = self.emit(Opcode::BitCount, vec![a], u);
                let r = self.emit(Opcode::IAdd, vec![c, b], u);
                self.vwrite(d, r)?;
            }
            ("v_cvt_f32_u32" | "v_cvt_f32_i32", Some(d)) => {
                let a = self.src(s[0].operand, u, lit)?;
                let r = self.emit(
                    if name == "v_cvt_f32_u32" {
                        Opcode::U2F
                    } else {
                        Opcode::I2F
                    },
                    vec![a],
                    f,
                );
                self.vwrite(d, r)?;
            }
            ("v_cvt_u32_f32" | "v_cvt_i32_f32", Some(d)) => {
                let a = self.src(s[0].operand, f, lit)?;
                let r = self.emit(
                    if name == "v_cvt_u32_f32" {
                        Opcode::F2U
                    } else {
                        Opcode::F2I
                    },
                    vec![a],
                    u,
                );
                self.vwrite(d, r)?;
            }
            ("v_cndmask_b32", Some(d)) => {
                // SPEC: RDNA2-ISA, §"V_CNDMASK_B32": D = mask[lane] ? S1 : S0 (unverified section no.).
                let a = self.src(s[0].operand, u, lit)?;
                let b = self.src(s[1].operand, u, lit)?;
                let mask: Vec<ValueId> = operand_regs(s[2].operand, s[2].width, self.wave)
                    .into_iter()
                    .map(|r| self.read(r, u))
                    .collect::<R<_>>()?;
                if mask.len() != self.wave.mask_words() {
                    return Ok(false);
                }
                let c = self.emit(Opcode::LaneBit, mask, Type::BOOL);
                let r = self.emit(Opcode::Select, vec![c, b, a], u);
                self.vwrite(d, r)?;
            }
            ("v_permlane16_b32", Some(d)) => {
                let v = self.src(s[0].operand, u, lit)?;
                let lo = self.src(s[1].operand, u, lit)?;
                let hi = self.src(s[2].operand, u, lit)?;
                let r = self.emit(Opcode::WavePermlane16, vec![v, lo, hi], u);
                self.vwrite(d, r)?;
            }
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", Some(d)) => {
                let a = self.src(s[0].operand, u, lit)?;
                let b = self.src(s[1].operand, u, lit)?;
                let r = self.emit(
                    if name.contains("_lo_") {
                        Opcode::MbcntLo
                    } else {
                        Opcode::MbcntHi
                    },
                    vec![a, b],
                    u,
                );
                self.vwrite(d, r)?;
            }
            ("v_writelane_b32", Some(d)) => {
                // Writes one lane regardless of EXEC: no lane_merge.
                let val = self.src(s[0].operand, u, lit)?;
                let lane = self.src(s[1].operand, u, lit)?;
                let old = self.read(Reg::Vgpr(d), u)?;
                let r = self.emit(Opcode::WriteLane, vec![old, val, lane], u);
                self.write(Reg::Vgpr(d), r);
            }
            ("v_readlane_b32", None) => {
                let val = self.src(s[0].operand, u, lit)?;
                let lane = self.src(s[1].operand, u, lit)?;
                let r = self.emit(Opcode::ReadLane, vec![val, lane], u);
                self.swrite(dst.operand, &[r]);
            }
            ("v_readfirstlane_b32", None) => {
                let val = self.src(s[0].operand, u, lit)?;
                let mut args = vec![val];
                args.extend(self.exec_words()?);
                let r = self.emit(Opcode::ReadFirstLane, args, u);
                self.swrite(dst.operand, &[r]);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn lift_compare(
        &mut self,
        cmpx: bool,
        rest: &str,
        shape: &AluShape,
        lit: Option<u32>,
        flags: FloatFlags,
    ) -> R<bool> {
        let Some((cc, ty)) = rest.rsplit_once('_') else {
            return Ok(false);
        };
        let s = &shape.srcs;
        let cond = match ty {
            "f32" => {
                let fcc = match cc {
                    "f" => FloatCC::False,
                    "lt" => FloatCC::Olt,
                    "eq" => FloatCC::Oeq,
                    "le" => FloatCC::Ole,
                    "gt" => FloatCC::Ogt,
                    "lg" => FloatCC::One,
                    "ge" => FloatCC::Oge,
                    "o" => FloatCC::Ord,
                    "u" => FloatCC::Uno,
                    "nge" => FloatCC::Ult,
                    "nlg" => FloatCC::Ueq,
                    "ngt" => FloatCC::Ule,
                    "nle" => FloatCC::Ugt,
                    "neq" => FloatCC::Une,
                    "nlt" => FloatCC::Uge,
                    "tru" => FloatCC::True,
                    _ => return Ok(false),
                };
                let a = self.src(s[0].operand, Type::F32, lit)?;
                let b = self.src(s[1].operand, Type::F32, lit)?;
                if flags.clamp || flags.omod != Omod::None {
                    return Ok(false);
                }
                self.emit_flags(Opcode::FCmp(fcc), vec![a, b], &[Type::BOOL], flags)[0]
            }
            "i32" | "u32" => {
                if !flags.is_none() {
                    return Ok(false);
                }
                let signed = ty == "i32";
                let icc = match cc {
                    "f" => None,
                    "t" => None,
                    "lt" => Some(if signed { IntCC::Slt } else { IntCC::Ult }),
                    "eq" => Some(IntCC::Eq),
                    "le" => Some(if signed { IntCC::Sle } else { IntCC::Ule }),
                    "gt" => Some(if signed { IntCC::Sgt } else { IntCC::Ugt }),
                    "ne" => Some(IntCC::Ne),
                    "ge" => Some(if signed { IntCC::Sge } else { IntCC::Uge }),
                    _ => return Ok(false),
                };
                match icc {
                    Some(icc) => {
                        let a = self.src(s[0].operand, Type::U32, lit)?;
                        let b = self.src(s[1].operand, Type::U32, lit)?;
                        self.emit(Opcode::ICmp(icc), vec![a, b], Type::BOOL)
                    }
                    None => self.konst(ConstValue::Bool(cc == "t")),
                }
            }
            _ => return Ok(false),
        };
        // SPEC: RDNA2-ISA, §"VOPC Instructions" — lanes inactive in EXEC write 0 to the mask (unverified section no.).
        let mut args = vec![cond];
        args.extend(self.exec_words()?);
        let words = self.wave.mask_words();
        let mask = self.emit_flags(
            Opcode::Ballot,
            args,
            &vec![Type::U32; words],
            FloatFlags::NONE,
        );
        if cmpx {
            for (r, &v) in mask_regs(Reg::ExecLo, self.wave).into_iter().zip(&mask) {
                self.write(r, v);
            }
        } else {
            let dst = shape.dsts.first().map_or(Operand::VccLo, |d| d.operand);
            self.swrite(dst, &mask);
        }
        Ok(true)
    }

    // --- finalisation -----------------------------------------------------------

    fn finish(mut self) -> Result<Lifted, LiftError> {
        simplify_block_params(&mut self.f);
        if self.wwm {
            self.diags.push(Diagnostic::new("W-LIFT-WWM", Severity::Warning, None, "EXEC is set from a constant (whole-wave mode); every VALU write keeps its lane_merge"));
        } else {
            let full: Vec<ValueId> = mask_regs(Reg::ExecLo, self.wave)
                .iter()
                .filter_map(|r| self.entry_params.get(r).copied())
                .collect();
            if full.len() == self.wave.mask_words() {
                fold_full_exec_lane_merges(&mut self.f, &full);
            }
        }
        dead_code_elimination(&mut self.f);
        verify(&self.f).map_err(LiftError::Verify)?;
        Ok(Lifted {
            function: self.f,
            diagnostics: self.diags,
        })
    }
}

/// Swaps the per-operand modifier bits of operands 0 and 1 (for `*rev` opcodes).
fn swap_flags(mut flags: FloatFlags) -> FloatFlags {
    let swap = |m: u8| (m & !0b11) | ((m & 1) << 1) | ((m >> 1) & 1);
    flags.abs = swap(flags.abs);
    flags.neg = swap(flags.neg);
    flags
}
