// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-wave` — Wave64 → Wave32 subgroup emulation (`ARCHITECTURE.md` §6).
//!
//! # Mode P: lane pairing
//!
//! A logical Wave64 program runs on a 32-wide physical subgroup; physical
//! invocation `p` carries logical lanes `p` (the *lo* copy) and `p + 32`
//! (the *hi* copy):
//!
//! ```text
//! logical lane   0 … 31 | 32 … 63
//! physical p     0 … 31 |  0 … 31
//! copy           lo     |  hi
//! ```
//!
//! * Wave-uniform values (SGPRs, EXEC/VCC words, ballots) stay single.
//! * Per-lane values are duplicated into lo/hi copies; every per-lane
//!   operation is emitted twice.
//! * Logical EXEC remains *data*. Lifted RDNA code only branches on scalar
//!   conditions, so the physical subgroup is always fully converged and the
//!   physical subgroup operations below are well-defined — no barrier or
//!   reconvergence behaviour changes, so emulation cannot deadlock.
//! * Cross-lane operations become portable subgroup operations
//!   (`subgroup.ballot`, `subgroup.shuffle`, `subgroup.reduce.*`,
//!   `subgroup.invocation_id`), which map 1:1 to SPIR-V
//!   `OpGroupNonUniform*` and DXIL `Wave*` intrinsics.
//!
//! The lowered program computes, for every logical lane, exactly what the
//! Wave64 program computes; [`prism_ir::wavesim`] checks this in tests.
//! Float `wave.reduce.fadd` is the one exception: the reduction order
//! changes (`(lo-half) + (hi-half)`), as it does between any two GPUs.
// SPEC: VK-1.3, §"Subgroups" / VK_EXT_subgroup_size_control requiredSubgroupSize = 32 (unverified section no.).

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use prism_ir::{
    structure, uniformity, verify, BlockCall, BlockId, ConstValue, Diagnostic, EntityId,
    FloatFlags, Function, InstId, IntCC, MachineOp, Opcode, ReduceOp, Severity, Terminator, Type,
    Uniformity, ValueDef, ValueId, VerifyError, WaveWidth,
};

/// Crate version, exposed for diagnostics and `.psoc` provenance records.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Suffix added to opaque machine operations whose per-lane operands were split into lo/hi copies.
pub const PAIRED_SUFFIX: &str = ".pair64";

/// A lowering failure.
#[derive(Clone, Debug)]
pub enum WaveError {
    /// A branch condition differs between lanes (Mode P requires wave-uniform control flow).
    DivergentBranch(BlockId),
    /// An operand that must be wave-uniform is per-lane.
    NonUniformOperand(String),
    /// A side-effecting IR operation with per-lane operands has no paired form.
    Unsupported(String),
    /// The lowered IR failed verification (a bug in the pass).
    Verify(Vec<VerifyError>),
}

impl fmt::Display for WaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DivergentBranch(b) => write!(f, "{b} branches on a per-lane condition; lane pairing requires wave-uniform control flow"),
            Self::NonUniformOperand(m) => write!(f, "operand must be wave-uniform: {m}"),
            Self::Unsupported(m) => write!(f, "no paired lowering for {m}"),
            Self::Verify(errs) => {
                f.write_str("lowered IR failed verification:")?;
                for e in errs {
                    write!(f, "\n  {e}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for WaveError {}

/// Result of [`lower`].
#[derive(Clone, Debug)]
pub struct Lowered {
    /// The lowered function.
    pub function: Function,
    /// Findings (Wave64 assumptions encountered, paired opaque operations, …).
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum M {
    One(ValueId),
    Pair(ValueId, ValueId),
}

impl M {
    const fn lo(self) -> ValueId {
        match self {
            Self::One(v) | Self::Pair(v, _) => v,
        }
    }
    const fn hi(self) -> ValueId {
        match self {
            Self::One(v) | Self::Pair(_, v) => v,
        }
    }
}

struct Lower<'a> {
    src: &'a Function,
    g: Function,
    map: BTreeMap<ValueId, M>,
    blocks: Vec<BlockId>,
    cur: BlockId,
    lane_id: ValueId,
    divergent: Vec<bool>,
    diags: Vec<Diagnostic>,
}

type R<T> = Result<T, WaveError>;

impl Lower<'_> {
    fn is_divergent(&self, v: ValueId) -> bool {
        self.divergent[v.index()]
    }

    fn m(&self, v: ValueId) -> R<M> {
        self.map
            .get(&v)
            .copied()
            .ok_or_else(|| WaveError::Unsupported(format!("{v} used before its lowering")))
    }

    fn uni(&self, v: ValueId, what: &str) -> R<ValueId> {
        match self.m(v)? {
            M::One(x) => Ok(x),
            M::Pair(..) => Err(WaveError::NonUniformOperand(what.to_owned())),
        }
    }

    fn emit(&mut self, op: Opcode, args: Vec<ValueId>, ty: Type) -> ValueId {
        let i = self.g.create_inst(op, args, &[ty], FloatFlags::NONE, None);
        self.g.blocks[self.cur].insts.push(i);
        self.g.insts[i].results[0]
    }

    fn k(&mut self, v: u32) -> ValueId {
        self.emit(Opcode::Const(ConstValue::U32(v)), Vec::new(), Type::U32)
    }

    /// `(word >> lane_id) & 1 != 0`.
    fn bit(&mut self, word: ValueId) -> ValueId {
        let sh = self.emit(Opcode::LShr, vec![word, self.lane_id], Type::U32);
        let one = self.k(1);
        let b = self.emit(Opcode::And, vec![sh, one], Type::U32);
        let zero = self.k(0);
        self.emit(Opcode::ICmp(IntCC::Ne), vec![b, zero], Type::BOOL)
    }

    /// Mask of the lanes below `lane_id` in a 32-bit word: `(1 << id) - 1`.
    fn below(&mut self) -> ValueId {
        let one = self.k(1);
        let sh = self.emit(Opcode::Shl, vec![one, self.lane_id], Type::U32);
        self.emit(Opcode::ISub, vec![sh, one], Type::U32)
    }

    fn shuffle(&mut self, v: ValueId, idx: ValueId) -> ValueId {
        let ty = self.g.value_type(v);
        self.emit(Opcode::SgShuffle, vec![v, idx], ty)
    }

    /// Value of logical lane `lane` (wave-uniform, 0..64) of the per-lane value `v`.
    fn read_logical_lane(&mut self, v: M, lane: ValueId) -> ValueId {
        match v {
            M::One(x) => x,
            M::Pair(lo, hi) => {
                let m63 = self.k(63);
                let l = self.emit(Opcode::And, vec![lane, m63], Type::U32);
                let m31 = self.k(31);
                let idx = self.emit(Opcode::And, vec![l, m31], Type::U32);
                let a = self.shuffle(lo, idx);
                let b = self.shuffle(hi, idx);
                let k32 = self.k(32);
                let is_hi = self.emit(Opcode::ICmp(IntCC::Uge), vec![l, k32], Type::BOOL);
                let ty = self.g.value_type(lo);
                self.emit(Opcode::Select, vec![is_hi, b, a], ty)
            }
        }
    }

    fn origin_offset(&self, i: InstId) -> Option<u32> {
        self.src.insts[i].origin.as_ref().map(|o| o.offset)
    }

    // --- instructions ---------------------------------------------------------

    #[allow(clippy::too_many_lines)] // one arm per logical wave operation
    fn inst(&mut self, i: InstId) -> R<()> {
        let data = self.src.insts[i].clone();
        let a: Vec<M> = data.args.iter().map(|&x| self.m(x)).collect::<R<_>>()?;
        let u = Type::U32;
        let set = |this: &mut Self, r: ValueId, v: M| {
            this.map.insert(r, v);
        };
        match &data.op {
            Opcode::Ballot => {
                let (e_lo, e_hi) = (
                    self.uni(data.args[1], "ballot exec")?,
                    self.uni(data.args[2], "ballot exec")?,
                );
                let mut out = Vec::new();
                for (cond, exec) in [(a[0].lo(), e_lo), (a[0].hi(), e_hi)] {
                    let active = self.bit(exec);
                    let c = self.emit(Opcode::And, vec![cond, active], Type::BOOL);
                    out.push(self.emit(Opcode::SgBallot, vec![c], u));
                }
                set(self, data.results[0], M::One(out[0]));
                set(self, data.results[1], M::One(out[1]));
            }
            Opcode::LaneBit => {
                let (lo, hi) = (
                    self.uni(data.args[0], "lane_bit mask")?,
                    self.uni(data.args[1], "lane_bit mask")?,
                );
                let (bl, bh) = (self.bit(lo), self.bit(hi));
                set(self, data.results[0], M::Pair(bl, bh));
            }
            Opcode::LaneMerge => {
                let (e_lo, e_hi) = (
                    self.uni(data.args[0], "lane_merge exec")?,
                    self.uni(data.args[1], "lane_merge exec")?,
                );
                let ty = self.src.value_type(data.results[0]);
                let al = self.bit(e_lo);
                let lo = self.emit(Opcode::Select, vec![al, a[2].lo(), a[3].lo()], ty);
                let ah = self.bit(e_hi);
                let hi = self.emit(Opcode::Select, vec![ah, a[2].hi(), a[3].hi()], ty);
                set(self, data.results[0], M::Pair(lo, hi));
            }
            Opcode::ReadLane => {
                let lane = self.uni(data.args[1], "readlane lane index")?;
                if let Some(c) = const_u32(self.src, data.args[1]) {
                    if c & 63 >= 32 {
                        self.diags.push(Diagnostic::new(
                            "I-WAVE64-001",
                            Severity::Info,
                            self.origin_offset(i),
                            format!("v_readlane of lane {} (upper half) emulated exactly via the hi copy", c & 63),
                        ));
                    }
                }
                let v = self.read_logical_lane(a[0], lane);
                set(self, data.results[0], M::One(v));
            }
            Opcode::ReadFirstLane => {
                let (e_lo, e_hi) = (
                    self.uni(data.args[1], "readfirstlane exec")?,
                    self.uni(data.args[2], "readfirstlane exec")?,
                );
                let v = if let M::One(x) = a[0] {
                    x
                } else {
                    // first = e_lo != 0 ? ctz(e_lo) : e_hi != 0 ? 32 + ctz(e_hi) : 0
                    let zero = self.k(0);
                    let lo_any = self.emit(Opcode::ICmp(IntCC::Ne), vec![e_lo, zero], Type::BOOL);
                    let hi_any = self.emit(Opcode::ICmp(IntCC::Ne), vec![e_hi, zero], Type::BOOL);
                    let lo_first = self.emit(Opcode::FindLsb, vec![e_lo], u);
                    let hi_ctz = self.emit(Opcode::FindLsb, vec![e_hi], u);
                    let k32 = self.k(32);
                    let hi_first = self.emit(Opcode::IAdd, vec![hi_ctz, k32], u);
                    let hi_or_zero = self.emit(Opcode::Select, vec![hi_any, hi_first, zero], u);
                    let lane = self.emit(Opcode::Select, vec![lo_any, lo_first, hi_or_zero], u);
                    self.read_logical_lane(a[0], lane)
                };
                set(self, data.results[0], M::One(v));
            }
            Opcode::WriteLane => {
                let val = self.uni(data.args[1], "writelane value")?;
                let lane = self.uni(data.args[2], "writelane lane index")?;
                let m63 = self.k(63);
                let l = self.emit(Opcode::And, vec![lane, m63], u);
                let ty = self.src.value_type(data.results[0]);
                let at_lo = self.emit(Opcode::ICmp(IntCC::Eq), vec![self.lane_id, l], Type::BOOL);
                let lo = self.emit(Opcode::Select, vec![at_lo, val, a[0].lo()], ty);
                let k32 = self.k(32);
                let hi_lane = self.emit(Opcode::IAdd, vec![self.lane_id, k32], u);
                let at_hi = self.emit(Opcode::ICmp(IntCC::Eq), vec![hi_lane, l], Type::BOOL);
                let hi = self.emit(Opcode::Select, vec![at_hi, val, a[0].hi()], ty);
                set(self, data.results[0], M::Pair(lo, hi));
            }
            Opcode::MbcntLo | Opcode::MbcntHi => {
                // SPEC: RDNA2-ISA, §"V_MBCNT_LO_U32_B32" / §"V_MBCNT_HI_U32_B32" (unverified section no.).
                let mask = self.uni(data.args[0], "mbcnt mask")?;
                let below = self.below();
                let partial = self.emit(Opcode::And, vec![mask, below], u);
                let partial = self.emit(Opcode::BitCount, vec![partial], u);
                let (lo, hi) = if data.op == Opcode::MbcntLo {
                    // Lanes 0–31 count the mask bits below them; lanes 32–63 count all 32 bits.
                    let full = self.emit(Opcode::BitCount, vec![mask], u);
                    (
                        self.emit(Opcode::IAdd, vec![partial, a[1].lo()], u),
                        self.emit(Opcode::IAdd, vec![full, a[1].hi()], u),
                    )
                } else {
                    self.diags.push(Diagnostic::new(
                        "I-WAVE64-001",
                        Severity::Info,
                        self.origin_offset(i),
                        "v_mbcnt_hi (Wave64 lane counting) emulated exactly",
                    ));
                    (
                        a[1].lo(),
                        self.emit(Opcode::IAdd, vec![partial, a[1].hi()], u),
                    )
                };
                set(self, data.results[0], M::Pair(lo, hi));
            }
            Opcode::WaveSwizzle { pattern } => {
                let v = match a[0] {
                    M::One(x) => M::One(x),
                    M::Pair(lo, hi) => {
                        let src = self.swizzle_index(*pattern);
                        M::Pair(self.shuffle(lo, src), self.shuffle(hi, src))
                    }
                };
                set(self, data.results[0], v);
            }
            Opcode::WavePermlane16 => {
                let (sel_lo, sel_hi) = (
                    self.uni(data.args[1], "permlane16 select")?,
                    self.uni(data.args[2], "permlane16 select")?,
                );
                let v = match a[0] {
                    M::One(x) => M::One(x),
                    M::Pair(lo, hi) => {
                        let src = self.permlane16_index(sel_lo, sel_hi);
                        M::Pair(self.shuffle(lo, src), self.shuffle(hi, src))
                    }
                };
                set(self, data.results[0], v);
            }
            Opcode::WaveReduce(op) => {
                let (e_lo, e_hi) = (
                    self.uni(data.args[1], "reduce exec")?,
                    self.uni(data.args[2], "reduce exec")?,
                );
                let ty = self.src.value_type(data.results[0]);
                let ident = self.emit(Opcode::Const(identity_const(*op)), Vec::new(), ty);
                let mut parts = Vec::new();
                for (v, e) in [(a[0].lo(), e_lo), (a[0].hi(), e_hi)] {
                    let active = self.bit(e);
                    let x = self.emit(Opcode::Select, vec![active, v, ident], ty);
                    parts.push(self.emit(Opcode::SgReduce(*op), vec![x], ty));
                }
                let r = self.combine(*op, parts[0], parts[1], ty);
                set(self, data.results[0], M::One(r));
            }
            Opcode::SgBallot | Opcode::SgShuffle | Opcode::SgReduce(_) | Opcode::SgInvocationId => {
                return Err(WaveError::Unsupported(
                    "physical subgroup operation in a Wave64 program".into(),
                ));
            }
            Opcode::Machine(m) => {
                let any_divergent = data
                    .args
                    .iter()
                    .chain(&data.results)
                    .any(|&v| self.is_divergent(v));
                if !any_divergent {
                    self.copy(i, &data, &a, false);
                } else {
                    // One paired operation: every operand as (lo, hi); per-lane results as (lo, hi).
                    let args: Vec<ValueId> = a.iter().flat_map(|x| [x.lo(), x.hi()]).collect();
                    let mut tys = Vec::new();
                    for &r in &data.results {
                        let t = self.src.value_type(r);
                        tys.push(t);
                        if self.is_divergent(r) {
                            tys.push(t);
                        }
                    }
                    let op = Opcode::Machine(MachineOp {
                        mnemonic: format!("{}{PAIRED_SUFFIX}", m.mnemonic).into(),
                        side_effects: m.side_effects,
                    });
                    let ni = self
                        .g
                        .create_inst(op, args, &tys, data.flags, data.origin.clone());
                    self.g.blocks[self.cur].insts.push(ni);
                    let mut out = self.g.insts[ni].results.clone().into_iter();
                    for &r in &data.results {
                        let first = out
                            .next()
                            .ok_or_else(|| WaveError::Unsupported("paired result count".into()))?;
                        let v = if self.is_divergent(r) {
                            M::Pair(first, out.next().unwrap_or(first))
                        } else {
                            M::One(first)
                        };
                        self.g.values[first].uniformity = self.src.values[r].uniformity;
                        set(self, r, v);
                    }
                }
            }
            op if op.has_side_effects() => {
                if data.args.iter().any(|&v| self.is_divergent(v)) {
                    return Err(WaveError::Unsupported(format!(
                        "{} with per-lane operands",
                        op.name()
                    )));
                }
                self.copy(i, &data, &a, false);
            }
            _ => {
                let per_lane = data
                    .args
                    .iter()
                    .chain(&data.results)
                    .any(|&v| self.is_divergent(v));
                self.copy(i, &data, &a, per_lane);
            }
        }
        Ok(())
    }

    /// Re-emits a non-wave instruction once (uniform) or twice (lo and hi copies).
    fn copy(&mut self, _i: InstId, data: &prism_ir::InstData, a: &[M], per_lane: bool) {
        let tys: Vec<Type> = data
            .results
            .iter()
            .map(|r| self.src.value_type(*r))
            .collect();
        let emit_copy = |this: &mut Self, hi: bool| -> Vec<ValueId> {
            let args = a.iter().map(|x| if hi { x.hi() } else { x.lo() }).collect();
            let ni =
                this.g
                    .create_inst(data.op.clone(), args, &tys, data.flags, data.origin.clone());
            this.g.blocks[this.cur].insts.push(ni);
            this.g.insts[ni].results.clone()
        };
        let lo = emit_copy(self, false);
        if per_lane {
            let hi = emit_copy(self, true);
            for ((r, l), h) in data.results.iter().zip(lo).zip(hi) {
                self.map.insert(*r, M::Pair(l, h));
            }
        } else {
            for (r, l) in data.results.iter().zip(lo) {
                self.map.insert(*r, M::One(l));
            }
        }
    }

    fn swizzle_index(&mut self, pattern: u16) -> ValueId {
        let u = Type::U32;
        let p = u32::from(pattern);
        if p & 0x8000 != 0 {
            // quad-perm: (j & ~3) | ((pattern >> 2*(j & 3)) & 3)
            let m3 = self.k(3);
            let q = self.emit(Opcode::And, vec![self.lane_id, m3], u);
            let one = self.k(1);
            let sh = self.emit(Opcode::Shl, vec![q, one], u);
            let pat = self.k(p & 0xFF);
            let sel = self.emit(Opcode::LShr, vec![pat, sh], u);
            let sel = self.emit(Opcode::And, vec![sel, m3], u);
            let not3 = self.k(!3);
            let base = self.emit(Opcode::And, vec![self.lane_id, not3], u);
            self.emit(Opcode::Or, vec![base, sel], u)
        } else {
            let (and, or, xor) = (
                self.k(p & 0x1F),
                self.k((p >> 5) & 0x1F),
                self.k((p >> 10) & 0x1F),
            );
            let x = self.emit(Opcode::And, vec![self.lane_id, and], u);
            let x = self.emit(Opcode::Or, vec![x, or], u);
            self.emit(Opcode::Xor, vec![x, xor], u)
        }
    }

    fn permlane16_index(&mut self, sel_lo: ValueId, sel_hi: ValueId) -> ValueId {
        let u = Type::U32;
        let m15 = self.k(15);
        let i = self.emit(Opcode::And, vec![self.lane_id, m15], u);
        let k8 = self.k(8);
        let low_half = self.emit(Opcode::ICmp(IntCC::Ult), vec![i, k8], Type::BOOL);
        let word = self.emit(Opcode::Select, vec![low_half, sel_lo, sel_hi], u);
        let m7 = self.k(7);
        let nib = self.emit(Opcode::And, vec![i, m7], u);
        let two = self.k(2);
        let sh = self.emit(Opcode::Shl, vec![nib, two], u);
        let s = self.emit(Opcode::LShr, vec![word, sh], u);
        let s = self.emit(Opcode::And, vec![s, m15], u);
        let not15 = self.k(!15);
        let row = self.emit(Opcode::And, vec![self.lane_id, not15], u);
        self.emit(Opcode::Or, vec![row, s], u)
    }

    fn combine(&mut self, op: ReduceOp, a: ValueId, b: ValueId, ty: Type) -> ValueId {
        let o = match op {
            ReduceOp::IAdd => Opcode::IAdd,
            ReduceOp::UMin => Opcode::UMin,
            ReduceOp::UMax => Opcode::UMax,
            ReduceOp::IMin => Opcode::IMin,
            ReduceOp::IMax => Opcode::IMax,
            ReduceOp::And => Opcode::And,
            ReduceOp::Or => Opcode::Or,
            ReduceOp::Xor => Opcode::Xor,
            ReduceOp::FAdd => Opcode::FAdd,
            ReduceOp::FMin => Opcode::FMin,
            ReduceOp::FMax => Opcode::FMax,
        };
        self.emit(o, vec![a, b], ty)
    }

    fn terminator(&mut self, b: BlockId) -> R<()> {
        let t = self.src.blocks[b]
            .terminator
            .clone()
            .ok_or_else(|| WaveError::Unsupported(format!("{b} has no terminator")))?;
        let call = |this: &Self, c: &BlockCall| -> R<BlockCall> {
            let mut args = Vec::new();
            for &a in &c.args {
                match this.m(a)? {
                    M::One(x) => args.push(x),
                    M::Pair(lo, hi) => {
                        args.push(lo);
                        args.push(hi);
                    }
                }
            }
            Ok(BlockCall {
                block: this.blocks[c.block.index()],
                args,
            })
        };
        let nt = match &t {
            Terminator::Br(c) => Terminator::Br(call(self, c)?),
            Terminator::BrIf {
                cond,
                then_dest,
                else_dest,
                kind,
            } => {
                let c = match self.m(*cond)? {
                    M::One(x) => x,
                    M::Pair(..) => return Err(WaveError::DivergentBranch(b)),
                };
                Terminator::BrIf {
                    cond: c,
                    then_dest: call(self, then_dest)?,
                    else_dest: call(self, else_dest)?,
                    kind: *kind,
                }
            }
            Terminator::Return => Terminator::Return,
            Terminator::Unreachable => Terminator::Unreachable,
        };
        let nb = self.blocks[b.index()];
        self.g.set_terminator(nb, nt);
        Ok(())
    }
}

fn const_u32(f: &Function, v: ValueId) -> Option<u32> {
    match f.values[v].def {
        ValueDef::Result(i, 0) => match f.insts[i].op {
            Opcode::Const(ConstValue::U32(c)) => Some(c),
            _ => None,
        },
        _ => None,
    }
}

const fn identity_const(op: ReduceOp) -> ConstValue {
    match op {
        ReduceOp::IAdd | ReduceOp::UMax | ReduceOp::Or | ReduceOp::Xor => ConstValue::U32(0),
        ReduceOp::UMin | ReduceOp::And => ConstValue::U32(u32::MAX),
        ReduceOp::IMin => ConstValue::U32(0x7FFF_FFFF),
        ReduceOp::IMax => ConstValue::U32(0x8000_0000),
        ReduceOp::FAdd => ConstValue::F32(0x8000_0000),
        ReduceOp::FMin => ConstValue::F32(0x7F80_0000),
        ReduceOp::FMax => ConstValue::F32(0xFF80_0000),
    }
}

/// Lowers `f` to run with physical subgroups of `target` lanes.
///
/// A Wave64 function lowered to Wave32 uses lane pairing (Mode P); every
/// other combination is returned unchanged.
///
/// # Errors
/// See [`WaveError`].
pub fn lower(f: &Function, target: WaveWidth) -> Result<Lowered, WaveError> {
    if f.wave != WaveWidth::Wave64 || target == WaveWidth::Wave64 {
        let note = Diagnostic::new(
            "I-WAVE-NATIVE",
            Severity::Info,
            None,
            format!("{} program runs natively on {target} subgroups", f.wave),
        );
        return Ok(Lowered {
            function: f.clone(),
            diagnostics: vec![note],
        });
    }

    // Per-lane classification.
    let mut analysed = f.clone();
    let s = structure::analyze(&analysed);
    uniformity::analyze(&mut analysed, &s);
    let divergent: Vec<bool> = analysed
        .values
        .iter()
        .map(|(_, d)| d.uniformity > Uniformity::Uniform)
        .collect();

    let mut g = Function::new(f.name.clone(), WaveWidth::Wave32);
    g.float_mode = f.float_mode;
    let mut lw = Lower {
        src: f,
        g,
        map: BTreeMap::new(),
        blocks: Vec::new(),
        cur: BlockId::from_index(0),
        lane_id: ValueId::from_index(0),
        divergent,
        diags: Vec::new(),
    };
    lw.cur = lw.g.entry;

    // Parameters.
    for &p in &f.params {
        let d = &f.values[p];
        let name = d.name.as_deref().unwrap_or("arg").to_owned();
        let m = if lw.is_divergent(p) {
            let lo =
                lw.g.add_param(d.ty, d.uniformity, Some(&format!("{name}.lo")));
            let hi =
                lw.g.add_param(d.ty, d.uniformity, Some(&format!("{name}.hi")));
            M::Pair(lo, hi)
        } else {
            M::One(lw.g.add_param(d.ty, d.uniformity, Some(&name)))
        };
        lw.map.insert(p, m);
    }

    // Blocks: the source entry maps onto the new entry; block parameters are paired.
    for (b, data) in f.blocks.iter() {
        let nb = if b == f.entry {
            lw.g.entry
        } else {
            lw.g.add_block()
        };
        lw.blocks.push(nb);
        for &p in &data.params {
            let ty = f.values[p].ty;
            let m = if lw.is_divergent(p) {
                M::Pair(
                    lw.g.add_block_param(nb, ty, Uniformity::Divergent),
                    lw.g.add_block_param(nb, ty, Uniformity::Divergent),
                )
            } else {
                M::One(lw.g.add_block_param(nb, ty, f.values[p].uniformity))
            };
            lw.map.insert(p, m);
        }
        lw.g.blocks[nb].annotations.clone_from(&data.annotations);
    }

    // The physical lane id, available everywhere.
    lw.cur = lw.g.entry;
    lw.lane_id = lw.emit(Opcode::SgInvocationId, Vec::new(), Type::U32);

    // Instructions in reverse post-order (definitions before uses), then terminators.
    let order: Vec<BlockId> = s
        .dom
        .rpo()
        .iter()
        .map(|&i| BlockId::from_index(i))
        .collect();
    for &b in &order {
        lw.cur = lw.blocks[b.index()];
        for &i in &f.blocks[b].insts {
            lw.inst(i)?;
        }
    }
    for &b in &order {
        lw.terminator(b)?;
    }
    for (b, _) in f.blocks.iter() {
        if lw.g.blocks[lw.blocks[b.index()]].terminator.is_none() {
            // Unreachable source block: keep the IR well-formed.
            let nb = lw.blocks[b.index()];
            lw.g.set_terminator(nb, Terminator::Unreachable);
        }
    }

    let paired = lw.g.placed_insts().filter(|&(_, i)| matches!(&lw.g.insts[i].op, Opcode::Machine(m) if m.mnemonic.ends_with(PAIRED_SUFFIX))).count();
    if paired > 0 {
        lw.diags.push(Diagnostic::new(
            "I-WAVE-PAIRED",
            Severity::Info,
            None,
            format!("{paired} opaque per-lane operation(s) carry lo/hi operand pairs (`{PAIRED_SUFFIX}`); the backend issues them per half-wave"),
        ));
    }
    lw.diags.push(Diagnostic::new(
        "I-WAVE-MODE-P",
        Severity::Info,
        None,
        "Wave64 lowered to Wave32 by lane pairing: dispatch with requiredSubgroupSize = 32 and half the X workgroup size",
    ));
    verify(&lw.g).map_err(WaveError::Verify)?;
    Ok(Lowered {
        function: lw.g,
        diagnostics: lw.diags,
    })
}
