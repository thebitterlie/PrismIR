// SPDX-License-Identifier: GPL-3.0-or-later
//! LLVM 3.7 module writer with deferred value numbering.
//!
//! LLVM bitcode numbers module values as *functions, then module constants,
//! then instruction results*, and encodes operands relative to the current
//! instruction. This writer records symbolic operands ([`V`]) and assigns
//! numbers only in [`Writer::finish`], so constants and `dx.op` declarations
//! can be requested at any point during lowering and `phi` operands may refer
//! forward.
// SPEC: DXIL, §"LLVM Bitcode version" — LLVM 3.7 record layouts (unverified section no.).

use std::collections::BTreeMap;

use prism_frontend::dxil::bitwriter::BitWriter;
use prism_frontend::dxil::module::block_id;

/// A symbolic value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum V {
    /// The *n*-th declared function.
    Func(u32),
    /// The *n*-th module constant.
    Const(u32),
    /// The *n*-th value-producing instruction.
    Inst(u32),
}

/// Interned LLVM types.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ty {
    /// `void`.
    Void,
    /// `iN`.
    Int(u32),
    /// `half`.
    Half,
    /// `float`.
    Float,
    /// `double`.
    Double,
    /// `T*`.
    Pointer(u32),
    /// Named struct.
    Struct(String, Vec<u32>),
    /// Function type.
    Function(u32, Vec<u32>),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ConstKind {
    Int(i64),
    Float(u64),
    Undef,
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Lit(u64),
    Rel(V),
    SignedRel(V),
}

#[derive(Clone, Debug)]
struct Rec {
    code: u32,
    ops: Vec<Op>,
    /// Number of instruction values defined before this record.
    inst_num: u32,
}

/// Comparison predicate codes (`FCMP_*` 0–15, `ICMP_*` 32–41).
pub mod pred {
    /// `fcmp false`.
    pub const F_FALSE: u64 = 0;
    /// `fcmp true`.
    pub const F_TRUE: u64 = 15;
    /// `icmp eq`.
    pub const I_EQ: u64 = 32;
    /// `icmp ne`.
    pub const I_NE: u64 = 33;
    /// `icmp ugt`.
    pub const I_UGT: u64 = 34;
    /// `icmp uge`.
    pub const I_UGE: u64 = 35;
    /// `icmp ult`.
    pub const I_ULT: u64 = 36;
    /// `icmp ule`.
    pub const I_ULE: u64 = 37;
    /// `icmp sgt`.
    pub const I_SGT: u64 = 38;
    /// `icmp sge`.
    pub const I_SGE: u64 = 39;
    /// `icmp slt`.
    pub const I_SLT: u64 = 40;
    /// `icmp sle`.
    pub const I_SLE: u64 = 41;
}

/// `CAST` opcodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cast {
    /// `trunc`.
    Trunc = 0,
    /// `zext`.
    ZExt = 1,
    /// `sext`.
    SExt = 2,
    /// `fptoui`.
    FpToUi = 3,
    /// `fptosi`.
    FpToSi = 4,
    /// `uitofp`.
    UiToFp = 5,
    /// `sitofp`.
    SiToFp = 6,
    /// `fptrunc`.
    FpTrunc = 7,
    /// `fpext`.
    FpExt = 8,
    /// `bitcast`.
    Bitcast = 11,
}

/// `BINOP` opcodes (float variants are selected by the operand type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bin {
    /// `add` / `fadd`.
    Add = 0,
    /// `sub` / `fsub`.
    Sub = 1,
    /// `mul` / `fmul`.
    Mul = 2,
    /// `fdiv` (as `sdiv` on floats).
    FDiv = 4,
    /// `shl`.
    Shl = 7,
    /// `lshr`.
    LShr = 8,
    /// `ashr`.
    AShr = 9,
    /// `and`.
    And = 10,
    /// `or`.
    Or = 11,
    /// `xor`.
    Xor = 12,
}

#[derive(Clone, Debug)]
struct FnDecl {
    name: String,
    ty: u32,
    proto: bool,
}

/// Handle to a phi whose incoming list is filled in later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiSlot {
    block: usize,
    index: usize,
}

/// One LLVM module with a single function body.
#[derive(Debug, Default)]
pub struct Writer {
    types: Vec<Ty>,
    type_ids: BTreeMap<Ty, u32>,
    fns: Vec<FnDecl>,
    fn_ids: BTreeMap<String, u32>,
    consts: Vec<(u32, ConstKind)>,
    const_ids: BTreeMap<(u32, ConstKind), u32>,
    inst_types: Vec<u32>,
    blocks: Vec<Vec<Rec>>,
    cur: usize,
}

fn signed(v: i64) -> u64 {
    if v >= 0 {
        v.unsigned_abs() << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

fn chars(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

impl Writer {
    /// Creates an empty module.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Interns a type.
    pub fn ty(&mut self, t: Ty) -> u32 {
        if let Some(&id) = self.type_ids.get(&t) {
            return id;
        }
        let id = u32::try_from(self.types.len()).unwrap_or(u32::MAX);
        self.types.push(t.clone());
        self.type_ids.insert(t, id);
        id
    }

    /// The type of a value.
    #[must_use]
    pub fn type_of(&self, v: V) -> u32 {
        match v {
            V::Func(i) => self.fns[i as usize].ty,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.inst_types[i as usize],
        }
    }

    /// Struct member types of `ty`, if it is a struct.
    #[must_use]
    pub fn struct_members(&self, ty: u32) -> Option<&[u32]> {
        match self.types.get(ty as usize)? {
            Ty::Struct(_, m) => Some(m),
            _ => None,
        }
    }

    /// Declares (`proto`) or defines a function, once per name.
    pub fn function(&mut self, name: &str, ret: u32, params: &[u32], proto: bool) -> V {
        if let Some(&i) = self.fn_ids.get(name) {
            return V::Func(i);
        }
        let ty = self.ty(Ty::Function(ret, params.to_vec()));
        let i = u32::try_from(self.fns.len()).unwrap_or(u32::MAX);
        self.fns.push(FnDecl {
            name: name.to_owned(),
            ty,
            proto,
        });
        self.fn_ids.insert(name.to_owned(), i);
        V::Func(i)
    }

    fn constant(&mut self, ty: u32, k: ConstKind) -> V {
        if let Some(&i) = self.const_ids.get(&(ty, k.clone())) {
            return V::Const(i);
        }
        let i = u32::try_from(self.consts.len()).unwrap_or(u32::MAX);
        self.consts.push((ty, k.clone()));
        self.const_ids.insert((ty, k), i);
        V::Const(i)
    }

    /// Integer constant (sign-extended into the record).
    pub fn const_int(&mut self, ty: u32, v: i64) -> V {
        self.constant(ty, ConstKind::Int(v))
    }

    /// Float constant from its bit pattern.
    pub fn const_float(&mut self, ty: u32, bits: u64) -> V {
        self.constant(ty, ConstKind::Float(bits))
    }

    /// `undef` of a type.
    pub fn undef(&mut self, ty: u32) -> V {
        self.constant(ty, ConstKind::Undef)
    }

    /// Creates `n` basic blocks (block 0 is the entry) and selects block 0.
    pub fn blocks(&mut self, n: usize) {
        self.blocks = vec![Vec::new(); n.max(1)];
        self.cur = 0;
    }

    /// Selects the insertion block.
    pub fn switch_to(&mut self, b: usize) {
        self.cur = b;
    }

    fn push(&mut self, code: u32, ops: Vec<Op>, result: Option<u32>) -> Option<V> {
        let inst_num = u32::try_from(self.inst_types.len()).unwrap_or(u32::MAX);
        self.blocks[self.cur].push(Rec {
            code,
            ops,
            inst_num,
        });
        result.map(|t| {
            self.inst_types.push(t);
            V::Inst(inst_num)
        })
    }

    /// `call callee(args…)`; returns the result unless the callee returns `void`.
    pub fn call(&mut self, callee: V, args: &[V]) -> Option<V> {
        let fnty = self.type_of(callee);
        let ret = match &self.types[fnty as usize] {
            Ty::Function(r, _) => *r,
            _ => return None,
        };
        let mut ops = vec![
            Op::Lit(0),
            Op::Lit(1 << 15),
            Op::Lit(u64::from(fnty)),
            Op::Rel(callee),
        ];
        ops.extend(args.iter().map(|a| Op::Rel(*a)));
        let is_void = self.types[ret as usize] == Ty::Void;
        self.push(34, ops, (!is_void).then_some(ret))
    }

    /// Binary operator.
    pub fn bin(&mut self, op: Bin, a: V, b: V) -> V {
        let t = self.type_of(a);
        self.push(2, vec![Op::Rel(a), Op::Rel(b), Op::Lit(op as u64)], Some(t))
            .unwrap_or(V::Inst(0))
    }

    /// Cast to `dest`.
    pub fn cast(&mut self, op: Cast, v: V, dest: u32) -> V {
        self.push(
            3,
            vec![Op::Rel(v), Op::Lit(u64::from(dest)), Op::Lit(op as u64)],
            Some(dest),
        )
        .unwrap_or(V::Inst(0))
    }

    /// Comparison with a raw predicate code (see [`pred`]).
    pub fn cmp(&mut self, predicate: u64, a: V, b: V) -> V {
        let i1 = self.ty(Ty::Int(1));
        self.push(
            28,
            vec![Op::Rel(a), Op::Rel(b), Op::Lit(predicate)],
            Some(i1),
        )
        .unwrap_or(V::Inst(0))
    }

    /// `select c, t, e`.
    pub fn select(&mut self, c: V, t: V, e: V) -> V {
        let ty = self.type_of(t);
        self.push(29, vec![Op::Rel(t), Op::Rel(e), Op::Rel(c)], Some(ty))
            .unwrap_or(V::Inst(0))
    }

    /// `extractvalue agg, idx`.
    pub fn extract(&mut self, agg: V, idx: u32) -> V {
        let t = self
            .struct_members(self.type_of(agg))
            .and_then(|m| m.get(idx as usize).copied())
            .unwrap_or(0);
        self.push(26, vec![Op::Rel(agg), Op::Lit(u64::from(idx))], Some(t))
            .unwrap_or(V::Inst(0))
    }

    /// A phi whose incoming list is supplied later with [`Writer::set_phi`].
    pub fn phi(&mut self, ty: u32) -> (V, PhiSlot) {
        let slot = PhiSlot {
            block: self.cur,
            index: self.blocks[self.cur].len(),
        };
        let v = self
            .push(16, vec![Op::Lit(u64::from(ty))], Some(ty))
            .unwrap_or(V::Inst(0));
        (v, slot)
    }

    /// Supplies the `(value, predecessor block)` pairs of a phi.
    pub fn set_phi(&mut self, slot: PhiSlot, incoming: &[(V, usize)]) {
        let rec = &mut self.blocks[slot.block][slot.index];
        for &(v, bb) in incoming {
            rec.ops.push(Op::SignedRel(v));
            rec.ops.push(Op::Lit(bb as u64));
        }
    }

    /// `br target`.
    pub fn br(&mut self, target: usize) {
        self.push(11, vec![Op::Lit(target as u64)], None);
    }

    /// `br cond, then, else`.
    pub fn br_cond(&mut self, cond: V, then_bb: usize, else_bb: usize) {
        self.push(
            11,
            vec![
                Op::Lit(then_bb as u64),
                Op::Lit(else_bb as u64),
                Op::Rel(cond),
            ],
            None,
        );
    }

    /// `ret void`.
    pub fn ret_void(&mut self) {
        self.push(10, Vec::new(), None);
    }

    /// `unreachable`.
    pub fn unreachable(&mut self) {
        self.push(15, Vec::new(), None);
    }

    fn number(&self, v: V) -> u64 {
        let nf = self.fns.len() as u64;
        let nc = self.consts.len() as u64;
        match v {
            V::Func(i) => u64::from(i),
            V::Const(i) => nf + u64::from(i),
            V::Inst(i) => nf + nc + u64::from(i),
        }
    }

    /// Serialises the module to LLVM bitcode.
    ///
    /// # Errors
    /// Fails if an operand refers forward outside a phi (the IR was not in dominance order).
    pub fn finish(self) -> Result<Vec<u8>, String> {
        let mut w = BitWriter::with_bitcode_magic();
        w.enter_block(block_id::IDENTIFICATION, 3);
        w.record(1, &chars("PrismIR DXIL backend"));
        w.record(2, &[0]);
        w.end_block();

        w.enter_block(block_id::MODULE, 3);
        w.record(1, &[1]);
        w.record(2, &chars("dxil-ms-dx"));
        w.record(
            3,
            &chars(
                "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        );

        w.enter_block(block_id::TYPE_NEW, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                Ty::Void => w.record(2, &[]),
                Ty::Int(b) => w.record(7, &[u64::from(*b)]),
                Ty::Half => w.record(10, &[]),
                Ty::Float => w.record(3, &[]),
                Ty::Double => w.record(4, &[]),
                Ty::Pointer(p) => w.record(8, &[u64::from(*p), 0]),
                Ty::Struct(name, elems) => {
                    w.record(19, &chars(name));
                    let mut ops = vec![0];
                    ops.extend(elems.iter().map(|e| u64::from(*e)));
                    w.record(20, &ops);
                }
                Ty::Function(ret, params) => {
                    let mut ops = vec![0, u64::from(*ret)];
                    ops.extend(params.iter().map(|p| u64::from(*p)));
                    w.record(21, &ops);
                }
            }
        }
        w.end_block();

        for f in &self.fns {
            w.record(
                8,
                &[u64::from(f.ty), 0, u64::from(f.proto), 0, 0, 0, 0, 0, 0, 0],
            );
        }
        if !self.consts.is_empty() {
            w.enter_block(block_id::CONSTANTS, 4);
            let mut cur = None;
            for (ty, k) in &self.consts {
                if cur != Some(*ty) {
                    w.record(1, &[u64::from(*ty)]);
                    cur = Some(*ty);
                }
                match k {
                    ConstKind::Int(v) => w.record(4, &[signed(*v)]),
                    ConstKind::Float(bits) => w.record(6, &[*bits]),
                    ConstKind::Undef => w.record(3, &[]),
                }
            }
            w.end_block();
        }

        w.enter_block(block_id::FUNCTION, 4);
        w.record(1, &[self.blocks.len() as u64]);
        let base = (self.fns.len() + self.consts.len()) as u64;
        for block in &self.blocks {
            for rec in block {
                let here = base + u64::from(rec.inst_num);
                let mut ops = Vec::with_capacity(rec.ops.len());
                for op in &rec.ops {
                    ops.push(match *op {
                        Op::Lit(l) => l,
                        Op::Rel(v) => {
                            let n = self.number(v);
                            if n >= here {
                                return Err(format!(
                                    "forward reference to value {n} at instruction {here}"
                                ));
                            }
                            here - n
                        }
                        Op::SignedRel(v) => {
                            let n = i64::try_from(self.number(v)).map_err(|e| e.to_string())?;
                            signed(i64::try_from(here).map_err(|e| e.to_string())? - n)
                        }
                    });
                }
                w.record(rec.code, &ops);
            }
        }
        w.end_block();

        w.enter_block(block_id::VALUE_SYMTAB, 4);
        for (i, f) in self.fns.iter().enumerate() {
            let mut ops = vec![i as u64];
            ops.extend(chars(&f.name));
            w.record(1, &ops);
        }
        w.end_block();
        w.end_block();
        Ok(w.finish())
    }
}
