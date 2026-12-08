// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal LLVM 3.7 / DXIL module writer.
//!
//! Authors synthetic DXIL test shaders without any third-party compiler
//! (`CONTRIBUTING.md` §7) and is the seed of the Milestone 4 DXIL backend. It emits
//! the record layouts the reader in [`super::lift`] consumes: type table,
//! module-level constants, function declarations, one function body with
//! relative value ids, and a module value symbol table.
//!
//! This is a tool for trusted, in-repo input: misuse (e.g. declaring a
//! function after creating constants) panics.
// SPEC: DXIL, §"LLVM Bitcode version" (LLVM 3.7 record layouts) (unverified section no.).

use std::collections::BTreeMap;

use super::bitwriter::BitWriter;
use super::module::block_id;

/// A module-level or body value (absolute value id).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Val(pub u32);

/// Integer/float binary operators (LLVM `BINOP` opcodes; float variants by operand type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    /// `add` / `fadd`.
    Add = 0,
    /// `sub` / `fsub`.
    Sub = 1,
    /// `mul` / `fmul`.
    Mul = 2,
    /// `udiv`.
    UDiv = 3,
    /// `sdiv` / `fdiv`.
    SDiv = 4,
    /// `and`.
    And = 10,
    /// `or`.
    Or = 11,
    /// `xor`.
    Xor = 12,
}

/// Floating-point comparison predicates (LLVM `FCMP_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FPred {
    /// Ordered equal.
    Oeq = 1,
    /// Ordered greater.
    Ogt = 2,
    /// Ordered greater or equal.
    Oge = 3,
    /// Ordered less.
    Olt = 4,
    /// Ordered less or equal.
    Ole = 5,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TypeKey {
    Void,
    Int(u32),
    Half,
    Float,
    Pointer(u32),
    Struct(String, Vec<u32>),
    Function(u32, Vec<u32>),
}

#[derive(Clone, Debug)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
}

#[derive(Clone, Debug)]
struct FnDecl {
    name: String,
    ty: u32,
    proto: bool,
}

/// Builds one DXIL module with a single function body.
#[derive(Debug, Default)]
pub struct ModuleBuilder {
    types: Vec<TypeKey>,
    type_ids: BTreeMap<TypeKey, u32>,
    functions: Vec<FnDecl>,
    constants: Vec<(u32, Const)>,
    const_ids: BTreeMap<(u32, String), Val>,
    val_types: Vec<u32>,
    blocks: Vec<Vec<(u32, Vec<u64>)>>,
    cur: usize,
    body_started: bool,
    body_fn: Option<usize>,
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

impl ModuleBuilder {
    /// Creates an empty module.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn ty(&mut self, key: TypeKey) -> u32 {
        if let Some(&id) = self.type_ids.get(&key) {
            return id;
        }
        let id = u32::try_from(self.types.len()).expect("type table overflow");
        self.types.push(key.clone());
        self.type_ids.insert(key, id);
        id
    }

    /// `void`.
    pub fn ty_void(&mut self) -> u32 {
        self.ty(TypeKey::Void)
    }
    /// `iN`.
    pub fn ty_int(&mut self, bits: u32) -> u32 {
        self.ty(TypeKey::Int(bits))
    }
    /// `half`.
    pub fn ty_half(&mut self) -> u32 {
        self.ty(TypeKey::Half)
    }
    /// `float`.
    pub fn ty_float(&mut self) -> u32 {
        self.ty(TypeKey::Float)
    }
    /// `T*` (address space 0).
    pub fn ty_ptr(&mut self, pointee: u32) -> u32 {
        self.ty(TypeKey::Pointer(pointee))
    }
    /// Named struct.
    pub fn ty_struct(&mut self, name: &str, elems: &[u32]) -> u32 {
        self.ty(TypeKey::Struct(name.into(), elems.to_vec()))
    }
    /// Function type.
    pub fn ty_fn(&mut self, ret: u32, params: &[u32]) -> u32 {
        self.ty(TypeKey::Function(ret, params.to_vec()))
    }

    /// `%dx.types.Handle = { i8* }`.
    pub fn ty_handle(&mut self) -> u32 {
        let i8t = self.ty_int(8);
        let p = self.ty_ptr(i8t);
        self.ty_struct("dx.types.Handle", &[p])
    }
    /// `%dx.types.ResRet.f32 = { float ×4, i32 }`.
    pub fn ty_resret_f32(&mut self) -> u32 {
        let f = self.ty_float();
        let i = self.ty_int(32);
        self.ty_struct("dx.types.ResRet.f32", &[f, f, f, f, i])
    }
    /// `%dx.types.CBufRet.f32 = { float ×4 }`.
    pub fn ty_cbufret_f32(&mut self) -> u32 {
        let f = self.ty_float();
        self.ty_struct("dx.types.CBufRet.f32", &[f, f, f, f])
    }

    /// Declares (`proto`) or defines a function. All functions must be declared before any constant.
    ///
    /// # Panics
    /// If constants were already created.
    pub fn function(&mut self, name: &str, ret: u32, params: &[u32], proto: bool) -> Val {
        assert!(
            self.constants.is_empty(),
            "declare every function before creating constants"
        );
        let ty = self.ty_fn(ret, params);
        let id = Val(u32::try_from(self.val_types.len()).expect("value overflow"));
        self.functions.push(FnDecl {
            name: name.into(),
            ty,
            proto,
        });
        self.val_types.push(ty);
        if !proto {
            self.body_fn = Some(self.functions.len() - 1);
        }
        id
    }

    fn constant(&mut self, ty: u32, key: String, c: Const) -> Val {
        assert!(
            !self.body_started,
            "create every constant before the function body"
        );
        if let Some(&v) = self.const_ids.get(&(ty, key.clone())) {
            return v;
        }
        let id = Val(u32::try_from(self.val_types.len()).expect("value overflow"));
        self.constants.push((ty, c));
        self.val_types.push(ty);
        self.const_ids.insert((ty, key), id);
        id
    }

    /// Integer constant of type `ty`.
    pub fn const_int(&mut self, ty: u32, v: i64) -> Val {
        self.constant(ty, format!("i{v}"), Const::Int(v))
    }
    /// `float` constant.
    pub fn const_f32(&mut self, v: f32) -> Val {
        let t = self.ty_float();
        self.constant(
            t,
            format!("f{:08x}", v.to_bits()),
            Const::Float(v.to_bits()),
        )
    }
    /// `undef` of type `ty`.
    pub fn undef(&mut self, ty: u32) -> Val {
        self.constant(ty, "undef".into(), Const::Undef)
    }

    /// Starts the body; returns the entry block index (0).
    pub fn begin_body(&mut self) -> usize {
        self.body_started = true;
        self.blocks.push(Vec::new());
        self.cur = 0;
        0
    }

    /// Appends a new basic block and returns its index.
    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Vec::new());
        self.blocks.len() - 1
    }

    /// Makes `b` the insertion block. Blocks must be filled in layout order.
    ///
    /// # Panics
    /// If `b` is before the current block.
    pub fn switch_to(&mut self, b: usize) {
        assert!(b >= self.cur, "blocks must be filled in layout order");
        self.cur = b;
    }

    fn next(&self) -> u64 {
        u64::try_from(self.val_types.len()).unwrap_or(0)
    }

    fn rel(&self, v: Val) -> u64 {
        self.next() - u64::from(v.0)
    }

    fn push(&mut self, code: u32, ops: Vec<u64>, result_ty: Option<u32>) -> Option<Val> {
        self.blocks[self.cur].push((code, ops));
        result_ty.map(|t| {
            let id = Val(u32::try_from(self.val_types.len()).expect("value overflow"));
            self.val_types.push(t);
            id
        })
    }

    fn type_of(&self, v: Val) -> u32 {
        self.val_types[v.0 as usize]
    }

    /// Calls `callee` (a declared function) with `args`; returns the result unless `void`.
    pub fn call(&mut self, callee: Val, args: &[Val]) -> Option<Val> {
        let fnty = self.type_of(callee);
        let ret = match &self.types[fnty as usize] {
            TypeKey::Function(r, _) => *r,
            _ => panic!("callee is not a function"),
        };
        let mut ops = vec![0, 1 << 15, u64::from(fnty), self.rel(callee)];
        ops.extend(args.iter().map(|a| self.rel(*a)));
        let is_void = self.types[ret as usize] == TypeKey::Void;
        self.push(34, ops, (!is_void).then_some(ret))
    }

    /// Binary operator.
    pub fn binop(&mut self, op: BinOp, a: Val, b: Val) -> Val {
        let t = self.type_of(a);
        let ops = vec![self.rel(a), self.rel(b), op as u64];
        self.push(2, ops, Some(t)).expect("binop result")
    }

    /// Floating-point comparison.
    pub fn fcmp(&mut self, p: FPred, a: Val, b: Val) -> Val {
        let i1 = self.ty_int(1);
        let ops = vec![self.rel(a), self.rel(b), p as u64];
        self.push(28, ops, Some(i1)).expect("cmp result")
    }

    /// `extractvalue agg, idx`.
    pub fn extract(&mut self, agg: Val, idx: u32) -> Val {
        let elem = match &self.types[self.type_of(agg) as usize] {
            TypeKey::Struct(_, e) => e[idx as usize],
            _ => panic!("extractvalue on a non-struct"),
        };
        let ops = vec![self.rel(agg), u64::from(idx)];
        self.push(26, ops, Some(elem)).expect("extract result")
    }

    /// `select c, t, e`.
    pub fn select(&mut self, c: Val, t: Val, e: Val) -> Val {
        let ty = self.type_of(t);
        let ops = vec![self.rel(t), self.rel(e), self.rel(c)];
        self.push(29, ops, Some(ty)).expect("select result")
    }

    /// `phi ty [v, bb]…` (values may be forward references).
    pub fn phi(&mut self, ty: u32, incoming: &[(Val, usize)]) -> Val {
        let mut ops = vec![u64::from(ty)];
        let next = i64::try_from(self.next()).unwrap_or(0);
        for &(v, bb) in incoming {
            ops.push(signed(next - i64::from(v.0)));
            ops.push(bb as u64);
        }
        self.push(16, ops, Some(ty)).expect("phi result")
    }

    /// Unconditional branch.
    pub fn br(&mut self, target: usize) {
        self.push(11, vec![target as u64], None);
    }

    /// Conditional branch.
    pub fn br_cond(&mut self, cond: Val, then_bb: usize, else_bb: usize) {
        let ops = vec![then_bb as u64, else_bb as u64, self.rel(cond)];
        self.push(11, ops, None);
    }

    /// `ret void`.
    pub fn ret_void(&mut self) {
        self.push(10, Vec::new(), None);
    }

    /// Serialises the module to LLVM bitcode.
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        let mut w = BitWriter::with_bitcode_magic();
        w.enter_block(block_id::IDENTIFICATION, 3);
        w.record(1, &chars("PrismIR torture builder"));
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
                TypeKey::Void => w.record(2, &[]),
                TypeKey::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeKey::Half => w.record(10, &[]),
                TypeKey::Float => w.record(3, &[]),
                TypeKey::Pointer(p) => w.record(8, &[u64::from(*p), 0]),
                TypeKey::Struct(name, elems) => {
                    w.record(19, &chars(name));
                    let mut ops = vec![0];
                    ops.extend(elems.iter().map(|e| u64::from(*e)));
                    w.record(20, &ops);
                }
                TypeKey::Function(ret, params) => {
                    let mut ops = vec![0, u64::from(*ret)];
                    ops.extend(params.iter().map(|p| u64::from(*p)));
                    w.record(21, &ops);
                }
            }
        }
        w.end_block();

        for f in &self.functions {
            w.record(
                8,
                &[u64::from(f.ty), 0, u64::from(f.proto), 0, 0, 0, 0, 0, 0, 0],
            );
        }

        if !self.constants.is_empty() {
            w.enter_block(block_id::CONSTANTS, 4);
            let mut cur_ty = None;
            for (ty, c) in &self.constants {
                if cur_ty != Some(*ty) {
                    w.record(1, &[u64::from(*ty)]);
                    cur_ty = Some(*ty);
                }
                match c {
                    Const::Int(v) => w.record(4, &[signed(*v)]),
                    Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                    Const::Undef => w.record(3, &[]),
                }
            }
            w.end_block();
        }

        if self.body_fn.is_some() {
            w.enter_block(block_id::FUNCTION, 4);
            w.record(1, &[self.blocks.len() as u64]);
            for block in &self.blocks {
                for (code, ops) in block {
                    w.record(*code, ops);
                }
            }
            w.end_block();
        }

        w.enter_block(block_id::VALUE_SYMTAB, 4);
        for (i, f) in self.functions.iter().enumerate() {
            let mut ops = vec![i as u64];
            ops.extend(chars(&f.name));
            w.record(1, &ops);
        }
        w.end_block();

        w.end_block();
        w.finish()
    }
}

/// DXIL shader-kind code of a pixel shader.
pub const KIND_PIXEL: u32 = 0;

/// Wraps bitcode in a DXBC container with a `DXIL` program part.
#[must_use]
pub fn wrap_container(bitcode: &[u8], kind: u32, major: u32, minor: u32) -> Vec<u8> {
    let mut part = Vec::new();
    part.extend_from_slice(&((kind << 16) | (major << 4) | minor).to_le_bytes());
    let total = 24 + bitcode.len();
    part.extend_from_slice(&u32::try_from(total.div_ceil(4)).unwrap_or(0).to_le_bytes());
    part.extend_from_slice(b"DXIL");
    part.extend_from_slice(&((major << 8) | minor).to_le_bytes());
    part.extend_from_slice(&16u32.to_le_bytes());
    part.extend_from_slice(&u32::try_from(bitcode.len()).unwrap_or(0).to_le_bytes());
    part.extend_from_slice(bitcode);

    let parts: [(&[u8; 4], &[u8]); 1] = [(b"DXIL", &part)];
    let header = 32 + 4 * parts.len();
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for (cc, data) in parts {
        offsets.push(u32::try_from(header + body.len()).unwrap_or(0));
        body.extend_from_slice(cc);
        body.extend_from_slice(&u32::try_from(data.len()).unwrap_or(0).to_le_bytes());
        body.extend_from_slice(data);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(
        &u32::try_from(header + body.len())
            .unwrap_or(0)
            .to_le_bytes(),
    );
    out.extend_from_slice(&u32::try_from(parts.len()).unwrap_or(0).to_le_bytes());
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}
