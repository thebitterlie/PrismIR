// SPDX-License-Identifier: GPL-3.0-or-later
//! DXIL (LLVM 3.7 bitcode) → `prism-ir` lifter.
//!
//! Reads the module value table (functions, module constants), then the
//! first function body: function-level constants and instruction records
//! with relative operand ids. LLVM basic blocks become IR blocks, `phi`
//! nodes become block parameters, and `dx.op.*` intrinsic calls become IR
//! operations (stage I/O, resources, sampling, derivatives, `discard`, math).
//! Intrinsics without a lowering yet are carried as opaque `isa.dx.op.*`
//! operations with their exact result types.
//!
//! Supported instruction records: `BINOP`, `CAST`, `CMP2`, `VSELECT`,
//! `EXTRACTVAL`, `PHI`, `CALL`, `BR`, `RET void`, `UNREACHABLE`. Anything else
//! (memory instructions, `switch`, forward references outside `phi`) is
//! rejected with the offending record code, never mis-lifted.
// SPEC: DXIL, §"Operations" opcode table in docs/DXIL.rst (unverified section no.).

use core::fmt;

use prism_ir::{
    verify, BlockCall, BlockId, BranchKind, ConstValue, Diagnostic, EntityId, FloatCC, FloatFlags,
    Function, IntCC, MachineOp, Opcode, ResourceClass, Rounding, SampleKind, ScalarType, Severity,
    Terminator, Type, Uniformity, ValueId, VerifyError, WaveWidth,
};

use super::bitstream::{Bitstream, Block};
use super::module::{block_id, ModuleSummary, TypeDesc};

/// Maximum number of values (instructions + constants) in one function.
pub const MAX_VALUES: usize = 1 << 20;

/// A DXIL lifting failure.
#[derive(Clone, Debug)]
pub enum DxilLiftError {
    /// The module has no function body.
    NoBody,
    /// Structural problem in the bitcode.
    Malformed(String),
    /// A construct this milestone does not lift.
    Unsupported(String),
    /// The lifted IR failed verification (a lifter bug).
    Verify(Vec<VerifyError>),
}

impl fmt::Display for DxilLiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBody => f.write_str("DXIL module has no function body"),
            Self::Malformed(m) => write!(f, "malformed DXIL: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported DXIL construct: {m}"),
            Self::Verify(errs) => {
                f.write_str("lifted DXIL failed verification:")?;
                for e in errs {
                    write!(f, "\n  {e}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for DxilLiftError {}

type R<T> = Result<T, DxilLiftError>;

fn malformed(m: impl Into<String>) -> DxilLiftError {
    DxilLiftError::Malformed(m.into())
}

/// A lifted DXIL function.
#[derive(Clone, Debug)]
pub struct LiftedDxil {
    /// The function.
    pub function: Function,
    /// Findings.
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Clone, Debug)]
enum Val {
    Function(usize),
    Int { ty: u64, value: i64 },
    Float { ty: u64, bits: u64 },
    Undef(u64),
    Null(u64),
    Ir(ValueId),
    Multi(Vec<ValueId>),
    Other,
}

/// IR shape of an LLVM type.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Shape {
    Void,
    Scalar(Type),
    Aggregate(Vec<Type>),
}

fn decode_signed(v: u64) -> i64 {
    let mag = i64::try_from(v >> 1).unwrap_or(i64::MAX);
    if v & 1 == 0 {
        mag
    } else if mag == 0 {
        i64::MIN
    } else {
        -mag
    }
}

/// `(LLVM block, block parameter, [(absolute value id, incoming LLVM block)])`.
type PendingPhi = (usize, ValueId, Vec<(i64, u64)>);

struct Lifter<'a> {
    types: &'a [TypeDesc],
    summary: &'a ModuleSummary,
    f: Function,
    values: Vec<Val>,
    blocks: Vec<BlockId>,
    cur: usize,
    phis: Vec<PendingPhi>,
    diags: Vec<Diagnostic>,
}

impl Lifter<'_> {
    fn type_desc(&self, ty: u64) -> R<&TypeDesc> {
        usize::try_from(ty)
            .ok()
            .and_then(|i| self.types.get(i))
            .ok_or_else(|| malformed(format!("type id {ty} out of range")))
    }

    fn shape(&self, ty: u64) -> R<Shape> {
        Ok(match self.type_desc(ty)? {
            TypeDesc::Void => Shape::Void,
            TypeDesc::Int(1) => Shape::Scalar(Type::BOOL),
            TypeDesc::Int(8 | 32) => Shape::Scalar(Type::U32),
            TypeDesc::Int(16) => Shape::Scalar(Type::Scalar(ScalarType::U16)),
            TypeDesc::Int(64) => Shape::Scalar(Type::U64),
            TypeDesc::Half => Shape::Scalar(Type::F16),
            TypeDesc::Float => Shape::Scalar(Type::F32),
            TypeDesc::Double => Shape::Scalar(Type::F64),
            TypeDesc::Struct { name: Some(n), .. } if n == "dx.types.Handle" => {
                Shape::Scalar(Type::Handle)
            }
            TypeDesc::Struct { elems, .. } => {
                let mut out = Vec::new();
                for &e in elems {
                    match self.shape(e)? {
                        Shape::Scalar(t) => out.push(t),
                        other => {
                            return Err(DxilLiftError::Unsupported(format!(
                                "nested aggregate element {other:?}"
                            )))
                        }
                    }
                }
                Shape::Aggregate(out)
            }
            other => {
                return Err(DxilLiftError::Unsupported(format!(
                    "value of type {other:?}"
                )))
            }
        })
    }

    fn scalar(&self, ty: u64) -> R<Type> {
        match self.shape(ty)? {
            Shape::Scalar(t) => Ok(t),
            other => Err(DxilLiftError::Unsupported(format!(
                "expected a scalar type, found {other:?}"
            ))),
        }
    }

    fn block(&self) -> BlockId {
        self.blocks[self.cur]
    }

    fn emit_in(
        &mut self,
        b: BlockId,
        op: Opcode,
        args: Vec<ValueId>,
        tys: &[Type],
    ) -> Vec<ValueId> {
        let i = self.f.create_inst(op, args, tys, FloatFlags::NONE, None);
        self.f.blocks[b].insts.push(i);
        self.f.insts[i].results.clone()
    }

    fn emit(&mut self, op: Opcode, args: Vec<ValueId>, ty: Type) -> ValueId {
        let b = self.block();
        self.emit_in(b, op, args, &[ty])[0]
    }

    fn abs(&self, rel: u64) -> R<usize> {
        let next = self.values.len();
        let r = usize::try_from(rel).map_err(|_| malformed("operand id overflow"))?;
        if r == 0 || r > next {
            return Err(DxilLiftError::Unsupported(format!(
                "forward reference (relative id {rel}) outside a phi"
            )));
        }
        Ok(next - r)
    }

    fn operand(&self, ops: &[u64], i: usize) -> R<usize> {
        self.abs(
            *ops.get(i)
                .ok_or_else(|| malformed("record has too few operands"))?,
        )
    }

    /// Materialises value `idx` as an IR value in block `b`.
    fn ir_in(&mut self, idx: usize, b: BlockId) -> R<ValueId> {
        let v = self
            .values
            .get(idx)
            .cloned()
            .ok_or_else(|| malformed(format!("value {idx} out of range")))?;
        Ok(match v {
            Val::Ir(v) => v,
            Val::Int { ty, value } => {
                let t = self.scalar(ty)?;
                let c = match t {
                    Type::Scalar(ScalarType::Bool) => ConstValue::Bool(value != 0),
                    Type::Scalar(ScalarType::U64) => {
                        ConstValue::U64(u64::from_le_bytes(value.to_le_bytes()))
                    }
                    Type::Scalar(ScalarType::U32) => ConstValue::U32(u32::from_le_bytes(
                        i32::try_from(value).unwrap_or(0).to_le_bytes(),
                    )),
                    other => {
                        return Err(DxilLiftError::Unsupported(format!(
                            "integer constant of type {other}"
                        )))
                    }
                };
                self.emit_in(b, Opcode::Const(c), Vec::new(), &[t])[0]
            }
            Val::Float { ty, bits } => {
                let t = self.scalar(ty)?;
                let c = match t {
                    Type::Scalar(ScalarType::F32) => ConstValue::F32(
                        u32::try_from(bits)
                            .map_err(|_| malformed("float constant exceeds 32 bits"))?,
                    ),
                    Type::Scalar(ScalarType::F16) => ConstValue::F16(
                        u16::try_from(bits)
                            .map_err(|_| malformed("half constant exceeds 16 bits"))?,
                    ),
                    other => {
                        return Err(DxilLiftError::Unsupported(format!(
                            "float constant of type {other}"
                        )))
                    }
                };
                self.emit_in(b, Opcode::Const(c), Vec::new(), &[t])[0]
            }
            Val::Null(ty) => {
                let t = self.scalar(ty)?;
                let c = match t {
                    Type::Scalar(ScalarType::Bool) => ConstValue::Bool(false),
                    Type::Scalar(ScalarType::F32) => ConstValue::F32(0),
                    Type::Scalar(ScalarType::U32) => ConstValue::U32(0),
                    other => {
                        return Err(DxilLiftError::Unsupported(format!(
                            "null constant of type {other}"
                        )))
                    }
                };
                self.emit_in(b, Opcode::Const(c), Vec::new(), &[t])[0]
            }
            Val::Undef(ty) => {
                let t = self.scalar(ty)?;
                self.emit_in(b, Opcode::Undef, Vec::new(), &[t])[0]
            }
            Val::Function(_) | Val::Multi(_) | Val::Other => {
                return Err(DxilLiftError::Unsupported(format!(
                    "value {idx} used as a scalar operand"
                )))
            }
        })
    }

    fn ir(&mut self, idx: usize) -> R<ValueId> {
        let b = self.block();
        self.ir_in(idx, b)
    }

    fn const_u(&self, idx: usize) -> Option<u64> {
        match self.values.get(idx)? {
            Val::Int { value, .. } => u64::try_from(*value).ok(),
            _ => None,
        }
    }

    /// Truth value of a constant (an `i1 true` is encoded sign-extended, i.e. as -1).
    fn const_true(&self, idx: usize) -> bool {
        matches!(self.values.get(idx), Some(Val::Int { value, .. }) if *value != 0)
    }

    fn is_undef(&self, idx: usize) -> bool {
        matches!(self.values.get(idx), Some(Val::Undef(_)))
    }

    fn is_zero_or_undef(&self, idx: usize) -> bool {
        self.is_undef(idx) || self.const_u(idx) == Some(0)
    }

    fn push(&mut self, v: Val) -> R<()> {
        if self.values.len() >= MAX_VALUES {
            return Err(malformed(format!("more than {MAX_VALUES} values")));
        }
        self.values.push(v);
        Ok(())
    }

    fn parse_constants(&mut self, block: &Block) -> R<()> {
        let mut ty: Option<u64> = None;
        for r in &block.records {
            let t = || ty.ok_or_else(|| malformed("constant before SETTYPE"));
            let v = match r.code {
                1 => {
                    ty = Some(
                        *r.ops
                            .first()
                            .ok_or_else(|| malformed("SETTYPE without type"))?,
                    );
                    continue;
                }
                2 => Val::Null(t()?),
                3 => Val::Undef(t()?),
                4 => Val::Int {
                    ty: t()?,
                    value: decode_signed(
                        *r.ops
                            .first()
                            .ok_or_else(|| malformed("INTEGER without value"))?,
                    ),
                },
                6 => Val::Float {
                    ty: t()?,
                    bits: *r
                        .ops
                        .first()
                        .ok_or_else(|| malformed("FLOAT without value"))?,
                },
                _ => Val::Other,
            };
            self.push(v)?;
        }
        Ok(())
    }

    // --- instruction records -------------------------------------------------

    fn result(&mut self, v: ValueId) -> R<()> {
        self.push(Val::Ir(v))
    }

    fn lift_record(&mut self, code: u32, ops: &[u64]) -> R<()> {
        match code {
            2 => self.binop(ops),
            3 => self.cast(ops),
            28 => self.cmp(ops),
            29 => {
                let t = self.operand(ops, 0)?;
                let e = self.operand(ops, 1)?;
                let c = self.operand(ops, 2)?;
                let (c, t, e) = (self.ir(c)?, self.ir(t)?, self.ir(e)?);
                let ty = self.f.value_type(t);
                let r = self.emit(Opcode::Select, vec![c, t, e], ty);
                self.result(r)
            }
            26 => {
                let agg = self.operand(ops, 0)?;
                let idx = usize::try_from(
                    *ops.get(1)
                        .ok_or_else(|| malformed("extractvalue without index"))?,
                )
                .unwrap_or(usize::MAX);
                match self.values.get(agg).cloned() {
                    Some(Val::Multi(parts)) => {
                        let v = *parts
                            .get(idx)
                            .ok_or_else(|| malformed("extractvalue index out of range"))?;
                        self.result(v)
                    }
                    _ => Err(DxilLiftError::Unsupported(
                        "extractvalue of a non-intrinsic aggregate".into(),
                    )),
                }
            }
            16 => {
                let ty = *ops.first().ok_or_else(|| malformed("phi without type"))?;
                let t = self.scalar(ty)?;
                let b = self.block();
                let p = self.f.add_block_param(b, t, Uniformity::Divergent);
                let next = i64::try_from(self.values.len()).unwrap_or(i64::MAX);
                let incoming: Vec<(i64, u64)> = ops[1..]
                    .chunks_exact(2)
                    .map(|c| {
                        next.checked_sub(decode_signed(c[0]))
                            .map(|v| (v, c[1]))
                            .ok_or_else(|| malformed("phi operand id overflow"))
                    })
                    .collect::<R<_>>()?;
                self.phis.push((self.cur, p, incoming));
                self.result(p)
            }
            34 => self.call(ops),
            11 => {
                let blocks = self.blocks.clone();
                let target = |x: u64| -> R<BlockId> {
                    usize::try_from(x)
                        .ok()
                        .and_then(|i| blocks.get(i).copied())
                        .ok_or_else(|| malformed(format!("branch to block {x}")))
                };
                let term = match ops.len() {
                    1 => Terminator::Br(BlockCall::new(target(ops[0])?)),
                    3 => {
                        let c = self.operand(ops, 2)?;
                        let cond = self.ir(c)?;
                        Terminator::BrIf {
                            cond,
                            then_dest: BlockCall::new(target(ops[0])?),
                            else_dest: BlockCall::new(target(ops[1])?),
                            kind: BranchKind::Uniform,
                        }
                    }
                    n => return Err(malformed(format!("br with {n} operands"))),
                };
                self.terminate(term)
            }
            10 if ops.is_empty() => self.terminate(Terminator::Return),
            10 => Err(DxilLiftError::Unsupported("non-void return".into())),
            15 => self.terminate(Terminator::Unreachable),
            other => Err(DxilLiftError::Unsupported(format!(
                "instruction record code {other}"
            ))),
        }
    }

    fn terminate(&mut self, t: Terminator) -> R<()> {
        let b = self.block();
        self.f.set_terminator(b, t);
        self.cur += 1;
        Ok(())
    }

    fn binop(&mut self, ops: &[u64]) -> R<()> {
        let a = self.operand(ops, 0)?;
        let b = self.operand(ops, 1)?;
        let code = *ops
            .get(2)
            .ok_or_else(|| malformed("binop without opcode"))?;
        let (a, b) = (self.ir(a)?, self.ir(b)?);
        let ty = self.f.value_type(a);
        let op = if ty.is_float() {
            match code {
                0 => Opcode::FAdd,
                1 => Opcode::FSub,
                2 => Opcode::FMul,
                4 => Opcode::FDiv,
                _ => return Err(DxilLiftError::Unsupported(format!("float binop {code}"))),
            }
        } else {
            match code {
                0 => Opcode::IAdd,
                1 => Opcode::ISub,
                2 => Opcode::IMul,
                7 => Opcode::Shl,
                8 => Opcode::LShr,
                9 => Opcode::AShr,
                10 => Opcode::And,
                11 => Opcode::Or,
                12 => Opcode::Xor,
                _ => return Err(DxilLiftError::Unsupported(format!("integer binop {code}"))),
            }
        };
        let r = self.emit(op, vec![a, b], ty);
        self.result(r)
    }

    fn cast(&mut self, ops: &[u64]) -> R<()> {
        let v = self.operand(ops, 0)?;
        let dest = self.scalar(*ops.get(1).ok_or_else(|| malformed("cast without type"))?)?;
        let opc = *ops.get(2).ok_or_else(|| malformed("cast without opcode"))?;
        let x = self.ir(v)?;
        let from = self.f.value_type(x);
        let r = match opc {
            1 | 2 if from == Type::BOOL && dest == Type::U32 => {
                let one = self.emit(
                    Opcode::Const(ConstValue::U32(if opc == 1 { 1 } else { u32::MAX })),
                    Vec::new(),
                    Type::U32,
                );
                let zero = self.emit(Opcode::Const(ConstValue::U32(0)), Vec::new(), Type::U32);
                self.emit(Opcode::Select, vec![x, one, zero], Type::U32)
            }
            3 => self.emit(Opcode::F2U, vec![x], dest),
            4 => self.emit(Opcode::F2I, vec![x], dest),
            5 => self.emit(Opcode::U2F, vec![x], dest),
            6 => self.emit(Opcode::I2F, vec![x], dest),
            7 | 8 => self.emit(Opcode::FCvt(Rounding::Rte), vec![x], dest),
            11 if from.bits() == dest.bits() => self.emit(Opcode::Bitcast, vec![x], dest),
            _ => {
                return Err(DxilLiftError::Unsupported(format!(
                    "cast opcode {opc} from {from} to {dest}"
                )))
            }
        };
        self.result(r)
    }

    fn cmp(&mut self, ops: &[u64]) -> R<()> {
        let a = self.operand(ops, 0)?;
        let b = self.operand(ops, 1)?;
        let pred = *ops
            .get(2)
            .ok_or_else(|| malformed("cmp without predicate"))?;
        let (a, b) = (self.ir(a)?, self.ir(b)?);
        let op = match pred {
            0..=15 => Opcode::FCmp(
                [
                    FloatCC::False,
                    FloatCC::Oeq,
                    FloatCC::Ogt,
                    FloatCC::Oge,
                    FloatCC::Olt,
                    FloatCC::Ole,
                    FloatCC::One,
                    FloatCC::Ord,
                    FloatCC::Uno,
                    FloatCC::Ueq,
                    FloatCC::Ugt,
                    FloatCC::Uge,
                    FloatCC::Ult,
                    FloatCC::Ule,
                    FloatCC::Une,
                    FloatCC::True,
                ][usize::try_from(pred).unwrap_or(0)],
            ),
            32..=41 => Opcode::ICmp(
                [
                    IntCC::Eq,
                    IntCC::Ne,
                    IntCC::Ugt,
                    IntCC::Uge,
                    IntCC::Ult,
                    IntCC::Ule,
                    IntCC::Sgt,
                    IntCC::Sge,
                    IntCC::Slt,
                    IntCC::Sle,
                ][usize::try_from(pred - 32).unwrap_or(0)],
            ),
            _ => return Err(malformed(format!("comparison predicate {pred}"))),
        };
        let r = self.emit(op, vec![a, b], Type::BOOL);
        self.result(r)
    }

    fn call(&mut self, ops: &[u64]) -> R<()> {
        let cc = *ops
            .get(1)
            .ok_or_else(|| malformed("call without calling convention"))?;
        let explicit = cc & (1 << 15) != 0;
        let mut i = 2;
        let explicit_ty = if explicit {
            i += 1;
            Some(
                *ops.get(2)
                    .ok_or_else(|| malformed("call without function type"))?,
            )
        } else {
            None
        };
        let callee = self.operand(ops, i)?;
        let Some(Val::Function(fidx)) = self.values.get(callee).cloned() else {
            return Err(DxilLiftError::Unsupported("indirect call".into()));
        };
        let decl = self
            .summary
            .functions
            .get(fidx)
            .ok_or_else(|| malformed("callee out of range"))?
            .clone();
        let fnty = explicit_ty.unwrap_or(decl.type_id);
        let (ret, params) = match self.type_desc(fnty)? {
            TypeDesc::Function { ret, params } => (*ret, params.clone()),
            TypeDesc::Pointer { pointee, .. } => match self.type_desc(*pointee)? {
                TypeDesc::Function { ret, params } => (*ret, params.clone()),
                _ => return Err(malformed("callee type is not a function")),
            },
            _ => return Err(malformed("callee type is not a function")),
        };
        let args: Vec<usize> = (0..params.len())
            .map(|k| self.operand(ops, i + 1 + k))
            .collect::<R<_>>()?;
        let name = decl.name.clone().unwrap_or_else(|| format!("fn{fidx}"));
        let shape = self.shape(ret)?;
        if name.starts_with("dx.op.") {
            let opcode = args
                .first()
                .and_then(|&a| self.const_u(a))
                .ok_or_else(|| malformed(format!("{name}: opcode is not a constant")))?;
            self.dx_op(&name, opcode, &args[1..], &shape)
        } else {
            self.opaque(&name, &args, &shape)
        }
    }

    fn produce(&mut self, shape: &Shape, results: Vec<ValueId>) -> R<()> {
        match shape {
            Shape::Void => Ok(()),
            Shape::Scalar(_) => self.result(results[0]),
            Shape::Aggregate(_) => self.push(Val::Multi(results)),
        }
    }

    fn opaque(&mut self, name: &str, args: &[usize], shape: &Shape) -> R<()> {
        let mut ir_args = Vec::new();
        for &a in args {
            if matches!(
                self.values.get(a),
                Some(Val::Function(_) | Val::Multi(_) | Val::Other)
            ) {
                continue;
            }
            ir_args.push(self.ir(a)?);
        }
        let tys: Vec<Type> = match shape {
            Shape::Void => Vec::new(),
            Shape::Scalar(t) => vec![*t],
            Shape::Aggregate(ts) => ts.clone(),
        };
        let b = self.block();
        let op = Opcode::Machine(MachineOp {
            mnemonic: name.into(),
            side_effects: true,
        });
        let results = self.emit_in(b, op, ir_args, &tys);
        for &r in &results {
            self.f.values[r].uniformity = Uniformity::Divergent;
        }
        self.diags.push(Diagnostic::new(
            "I-DXIL-OPAQUE",
            Severity::Info,
            None,
            format!("{name} lifted as an opaque operation"),
        ));
        self.produce(shape, results)
    }

    #[allow(clippy::too_many_lines)] // one arm per intrinsic family
    fn dx_op(&mut self, name: &str, opcode: u64, a: &[usize], shape: &Shape) -> R<()> {
        let ret_ty = match shape {
            Shape::Scalar(t) => Some(*t),
            _ => None,
        };
        let need = |n: usize| {
            if a.len() >= n {
                Ok(())
            } else {
                Err(malformed(format!("{name}: expected {n} operands")))
            }
        };
        let cu32 = |s: &Self, idx: usize, what: &str| -> R<u32> {
            s.const_u(idx)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| DxilLiftError::Unsupported(format!("{name}: non-constant {what}")))
        };
        let unary = |op: Opcode| Some(op);
        let un = match opcode {
            6 => unary(Opcode::FAbs),
            7 => unary(Opcode::FSaturate),
            12 => unary(Opcode::FCos),
            13 => unary(Opcode::FSin),
            21 => unary(Opcode::FExp2),
            22 => unary(Opcode::FFract),
            23 => unary(Opcode::FLog2),
            24 => unary(Opcode::FSqrt),
            25 => unary(Opcode::FRsq),
            26 => unary(Opcode::FRoundEven),
            27 => unary(Opcode::FFloor),
            28 => unary(Opcode::FCeil),
            29 => unary(Opcode::FTrunc),
            30 => unary(Opcode::BitReverse),
            83 => unary(Opcode::DdxCoarse),
            84 => unary(Opcode::DdyCoarse),
            85 => unary(Opcode::DdxFine),
            86 => unary(Opcode::DdyFine),
            _ => None,
        };
        if let (Some(op), Some(t)) = (un, ret_ty) {
            need(1)?;
            let x = self.ir(a[0])?;
            let r = self.emit(op, vec![x], t);
            return self.result(r);
        }
        let bin = match opcode {
            35 => Some(Opcode::FMax),
            36 => Some(Opcode::FMin),
            37 => Some(Opcode::IMax),
            38 => Some(Opcode::IMin),
            39 => Some(Opcode::UMax),
            40 => Some(Opcode::UMin),
            _ => None,
        };
        if let (Some(op), Some(t)) = (bin, ret_ty) {
            need(2)?;
            let (x, y) = (self.ir(a[0])?, self.ir(a[1])?);
            let r = self.emit(op, vec![x, y], t);
            return self.result(r);
        }
        match (opcode, ret_ty) {
            (4, Some(t)) => {
                need(3)?;
                let op = Opcode::LoadInput {
                    sig: cu32(self, a[0], "signature id")?,
                    row: cu32(self, a[1], "row")?,
                    col: u8::try_from(cu32(self, a[2], "column")?).unwrap_or(0),
                };
                let r = self.emit(op, Vec::new(), t);
                self.result(r)
            }
            (5, None) => {
                need(4)?;
                let op = Opcode::StoreOutput {
                    sig: cu32(self, a[0], "signature id")?,
                    row: cu32(self, a[1], "row")?,
                    col: u8::try_from(cu32(self, a[2], "column")?).unwrap_or(0),
                };
                let v = self.ir(a[3])?;
                let b = self.block();
                self.emit_in(b, op, vec![v], &[]);
                Ok(())
            }
            (8, Some(Type::Scalar(ScalarType::Bool))) => {
                need(1)?;
                let x = self.ir(a[0])?;
                let r = self.emit(Opcode::FCmp(FloatCC::Uno), vec![x, x], Type::BOOL);
                self.result(r)
            }
            (32, Some(t)) => {
                need(1)?;
                let x = self.ir(a[0])?;
                let r = self.emit(Opcode::FindLsb, vec![x], t);
                self.result(r)
            }
            (31, Some(t)) => {
                need(1)?;
                let x = self.ir(a[0])?;
                let r = self.emit(Opcode::BitCount, vec![x], t);
                self.result(r)
            }
            (46 | 47, Some(t)) => {
                need(3)?;
                let args = vec![self.ir(a[0])?, self.ir(a[1])?, self.ir(a[2])?];
                let r = self.emit(
                    if opcode == 46 {
                        Opcode::FMad
                    } else {
                        Opcode::Fma
                    },
                    args,
                    t,
                );
                self.result(r)
            }
            (54..=56, Some(t)) => {
                let n = usize::try_from(opcode - 52).unwrap_or(2);
                need(2 * n)?;
                let mut acc: Option<ValueId> = None;
                for k in 0..n {
                    let (x, y) = (self.ir(a[k])?, self.ir(a[n + k])?);
                    let p = self.emit(Opcode::FMul, vec![x, y], t);
                    acc = Some(match acc {
                        None => p,
                        Some(s) => self.emit(Opcode::FAdd, vec![s, p], t),
                    });
                }
                self.result(acc.ok_or_else(|| malformed("empty dot product"))?)
            }
            (57, Some(Type::Handle)) => {
                need(3)?;
                let class = self
                    .const_u(a[0])
                    .and_then(ResourceClass::from_dxil)
                    .ok_or_else(|| malformed("createHandle: bad resource class"))?;
                let range = cu32(self, a[1], "range id")?;
                let non_uniform = a.get(3).is_some_and(|&x| self.const_true(x));
                let idx = self.ir(a[2])?;
                let r = self.emit(
                    Opcode::CreateHandle {
                        class,
                        range,
                        non_uniform,
                    },
                    vec![idx],
                    Type::Handle,
                );
                self.result(r)
            }
            // SPEC: DXIL, §"Operations" AnnotateHandle (216) / CreateHandleFromHeap (218) (unverified opcode numbers).
            (216, Some(Type::Handle)) => {
                need(1)?;
                let h = self.ir(a[0])?;
                self.result(h)
            }
            (218, Some(Type::Handle)) => {
                need(3)?;
                let idx = self.ir(a[0])?;
                let sampler = self.const_true(a[1]);
                let non_uniform = self.const_true(a[2]);
                let r = self.emit(
                    Opcode::CreateHandleFromHeap {
                        sampler,
                        non_uniform,
                    },
                    vec![idx],
                    Type::Handle,
                );
                self.result(r)
            }
            (59, None) => {
                need(2)?;
                let Shape::Aggregate(tys) = shape else {
                    return Err(malformed("cbufferLoadLegacy result"));
                };
                let elem = tys
                    .first()
                    .and_then(|t| t.elem())
                    .ok_or_else(|| malformed("cbufferLoadLegacy element type"))?;
                if tys.len() != 4 {
                    return self.opaque(name, a, shape);
                }
                let args = vec![self.ir(a[0])?, self.ir(a[1])?];
                let b = self.block();
                let results = self.emit_in(b, Opcode::CBufferLoad { elem }, args, tys);
                self.produce(shape, results)
            }
            (60..=65, None) => self.sample(name, opcode, a, shape),
            (68, None) => {
                need(3)?;
                let Shape::Aggregate(tys) = shape else {
                    return Err(malformed("bufferLoad result"));
                };
                let elem = tys
                    .first()
                    .and_then(|t| t.elem())
                    .ok_or_else(|| malformed("bufferLoad element type"))?;
                if tys.len() != 5 {
                    return self.opaque(name, a, shape);
                }
                let off = if self.is_undef(a[2]) {
                    self.emit(Opcode::Const(ConstValue::U32(0)), Vec::new(), Type::U32)
                } else {
                    self.ir(a[2])?
                };
                let args = vec![self.ir(a[0])?, self.ir(a[1])?, off];
                let b = self.block();
                let results = self.emit_in(b, Opcode::BufferLoad { elem }, args, tys);
                self.produce(shape, results)
            }
            (69, None) => {
                need(8)?;
                let mask = u8::try_from(cu32(self, a[7], "write mask")?).unwrap_or(0xF);
                let h = self.ir(a[0])?;
                let i0 = self.ir(a[1])?;
                let i1 = if self.is_undef(a[2]) {
                    self.emit(Opcode::Const(ConstValue::U32(0)), Vec::new(), Type::U32)
                } else {
                    self.ir(a[2])?
                };
                let mut args = vec![h, i0, i1];
                for &v in &a[3..7] {
                    args.push(self.ir(v)?);
                }
                let elem = self
                    .f
                    .value_type(args[3])
                    .elem()
                    .ok_or_else(|| malformed("bufferStore value type"))?;
                let b = self.block();
                self.emit_in(b, Opcode::BufferStore { elem, mask }, args, &[]);
                Ok(())
            }
            (82, None) => {
                need(1)?;
                let c = self.ir(a[0])?;
                let b = self.block();
                self.emit_in(b, Opcode::Discard, vec![c], &[]);
                Ok(())
            }
            _ => self.opaque(name, a, shape),
        }
    }

    fn sample(&mut self, name: &str, opcode: u64, a: &[usize], shape: &Shape) -> R<()> {
        // (srv, sampler, c0..c3, o0..o2, extras…)
        if a.len() < 9 {
            return Err(malformed(format!("{name}: too few operands")));
        }
        let dims = (2..6).take_while(|&k| !self.is_undef(a[k])).count();
        if dims == 0 || (2 + dims..6).any(|k| !self.is_undef(a[k])) {
            return self.opaque(name, a, shape);
        }
        if (6..9).any(|k| !self.is_zero_or_undef(a[k])) {
            self.diags.push(Diagnostic::new(
                "I-DXIL-OPAQUE",
                Severity::Info,
                None,
                format!("{name}: texel offsets are not lifted yet"),
            ));
            return self.opaque(name, a, shape);
        }
        let extras = &a[9..];
        let (kind, extra, clamp): (SampleKind, Vec<usize>, Option<usize>) = match opcode {
            60 => (SampleKind::Implicit, Vec::new(), extras.first().copied()),
            61 => (
                SampleKind::Bias,
                extras.iter().take(1).copied().collect(),
                extras.get(1).copied(),
            ),
            62 => (
                SampleKind::Level,
                extras.iter().take(1).copied().collect(),
                None,
            ),
            63 => {
                let g: Vec<usize> = (0..dims)
                    .map(|k| extras.get(k))
                    .chain((0..dims).map(|k| extras.get(3 + k)))
                    .collect::<Option<Vec<_>>>()
                    .map(|v| v.into_iter().copied().collect())
                    .unwrap_or_default();
                (SampleKind::Grad, g, extras.get(6).copied())
            }
            64 => (
                SampleKind::Cmp,
                extras.iter().take(1).copied().collect(),
                extras.get(1).copied(),
            ),
            _ => (
                SampleKind::CmpLevelZero,
                extras.iter().take(1).copied().collect(),
                None,
            ),
        };
        if clamp.is_some_and(|c| !self.is_undef(c)) {
            self.diags.push(Diagnostic::new(
                "I-DXIL-OPAQUE",
                Severity::Info,
                None,
                format!("{name}: LOD clamp is not lifted yet"),
            ));
            return self.opaque(name, a, shape);
        }
        let dims_u8 = u8::try_from(dims).unwrap_or(1);
        if extra.len() != kind.extra_operands(dims_u8) {
            return Err(malformed(format!("{name}: wrong operand count")));
        }
        let mut args = vec![self.ir(a[0])?, self.ir(a[1])?];
        for k in 0..dims {
            args.push(self.ir(a[2 + k])?);
        }
        for e in extra {
            args.push(self.ir(e)?);
        }
        let Shape::Aggregate(tys) = shape else {
            return Err(malformed("sample result"));
        };
        if tys.len() != 5 || tys[..4].iter().any(|t| *t != Type::F32) {
            return self.opaque(name, a, shape);
        }
        let tys = tys.clone();
        let b = self.block();
        let results = self.emit_in(
            b,
            Opcode::Sample {
                kind,
                dims: dims_u8,
            },
            args,
            &tys,
        );
        self.produce(shape, results)
    }

    fn resolve_phis(&mut self) -> R<()> {
        let mut incoming: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); self.f.blocks.len()];
        for (b, data) in self.f.blocks.iter() {
            if let Some(t) = &data.terminator {
                for (slot, d) in t.dests().into_iter().enumerate() {
                    incoming[d.block.index()].push((b, slot));
                }
            }
        }
        let phis = core::mem::take(&mut self.phis);
        for (bb, _param, list) in phis {
            let target = self.blocks[bb];
            for &(pred, slot) in &incoming[target.index()] {
                let pred_bb = self
                    .blocks
                    .iter()
                    .position(|&x| x == pred)
                    .unwrap_or(usize::MAX) as u64;
                let (val, _) = *list.iter().find(|&&(_, b)| b == pred_bb).ok_or_else(|| {
                    malformed(format!(
                        "phi in block {bb} lacks an entry for block {pred_bb}"
                    ))
                })?;
                let idx =
                    usize::try_from(val).map_err(|_| malformed("phi operand out of range"))?;
                let v = self.ir_in(idx, pred)?;
                let dest = self.f.blocks[pred]
                    .terminator
                    .as_mut()
                    .and_then(|t| t.dest_mut(slot))
                    .ok_or_else(|| malformed("phi edge without destination"))?;
                dest.args.push(v);
            }
        }
        Ok(())
    }
}

/// Lifts the first function body of a parsed DXIL module.
///
/// # Errors
/// See [`DxilLiftError`].
pub fn lift_module(
    stream: &Bitstream,
    summary: &ModuleSummary,
) -> Result<LiftedDxil, DxilLiftError> {
    let module = stream
        .top(block_id::MODULE)
        .next()
        .ok_or_else(|| malformed("no MODULE_BLOCK"))?;
    let body = module
        .children(block_id::FUNCTION)
        .next()
        .ok_or(DxilLiftError::NoBody)?;
    let def_index = summary
        .functions
        .iter()
        .position(|f| !f.is_proto)
        .ok_or(DxilLiftError::NoBody)?;
    let name = summary.functions[def_index]
        .name
        .clone()
        .unwrap_or_else(|| "main".into());

    // DXIL is wave-size agnostic; wave32 only fixes the width of mask-typed operations.
    let mut lifter = Lifter {
        types: &summary.types,
        summary,
        f: Function::new(name, WaveWidth::Wave32),
        values: Vec::new(),
        blocks: Vec::new(),
        cur: 0,
        phis: Vec::new(),
        diags: Vec::new(),
    };

    let mut fidx = 0usize;
    for r in &module.records {
        match r.code {
            7 | 9 | 14 => lifter.push(Val::Other)?,
            8 => {
                lifter.push(Val::Function(fidx))?;
                fidx += 1;
            }
            _ => {}
        }
    }
    for c in module.children(block_id::CONSTANTS) {
        lifter.parse_constants(c)?;
    }

    // Parameters of the defined function.
    let fnty = summary.functions[def_index].type_id;
    if let TypeDesc::Function { params, .. } = lifter.type_desc(fnty)?.clone() {
        for (k, p) in params.iter().enumerate() {
            let t = lifter.scalar(*p)?;
            let v = lifter
                .f
                .add_param(t, Uniformity::Divergent, Some(&format!("arg{k}")));
            lifter.push(Val::Ir(v))?;
        }
    }
    for c in body.children(block_id::CONSTANTS) {
        lifter.parse_constants(c)?;
    }

    let declared = body
        .records_with(1)
        .next()
        .and_then(|r| r.ops.first().copied())
        .ok_or_else(|| malformed("function body without DECLAREBLOCKS"))?;
    let declared = usize::try_from(declared)
        .ok()
        .filter(|&n| n > 0 && n <= 1 << 16)
        .ok_or_else(|| malformed(format!("{declared} basic blocks")))?;
    lifter.blocks.push(lifter.f.entry);
    for _ in 1..declared {
        let b = lifter.f.add_block();
        lifter.blocks.push(b);
    }
    for r in body.records.iter().filter(|r| r.code != 1) {
        if lifter.cur >= lifter.blocks.len() {
            return Err(malformed("instructions after the last basic block"));
        }
        lifter.lift_record(r.code, &r.ops)?;
    }
    if lifter.cur != lifter.blocks.len() {
        return Err(malformed("function body ends inside a basic block"));
    }
    lifter.resolve_phis()?;
    verify(&lifter.f).map_err(DxilLiftError::Verify)?;
    Ok(LiftedDxil {
        function: lifter.f,
        diagnostics: lifter.diags,
    })
}
