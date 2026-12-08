// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-ir` → DXIL (LLVM 3.7 bitcode in a DXBC container).
//!
//! Pixel-shader lowering covering stage I/O, resource handles (ranges and
//! the SM 6.6 heap), constant/structured buffers, `Sample`/`SampleBias`/
//! `SampleLevel`/`SampleGrad`, derivatives, `discard`, integer and float
//! arithmetic with modifiers, and control flow with `phi`. Every operation
//! is expressed either as a plain LLVM instruction or as a `dx.op.*` call.
//!
//! Semantics notes:
//! * IR shifts take the amount modulo the bit width; LLVM shifts are poison
//!   past it, so the amount is masked first.
//! * `fmad` (unfused) is emitted as separate `fmul`/`fadd` without
//!   fast-math flags, which LLVM may not contract.
//! * `fma` on `f32` has no exact DXIL equivalent (`Fma` is double-only); it
//!   is emitted as `FMad` with `W-DXIL-FMA`.
//!
//! The output is structurally valid bitcode that PrismIR's own DXIL frontend
//! reads back. It does not yet carry the metadata, signature parts (`ISG1`,
//! `OSG1`, `PSV0`) and validator hash the D3D12 runtime requires.
// SPEC: DXIL, §"Operations" opcode table in docs/DXIL.rst (unverified section no.).

use core::fmt;
use std::collections::BTreeMap;

use prism_frontend::dxil::builder::{wrap_container, KIND_PIXEL};
use prism_ir::{
    structure, verify, BlockId, ConstValue, Diagnostic, EntityId, FloatCC, FloatFlags, Function,
    InstData, IntCC, Omod, Opcode, ResourceClass, SampleKind, ScalarType, Severity, Terminator,
    Type, ValueId,
};

use super::writer::{pred, Bin, Cast, PhiSlot, Ty, Writer, V};

/// Emission options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxilOptions {
    /// Shader model `(major, minor)` written to the program header (raised to 6.6 when the heap is used).
    pub shader_model: (u32, u32),
}

impl Default for DxilOptions {
    fn default() -> Self {
        Self {
            shader_model: (6, 0),
        }
    }
}

/// An emitted DXIL shader.
#[derive(Clone, Debug)]
pub struct DxilModule {
    /// DXBC container bytes.
    pub container: Vec<u8>,
    /// Shader model actually used.
    pub shader_model: (u32, u32),
    /// Findings.
    pub diagnostics: Vec<Diagnostic>,
}

/// A DXIL emission failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DxilEmitError {
    /// The IR uses something the DXIL backend does not lower.
    Unsupported(String),
    /// Internal inconsistency (a bug).
    Internal(String),
}

impl fmt::Display for DxilEmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(m) => write!(f, "DXIL backend: unsupported: {m}"),
            Self::Internal(m) => write!(f, "DXIL backend: internal error: {m}"),
        }
    }
}

impl std::error::Error for DxilEmitError {}

type R<T> = Result<T, DxilEmitError>;

fn unsupported<T>(m: impl Into<String>) -> R<T> {
    Err(DxilEmitError::Unsupported(m.into()))
}

struct E<'a> {
    f: &'a Function,
    w: Writer,
    map: BTreeMap<ValueId, V>,
    bb: BTreeMap<BlockId, usize>,
    phis: Vec<(PhiSlot, BlockId, usize)>,
    diags: Vec<Diagnostic>,
    uses_heap: bool,
}

impl E<'_> {
    fn i(&mut self, bits: u32) -> u32 {
        self.w.ty(Ty::Int(bits))
    }

    fn fl(&mut self) -> u32 {
        self.w.ty(Ty::Float)
    }

    fn handle(&mut self) -> u32 {
        let i8t = self.i(8);
        let p = self.w.ty(Ty::Pointer(i8t));
        self.w.ty(Ty::Struct("dx.types.Handle".into(), vec![p]))
    }

    fn lty(&mut self, t: Type) -> R<u32> {
        Ok(match t {
            Type::Scalar(ScalarType::Bool) => self.i(1),
            Type::Scalar(ScalarType::I16 | ScalarType::U16) => self.i(16),
            Type::Scalar(ScalarType::I32 | ScalarType::U32) => self.i(32),
            Type::Scalar(ScalarType::I64 | ScalarType::U64) => self.i(64),
            Type::Scalar(ScalarType::F16) => self.w.ty(Ty::Half),
            Type::Scalar(ScalarType::F32) => self.fl(),
            Type::Scalar(ScalarType::F64) => self.w.ty(Ty::Double),
            Type::Handle => self.handle(),
            Type::Vector { .. } => return unsupported("vector values"),
        })
    }

    fn overload(t: Type) -> R<&'static str> {
        Ok(match t {
            Type::Scalar(ScalarType::F32) => "f32",
            Type::Scalar(ScalarType::U32 | ScalarType::I32) => "i32",
            Type::Scalar(ScalarType::F16) => "f16",
            other => return unsupported(format!("dx.op overload for {other}")),
        })
    }

    fn c32(&mut self, v: i64) -> V {
        let t = self.i(32);
        self.w.const_int(t, v)
    }

    fn c8(&mut self, v: i64) -> V {
        let t = self.i(8);
        self.w.const_int(t, v)
    }

    fn cbool(&mut self, b: bool) -> V {
        let t = self.i(1);
        self.w.const_int(t, if b { -1 } else { 0 })
    }

    fn cf32(&mut self, v: f32) -> V {
        let t = self.fl();
        self.w.const_float(t, u64::from(v.to_bits()))
    }

    fn constant(&mut self, c: ConstValue) -> V {
        match c {
            ConstValue::Bool(b) => self.cbool(b),
            ConstValue::U32(v) => self.c32(i64::from(i32::from_le_bytes(v.to_le_bytes()))),
            ConstValue::U64(v) => {
                let t = self.i(64);
                self.w.const_int(t, i64::from_le_bytes(v.to_le_bytes()))
            }
            ConstValue::F32(bits) => {
                let t = self.fl();
                self.w.const_float(t, u64::from(bits))
            }
            ConstValue::F16(bits) => {
                let t = self.w.ty(Ty::Half);
                self.w.const_float(t, u64::from(bits))
            }
        }
    }

    fn val(&self, v: ValueId) -> R<V> {
        self.map
            .get(&v)
            .copied()
            .ok_or_else(|| DxilEmitError::Internal(format!("{v} used before its definition")))
    }

    /// Calls `dx.op.<name>` with opcode `opcode` prepended.
    fn dxop(&mut self, name: &str, opcode: i64, ret: u32, params: &[u32], args: &[V]) -> Option<V> {
        let i32t = self.i(32);
        let mut ps = vec![i32t];
        ps.extend_from_slice(params);
        let callee = self.w.function(&format!("dx.op.{name}"), ret, &ps, true);
        let opc = self.c32(opcode);
        let mut a = vec![opc];
        a.extend_from_slice(args);
        self.w.call(callee, &a)
    }

    fn unary_f(&mut self, opcode: i64, x: V, t: Type) -> R<V> {
        let ty = self.lty(t)?;
        let ov = Self::overload(t)?;
        self.dxop(&format!("unary.{ov}"), opcode, ty, &[ty], &[x])
            .ok_or_else(|| DxilEmitError::Internal("unary".into()))
    }

    fn binary(&mut self, opcode: i64, x: V, y: V, t: Type) -> R<V> {
        let ty = self.lty(t)?;
        let ov = Self::overload(t)?;
        self.dxop(&format!("binary.{ov}"), opcode, ty, &[ty, ty], &[x, y])
            .ok_or_else(|| DxilEmitError::Internal("binary".into()))
    }

    /// Operand `k` of `inst` with `abs`/`neg` input modifiers applied.
    fn farg(&mut self, inst: &InstData, k: usize) -> R<V> {
        let v = inst.args[k];
        let t = self.f.values[v].ty;
        let mut x = self.val(v)?;
        if k < 8 && inst.flags.abs & (1 << k) != 0 {
            x = self.unary_f(6, x, t)?;
        }
        if k < 8 && inst.flags.neg & (1 << k) != 0 {
            let ty = self.lty(t)?;
            let nz = self.w.const_float(ty, u64::from((-0.0f32).to_bits()));
            x = self.w.bin(Bin::Sub, nz, x);
        }
        Ok(x)
    }

    /// Output modifiers (`omod`, then `clamp` = Saturate).
    fn fpost(&mut self, flags: &FloatFlags, mut x: V, t: Type) -> R<V> {
        let scale = match flags.omod {
            Omod::None => None,
            Omod::Mul2 => Some(2.0),
            Omod::Mul4 => Some(4.0),
            Omod::Div2 => Some(0.5),
        };
        if let Some(s) = scale {
            let c = self.cf32(s);
            x = self.w.bin(Bin::Mul, x, c);
        }
        if flags.clamp {
            x = self.unary_f(7, x, t)?;
        }
        Ok(x)
    }

    fn set(&mut self, r: ValueId, v: V) {
        self.map.insert(r, v);
    }

    #[allow(clippy::too_many_lines)] // one arm per opcode family
    fn inst(&mut self, inst: &InstData) -> R<()> {
        let r0 = inst.results.first().copied();
        let rty = r0.map(|r| self.f.values[r].ty);
        let arg = |s: &Self, k: usize| s.val(inst.args[k]);
        let aty = |k: usize| self.f.values[inst.args[k]].ty;
        let out = match &inst.op {
            Opcode::Const(_) | Opcode::Undef => return Ok(()),
            Opcode::IAdd | Opcode::ISub | Opcode::IMul | Opcode::And | Opcode::Or | Opcode::Xor => {
                let b = match inst.op {
                    Opcode::IAdd => Bin::Add,
                    Opcode::ISub => Bin::Sub,
                    Opcode::IMul => Bin::Mul,
                    Opcode::And => Bin::And,
                    Opcode::Or => Bin::Or,
                    _ => Bin::Xor,
                };
                let (x, y) = (arg(self, 0)?, arg(self, 1)?);
                self.w.bin(b, x, y)
            }
            Opcode::Not => {
                let t = self.lty(aty(0))?;
                let ones = self.w.const_int(t, -1);
                let x = arg(self, 0)?;
                self.w.bin(Bin::Xor, x, ones)
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                let t = self.lty(aty(0))?;
                let m = self.w.const_int(t, i64::from(aty(0).bits()) - 1);
                let (x, y) = (arg(self, 0)?, arg(self, 1)?);
                let amt = self.w.bin(Bin::And, y, m);
                let b = match inst.op {
                    Opcode::Shl => Bin::Shl,
                    Opcode::LShr => Bin::LShr,
                    _ => Bin::AShr,
                };
                self.w.bin(b, x, amt)
            }
            Opcode::IMin | Opcode::IMax | Opcode::UMin | Opcode::UMax => {
                let opc = match inst.op {
                    Opcode::IMax => 37,
                    Opcode::IMin => 38,
                    Opcode::UMax => 39,
                    _ => 40,
                };
                let (x, y) = (arg(self, 0)?, arg(self, 1)?);
                self.binary(opc, x, y, aty(0))?
            }
            Opcode::IMulHiU | Opcode::IMulHiS => {
                let (i32t, i64t) = (self.i(32), self.i(64));
                let ext = if inst.op == Opcode::IMulHiU {
                    Cast::ZExt
                } else {
                    Cast::SExt
                };
                let (x, y) = (arg(self, 0)?, arg(self, 1)?);
                let (a, b) = (self.w.cast(ext, x, i64t), self.w.cast(ext, y, i64t));
                let p = self.w.bin(Bin::Mul, a, b);
                let k = self.w.const_int(i64t, 32);
                let hi = self.w.bin(Bin::LShr, p, k);
                self.w.cast(Cast::Trunc, hi, i32t)
            }
            Opcode::IAddCarry | Opcode::ISubBorrow => {
                let i32t = self.i(32);
                let add = inst.op == Opcode::IAddCarry;
                let (x, y) = (arg(self, 0)?, arg(self, 1)?);
                let mut v = self.w.bin(if add { Bin::Add } else { Bin::Sub }, x, y);
                let mut c = if add {
                    self.w.cmp(pred::I_ULT, v, x)
                } else {
                    self.w.cmp(pred::I_ULT, x, y)
                };
                if inst.args.len() == 3 {
                    let cin = arg(self, 2)?;
                    let cw = self.w.cast(Cast::ZExt, cin, i32t);
                    let v2 = self.w.bin(if add { Bin::Add } else { Bin::Sub }, v, cw);
                    let c2 = if add {
                        self.w.cmp(pred::I_ULT, v2, v)
                    } else {
                        self.w.cmp(pred::I_ULT, v, cw)
                    };
                    c = self.w.bin(Bin::Or, c, c2);
                    v = v2;
                }
                self.set(inst.results[0], v);
                self.set(inst.results[1], c);
                return Ok(());
            }
            Opcode::UBfe | Opcode::SBfe => {
                // (v >> (off & 31)) << (32 - w) >> (32 - w), with w = width & 31; w == 0 yields 0.
                let (x, off, width) = (arg(self, 0)?, arg(self, 1)?, arg(self, 2)?);
                let m31 = self.c32(31);
                let o = self.w.bin(Bin::And, off, m31);
                let wv = self.w.bin(Bin::And, width, m31);
                let k32 = self.c32(32);
                let sh = self.w.bin(Bin::Sub, k32, wv);
                let sh = self.w.bin(Bin::And, sh, m31);
                let t = self.w.bin(Bin::LShr, x, o);
                let t = self.w.bin(Bin::Shl, t, sh);
                let t = self.w.bin(
                    if inst.op == Opcode::UBfe {
                        Bin::LShr
                    } else {
                        Bin::AShr
                    },
                    t,
                    sh,
                );
                let zero = self.c32(0);
                let is0 = self.w.cmp(pred::I_EQ, wv, zero);
                self.w.select(is0, zero, t)
            }
            Opcode::Bfi => {
                let (m, x, y) = (arg(self, 0)?, arg(self, 1)?, arg(self, 2)?);
                let ones = self.c32(-1);
                let nm = self.w.bin(Bin::Xor, m, ones);
                let a = self.w.bin(Bin::And, x, m);
                let b = self.w.bin(Bin::And, y, nm);
                self.w.bin(Bin::Or, a, b)
            }
            Opcode::BitCount | Opcode::FindLsb => {
                let i32t = self.i(32);
                let x = arg(self, 0)?;
                let opc = if inst.op == Opcode::BitCount { 31 } else { 32 };
                self.dxop("unaryBits.i32", opc, i32t, &[i32t], &[x])
                    .ok_or_else(|| DxilEmitError::Internal("unaryBits".into()))?
            }
            Opcode::BitReverse => {
                let x = arg(self, 0)?;
                self.unary_f(30, x, Type::U32)?
            }
            Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FMin
            | Opcode::FMax => {
                let t = aty(0);
                let (x, y) = (self.farg(inst, 0)?, self.farg(inst, 1)?);
                let v = match inst.op {
                    Opcode::FAdd => self.w.bin(Bin::Add, x, y),
                    Opcode::FSub => self.w.bin(Bin::Sub, x, y),
                    Opcode::FMul => self.w.bin(Bin::Mul, x, y),
                    Opcode::FDiv => self.w.bin(Bin::FDiv, x, y),
                    Opcode::FMax => self.binary(35, x, y, t)?,
                    _ => self.binary(36, x, y, t)?,
                };
                self.fpost(&inst.flags, v, t)?
            }
            Opcode::FMulLegacy => {
                let t = aty(0);
                let (x, y) = (self.farg(inst, 0)?, self.farg(inst, 1)?);
                let zero = self.cf32(0.0);
                let p = self.w.bin(Bin::Mul, x, y);
                let za = self.w.cmp(1, x, zero);
                let zb = self.w.cmp(1, y, zero);
                let z = self.w.bin(Bin::Or, za, zb);
                let v = self.w.select(z, zero, p);
                self.fpost(&inst.flags, v, t)?
            }
            Opcode::Fma | Opcode::FMad | Opcode::FMed3 => {
                let t = aty(0);
                let (a, b, c) = (
                    self.farg(inst, 0)?,
                    self.farg(inst, 1)?,
                    self.farg(inst, 2)?,
                );
                let v = match inst.op {
                    Opcode::FMad => {
                        let p = self.w.bin(Bin::Mul, a, b);
                        self.w.bin(Bin::Add, p, c)
                    }
                    Opcode::Fma => {
                        self.diags.push(Diagnostic::new(
                            "W-DXIL-FMA",
                            Severity::Warning,
                            inst.origin.as_ref().map(|o| o.offset),
                            "f32 fma emitted as DXIL FMad (DXIL Fma is double-only)",
                        ));
                        let ty = self.lty(t)?;
                        let ov = Self::overload(t)?;
                        self.dxop(&format!("tertiary.{ov}"), 46, ty, &[ty, ty, ty], &[a, b, c])
                            .ok_or_else(|| DxilEmitError::Internal("tertiary".into()))?
                    }
                    _ => {
                        let lo = self.binary(36, a, b, t)?;
                        let hi = self.binary(35, a, b, t)?;
                        let m = self.binary(36, hi, c, t)?;
                        self.binary(35, lo, m, t)?
                    }
                };
                self.fpost(&inst.flags, v, t)?
            }
            Opcode::FRcp => {
                let t = aty(0);
                let x = self.farg(inst, 0)?;
                let one = self.cf32(1.0);
                let v = self.w.bin(Bin::FDiv, one, x);
                self.fpost(&inst.flags, v, t)?
            }
            Opcode::FRsq
            | Opcode::FSqrt
            | Opcode::FExp2
            | Opcode::FLog2
            | Opcode::FFloor
            | Opcode::FCeil
            | Opcode::FTrunc
            | Opcode::FFract
            | Opcode::FRoundEven
            | Opcode::FAbs
            | Opcode::FSaturate
            | Opcode::FSin
            | Opcode::FCos
            | Opcode::DdxCoarse
            | Opcode::DdyCoarse
            | Opcode::DdxFine
            | Opcode::DdyFine => {
                let opc = match inst.op {
                    Opcode::FRsq => 25,
                    Opcode::FSqrt => 24,
                    Opcode::FExp2 => 21,
                    Opcode::FLog2 => 23,
                    Opcode::FFloor => 27,
                    Opcode::FCeil => 28,
                    Opcode::FTrunc => 29,
                    Opcode::FFract => 22,
                    Opcode::FRoundEven => 26,
                    Opcode::FAbs => 6,
                    Opcode::FSaturate => 7,
                    Opcode::FSin => 13,
                    Opcode::FCos => 12,
                    Opcode::DdxCoarse => 83,
                    Opcode::DdyCoarse => 84,
                    Opcode::DdxFine => 85,
                    _ => 86,
                };
                let t = aty(0);
                let x = self.farg(inst, 0)?;
                let v = self.unary_f(opc, x, t)?;
                self.fpost(&inst.flags, v, t)?
            }
            Opcode::FCvt(rounding) => {
                if *rounding != prism_ir::Rounding::Rte {
                    return unsupported("round-toward-zero float conversion");
                }
                let (from, to) = (aty(0), rty.unwrap_or(Type::F32));
                let x = arg(self, 0)?;
                if from == to {
                    x
                } else {
                    let dt = self.lty(to)?;
                    self.w.cast(
                        if to.bits() < from.bits() {
                            Cast::FpTrunc
                        } else {
                            Cast::FpExt
                        },
                        x,
                        dt,
                    )
                }
            }
            Opcode::FFlushDenorm => {
                let x = arg(self, 0)?;
                let ax = self.unary_f(6, x, Type::F32)?;
                let min = self.cf32(f32::MIN_POSITIVE);
                let small = self.w.cmp(4, ax, min);
                let zero = self.cf32(0.0);
                let z = self.w.bin(Bin::Mul, x, zero);
                self.w.select(small, z, x)
            }
            Opcode::ICmp(cc) => {
                let p = match cc {
                    IntCC::Eq => pred::I_EQ,
                    IntCC::Ne => pred::I_NE,
                    IntCC::Ugt => pred::I_UGT,
                    IntCC::Uge => pred::I_UGE,
                    IntCC::Ult => pred::I_ULT,
                    IntCC::Ule => pred::I_ULE,
                    IntCC::Sgt => pred::I_SGT,
                    IntCC::Sge => pred::I_SGE,
                    IntCC::Slt => pred::I_SLT,
                    IntCC::Sle => pred::I_SLE,
                };
                let (x, y) = (arg(self, 0)?, arg(self, 1)?);
                self.w.cmp(p, x, y)
            }
            Opcode::FCmp(cc) => {
                let p = match cc {
                    FloatCC::False => pred::F_FALSE,
                    FloatCC::Oeq => 1,
                    FloatCC::Ogt => 2,
                    FloatCC::Oge => 3,
                    FloatCC::Olt => 4,
                    FloatCC::Ole => 5,
                    FloatCC::One => 6,
                    FloatCC::Ord => 7,
                    FloatCC::Uno => 8,
                    FloatCC::Ueq => 9,
                    FloatCC::Ugt => 10,
                    FloatCC::Uge => 11,
                    FloatCC::Ult => 12,
                    FloatCC::Ule => 13,
                    FloatCC::Une => 14,
                    FloatCC::True => pred::F_TRUE,
                };
                let (x, y) = (self.farg(inst, 0)?, self.farg(inst, 1)?);
                self.w.cmp(p, x, y)
            }
            Opcode::Select => {
                let (c, x, y) = (arg(self, 0)?, arg(self, 1)?, arg(self, 2)?);
                self.w.select(c, x, y)
            }
            Opcode::Bitcast | Opcode::F2I | Opcode::F2U | Opcode::I2F | Opcode::U2F => {
                let to = rty.unwrap_or(Type::U32);
                let x = arg(self, 0)?;
                if inst.op == Opcode::Bitcast && aty(0) == to {
                    x
                } else {
                    let c = match inst.op {
                        Opcode::Bitcast => Cast::Bitcast,
                        Opcode::F2I => Cast::FpToSi,
                        Opcode::F2U => Cast::FpToUi,
                        Opcode::I2F => Cast::SiToFp,
                        _ => Cast::UiToFp,
                    };
                    let dt = self.lty(to)?;
                    self.w.cast(c, x, dt)
                }
            }
            Opcode::Discard => {
                let i1 = self.i(1);
                let void = self.w.ty(Ty::Void);
                let c = arg(self, 0)?;
                self.dxop("discard", 82, void, &[i1], &[c]);
                return Ok(());
            }
            Opcode::LoadInput { sig, row, col } => {
                let t = rty.unwrap_or(Type::F32);
                let (ty, i32t, i8t) = (self.lty(t)?, self.i(32), self.i(8));
                let ov = Self::overload(t)?;
                let (s, r, c, u) = (
                    self.c32(i64::from(*sig)),
                    self.c32(i64::from(*row)),
                    self.c8(i64::from(*col)),
                    self.w.undef(i32t),
                );
                self.dxop(
                    &format!("loadInput.{ov}"),
                    4,
                    ty,
                    &[i32t, i32t, i8t, i32t],
                    &[s, r, c, u],
                )
                .ok_or_else(|| DxilEmitError::Internal("loadInput".into()))?
            }
            Opcode::StoreOutput { sig, row, col } => {
                let t = aty(0);
                let (ty, i32t, i8t) = (self.lty(t)?, self.i(32), self.i(8));
                let void = self.w.ty(Ty::Void);
                let ov = Self::overload(t)?;
                let (s, r, c) = (
                    self.c32(i64::from(*sig)),
                    self.c32(i64::from(*row)),
                    self.c8(i64::from(*col)),
                );
                let v = arg(self, 0)?;
                self.dxop(
                    &format!("storeOutput.{ov}"),
                    5,
                    void,
                    &[i32t, i32t, i8t, ty],
                    &[s, r, c, v],
                );
                return Ok(());
            }
            Opcode::CreateHandle {
                class,
                range,
                non_uniform,
            } => {
                let (h, i32t, i8t, i1) = (self.handle(), self.i(32), self.i(8), self.i(1));
                let cls = match class {
                    ResourceClass::Srv => 0,
                    ResourceClass::Uav => 1,
                    ResourceClass::Cbv => 2,
                    ResourceClass::Sampler => 3,
                };
                let (c, r, nu) = (
                    self.c8(cls),
                    self.c32(i64::from(*range)),
                    self.cbool(*non_uniform),
                );
                let idx = arg(self, 0)?;
                self.dxop(
                    "createHandle",
                    57,
                    h,
                    &[i8t, i32t, i32t, i1],
                    &[c, r, idx, nu],
                )
                .ok_or_else(|| DxilEmitError::Internal("createHandle".into()))?
            }
            Opcode::CreateHandleFromHeap {
                sampler,
                non_uniform,
            } => {
                self.uses_heap = true;
                let (h, i32t, i1) = (self.handle(), self.i(32), self.i(1));
                let (s, nu) = (self.cbool(*sampler), self.cbool(*non_uniform));
                let idx = arg(self, 0)?;
                self.dxop(
                    "createHandleFromHeap",
                    218,
                    h,
                    &[i32t, i1, i1],
                    &[idx, s, nu],
                )
                .ok_or_else(|| DxilEmitError::Internal("createHandleFromHeap".into()))?
            }
            Opcode::CBufferLoad { elem } => {
                let t = Type::Scalar(*elem);
                let (et, h, i32t) = (self.lty(t)?, self.handle(), self.i(32));
                let ov = Self::overload(t)?;
                let ret = self
                    .w
                    .ty(Ty::Struct(format!("dx.types.CBufRet.{ov}"), vec![et; 4]));
                let (hv, row) = (arg(self, 0)?, arg(self, 1)?);
                let agg = self
                    .dxop(
                        &format!("cbufferLoadLegacy.{ov}"),
                        59,
                        ret,
                        &[h, i32t],
                        &[hv, row],
                    )
                    .ok_or_else(|| DxilEmitError::Internal("cbuffer".into()))?;
                for (k, r) in inst.results.iter().enumerate() {
                    let x = self.w.extract(agg, u32::try_from(k).unwrap_or(0));
                    self.set(*r, x);
                }
                return Ok(());
            }
            Opcode::BufferLoad { elem } | Opcode::BufferStore { elem, .. } => {
                let t = Type::Scalar(*elem);
                let (et, h, i32t, i8t) = (self.lty(t)?, self.handle(), self.i(32), self.i(8));
                let ov = Self::overload(t)?;
                let (hv, i0, i1v) = (arg(self, 0)?, arg(self, 1)?, arg(self, 2)?);
                if let Opcode::BufferStore { mask, .. } = inst.op {
                    let void = self.w.ty(Ty::Void);
                    let vals: Vec<V> = (3..7).map(|k| arg(self, k)).collect::<R<_>>()?;
                    let m = self.c8(i64::from(mask));
                    let mut a = vec![hv, i0, i1v];
                    a.extend(vals);
                    a.push(m);
                    self.dxop(
                        &format!("bufferStore.{ov}"),
                        69,
                        void,
                        &[h, i32t, i32t, et, et, et, et, i8t],
                        &a,
                    );
                    return Ok(());
                }
                let ret = self.w.ty(Ty::Struct(
                    format!("dx.types.ResRet.{ov}"),
                    vec![et, et, et, et, i32t],
                ));
                let agg = self
                    .dxop(
                        &format!("bufferLoad.{ov}"),
                        68,
                        ret,
                        &[h, i32t, i32t],
                        &[hv, i0, i1v],
                    )
                    .ok_or_else(|| DxilEmitError::Internal("bufferLoad".into()))?;
                for (k, r) in inst.results.iter().enumerate() {
                    let x = self.w.extract(agg, u32::try_from(k).unwrap_or(0));
                    self.set(*r, x);
                }
                return Ok(());
            }
            Opcode::Sample { kind, dims } => {
                self.sample(inst, *kind, usize::from(*dims))?;
                return Ok(());
            }
            other => {
                return unsupported(format!(
                    "{} (wave, machine and scalar-memory operations need the compute ABI)",
                    other.name()
                ))
            }
        };
        let r = r0.ok_or_else(|| DxilEmitError::Internal("missing result".into()))?;
        self.set(r, out);
        Ok(())
    }

    fn sample(&mut self, inst: &InstData, kind: SampleKind, d: usize) -> R<()> {
        let (f, h, i32t) = (self.fl(), self.handle(), self.i(32));
        let (uf, ui) = (self.w.undef(f), self.w.undef(i32t));
        let args: Vec<V> = inst.args.iter().map(|v| self.val(*v)).collect::<R<_>>()?;
        let mut a = vec![args[0], args[1]];
        a.extend((0..4).map(|k| if k < d { args[2 + k] } else { uf }));
        a.extend([ui, ui, ui]);
        let mut params = vec![h, h, f, f, f, f, i32t, i32t, i32t];
        let extra = &args[2 + d..];
        let pad3 =
            |xs: &[V]| -> Vec<V> { (0..3).map(|k| xs.get(k).copied().unwrap_or(uf)).collect() };
        let (name, opc) = match kind {
            SampleKind::Implicit => {
                a.push(uf);
                params.push(f);
                ("sample", 60)
            }
            SampleKind::Bias => {
                a.extend([extra[0], uf]);
                params.extend([f, f]);
                ("sampleBias", 61)
            }
            SampleKind::Level => {
                a.push(extra[0]);
                params.push(f);
                ("sampleLevel", 62)
            }
            SampleKind::Grad => {
                a.extend(pad3(&extra[..d]));
                a.extend(pad3(&extra[d..2 * d]));
                a.push(uf);
                params.extend([f, f, f, f, f, f, f]);
                ("sampleGrad", 63)
            }
            SampleKind::Cmp | SampleKind::CmpLevelZero | SampleKind::CmpGrad => {
                return unsupported("depth-compare sampling")
            }
        };
        let ret = self.w.ty(Ty::Struct(
            "dx.types.ResRet.f32".into(),
            vec![f, f, f, f, i32t],
        ));
        let agg = self
            .dxop(&format!("{name}.f32"), opc, ret, &params, &a)
            .ok_or_else(|| DxilEmitError::Internal("sample".into()))?;
        for (k, r) in inst.results.iter().enumerate() {
            let x = self.w.extract(agg, u32::try_from(k).unwrap_or(0));
            self.set(*r, x);
        }
        Ok(())
    }
}

/// Lowers a pixel-shader `f` to a DXBC container with a DXIL part.
///
/// # Errors
/// See [`DxilEmitError`].
pub fn emit_dxil(f: &Function, opts: &DxilOptions) -> Result<DxilModule, DxilEmitError> {
    verify(f).map_err(|e| DxilEmitError::Internal(format!("invalid input IR: {e:?}")))?;
    if !f.params.is_empty() {
        return unsupported("function parameters (live-in registers need the compute ABI)");
    }
    let s = structure::analyze(f);
    let order: Vec<BlockId> = s
        .dom
        .rpo()
        .iter()
        .map(|&i| BlockId::from_index(i))
        .collect();
    let mut e = E {
        f,
        w: Writer::new(),
        map: BTreeMap::new(),
        bb: BTreeMap::new(),
        phis: Vec::new(),
        diags: Vec::new(),
        uses_heap: false,
    };
    let void = e.w.ty(Ty::Void);
    e.w.function("main", void, &[], false);
    for (_, i) in f.placed_insts() {
        let inst = &f.insts[i];
        match inst.op {
            Opcode::Const(c) => {
                let v = e.constant(c);
                e.set(inst.results[0], v);
            }
            Opcode::Undef => {
                let t = e.lty(f.values[inst.results[0]].ty)?;
                let v = e.w.undef(t);
                e.set(inst.results[0], v);
            }
            _ => {}
        }
    }
    for (k, b) in order.iter().enumerate() {
        e.bb.insert(*b, k);
    }
    e.w.blocks(order.len());
    for (k, &b) in order.iter().enumerate() {
        e.w.switch_to(k);
        for (pi, &p) in f.blocks[b].params.iter().enumerate() {
            let t = e.lty(f.values[p].ty)?;
            let (v, slot) = e.w.phi(t);
            e.set(p, v);
            e.phis.push((slot, b, pi));
        }
        for &i in &f.blocks[b].insts {
            let inst = f.insts[i].clone();
            e.inst(&inst)?;
        }
        match f.blocks[b].terminator.clone() {
            Some(Terminator::Return) => e.w.ret_void(),
            Some(Terminator::Unreachable) | None => e.w.unreachable(),
            Some(Terminator::Br(c)) => {
                let t = e.bb[&c.block];
                e.w.br(t);
            }
            Some(Terminator::BrIf {
                cond,
                then_dest,
                else_dest,
                ..
            }) => {
                let c = e.val(cond)?;
                let (t, el) = (e.bb[&then_dest.block], e.bb[&else_dest.block]);
                e.w.br_cond(c, t, el);
            }
        }
    }
    // Phi incoming values: one entry per incoming edge.
    let phis = core::mem::take(&mut e.phis);
    for (slot, b, k) in phis {
        let mut incoming = Vec::new();
        for &pred_b in &order {
            let Some(t) = &f.blocks[pred_b].terminator else {
                continue;
            };
            for d in t.dests() {
                if d.block == b {
                    incoming.push((e.val(d.args[k])?, e.bb[&pred_b]));
                }
            }
        }
        e.w.set_phi(slot, &incoming);
    }
    let sm = if e.uses_heap {
        (6, opts.shader_model.1.max(6))
    } else {
        opts.shader_model
    };
    let E { w, diags, .. } = e;
    let bitcode = w.finish().map_err(DxilEmitError::Internal)?;
    let mut diags = diags;
    diags.push(Diagnostic::new(
        "I-DXIL-NO-METADATA",
        Severity::Info,
        None,
        "DXIL emitted without dx.* metadata, signature parts or validator hash: readable by PrismIR, not yet loadable by the D3D12 runtime",
    ));
    Ok(DxilModule {
        container: wrap_container(&bitcode, KIND_PIXEL, sm.0, sm.1),
        shader_model: sm,
        diagnostics: diags,
    })
}
