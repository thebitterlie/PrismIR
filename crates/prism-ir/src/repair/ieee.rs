// SPDX-License-Identifier: GPL-3.0-or-later
//! IEEE-754 semantic preservation and NaN/Inf repair (`ARCHITECTURE.md` §5.2).
//!
//! Two layers:
//!
//! * **Preservation (always on).** `fmul.legacy` (RDNA `v_mul_legacy_f32`,
//!   DX9 rules: `±0 × x = +0` for every `x`) has no SPIR-V/DXIL equivalent and
//!   is lowered to `select(a == 0 || b == 0, +0, a * b)`. Under a flush-to-zero
//!   float mode a denormal operand is zero for the hardware, so the zero test
//!   becomes `|x| < 2^-126`.
//! * **Repair (opt-in, [`NanPolicy`]).** Changes what the program computes in
//!   order to stop NaN/Inf from reaching lighting buffers, where every blur,
//!   bloom and TAA pass spreads it into black squares:
//!   `sqrt(max(x, 0))`, `log2(max(x, 2^-126))` (also covers `pow`, which DXIL
//!   lowers to `exp2(y * log2(x))`), `rsqrt(max(x, 2^-126))`, legacy `0 × Inf = 0`
//!   multiplication, and NaN→0 / ±Inf→±FLT_MAX scrubbing of stage outputs.
//!
//! A guard is skipped when a small range analysis proves the operand is
//! already in range (e.g. it comes from `saturate` or a `max` with a safe constant).
// SPEC: RDNA2-ISA, §"VOP2 Instructions" V_MUL_LEGACY_F32 (unverified section no.); IEEE754 §6.2 (NaN propagation).

use crate::diag::{Diagnostic, Severity};
use crate::function::{BlockId, Function, InstId, ValueDef, ValueId};
use crate::inst::{ConstValue, FloatCC, FloatFlags, Opcode};
use crate::types::{DenormMode, Type};

/// Smallest positive normal binary32 (`2^-126`).
pub const F32_MIN_NORMAL_BITS: u32 = 0x0080_0000;
const F32_MAX_BITS: u32 = 0x7F7F_FFFF;
const F32_NEG_MAX_BITS: u32 = 0xFF7F_FFFF;

/// Opt-in value-changing repairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // independent switches, mirrored by the policy file
pub struct NanPolicy {
    /// `sqrt(x)` → `sqrt(max(x, 0))`.
    pub sqrt_neg_to_zero: bool,
    /// `log2(x)` → `log2(max(x, 2^-126))`.
    pub log_nonpos_to_min: bool,
    /// `rsqrt(x)` → `rsqrt(max(x, 2^-126))`.
    pub rsq_guard: bool,
    /// IEEE `fmul` → legacy multiply (`0 × Inf = 0`).
    pub zero_times_inf: bool,
    /// Stage outputs: NaN → 0, ±Inf → ±FLT_MAX.
    pub scrub_outputs: bool,
}

impl NanPolicy {
    /// Preserve source semantics exactly (`--strict-precision`).
    pub const STRICT: Self = Self {
        sqrt_neg_to_zero: false,
        log_nonpos_to_min: false,
        rsq_guard: false,
        zero_times_inf: false,
        scrub_outputs: false,
    };
    /// Every repair enabled.
    pub const REPAIR: Self = Self {
        sqrt_neg_to_zero: true,
        log_nonpos_to_min: true,
        rsq_guard: true,
        zero_times_inf: true,
        scrub_outputs: true,
    };
}

fn locate(f: &Function, inst: InstId) -> Option<(BlockId, usize)> {
    f.blocks
        .iter()
        .find_map(|(b, d)| d.insts.iter().position(|&i| i == inst).map(|p| (b, p)))
}

/// Inserts `op(args) -> ty` before position `*pos` of block `b`.
fn emit(
    f: &mut Function,
    b: BlockId,
    pos: &mut usize,
    op: Opcode,
    args: Vec<ValueId>,
    ty: Type,
    origin: Option<crate::inst::Origin>,
) -> ValueId {
    let i = f.create_inst(op, args, &[ty], FloatFlags::NONE, origin);
    f.insert_inst(b, *pos, i);
    *pos += 1;
    f.insts[i].results[0]
}

fn const_f32(f: &Function, v: ValueId) -> Option<f32> {
    match f.values[v].def {
        ValueDef::Result(i, 0) => match f.insts[i].op {
            Opcode::Const(ConstValue::F32(bits)) => Some(f32::from_bits(bits)),
            _ => None,
        },
        _ => None,
    }
}

/// `true` if `v` is provably `>= 0` and not NaN.
fn nonneg(f: &Function, v: ValueId, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    if let Some(c) = const_f32(f, v) {
        return c >= 0.0;
    }
    let ValueDef::Result(i, _) = f.values[v].def else {
        return false;
    };
    let inst = &f.insts[i];
    if !inst.flags.is_none() {
        return false;
    }
    match inst.op {
        Opcode::FSaturate => true,
        // maxNum returns the non-NaN operand, so one safe operand suffices.
        Opcode::FMax => inst.args.iter().any(|a| nonneg(f, *a, depth + 1)),
        _ => false,
    }
}

/// `true` if `v` is provably `>= 2^-126` and not NaN.
fn positive_normal(f: &Function, v: ValueId, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    if let Some(c) = const_f32(f, v) {
        return c >= f32::MIN_POSITIVE;
    }
    let ValueDef::Result(i, _) = f.values[v].def else {
        return false;
    };
    let inst = &f.insts[i];
    inst.flags.is_none()
        && inst.op == Opcode::FMax
        && inst.args.iter().any(|a| positive_normal(f, *a, depth + 1))
}

fn placed(f: &Function, pred: impl Fn(&Function, InstId) -> bool) -> Vec<InstId> {
    f.placed_insts()
        .filter(|&(_, i)| pred(f, i))
        .map(|(_, i)| i)
        .collect()
}

fn is_f32_op(f: &Function, i: InstId, op: &Opcode) -> bool {
    f.insts[i].op == *op
        && f.insts[i]
            .results
            .first()
            .is_some_and(|r| f.values[*r].ty == Type::F32)
}

/// Applies `policy`, then lowers every `fmul.legacy`. Returns one diagnostic per changed site.
pub fn sanitize(f: &mut Function, policy: NanPolicy) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let off = |f: &Function, i: InstId| f.insts[i].origin.as_ref().map(|o| o.offset);

    if policy.zero_times_inf {
        for i in placed(f, |f, i| is_f32_op(f, i, &Opcode::FMul)) {
            f.insts[i].op = Opcode::FMulLegacy;
            diags.push(Diagnostic::new(
                "I-NAN-MUL0",
                Severity::Info,
                off(f, i),
                "fmul made legacy: 0 × Inf = 0",
            ));
        }
    }

    let guards: [(bool, Opcode, u32, &str, &str); 3] = [
        (
            policy.sqrt_neg_to_zero,
            Opcode::FSqrt,
            0,
            "I-NAN-SQRT",
            "fsqrt guarded: sqrt(max(x, 0))",
        ),
        (
            policy.log_nonpos_to_min,
            Opcode::FLog2,
            F32_MIN_NORMAL_BITS,
            "I-NAN-LOG",
            "flog2 guarded: log2(max(x, 2^-126))",
        ),
        (
            policy.rsq_guard,
            Opcode::FRsq,
            F32_MIN_NORMAL_BITS,
            "I-NAN-RSQ",
            "frsq guarded: rsqrt(max(x, 2^-126))",
        ),
    ];
    for (on, op, floor, code, msg) in guards {
        if !on {
            continue;
        }
        for i in placed(f, |f, i| is_f32_op(f, i, &op)) {
            let x = f.insts[i].args[0];
            let safe = if floor == 0 {
                nonneg(f, x, 0)
            } else {
                positive_normal(f, x, 0)
            };
            if safe {
                continue;
            }
            let Some((b, mut pos)) = locate(f, i) else {
                continue;
            };
            let origin = f.insts[i].origin.clone();
            let c = emit(
                f,
                b,
                &mut pos,
                Opcode::Const(ConstValue::F32(floor)),
                Vec::new(),
                Type::F32,
                origin.clone(),
            );
            let m = emit(f, b, &mut pos, Opcode::FMax, vec![x, c], Type::F32, origin);
            f.insts[i].args[0] = m;
            diags.push(Diagnostic::new(code, Severity::Info, off(f, i), msg));
        }
    }

    if policy.scrub_outputs {
        let stores = placed(f, |f, i| {
            matches!(f.insts[i].op, Opcode::StoreOutput { .. })
                && f.values[f.insts[i].args[0]].ty == Type::F32
        });
        for i in stores {
            let Some((b, mut pos)) = locate(f, i) else {
                continue;
            };
            let v = f.insts[i].args[0];
            let o = f.insts[i].origin.clone();
            let is_nan = emit(
                f,
                b,
                &mut pos,
                Opcode::FCmp(FloatCC::Uno),
                vec![v, v],
                Type::BOOL,
                o.clone(),
            );
            let zero = emit(
                f,
                b,
                &mut pos,
                Opcode::Const(ConstValue::F32(0)),
                Vec::new(),
                Type::F32,
                o.clone(),
            );
            let no_nan = emit(
                f,
                b,
                &mut pos,
                Opcode::Select,
                vec![is_nan, zero, v],
                Type::F32,
                o.clone(),
            );
            let lo = emit(
                f,
                b,
                &mut pos,
                Opcode::Const(ConstValue::F32(F32_NEG_MAX_BITS)),
                Vec::new(),
                Type::F32,
                o.clone(),
            );
            let hi = emit(
                f,
                b,
                &mut pos,
                Opcode::Const(ConstValue::F32(F32_MAX_BITS)),
                Vec::new(),
                Type::F32,
                o.clone(),
            );
            let clamped_lo = emit(
                f,
                b,
                &mut pos,
                Opcode::FMax,
                vec![no_nan, lo],
                Type::F32,
                o.clone(),
            );
            let clamped = emit(
                f,
                b,
                &mut pos,
                Opcode::FMin,
                vec![clamped_lo, hi],
                Type::F32,
                o,
            );
            f.insts[i].args[0] = clamped;
            diags.push(Diagnostic::new(
                "I-NAN-OUTPUT",
                Severity::Info,
                off(f, i),
                "stage output scrubbed: NaN → 0, ±Inf → ±FLT_MAX",
            ));
        }
    }

    // Preservation: lower legacy multiplies.
    let ftz = f.float_mode.f32 == DenormMode::FlushToZero;
    for i in placed(f, |f, i| f.insts[i].op == Opcode::FMulLegacy) {
        let Some((b, mut pos)) = locate(f, i) else {
            continue;
        };
        let o = f.insts[i].origin.clone();
        let (a, c) = (f.insts[i].args[0], f.insts[i].args[1]);
        let flags = f.insts[i].flags;
        let prod = {
            let p = f.create_inst(Opcode::FMul, vec![a, c], &[Type::F32], flags, o.clone());
            f.insert_inst(b, pos, p);
            pos += 1;
            f.insts[p].results[0]
        };
        let zero = emit(
            f,
            b,
            &mut pos,
            Opcode::Const(ConstValue::F32(0)),
            Vec::new(),
            Type::F32,
            o.clone(),
        );
        let zero_test = |f: &mut Function, pos: &mut usize, x: ValueId| -> ValueId {
            if ftz {
                // SPEC: RDNA2-ISA, §"MODE register" FP_DENORM — flushed denormal inputs behave as zero (unverified section no.).
                let ax = emit(f, b, pos, Opcode::FAbs, vec![x], Type::F32, o.clone());
                let min = emit(
                    f,
                    b,
                    pos,
                    Opcode::Const(ConstValue::F32(F32_MIN_NORMAL_BITS)),
                    Vec::new(),
                    Type::F32,
                    o.clone(),
                );
                emit(
                    f,
                    b,
                    pos,
                    Opcode::FCmp(FloatCC::Olt),
                    vec![ax, min],
                    Type::BOOL,
                    o.clone(),
                )
            } else {
                emit(
                    f,
                    b,
                    pos,
                    Opcode::FCmp(FloatCC::Oeq),
                    vec![x, zero],
                    Type::BOOL,
                    o.clone(),
                )
            }
        };
        let either = if a == c {
            // x · x: one zero test suffices.
            zero_test(f, &mut pos, a)
        } else {
            let za = zero_test(f, &mut pos, a);
            let zc = zero_test(f, &mut pos, c);
            emit(f, b, &mut pos, Opcode::Or, vec![za, zc], Type::BOOL, o)
        };
        f.insts[i].op = Opcode::Select;
        f.insts[i].args = vec![either, zero, prod];
        f.insts[i].flags = FloatFlags::NONE;
        diags.push(Diagnostic::new(
            "I-IEEE-LEGACY-MUL",
            Severity::Info,
            off(f, i),
            if ftz {
                "fmul.legacy lowered (FTZ zero test |x| < 2^-126)"
            } else {
                "fmul.legacy lowered (IEEE zero test)"
            },
        ));
    }
    diags
}
