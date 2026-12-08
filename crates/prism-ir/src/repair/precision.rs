// SPDX-License-Identifier: GPL-3.0-or-later
//! FP16 legalisation and denormal-mode consistency (`ARCHITECTURE.md` §5.3).
//!
//! * **f16 widening.** On targets without native binary16 arithmetic, each
//!   f16 operation is computed in binary32 and rounded back with
//!   round-to-nearest-even. `f16 → f32` is exact, and for `+ − × ÷ √` a
//!   binary32 intermediate (p = 24 ≥ 2·11 + 2) makes the double rounding
//!   innocuous, so results are bit-identical to native f16. `fma`/`fmad` are
//!   flagged: their emulation is not guaranteed correctly rounded.
//! * **Denormals.** If the source requires flush-to-zero (or preserve) for a
//!   width and the target cannot run in that mode, the pass either emulates
//!   FTZ with explicit `fflush_denorm` on every produced value of that width,
//!   or reports that preservation cannot be emulated.
// SPEC: IEEE754 §5.4.2 (formatOf conversions); SPIRV-1.6, §3.31 DenormFlushToZero/DenormPreserve (unverified section no.).

use crate::diag::{Diagnostic, Severity};
use crate::function::{BlockId, Function, InstId};
use crate::inst::{FloatFlags, Opcode, Rounding};
use crate::types::{DenormMode, Type};

/// Floating-point capabilities of the target device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // mirrors VkPhysicalDeviceFloatControlsProperties
pub struct FloatCaps {
    /// Native binary16 arithmetic (`shaderFloat16`).
    pub native_f16: bool,
    /// binary32 flush-to-zero execution mode.
    pub f32_ftz: bool,
    /// binary32 denormal-preserve execution mode.
    pub f32_preserve: bool,
    /// binary16 flush-to-zero execution mode.
    pub f16_ftz: bool,
    /// binary16 denormal-preserve execution mode.
    pub f16_preserve: bool,
}

impl FloatCaps {
    /// A device supporting every mode natively.
    pub const FULL: Self = Self {
        native_f16: true,
        f32_ftz: true,
        f32_preserve: true,
        f16_ftz: true,
        f16_preserve: true,
    };
    /// A conservative device: no f16 arithmetic, no float-controls execution modes.
    pub const MINIMAL: Self = Self {
        native_f16: false,
        f32_ftz: false,
        f32_preserve: false,
        f16_ftz: false,
        f16_preserve: false,
    };
}

/// Float operations whose operands/results are widened and flushed.
fn is_float_arith(op: &Opcode) -> bool {
    op.is_float_op() || matches!(op, Opcode::FMulLegacy | Opcode::FFlushDenorm)
}

fn locate(f: &Function, inst: InstId) -> Option<(BlockId, usize)> {
    f.blocks
        .iter()
        .find_map(|(b, d)| d.insts.iter().position(|&i| i == inst).map(|p| (b, p)))
}

fn widen_f16(f: &mut Function, diags: &mut Vec<Diagnostic>) {
    let targets: Vec<InstId> = f
        .placed_insts()
        .map(|(_, i)| i)
        .filter(|&i| {
            let d = &f.insts[i];
            is_float_arith(&d.op)
                && d.op != Opcode::FFlushDenorm
                && (d.args.iter().any(|a| f.values[*a].ty == Type::F16)
                    || d.results.iter().any(|r| f.values[*r].ty == Type::F16))
        })
        .collect();
    let mut fma_sites = 0usize;
    for i in &targets {
        let Some((b, mut pos)) = locate(f, *i) else {
            continue;
        };
        let data = f.insts[*i].clone();
        let mut args = Vec::with_capacity(data.args.len());
        for &a in &data.args {
            if f.values[a].ty == Type::F16 {
                let w = f.create_inst(
                    Opcode::FCvt(Rounding::Rte),
                    vec![a],
                    &[Type::F32],
                    FloatFlags::NONE,
                    data.origin.clone(),
                );
                f.insert_inst(b, pos, w);
                pos += 1;
                args.push(f.insts[w].results[0]);
            } else {
                args.push(a);
            }
        }
        let result_tys: Vec<Type> = data
            .results
            .iter()
            .map(|r| {
                if f.values[*r].ty == Type::F16 {
                    Type::F32
                } else {
                    f.values[*r].ty
                }
            })
            .collect();
        let wide = f.create_inst(
            data.op.clone(),
            args,
            &result_tys,
            data.flags,
            data.origin.clone(),
        );
        f.insert_inst(b, pos, wide);
        pos += 1;
        for (k, &old) in data.results.iter().enumerate() {
            let w = f.insts[wide].results[k];
            let new = if f.values[old].ty == Type::F16 {
                let n = f.create_inst(
                    Opcode::FCvt(Rounding::Rte),
                    vec![w],
                    &[Type::F16],
                    FloatFlags::NONE,
                    data.origin.clone(),
                );
                f.insert_inst(b, pos, n);
                pos += 1;
                f.insts[n].results[0]
            } else {
                w
            };
            f.replace_all_uses(old, new);
        }
        f.blocks[b].insts.retain(|x| x != i);
        if matches!(data.op, Opcode::Fma | Opcode::FMad) {
            fma_sites += 1;
        }
    }
    if !targets.is_empty() {
        diags.push(Diagnostic::new(
            "I-FP16-WIDEN",
            Severity::Info,
            None,
            format!("{} f16 operation(s) emulated in f32 with RTE narrowing (bit-exact for + - * / sqrt)", targets.len()),
        ));
    }
    if fma_sites > 0 {
        diags.push(Diagnostic::new(
            "W-FP16-FMA",
            Severity::Warning,
            None,
            format!("{fma_sites} f16 fma/fmad emulated in f32: results may differ from native f16 in the last bit (double rounding)"),
        ));
    }
}

fn flush_width(f: &mut Function, ty: Type) -> usize {
    // Every value of `ty` produced by float arithmetic or read from memory/inputs is flushed once.
    let producers: Vec<InstId> = f
        .placed_insts()
        .map(|(_, i)| i)
        .filter(|&i| {
            let d = &f.insts[i];
            d.op != Opcode::FFlushDenorm
                && !matches!(d.op, Opcode::Const(_) | Opcode::Undef | Opcode::FCmp(_))
                && (is_float_arith(&d.op)
                    || matches!(
                        d.op,
                        Opcode::LoadInput { .. }
                            | Opcode::CBufferLoad { .. }
                            | Opcode::Sample { .. }
                            | Opcode::BufferLoad { .. }
                            | Opcode::FCvt(_)
                    ))
                && d.results.iter().any(|r| f.values[*r].ty == ty)
        })
        .collect();
    let mut count = 0;
    for i in producers {
        let Some((b, pos)) = locate(f, i) else {
            continue;
        };
        let mut at = pos + 1;
        for r in f.insts[i].results.clone() {
            if f.values[r].ty != ty {
                continue;
            }
            let fl = f.create_inst(
                Opcode::FFlushDenorm,
                vec![r],
                &[ty],
                FloatFlags::NONE,
                f.insts[i].origin.clone(),
            );
            f.insert_inst(b, at, fl);
            at += 1;
            let flushed = f.insts[fl].results[0];
            f.replace_all_uses(r, flushed);
            f.insts[fl].args[0] = r;
            count += 1;
        }
    }
    count
}

/// Legalises f16 arithmetic and the denormal mode of `f` for a device with `caps`.
pub fn legalize(f: &mut Function, caps: FloatCaps) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    if !caps.native_f16 {
        widen_f16(f, &mut diags);
    }
    let checks = [
        (
            f.float_mode.f32,
            Type::F32,
            caps.f32_ftz,
            caps.f32_preserve,
            "f32",
        ),
        (
            f.float_mode.f16,
            Type::F16,
            caps.f16_ftz,
            caps.f16_preserve,
            "f16",
        ),
    ];
    for (mode, ty, ftz, preserve, name) in checks {
        match mode {
            DenormMode::Any => {}
            DenormMode::FlushToZero if ftz => {
                diags.push(Diagnostic::new("I-FP-MODE", Severity::Info, None, format!("{name}: requires the DenormFlushToZero execution mode")));
            }
            DenormMode::FlushToZero => {
                let n = flush_width(f, ty);
                diags.push(Diagnostic::new(
                    "I-FP-FTZ-EMULATED",
                    Severity::Info,
                    None,
                    format!("{name}: device lacks flush-to-zero; {n} value(s) flushed explicitly"),
                ));
            }
            DenormMode::Preserve if preserve => {
                diags.push(Diagnostic::new("I-FP-MODE", Severity::Info, None, format!("{name}: requires the DenormPreserve execution mode")));
            }
            DenormMode::Preserve => diags.push(Diagnostic::new(
                "W-FP-DENORM",
                Severity::Warning,
                None,
                format!("{name}: source requires denormal preservation, which this device cannot guarantee"),
            )),
        }
    }
    // Constants that are themselves denormal under FTZ fold to signed zero.
    if f.float_mode.f32 == DenormMode::FlushToZero {
        for (_, i) in f.placed_insts().collect::<Vec<_>>() {
            if let Opcode::Const(crate::inst::ConstValue::F32(bits)) = f.insts[i].op {
                if bits & 0x7F80_0000 == 0 && bits & 0x007F_FFFF != 0 {
                    f.insts[i].op = Opcode::Const(crate::inst::ConstValue::F32(bits & 0x8000_0000));
                }
            }
        }
    }
    diags
}
