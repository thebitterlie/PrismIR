// SPDX-License-Identifier: GPL-3.0-or-later
//! Shader translation run on background workers (not a hot path).
//!
//! What `vkCreateShaderModule` can carry:
//!
//! * **SPIR-V** (magic `0x07230203`): passed to the driver unchanged. PrismIR
//!   has no SPIR-V frontend yet, so these modules are not repaired; the layer
//!   still compiles their pipelines in the background behind the ubershader.
//! * **DXBC container with DXIL** (`"DXBC"`): a PrismIR extension of
//!   `pCode` for D3D-to-Vulkan producers. Lifted, repaired and emitted as a
//!   SPIR-V 1.6 fragment shader (pixel shaders only, as in `prism compile`).
//! * **PrismIR envelope** (`"PRSM"`, version 1, kind 1): raw RDNA 2 Wave64
//!   machine code, lifted under the PrismIR register ABI v0, optionally
//!   lowered to Wave32, and emitted as a SPIR-V compute shader.
//!
//! The driver never sees the DXBC or envelope bytes: the layer substitutes the
//! translated SPIR-V before any call reaches it.

use prism_backend::spirv::{emit, SpirvOptions, Stage};
use prism_frontend::dxil::{self, ShaderKind};
use prism_frontend::rdna2::{decode_all, lift, LiftOptions, MachineCfg};
use prism_ir::repair::{repair, RepairOptions};
use prism_ir::{Diagnostic, WaveWidth};

/// SPIR-V magic number.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// PrismIR envelope magic (`"PRSM"`).
pub const ENVELOPE_MAGIC: [u8; 4] = *b"PRSM";
/// Envelope kind: RDNA 2 Wave64 machine code.
pub const ENVELOPE_RDNA2_WAVE64: u32 = 1;

/// What a module's bytes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// SPIR-V (passed through).
    Spirv,
    /// DXBC container.
    Dxbc,
    /// PrismIR envelope around RDNA 2 machine code.
    Rdna2,
    /// Anything else (passed through; the driver reports the error).
    Unknown,
}

/// Classifies module bytes by content.
#[must_use]
pub fn classify(bytes: &[u8]) -> SourceKind {
    let word = |at: usize| {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    if word(0) == Some(SPIRV_MAGIC) {
        SourceKind::Spirv
    } else if dxil::container::is_container(bytes) {
        SourceKind::Dxbc
    } else if bytes.get(0..4) == Some(&ENVELOPE_MAGIC[..])
        && word(4) == Some(1)
        && word(8) == Some(ENVELOPE_RDNA2_WAVE64)
    {
        SourceKind::Rdna2
    } else {
        SourceKind::Unknown
    }
}

/// Wraps RDNA 2 Wave64 machine code in a PrismIR envelope.
#[must_use]
pub fn envelope_rdna2(code: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(12 + code.len() + 3);
    v.extend_from_slice(&ENVELOPE_MAGIC);
    v.extend_from_slice(&1u32.to_le_bytes());
    v.extend_from_slice(&ENVELOPE_RDNA2_WAVE64.to_le_bytes());
    v.extend_from_slice(code);
    while v.len() % 4 != 0 {
        v.push(0);
    }
    v
}

/// Translation options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TranslateOptions {
    /// Run the repair passes.
    pub repair: bool,
    /// Semantics-preserving repairs only.
    pub strict_precision: bool,
    /// Wave lowering target.
    pub target_wave: Option<WaveWidth>,
}

/// How many repairs a translation applied, by HUD category.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RepairCounts {
    /// Divergent-derivative fixes.
    pub derivative: u64,
    /// NaN guards (legacy multiply, NaN-safe outputs).
    pub nan: u64,
    /// Precision fixes (fp16 widening, denormal emulation).
    pub precision: u64,
    /// Wave64 → Wave32 lowerings.
    pub wave: u64,
}

impl RepairCounts {
    fn count(&mut self, diags: &[Diagnostic]) {
        for d in diags {
            match d.code {
                "I-DERIV-FIXED" => self.derivative += 1,
                "I-NAN-MUL0" | "I-NAN-OUTPUT" | "I-IEEE-LEGACY-MUL" => self.nan += 1,
                "I-FP16-WIDEN" | "I-FP-FTZ-EMULATED" => self.precision += 1,
                _ => {}
            }
        }
    }
}

/// A translated module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translated {
    /// Verified SPIR-V words.
    pub words: Vec<u32>,
    /// `true` for a fragment shader, `false` for compute.
    pub fragment: bool,
    /// Repairs applied.
    pub repairs: RepairCounts,
}

/// Translates DXBC or an RDNA 2 envelope to SPIR-V.
///
/// # Errors
/// A message if the input is not translatable or a stage fails.
pub fn translate(bytes: &[u8], o: &TranslateOptions) -> Result<Translated, String> {
    let mut repairs = RepairCounts::default();
    let (mut f, fragment) = match classify(bytes) {
        SourceKind::Dxbc => {
            let shader = dxil::read_container(bytes).map_err(|e| e.to_string())?;
            if shader.kind != ShaderKind::Pixel {
                return Err(format!(
                    "{} DXIL shaders are not supported yet",
                    shader.kind.prefix()
                ));
            }
            let lifted =
                dxil::lift_module(&shader.stream, &shader.module).map_err(|e| e.to_string())?;
            (lifted.function, true)
        }
        SourceKind::Rdna2 => {
            let code = bytes.get(12..).unwrap_or_default();
            let insts = decode_all(code).map_err(|e| e.to_string())?;
            let cfg = MachineCfg::build(&insts).map_err(|e| e.to_string())?;
            let lifted = lift(
                &insts,
                &cfg,
                &LiftOptions {
                    name: "prism_rdna2".into(),
                    wave: WaveWidth::Wave64,
                    abi: None,
                },
            )
            .map_err(|e| e.to_string())?;
            (lifted.function, false)
        }
        SourceKind::Spirv | SourceKind::Unknown => {
            return Err("not a DXBC container or PrismIR envelope".into())
        }
    };
    if o.repair {
        let opts = if o.strict_precision {
            RepairOptions::STRICT
        } else {
            RepairOptions::REPAIR
        };
        let diags =
            repair(&mut f, &opts).map_err(|e| format!("repair produced invalid IR: {e:?}"))?;
        repairs.count(&diags);
    }
    if let Some(target) = o.target_wave {
        if f.wave != target {
            let lowered = prism_wave::lower(&f, target).map_err(|e| e.to_string())?;
            f = lowered.function;
            repairs.wave += 1;
        }
    }
    let stage = if fragment {
        Stage::Fragment
    } else {
        Stage::Compute {
            local_size: [f.wave.lanes(), 1, 1],
        }
    };
    let module = emit(
        &f,
        &SpirvOptions {
            stage,
            entry_point: "main".into(),
        },
    )
    .map_err(|e| e.to_string())?;
    Ok(Translated {
        words: module.words,
        fragment,
        repairs,
    })
}

/// `Location`s of the `Output` variables of a SPIR-V module (vertex-stage
/// reflection for the ubershader interface check). Malformed input yields
/// whatever was found before the malformation.
// SPEC: SPIRV-1.6, §2.3 "Physical Layout of a SPIR-V Module and Instruction" (unverified section no.).
#[must_use]
pub fn output_locations(words: &[u32]) -> Vec<u32> {
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const DECORATION_LOCATION: u32 = 30;
    const STORAGE_OUTPUT: u32 = 3;
    let mut locations: Vec<(u32, u32)> = Vec::new();
    let mut outputs: Vec<u32> = Vec::new();
    let mut at = 5usize;
    while let Some(&head) = words.get(at) {
        let count = usize::try_from(head >> 16).unwrap_or(0);
        let Some(inst) = (count > 0)
            .then(|| words.get(at..at.saturating_add(count)))
            .flatten()
        else {
            break;
        };
        match (head & 0xFFFF, inst) {
            (OP_DECORATE, [_, target, DECORATION_LOCATION, loc, ..]) => {
                locations.push((*target, *loc));
            }
            (OP_VARIABLE, [_, _, id, STORAGE_OUTPUT, ..]) => outputs.push(*id),
            _ => {}
        }
        at += count;
    }
    let mut out: Vec<u32> = locations
        .iter()
        .filter(|(t, _)| outputs.contains(t))
        .map(|(_, l)| *l)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}
