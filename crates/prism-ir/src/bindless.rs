// SPDX-License-Identifier: GPL-3.0-or-later
//! Bindless descriptor lowering (`ARCHITECTURE.md` §7).
//!
//! Turns every dynamic descriptor access into a *bounded, validated* access
//! against a declared [`BindingLayout`]:
//!
//! * **DXIL descriptor ranges** (`create_handle`) and **SM 6.6 dynamic
//!   resources** (`create_handle_from_heap`): constant indices are checked
//!   against the range/heap size; dynamic indices are guarded (clamped, or
//!   redirected to a reserved null descriptor); a per-lane index without
//!   `NonUniformResourceIndex` is marked non-uniform — omitting it is
//!   undefined behaviour in Vulkan and a classic source of corrupted
//!   materials on desktop GPUs.
//! * **RDNA 2 descriptor-table fetches** (`scalar_load.x4/x8` from a table
//!   pointer held in user SGPRs): the byte offset is checked for alignment
//!   and range, and a dynamic `soffset` is guarded the same way.
//!
//! Findings: `W-BINDLESS-001` (out of bounds, or a dynamic index into an
//! unbounded/undeclared range), `W-BINDLESS-002` (missing non-uniform
//! qualifier, fixed), `W-BINDLESS-003` (misaligned descriptor offset),
//! `I-BINDLESS-GUARD` (guard inserted).
// SPEC: VK-1.3, §"Descriptor Indexing" (NonUniform requirement) and VK_EXT_robustness2 nullDescriptor (unverified section no.).

use crate::diag::{Diagnostic, Severity};
use crate::function::{BlockId, Function, InstId, ValueDef, ValueId};
use crate::inst::{ConstValue, FloatFlags, IntCC, Opcode, ResourceClass};
use crate::types::{Type, Uniformity};
use crate::{structure, uniformity};

/// What an out-of-bounds dynamic index resolves to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OobPolicy {
    /// Clamp to the last valid descriptor.
    #[default]
    Clamp,
    /// Redirect to a null descriptor reserved at index `count` (reads return 0 under `robustness2`).
    NullDescriptor,
}

/// A declared descriptor range (DXIL resource binding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorRange {
    /// Resource class.
    pub class: ResourceClass,
    /// Range id as used by `create_handle`.
    pub range: u32,
    /// Number of descriptors (`None` = unbounded).
    pub count: Option<u32>,
}

/// An RDNA descriptor table addressed by a 64-bit pointer in two user SGPRs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorTable {
    /// First SGPR of the pointer pair (`s[base:base+1]`).
    pub base_sgpr: u8,
    /// Descriptor size in bytes (32 for image T#, 16 for buffer V# / sampler S#).
    pub stride: u32,
    /// Number of descriptors in the table.
    pub count: u32,
}

/// Resource binding layout of a pipeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BindingLayout {
    /// DXIL descriptor ranges.
    pub ranges: Vec<DescriptorRange>,
    /// SM 6.6 resource-heap size, if bounded.
    pub resource_heap: Option<u32>,
    /// SM 6.6 sampler-heap size, if bounded.
    pub sampler_heap: Option<u32>,
    /// RDNA descriptor tables.
    pub tables: Vec<DescriptorTable>,
    /// Out-of-bounds policy for guarded indices.
    pub policy: OobPolicy,
}

fn locate(f: &Function, inst: InstId) -> Option<(BlockId, usize)> {
    f.blocks
        .iter()
        .find_map(|(b, d)| d.insts.iter().position(|&i| i == inst).map(|p| (b, p)))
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

fn param_name(f: &Function, v: ValueId) -> Option<&str> {
    match f.values[v].def {
        ValueDef::Param(_) => f.values[v].name.as_deref(),
        _ => None,
    }
}

/// Inserts `guard(index)` before `inst` and returns the guarded value.
fn guard(
    f: &mut Function,
    inst: InstId,
    index: ValueId,
    last: u32,
    null_slot: u32,
    policy: OobPolicy,
) -> Option<ValueId> {
    let (b, mut pos) = locate(f, inst)?;
    let origin = f.insts[inst].origin.clone();
    let mut emit = |f: &mut Function, op: Opcode, args: Vec<ValueId>, ty: Type| {
        let i = f.create_inst(op, args, &[ty], FloatFlags::NONE, origin.clone());
        f.insert_inst(b, pos, i);
        pos += 1;
        f.insts[i].results[0]
    };
    let max = emit(
        f,
        Opcode::Const(ConstValue::U32(last)),
        Vec::new(),
        Type::U32,
    );
    Some(match policy {
        OobPolicy::Clamp => emit(f, Opcode::UMin, vec![index, max], Type::U32),
        OobPolicy::NullDescriptor => {
            let ok = emit(f, Opcode::ICmp(IntCC::Ule), vec![index, max], Type::BOOL);
            let null = emit(
                f,
                Opcode::Const(ConstValue::U32(null_slot)),
                Vec::new(),
                Type::U32,
            );
            emit(f, Opcode::Select, vec![ok, index, null], Type::U32)
        }
    })
}

struct Site {
    inst: InstId,
    offset: Option<u32>,
}

/// Validates and bounds every descriptor access of `f` against `layout`.
#[allow(clippy::too_many_lines)] // three access kinds, each with its own checks
pub fn lower_bindless(f: &mut Function, layout: &BindingLayout) -> Vec<Diagnostic> {
    let s = structure::analyze(f);
    uniformity::analyze(f, &s);
    let mut diags = Vec::new();
    let sites: Vec<Site> = f
        .placed_insts()
        .filter(|&(_, i)| {
            matches!(
                f.insts[i].op,
                Opcode::CreateHandle { .. }
                    | Opcode::CreateHandleFromHeap { .. }
                    | Opcode::ScalarLoad { .. }
            )
        })
        .map(|(_, i)| Site {
            inst: i,
            offset: f.insts[i].origin.as_ref().map(|o| o.offset),
        })
        .collect();

    for Site { inst, offset } in sites {
        match f.insts[inst].op.clone() {
            Opcode::CreateHandle { .. } | Opcode::CreateHandleFromHeap { .. } => {
                handle_site(f, inst, offset, layout, &mut diags)
            }
            Opcode::ScalarLoad {
                dwords,
                offset: imm,
            } => {
                let args = f.insts[inst].args.clone();
                let (Some(lo), Some(hi)) = (param_name(f, args[0]), param_name(f, args[1])) else {
                    continue;
                };
                let Some(table) = layout.tables.iter().find(|t| {
                    lo == format!("s{}", t.base_sgpr)
                        && hi == format!("s{}", u16::from(t.base_sgpr) + 1)
                }) else {
                    continue;
                };
                let what = format!(
                    "scalar_load.x{dwords} from descriptor table s[{}:{}]",
                    table.base_sgpr,
                    u16::from(table.base_sgpr) + 1
                );
                if u32::from(dwords) * 4 > table.stride {
                    diags.push(Diagnostic::new(
                        "W-BINDLESS-003",
                        Severity::Warning,
                        offset,
                        format!(
                            "{what}: loads {} bytes from {}-byte descriptors",
                            u32::from(dwords) * 4,
                            table.stride
                        ),
                    ));
                }
                if imm % table.stride != 0 {
                    diags.push(Diagnostic::new(
                        "W-BINDLESS-003",
                        Severity::Warning,
                        offset,
                        format!(
                            "{what}: offset 0x{imm:x} is not a multiple of the {}-byte stride",
                            table.stride
                        ),
                    ));
                }
                let last_off = table.count.saturating_sub(1) * table.stride;
                if args.len() == 2 {
                    if imm > last_off {
                        diags.push(Diagnostic::new(
                            "W-BINDLESS-001",
                            Severity::Warning,
                            offset,
                            format!(
                                "{what}: descriptor {} is outside the {}-entry table",
                                imm / table.stride,
                                table.count
                            ),
                        ));
                    }
                    continue;
                }
                // Dynamic soffset: guard so that soffset + imm stays inside the table.
                let soff = args[2];
                if let Some(c) = const_u32(f, soff) {
                    if c.saturating_add(imm) > last_off {
                        diags.push(Diagnostic::new(
                            "W-BINDLESS-001",
                            Severity::Warning,
                            offset,
                            format!(
                                "{what}: constant offset 0x{:x} is outside the table",
                                c.saturating_add(imm)
                            ),
                        ));
                    }
                    continue;
                }
                let Some(max_soff) = last_off.checked_sub(imm) else {
                    diags.push(Diagnostic::new(
                        "W-BINDLESS-001",
                        Severity::Warning,
                        offset,
                        format!("{what}: immediate offset 0x{imm:x} is already outside the table"),
                    ));
                    continue;
                };
                let null_soff = (table.count * table.stride).saturating_sub(imm);
                if let Some(g) = guard(f, inst, soff, max_soff, null_soff, layout.policy) {
                    f.insts[inst].args[2] = g;
                    diags.push(Diagnostic::new(
                        "I-BINDLESS-GUARD",
                        Severity::Info,
                        offset,
                        format!("{what}: dynamic soffset bounded to [0, 0x{max_soff:x}]"),
                    ));
                }
            }
            _ => {}
        }
    }
    diags
}

fn handle_site(
    f: &mut Function,
    inst: InstId,
    offset: Option<u32>,
    layout: &BindingLayout,
    diags: &mut Vec<Diagnostic>,
) {
    let index = f.insts[inst].args[0];
    let (count, what) = match f.insts[inst].op {
        Opcode::CreateHandle { class, range, .. } => {
            let r = layout
                .ranges
                .iter()
                .find(|r| r.class == class && r.range == range);
            if r.is_none() {
                diags.push(Diagnostic::new(
                    "W-BINDLESS-001",
                    Severity::Warning,
                    offset,
                    format!("{class:?} range {range} is not declared in the binding layout"),
                ));
                return;
            }
            (r.and_then(|r| r.count), format!("{class:?} range {range}"))
        }
        Opcode::CreateHandleFromHeap { sampler, .. } => (
            if sampler {
                layout.sampler_heap
            } else {
                layout.resource_heap
            },
            if sampler {
                "sampler heap".to_owned()
            } else {
                "resource heap".to_owned()
            },
        ),
        _ => return,
    };

    // Per-lane index without the non-uniform qualifier.
    let divergent = f.values[index].uniformity > Uniformity::Uniform;
    let marked = match &mut f.insts[inst].op {
        Opcode::CreateHandle { non_uniform, .. }
        | Opcode::CreateHandleFromHeap { non_uniform, .. } => {
            let was = *non_uniform;
            *non_uniform |= divergent;
            was
        }
        _ => true,
    };
    if divergent && !marked {
        diags.push(Diagnostic::new(
            "W-BINDLESS-002",
            Severity::Warning,
            offset,
            format!("{what}: per-lane descriptor index without NonUniformResourceIndex; marked non-uniform"),
        ));
    }

    match (const_u32(f, index), count) {
        (Some(c), Some(n)) if c >= n => {
            diags.push(Diagnostic::new(
                "W-BINDLESS-001",
                Severity::Warning,
                offset,
                format!("{what}: constant index {c} is outside [0, {n})"),
            ));
        }
        (Some(_), _) => {}
        (None, None) => {
            diags.push(Diagnostic::new(
                "W-BINDLESS-001",
                Severity::Warning,
                offset,
                format!("{what}: dynamic index into an unbounded range cannot be validated"),
            ));
        }
        (None, Some(n)) => {
            if n == 0 {
                diags.push(Diagnostic::new(
                    "W-BINDLESS-001",
                    Severity::Warning,
                    offset,
                    format!("{what}: range is empty"),
                ));
                return;
            }
            if let Some(g) = guard(f, inst, index, n - 1, n, layout.policy) {
                f.insts[inst].args[0] = g;
                diags.push(Diagnostic::new(
                    "I-BINDLESS-GUARD",
                    Severity::Info,
                    offset,
                    format!("{what}: dynamic index bounded to [0, {n})"),
                ));
            }
        }
    }
}
