// SPDX-License-Identifier: GPL-3.0-or-later
//! VGPR/SGPR register-pressure analysis and latency-aware instruction scheduling.
//!
//! # Register model
//!
//! Values are assigned to a register file by uniformity (`ARCHITECTURE.md`
//! §4.5): per-lane values live in VGPRs, wave-uniform values in SGPRs. Sizes
//! are in 32-bit registers; a per-lane `b1` is a wave-wide lane mask (one or
//! two SGPRs), a resource handle is a descriptor (8 SGPRs for image views and
//! heap resources, 4 for samplers and buffers). Constants are immediates and
//! occupy nothing.
//!
//! # Analysis
//!
//! Classic backward liveness over blocks (block parameters are defined at
//! block entry, branch arguments are uses of the predecessor). Pressure at an
//! instruction is the size of `live-after ∪ results`.
//!
//! # Scheduling
//!
//! Per block, a top-down list scheduler over the dependence DAG (data edges;
//! side-effecting operations stay ordered and act as barriers for memory and
//! derivative operations). While the running VGPR pressure is within the
//! budget it issues the node with the longest latency-weighted path first —
//! which issues texture/buffer loads as early as possible so their latency is
//! hidden. When issuing would exceed the budget it picks the node that frees
//! the most registers, so occupancy does not drop. Semantics are unchanged:
//! the result is a topological order of the same DAG.
// SPEC: RDNA2-ISA, §"Wave Occupancy" / VGPR allocation granularity (unverified section no.; model figures are illustrative).

use std::collections::{BTreeMap, BTreeSet};

use prism_ir::{
    structure, uniformity, verify, BlockId, EntityId, Function, Opcode, ResourceClass, ScalarType,
    Type, Uniformity, ValueDef, ValueId,
};

/// Register-file and occupancy model of a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OccupancyModel {
    /// VGPRs per SIMD available to resident waves.
    pub vgprs_per_simd: u32,
    /// VGPR allocation granule per wave.
    pub vgpr_granule: u32,
    /// Maximum VGPRs one wave may allocate.
    pub max_vgprs_per_wave: u32,
    /// Hardware wave slots per SIMD.
    pub max_waves_per_simd: u32,
    /// Addressable SGPRs per wave.
    pub sgprs_per_wave: u32,
}

impl OccupancyModel {
    /// Illustrative RDNA 2 Wave32 figures (to be confirmed against the ISA guide).
    pub const RDNA2_WAVE32: Self = Self {
        vgprs_per_simd: 1024,
        vgpr_granule: 8,
        max_vgprs_per_wave: 256,
        max_waves_per_simd: 16,
        sgprs_per_wave: 106,
    };

    /// Resident waves per SIMD for a wave using `vgprs` VGPRs.
    #[must_use]
    pub fn waves(&self, vgprs: u32) -> u32 {
        if vgprs > self.max_vgprs_per_wave {
            return 0;
        }
        let alloc = vgprs.max(1).div_ceil(self.vgpr_granule) * self.vgpr_granule;
        (self.vgprs_per_simd / alloc).min(self.max_waves_per_simd)
    }

    /// Largest VGPR count that still allows `waves` resident waves.
    #[must_use]
    pub fn vgprs_for_waves(&self, waves: u32) -> u32 {
        let per = self.vgprs_per_simd / waves.max(1);
        (per / self.vgpr_granule * self.vgpr_granule).min(self.max_vgprs_per_wave)
    }
}

/// Register file of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegClass {
    /// Per-lane.
    Vgpr,
    /// Wave-uniform.
    Sgpr,
    /// Immediate (no register).
    None,
}

/// Pressure of one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockPressure {
    /// Block.
    pub block: BlockId,
    /// Peak live VGPRs inside the block.
    pub vgprs: u32,
    /// Peak live SGPRs inside the block.
    pub sgprs: u32,
}

/// Register-pressure report of a function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PressureReport {
    /// Peak live VGPRs.
    pub peak_vgprs: u32,
    /// Peak live SGPRs.
    pub peak_sgprs: u32,
    /// Block and instruction index of the VGPR peak (`index == insts.len()` means the terminator).
    pub peak_at: (BlockId, usize),
    /// Per-block peaks in block order.
    pub per_block: Vec<BlockPressure>,
    /// Resident waves per SIMD at the VGPR peak.
    pub waves_per_simd: u32,
}

struct Classes {
    class: Vec<RegClass>,
    size: Vec<u32>,
}

fn classify(f: &Function) -> Classes {
    let mut g = f.clone();
    let s = structure::analyze(&g);
    uniformity::analyze(&mut g, &s);
    let words = u32::try_from(f.wave.mask_words()).unwrap_or(1);
    let mut class = Vec::with_capacity(g.values.len());
    let mut size = Vec::with_capacity(g.values.len());
    for (_, d) in g.values.iter() {
        let constant = matches!(d.def, ValueDef::Result(i, _) if matches!(g.insts[i].op, Opcode::Const(_) | Opcode::Undef));
        let per_lane = d.uniformity > Uniformity::Uniform;
        let (c, n) = if constant {
            (RegClass::None, 0)
        } else {
            match d.ty {
                Type::Handle => {
                    let n = match d.def {
                        ValueDef::Result(i, _) => match g.insts[i].op {
                            Opcode::CreateHandle {
                                class: ResourceClass::Srv,
                                ..
                            }
                            | Opcode::CreateHandleFromHeap { sampler: false, .. } => 8,
                            _ => 4,
                        },
                        _ => 8,
                    };
                    (RegClass::Sgpr, n)
                }
                Type::Scalar(ScalarType::Bool) if per_lane => (RegClass::Sgpr, words),
                t => (
                    if per_lane {
                        RegClass::Vgpr
                    } else {
                        RegClass::Sgpr
                    },
                    t.bits().div_ceil(32).max(1),
                ),
            }
        };
        class.push(c);
        size.push(n);
    }
    Classes { class, size }
}

fn uses_of_terminator(f: &Function, b: BlockId) -> Vec<ValueId> {
    f.blocks[b]
        .terminator
        .as_ref()
        .map(prism_ir::Terminator::uses)
        .unwrap_or_default()
}

/// Live-out sets of every block.
fn liveness(f: &Function) -> Vec<BTreeSet<ValueId>> {
    let n = f.blocks.len();
    let mut live_in: Vec<BTreeSet<ValueId>> = vec![BTreeSet::new(); n];
    let mut live_out: Vec<BTreeSet<ValueId>> = vec![BTreeSet::new(); n];
    let order: Vec<BlockId> = f.blocks.keys().collect();
    let mut changed = true;
    let mut rounds = 0;
    while changed && rounds < 4 * n + 8 {
        changed = false;
        rounds += 1;
        for &b in order.iter().rev() {
            let mut out = BTreeSet::new();
            for s in f.successors(b) {
                out.extend(live_in[s.index()].iter().copied());
            }
            let mut live = out.clone();
            live.extend(uses_of_terminator(f, b));
            for &i in f.blocks[b].insts.iter().rev() {
                for r in &f.insts[i].results {
                    live.remove(r);
                }
                live.extend(f.insts[i].args.iter().copied());
            }
            for p in &f.blocks[b].params {
                live.remove(p);
            }
            if live != live_in[b.index()] || out != live_out[b.index()] {
                live_in[b.index()] = live;
                live_out[b.index()] = out;
                changed = true;
            }
        }
    }
    live_out
}

fn weigh(c: &Classes, set: &BTreeSet<ValueId>) -> (u32, u32) {
    set.iter()
        .fold((0, 0), |(v, s), x| match c.class[x.index()] {
            RegClass::Vgpr => (v + c.size[x.index()], s),
            RegClass::Sgpr => (v, s + c.size[x.index()]),
            RegClass::None => (v, s),
        })
}

/// Analyses the register pressure of `f`.
#[must_use]
pub fn analyze_pressure(f: &Function, model: &OccupancyModel) -> PressureReport {
    let c = classify(f);
    let live_out = liveness(f);
    // Results nobody reads (e.g. unused sample channels) are masked off by the backend and occupy nothing.
    let mut used: BTreeSet<ValueId> = BTreeSet::new();
    for (b, data) in f.blocks.iter() {
        for &i in &data.insts {
            used.extend(f.insts[i].args.iter().copied());
        }
        used.extend(uses_of_terminator(f, b));
    }
    let mut report = PressureReport {
        peak_vgprs: 0,
        peak_sgprs: 0,
        peak_at: (f.entry, 0),
        per_block: Vec::new(),
        waves_per_simd: 0,
    };
    for (b, data) in f.blocks.iter() {
        let mut live = live_out[b.index()].clone();
        live.extend(uses_of_terminator(f, b));
        let (mut bv, mut bs) = weigh(&c, &live);
        let mut at = data.insts.len();
        for (k, &i) in data.insts.iter().enumerate().rev() {
            let mut across = live.clone();
            across.extend(
                f.insts[i]
                    .results
                    .iter()
                    .copied()
                    .filter(|r| used.contains(r)),
            );
            let (v, s) = weigh(&c, &across);
            if v > bv {
                at = k;
            }
            bv = bv.max(v);
            bs = bs.max(s);
            for r in &f.insts[i].results {
                live.remove(r);
            }
            live.extend(f.insts[i].args.iter().copied());
        }
        live.extend(data.params.iter().copied());
        let (v, s) = weigh(&c, &live);
        bv = bv.max(v);
        bs = bs.max(s);
        if bv > report.peak_vgprs {
            report.peak_vgprs = bv;
            report.peak_at = (b, at);
        }
        report.peak_sgprs = report.peak_sgprs.max(bs);
        report.per_block.push(BlockPressure {
            block: b,
            vgprs: bv,
            sgprs: bs,
        });
    }
    report.waves_per_simd = model.waves(report.peak_vgprs);
    report
}

/// Scheduler options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduleOptions {
    /// Live-VGPR budget the scheduler tries not to exceed.
    pub vgpr_budget: u32,
}

/// What the scheduler did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleReport {
    /// Pressure before scheduling.
    pub before: PressureReport,
    /// Pressure after scheduling.
    pub after: PressureReport,
    /// Instructions whose position changed.
    pub moved: usize,
    /// Long-latency loads issued earlier than in the original order.
    pub hoisted_loads: usize,
}

/// Latency estimate in cycles (relative weights, not measurements).
#[must_use]
pub fn latency(op: &Opcode) -> u32 {
    match op {
        Opcode::Sample { .. } => 300,
        Opcode::BufferLoad { .. } => 200,
        Opcode::ScalarLoad { .. } | Opcode::CBufferLoad { .. } => 50,
        Opcode::Machine(_) => 100,
        Opcode::FRcp
        | Opcode::FRsq
        | Opcode::FSqrt
        | Opcode::FExp2
        | Opcode::FLog2
        | Opcode::FSin
        | Opcode::FCos
        | Opcode::FDiv => 16,
        Opcode::SgShuffle
        | Opcode::SgReduce(_)
        | Opcode::SgBallot
        | Opcode::ReadLane
        | Opcode::ReadFirstLane => 12,
        _ => 4,
    }
}

fn is_long_latency(op: &Opcode) -> bool {
    matches!(
        op,
        Opcode::Sample { .. }
            | Opcode::BufferLoad { .. }
            | Opcode::ScalarLoad { .. }
            | Opcode::CBufferLoad { .. }
    )
}

/// Must keep its position relative to side effects (memory reads and quad-dependent operations).
fn ordered_with_effects(op: &Opcode) -> bool {
    is_long_latency(op)
        || op.uses_implicit_derivatives()
        || matches!(op, Opcode::DdxFine | Opcode::DdyFine)
}

#[allow(clippy::too_many_lines)] // DAG construction and the list scheduler for one block
fn schedule_block(
    f: &mut Function,
    b: BlockId,
    c: &Classes,
    live_out: &BTreeSet<ValueId>,
    budget: u32,
) -> (usize, usize) {
    let insts = f.blocks[b].insts.clone();
    let n = insts.len();
    if n < 2 {
        return (0, 0);
    }
    let def_pos: BTreeMap<ValueId, usize> = insts
        .iter()
        .enumerate()
        .flat_map(|(k, i)| f.insts[*i].results.iter().map(move |r| (*r, k)))
        .collect();
    let mut preds: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut last_effect: Option<usize> = None;
    let mut since_effect: Vec<usize> = Vec::new();
    for (k, &i) in insts.iter().enumerate() {
        for a in &f.insts[i].args {
            if let Some(&d) = def_pos.get(a) {
                preds[k].insert(d);
            }
        }
        let op = &f.insts[i].op;
        if op.has_side_effects() {
            if let Some(e) = last_effect {
                preds[k].insert(e);
            }
            preds[k].extend(since_effect.drain(..));
            last_effect = Some(k);
        } else if ordered_with_effects(op) {
            if let Some(e) = last_effect {
                preds[k].insert(e);
            }
            since_effect.push(k);
        }
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, p) in preds.iter().enumerate() {
        for &q in p {
            succs[q].push(k);
        }
    }
    // Longest latency-weighted path to the end of the block.
    let mut height = vec![0u32; n];
    for k in (0..n).rev() {
        let own = latency(&f.insts[insts[k]].op);
        height[k] = own + succs[k].iter().map(|&s| height[s]).max().unwrap_or(0);
    }
    // Remaining in-block uses of each value (values used by the terminator or live-out never die here).
    let mut term_uses: BTreeSet<ValueId> = uses_of_terminator(f, b).into_iter().collect();
    term_uses.extend(live_out.iter().copied());
    let mut remaining: BTreeMap<ValueId, usize> = BTreeMap::new();
    for &i in &insts {
        for a in &f.insts[i].args {
            *remaining.entry(*a).or_default() += 1;
        }
    }
    let vsize = |v: &ValueId| {
        if c.class[v.index()] == RegClass::Vgpr {
            c.size[v.index()]
        } else {
            0
        }
    };
    // Values live at block entry (defined elsewhere) count from the start.
    let mut live: BTreeSet<ValueId> = BTreeSet::new();
    for &v in remaining.keys() {
        if !def_pos.contains_key(&v) {
            live.insert(v);
        }
    }
    live.extend(
        term_uses
            .iter()
            .copied()
            .filter(|v| !def_pos.contains_key(v)),
    );
    let mut pressure: u32 = live.iter().map(vsize).sum();

    let mut indeg: Vec<usize> = preds.iter().map(BTreeSet::len).collect();
    let mut ready: Vec<usize> = (0..n).filter(|&k| indeg[k] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while !ready.is_empty() {
        let delta = |k: usize, remaining: &BTreeMap<ValueId, usize>| -> i64 {
            let inst = &f.insts[insts[k]];
            let born: u32 = inst
                .results
                .iter()
                .filter(|r| remaining.get(r).copied().unwrap_or(0) > 0 || term_uses.contains(r))
                .map(vsize)
                .sum();
            let mut dying = BTreeSet::new();
            for a in &inst.args {
                let uses_here = inst.args.iter().filter(|x| *x == a).count();
                if remaining.get(a).copied().unwrap_or(0) == uses_here && !term_uses.contains(a) {
                    dying.insert(*a);
                }
            }
            let freed: u32 = dying.iter().map(vsize).sum();
            i64::from(born) - i64::from(freed)
        };
        let over = ready
            .iter()
            .all(|&k| i64::from(pressure) + delta(k, &remaining).max(0) > i64::from(budget));
        let pick = if over {
            *ready
                .iter()
                .min_by_key(|&&k| (delta(k, &remaining), core::cmp::Reverse(height[k]), k))
                .unwrap_or(&ready[0])
        } else {
            *ready
                .iter()
                .filter(|&&k| {
                    i64::from(pressure) + delta(k, &remaining).max(0) <= i64::from(budget)
                })
                .max_by_key(|&&k| (height[k], core::cmp::Reverse(k)))
                .unwrap_or(&ready[0])
        };
        let d = delta(pick, &remaining);
        pressure = u32::try_from((i64::from(pressure) + d).max(0)).unwrap_or(0);
        for a in &f.insts[insts[pick]].args {
            if let Some(r) = remaining.get_mut(a) {
                *r = r.saturating_sub(1);
            }
        }
        ready.retain(|&k| k != pick);
        order.push(pick);
        for &s in &succs[pick] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(s);
            }
        }
    }
    let moved = order
        .iter()
        .enumerate()
        .filter(|(new, old)| new != *old)
        .count();
    let hoisted = order
        .iter()
        .enumerate()
        .filter(|(new, old)| new < *old && is_long_latency(&f.insts[insts[**old]].op))
        .count();
    f.blocks[b].insts = order.into_iter().map(|k| insts[k]).collect();
    (moved, hoisted)
}

/// Reorders instructions inside each block (see the module documentation).
///
/// # Panics
/// Never on valid IR; the result is re-verified in debug builds.
pub fn schedule(
    f: &mut Function,
    opts: &ScheduleOptions,
    model: &OccupancyModel,
) -> ScheduleReport {
    let before = analyze_pressure(f, model);
    let c = classify(f);
    let live_out = liveness(f);
    let mut moved = 0;
    let mut hoisted = 0;
    for b in f.blocks.keys().collect::<Vec<_>>() {
        let (m, h) = schedule_block(f, b, &c, &live_out[b.index()], opts.vgpr_budget);
        moved += m;
        hoisted += h;
    }
    debug_assert!(verify(f).is_ok(), "scheduling produced invalid IR");
    let after = analyze_pressure(f, model);
    ScheduleReport {
        before,
        after,
        moved,
        hoisted_loads: hoisted,
    }
}
