// SPDX-License-Identifier: GPL-3.0-or-later
//! DerivFix — divergent-derivative repair (`ARCHITECTURE.md` §5.1).
//!
//! Implicit screen-space derivatives (`ddx`/`ddy`, implicit-LOD sampling) are
//! only defined when every lane of the 2×2 quad executes them. Alpha-tested
//! foliage typically samples inside a per-pixel branch or after a `discard`;
//! on desktop drivers the LOD then becomes garbage and the texture flickers.
//!
//! For each such operation the pass
//! 1. finds the nearest dominating block in quad-uniform control flow (and,
//!    within it, a position before any `discard` that precedes the use);
//! 2. rematerialises the coordinate computation there when its inputs are
//!    available (pure operations only, bounded depth);
//! 3. computes fine derivatives at that point, and rewrites the use into
//!    explicit-gradient form (`sample.grad`, `sample.cmp_grad`; bias becomes
//!    a `2^bias` gradient scale) or forwards the hoisted derivative.
//!
//! The rewrite never changes results where the original was well-defined:
//! the coordinates are recomputed by identical pure operations, and in
//! quad-uniform flow nothing is rewritten.
// SPEC: VK-1.3, §"Derivative Operations" and §"Texel Filtering" — implicit derivatives require quad-uniform control flow (unverified section no.).

use std::collections::BTreeMap;

use crate::arena::EntityId;
use crate::diag::{Diagnostic, Severity};
use crate::dom::DomTree;
use crate::function::{BlockId, Function, InstId, ValueDef, ValueId};
use crate::inst::{FloatFlags, Opcode, SampleKind};
use crate::types::Type;
use crate::{structure, uniformity};

const MAX_REMAT_DEPTH: usize = 16;

fn locate(f: &Function, inst: InstId) -> Option<(BlockId, usize)> {
    f.blocks
        .iter()
        .find_map(|(b, d)| d.insts.iter().position(|&i| i == inst).map(|p| (b, p)))
}

fn first_discard(f: &Function, b: BlockId, before: usize) -> Option<usize> {
    f.blocks[b]
        .insts
        .iter()
        .take(before)
        .position(|&i| f.insts[i].op == Opcode::Discard)
}

/// Pure operations that may be duplicated at the hoist point.
fn rematerializable(op: &Opcode) -> bool {
    !op.has_side_effects()
        && !op.uses_implicit_derivatives()
        && !matches!(
            op,
            Opcode::Machine(_)
                | Opcode::Sample { .. }
                | Opcode::BufferLoad { .. }
                | Opcode::Ballot
                | Opcode::LaneBit
                | Opcode::LaneMerge
                | Opcode::ReadLane
                | Opcode::ReadFirstLane
                | Opcode::WriteLane
                | Opcode::MbcntLo
                | Opcode::MbcntHi
                | Opcode::WaveSwizzle { .. }
                | Opcode::WavePermlane16
                | Opcode::WaveReduce(_)
                | Opcode::SgInvocationId
                | Opcode::SgBallot
                | Opcode::SgShuffle
                | Opcode::SgReduce(_)
        )
}

struct Hoister<'a> {
    dom: &'a DomTree,
    cache: BTreeMap<ValueId, ValueId>,
}

impl Hoister<'_> {
    fn available(&self, f: &Function, v: ValueId, at: BlockId, pos: usize) -> bool {
        match f.values[v].def {
            ValueDef::Param(_) => true,
            ValueDef::BlockParam(b, _) => self.dom.dominates(b.index(), at.index()),
            ValueDef::Result(i, _) => match locate(f, i) {
                Some((b, p)) if b == at => p < pos,
                Some((b, _)) => self.dom.dominates(b.index(), at.index()),
                None => false,
            },
        }
    }

    /// Returns a value equal to `v` that is available at `(at, *pos)`, cloning pure definitions as needed.
    fn materialize(
        &mut self,
        f: &mut Function,
        v: ValueId,
        at: BlockId,
        pos: &mut usize,
        depth: usize,
    ) -> Option<ValueId> {
        if self.available(f, v, at, *pos) {
            return Some(v);
        }
        if let Some(&c) = self.cache.get(&v) {
            return Some(c);
        }
        if depth > MAX_REMAT_DEPTH {
            return None;
        }
        let ValueDef::Result(inst, k) = f.values[v].def else {
            return None;
        };
        let data = f.insts[inst].clone();
        if !rematerializable(&data.op) {
            return None;
        }
        let mut args = Vec::with_capacity(data.args.len());
        for a in &data.args {
            args.push(self.materialize(f, *a, at, pos, depth + 1)?);
        }
        let tys: Vec<Type> = data.results.iter().map(|r| f.values[*r].ty).collect();
        let clone = f.create_inst(data.op.clone(), args, &tys, data.flags, data.origin.clone());
        f.insert_inst(at, *pos, clone);
        *pos += 1;
        for (old, new) in data.results.iter().zip(f.insts[clone].results.clone()) {
            f.values[new].uniformity = f.values[*old].uniformity;
            self.cache.insert(*old, new);
        }
        self.cache
            .get(&v)
            .copied()
            .or_else(|| f.insts[clone].results.get(k as usize).copied())
    }
}

fn emit_at(
    f: &mut Function,
    b: BlockId,
    pos: &mut usize,
    op: Opcode,
    args: Vec<ValueId>,
    ty: Type,
) -> ValueId {
    let i = f.create_inst(op, args, &[ty], FloatFlags::NONE, None);
    f.insert_inst(b, *pos, i);
    *pos += 1;
    f.insts[i].results[0]
}

/// Runs DerivFix on `f`. Returns one diagnostic per repaired or unrepairable site.
pub fn fix_divergent_derivatives(f: &mut Function) -> Vec<Diagnostic> {
    let s = structure::analyze(f);
    uniformity::analyze(f, &s);
    let divergent = uniformity::divergent_blocks(f, &s, true);
    let dom = s.dom.clone();

    // Candidates, in program order.
    let mut candidates = Vec::new();
    for (b, data) in f.blocks.iter() {
        for (pos, &i) in data.insts.iter().enumerate() {
            if !f.insts[i].op.uses_implicit_derivatives() {
                continue;
            }
            let after_discard = first_discard(f, b, pos).is_some()
                || dominating_chain(&dom, b)
                    .iter()
                    .skip(1)
                    .any(|&d| first_discard(f, d, usize::MAX).is_some());
            if divergent[b.index()] || after_discard {
                candidates.push(i);
            }
        }
    }

    let mut diags = Vec::new();
    let mut hoister = Hoister {
        dom: &dom,
        cache: BTreeMap::new(),
    };
    for inst in candidates {
        let Some((use_block, use_pos)) = locate(f, inst) else {
            continue;
        };
        let offset = f.insts[inst].origin.as_ref().map(|o| o.offset);
        let what = f.insts[inst].op.name().into_owned();

        // 1. Hoist point: nearest quad-uniform dominator, then before the earliest discard on the dominator chain.
        let mut p = use_block;
        while divergent[p.index()] {
            match dom.idom(p.index()) {
                Some(up) => p = BlockId::from_index(up),
                None => break,
            }
        }
        let limit_in = |blk: BlockId| {
            if blk == use_block {
                use_pos
            } else {
                usize::MAX
            }
        };
        let chain = dominating_chain(&dom, p);
        let (hoist_block, mut pos) = chain
            .iter()
            .rev()
            .find_map(|&blk| first_discard(f, blk, limit_in(blk)).map(|d| (blk, d)))
            .unwrap_or_else(|| {
                (
                    p,
                    if p == use_block {
                        use_pos
                    } else {
                        f.blocks[p].insts.len()
                    },
                )
            });
        if divergent[hoist_block.index()] {
            diags.push(Diagnostic::new(
                "W-DERIV-001",
                Severity::Warning,
                offset,
                format!("{what}: no quad-uniform dominator; left unchanged"),
            ));
            continue;
        }

        // 2. Coordinates available at the hoist point.
        let (coords, dims, kind) = match f.insts[inst].op {
            Opcode::Sample { kind, dims } => (
                f.insts[inst].args[2..2 + usize::from(dims)].to_vec(),
                dims,
                Some(kind),
            ),
            _ => (vec![f.insts[inst].args[0]], 1, None),
        };
        let mut hoisted = Vec::new();
        for &c in &coords {
            match hoister.materialize(f, c, hoist_block, &mut pos, 0) {
                Some(v) => hoisted.push(v),
                None => break,
            }
        }
        if hoisted.len() != coords.len() {
            diags.push(Diagnostic::new(
                "W-DERIV-002",
                Severity::Warning,
                offset,
                format!("{what}: coordinates depend on values computed only in divergent control flow; left unchanged"),
            ));
            continue;
        }

        // 3. Derivatives in quad-uniform flow, then rewrite the use.
        match kind {
            None => {
                let op = f.insts[inst].op.clone();
                let d = emit_at(f, hoist_block, &mut pos, op, vec![hoisted[0]], Type::F32);
                let r = f.insts[inst].results[0];
                f.replace_all_uses(r, d);
                f.blocks[use_block].insts.retain(|&i| i != inst);
            }
            Some(kind) => {
                let mut ddx = Vec::new();
                let mut ddy = Vec::new();
                for &h in &hoisted {
                    ddx.push(emit_at(
                        f,
                        hoist_block,
                        &mut pos,
                        Opcode::DdxFine,
                        vec![h],
                        Type::F32,
                    ));
                    ddy.push(emit_at(
                        f,
                        hoist_block,
                        &mut pos,
                        Opcode::DdyFine,
                        vec![h],
                        Type::F32,
                    ));
                }
                let Some((use_block, mut use_pos)) = locate(f, inst) else {
                    continue;
                };
                let args = f.insts[inst].args.clone();
                let base = &args[..2 + usize::from(dims)];
                let (new_kind, extra) = match kind {
                    SampleKind::Bias => {
                        // LOD = log2(|grad|) + bias  ⇔  grad · 2^bias.
                        let bias = args[2 + usize::from(dims)];
                        let scale = emit_at(
                            f,
                            use_block,
                            &mut use_pos,
                            Opcode::FExp2,
                            vec![bias],
                            Type::F32,
                        );
                        for g in ddx.iter_mut().chain(ddy.iter_mut()) {
                            *g = emit_at(
                                f,
                                use_block,
                                &mut use_pos,
                                Opcode::FMul,
                                vec![*g, scale],
                                Type::F32,
                            );
                        }
                        (SampleKind::Grad, Vec::new())
                    }
                    SampleKind::Cmp => (SampleKind::CmpGrad, vec![args[2 + usize::from(dims)]]),
                    _ => (SampleKind::Grad, Vec::new()),
                };
                let mut new_args = base.to_vec();
                new_args.extend(extra);
                new_args.extend(ddx);
                new_args.extend(ddy);
                f.insts[inst].op = Opcode::Sample {
                    kind: new_kind,
                    dims,
                };
                f.insts[inst].args = new_args;
            }
        }
        diags.push(Diagnostic::new(
            "I-DERIV-FIXED",
            Severity::Info,
            offset,
            format!("{what} in {use_block}: derivatives hoisted to {hoist_block} (quad-uniform control flow)"),
        ));
    }
    diags
}

/// `b` and its dominators, innermost first.
fn dominating_chain(dom: &DomTree, b: BlockId) -> Vec<BlockId> {
    let mut out = vec![b];
    let mut x = b.index();
    while let Some(p) = dom.idom(x) {
        out.push(BlockId::from_index(p));
        x = p;
    }
    out
}
