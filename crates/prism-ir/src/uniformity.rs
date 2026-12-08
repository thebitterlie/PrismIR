// SPDX-License-Identifier: GPL-3.0-or-later
//! Uniformity analysis (`ARCHITECTURE.md` §4.5).
//!
//! Forward data-flow over the lattice `Constant ⊑ Uniform ⊑ QuadUniform ⊑
//! Divergent`, iterated to a fixed point. Control dependence is handled with
//! *sync dependence*: a value merged at the reconvergence point of a branch
//! is at least as divergent as the branch condition, and values leaving a
//! loop are at least as divergent as its exit conditions.

use crate::arena::EntityId;
use crate::function::{BlockId, Function, ValueDef};
use crate::inst::{Opcode, Terminator};
use crate::structure::Structure;
use crate::types::Uniformity;

/// Result uniformity of `op` given its operand uniformities.
fn rule(op: &Opcode, args: Uniformity, seed: Uniformity) -> Uniformity {
    match op {
        Opcode::Const(_) => Uniformity::Constant,
        Opcode::Undef
        | Opcode::Ballot
        | Opcode::ReadLane
        | Opcode::ReadFirstLane
        | Opcode::SgBallot
        | Opcode::SgReduce(_)
        | Opcode::WaveReduce(_)
        | Opcode::ScalarLoad { .. } => Uniformity::Uniform,
        Opcode::SgInvocationId | Opcode::WaveSwizzle { .. } | Opcode::WavePermlane16 => {
            Uniformity::Divergent
        }
        // A shuffle with a wave-uniform index is a broadcast.
        Opcode::SgShuffle => args,
        Opcode::LoadInput { .. }
        | Opcode::LaneBit
        | Opcode::LaneMerge
        | Opcode::MbcntLo
        | Opcode::MbcntHi
        | Opcode::WriteLane => Uniformity::Divergent,
        // The derivative of a wave-uniform value is uniform; otherwise coarse
        // derivatives are shared by the quad and fine ones are per pixel row.
        Opcode::DdxCoarse | Opcode::DdyCoarse => {
            if args <= Uniformity::Uniform {
                Uniformity::Uniform
            } else {
                Uniformity::QuadUniform
            }
        }
        Opcode::DdxFine | Opcode::DdyFine => {
            if args <= Uniformity::Uniform {
                Uniformity::Uniform
            } else {
                Uniformity::Divergent
            }
        }
        // Frontends know what opaque machine operations produce.
        Opcode::Machine(_) => seed,
        _ => args,
    }
}

/// Uniformity of a block's incoming control: the join of the conditions of
/// every divergent region this block reconverges from or exits.
fn sync_uniformity(f: &Function, s: &Structure, b: BlockId) -> Uniformity {
    let cond_u = |c| {
        f.values
            .get(c)
            .map_or(Uniformity::Divergent, |v| v.uniformity)
    };
    let mut u = Uniformity::Constant;
    for sel in &s.selections {
        if sel.merge == Some(b) {
            u = u.join(cond_u(sel.cond));
        }
    }
    for l in &s.loops {
        let exit_conds = l
            .exits
            .iter()
            .filter_map(|&(e, _)| match &f.blocks[e].terminator {
                Some(Terminator::BrIf { cond, .. }) => Some(cond_u(*cond)),
                _ => None,
            });
        let loop_u = exit_conds.fold(Uniformity::Constant, Uniformity::join);
        // Exit targets reconverge lanes that left in different iterations;
        // the header merges values from iterations with different active sets.
        if l.exits.iter().any(|&(_, t)| t == b) || l.header == b {
            u = u.join(loop_u);
        }
    }
    u
}

/// Recomputes the uniformity of every block parameter and instruction result.
///
/// Function parameters and opaque machine results keep their frontend seeds.
pub fn analyze(f: &mut Function, s: &Structure) {
    let order: Vec<BlockId> = s
        .dom
        .rpo()
        .iter()
        .map(|&i| BlockId::from_index(i))
        .collect();
    // Reset everything the analysis owns to the bottom of the lattice.
    let mut seeds = vec![Uniformity::Constant; f.values.len()];
    for (v, d) in f.values.iter() {
        seeds[v.index()] = d.uniformity;
    }
    let owned: Vec<_> = f
        .values
        .iter()
        .filter(|(_, d)| match d.def {
            ValueDef::Param(_) => false,
            ValueDef::BlockParam(..) => true,
            ValueDef::Result(i, _) => !matches!(f.insts[i].op, Opcode::Machine(_)),
        })
        .map(|(v, _)| v)
        .collect();
    for v in owned {
        f.values[v].uniformity = Uniformity::Constant;
    }

    let incoming = {
        let mut inc = vec![Vec::new(); f.blocks.len()];
        for (b, data) in f.blocks.iter() {
            if let Some(t) = &data.terminator {
                for (slot, d) in t.dests().into_iter().enumerate() {
                    inc[d.block.index()].push((b, slot));
                }
            }
        }
        inc
    };

    let limit = 4 * (f.values.len() + f.blocks.len()) + 16;
    for _ in 0..limit {
        let mut changed = false;
        for &b in &order {
            let sync = sync_uniformity(f, s, b);
            let params = f.blocks[b].params.clone();
            for (k, p) in params.into_iter().enumerate() {
                let mut u = sync;
                for &(pred, slot) in &incoming[b.index()] {
                    if let Some(arg) = f.blocks[pred]
                        .terminator
                        .as_ref()
                        .and_then(|t| t.dests().get(slot).and_then(|d| d.args.get(k).copied()))
                    {
                        u = u.join(f.values[arg].uniformity);
                    }
                }
                if u > f.values[p].uniformity {
                    f.values[p].uniformity = u;
                    changed = true;
                }
            }
            let insts = f.blocks[b].insts.clone();
            for i in insts {
                let args = f.insts[i].args.iter().fold(Uniformity::Constant, |acc, a| {
                    acc.join(f.values[*a].uniformity)
                });
                let results = f.insts[i].results.clone();
                for r in results {
                    let u = rule(&f.insts[i].op, args, seeds[r.index()]);
                    if u > f.values[r].uniformity {
                        f.values[r].uniformity = u;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return;
        }
    }
}

/// Blocks executed under divergent control flow.
///
/// With `quad == true` a branch is considered divergent only if lanes of the
/// same 2×2 quad may disagree (condition `Divergent`); this is the criterion
/// for well-defined derivatives. With `quad == false` any non-uniform branch
/// counts.
#[must_use]
pub fn divergent_blocks(f: &Function, s: &Structure, quad: bool) -> Vec<bool> {
    let limit = if quad {
        Uniformity::QuadUniform
    } else {
        Uniformity::Uniform
    };
    let cond_u = |c| {
        f.values
            .get(c)
            .map_or(Uniformity::Divergent, |v| v.uniformity)
    };
    let mut out = vec![false; f.blocks.len()];
    for sel in &s.selections {
        if cond_u(sel.cond) > limit {
            for b in &sel.body {
                out[b.index()] = true;
            }
        }
    }
    for l in &s.loops {
        let divergent_exit = l.exits.iter().any(|&(e, _)| match &f.blocks[e].terminator {
            Some(Terminator::BrIf { cond, .. }) => cond_u(*cond) > limit,
            _ => false,
        });
        if divergent_exit {
            for b in &l.body {
                out[b.index()] = true;
            }
        }
    }
    // Nested regions inherit divergence from any enclosing divergent region:
    // propagate down the dominator tree for blocks inside divergent bodies.
    let mut changed = true;
    while changed {
        changed = false;
        for sel in &s.selections {
            if out[sel.header.index()] {
                for b in &sel.body {
                    if !out[b.index()] {
                        out[b.index()] = true;
                        changed = true;
                    }
                }
            }
        }
    }
    out
}
