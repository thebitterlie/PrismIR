// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-up passes used by the frontends.
//!
//! Every pass preserves the invariants checked by [`crate::verify()`].

use std::collections::BTreeSet;

use crate::arena::EntityId;
use crate::function::{BlockId, Function, ValueDef, ValueId};
use crate::inst::Opcode;

/// Incoming edges of every block as `(predecessor, destination slot)`.
fn incoming_edges(f: &Function) -> Vec<Vec<(BlockId, usize)>> {
    let mut inc = vec![Vec::new(); f.blocks.len()];
    for (b, data) in f.blocks.iter() {
        if let Some(t) = &data.terminator {
            for (slot, d) in t.dests().into_iter().enumerate() {
                if let Some(list) = inc.get_mut(d.block.index()) {
                    list.push((b, slot));
                }
            }
        }
    }
    inc
}

/// Removes block parameters whose incoming arguments are all the same value
/// (ignoring the parameter itself), replacing uses with that value.
///
/// This is the block-parameter form of trivial-φ elimination (Braun et al.,
/// "Simple and Efficient Construction of Static Single Assignment Form", 2013).
/// Returns the number of parameters removed.
pub fn simplify_block_params(f: &mut Function) -> usize {
    let mut removed = 0;
    loop {
        let incoming = incoming_edges(f);
        let mut changed = false;
        let blocks: Vec<BlockId> = f.blocks.keys().collect();
        for b in blocks {
            if b == f.entry {
                continue;
            }
            let edges = &incoming[b.index()];
            if edges.is_empty() {
                continue;
            }
            let mut i = f.blocks[b].params.len();
            while i > 0 {
                i -= 1;
                let p = f.blocks[b].params[i];
                let mut same: Option<ValueId> = None;
                let mut trivial = true;
                for &(pred, slot) in edges {
                    let Some(arg) = f.blocks[pred]
                        .terminator
                        .as_ref()
                        .and_then(|t| t.dests().get(slot).and_then(|d| d.args.get(i).copied()))
                    else {
                        trivial = false;
                        break;
                    };
                    if arg == p {
                        continue;
                    }
                    match same {
                        None => same = Some(arg),
                        Some(s) if s == arg => {}
                        Some(_) => {
                            trivial = false;
                            break;
                        }
                    }
                }
                let (true, Some(x)) = (trivial, same) else {
                    continue;
                };
                f.replace_all_uses(p, x);
                f.blocks[b].params.remove(i);
                for &(pred, slot) in edges {
                    if let Some(d) = f.blocks[pred]
                        .terminator
                        .as_mut()
                        .and_then(|t| t.dest_mut(slot))
                    {
                        if i < d.args.len() {
                            d.args.remove(i);
                        }
                    }
                }
                let params = f.blocks[b].params.clone();
                for (j, q) in params.into_iter().enumerate().skip(i) {
                    f.values[q].def = ValueDef::BlockParam(b, u32::try_from(j).unwrap_or(u32::MAX));
                }
                removed += 1;
                changed = true;
            }
        }
        if !changed {
            return removed;
        }
    }
}

/// Replaces `lane_merge` instructions whose EXEC operands are exactly
/// `full_exec` with their `new` operand. Valid when lanes inactive under
/// `full_exec` can never be observed later (no whole-wave-mode code).
/// Returns the number of merges folded.
pub fn fold_full_exec_lane_merges(f: &mut Function, full_exec: &[ValueId]) -> usize {
    let w = f.wave.mask_words();
    if full_exec.len() != w {
        return 0;
    }
    let mut folds = Vec::new();
    for (_, i) in f.placed_insts() {
        let inst = &f.insts[i];
        if inst.op == Opcode::LaneMerge && inst.args.len() == w + 2 && inst.args[..w] == *full_exec
        {
            if let Some(&r) = inst.results.first() {
                folds.push((r, inst.args[w]));
            }
        }
    }
    for &(from, to) in &folds {
        f.replace_all_uses(from, to);
    }
    folds.len()
}

/// Removes placed instructions without side effects whose results are unused.
/// Returns the number of instructions removed.
pub fn dead_code_elimination(f: &mut Function) -> usize {
    let mut removed = 0;
    loop {
        let mut used: BTreeSet<ValueId> = BTreeSet::new();
        for (_, data) in f.blocks.iter() {
            for &i in &data.insts {
                used.extend(f.insts[i].args.iter().copied());
            }
            if let Some(t) = &data.terminator {
                used.extend(t.uses());
            }
        }
        let mut changed = false;
        let blocks: Vec<BlockId> = f.blocks.keys().collect();
        for b in blocks {
            let before = f.blocks[b].insts.len();
            let insts = core::mem::take(&mut f.blocks[b].insts);
            let kept: Vec<_> = insts
                .into_iter()
                .filter(|&i| {
                    let inst = &f.insts[i];
                    inst.op.has_side_effects() || inst.results.iter().any(|r| used.contains(r))
                })
                .collect();
            removed += before - kept.len();
            changed |= before != kept.len();
            f.blocks[b].insts = kept;
        }
        if !changed {
            return removed;
        }
    }
}
