// SPDX-License-Identifier: GPL-3.0-or-later
//! CFG normalisation for structured emission (SPIR-V `OpSelectionMerge` / `OpLoopMerge`).
//!
//! SPIR-V requires that a block is the merge or continue target of at most one
//! construct, that a loop has a single continue construct, and that a header
//! carries exactly one merge instruction. This pass rewrites a reducible CFG
//! into that shape without changing semantics, by inserting forwarding blocks
//! whose parameters mirror the target's:
//!
//! 1. **single latch** — several back edges to one header are funnelled
//!    through a new latch block;
//! 2. **header split** — a loop header whose conditional branch stays inside
//!    the loop (it would need both `OpLoopMerge` and `OpSelectionMerge`)
//!    forwards to a new block that carries the branch;
//! 3. **unique merges** — when several constructs reconverge at one block,
//!    the inner selection gets its own forwarding merge block.
// SPEC: SPIRV-1.6, §2.11 "Structured Control Flow" (unverified section no.).

use std::collections::BTreeSet;

use crate::arena::EntityId;
use crate::function::{BlockId, Function, ValueId};
use crate::inst::{BlockCall, Terminator};
use crate::structure::{self, Structure};

/// Work budget: rewrites per function.
const MAX_REWRITES: usize = 4096;

/// A CFG this pass cannot structure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructurizeError(pub String);

impl core::fmt::Display for StructurizeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cannot structure control flow: {}", self.0)
    }
}

impl std::error::Error for StructurizeError {}

/// New block whose parameters mirror `target`'s and which forwards them to it.
fn forwarder(f: &mut Function, target: BlockId) -> BlockId {
    let n = f.add_block();
    let tys: Vec<_> = f.blocks[target]
        .params
        .iter()
        .map(|p| (f.values[*p].ty, f.values[*p].uniformity))
        .collect();
    let args: Vec<ValueId> = tys
        .into_iter()
        .map(|(t, u)| f.add_block_param(n, t, u))
        .collect();
    f.set_terminator(
        n,
        Terminator::Br(BlockCall {
            block: target,
            args,
        }),
    );
    n
}

/// Redirects every edge `from → old` (for `from` in `sources`) to `new`, keeping the arguments.
fn redirect(f: &mut Function, sources: &BTreeSet<BlockId>, old: BlockId, new: BlockId) -> usize {
    let mut n = 0;
    for &b in sources {
        if let Some(t) = f.blocks[b].terminator.as_mut() {
            for slot in 0..2 {
                if let Some(d) = t.dest_mut(slot) {
                    if d.block == old {
                        d.block = new;
                        n += 1;
                    }
                }
            }
        }
    }
    n
}

fn unify_latches(f: &mut Function, s: &Structure) -> bool {
    for l in &s.loops {
        if l.latches.len() > 1 {
            let latch = forwarder(f, l.header);
            let sources: BTreeSet<BlockId> = l.latches.iter().copied().collect();
            redirect(f, &sources, l.header, latch);
            return true;
        }
    }
    false
}

fn split_headers(f: &mut Function, s: &Structure) -> bool {
    for l in &s.loops {
        let Some(Terminator::BrIf {
            then_dest,
            else_dest,
            ..
        }) = &f.blocks[l.header].terminator
        else {
            continue;
        };
        let inside = |b: BlockId| l.body.binary_search(&b).is_ok() && b != l.header;
        if inside(then_dest.block) && inside(else_dest.block) {
            let n = f.add_block();
            let t = f.blocks[l.header].terminator.take();
            f.blocks[n].terminator = t;
            f.set_terminator(l.header, Terminator::Br(BlockCall::new(n)));
            return true;
        }
    }
    false
}

fn unique_merges(f: &mut Function, s: &Structure) -> bool {
    // Blocks already claimed by a loop (merge or continue target).
    let mut claimed: BTreeSet<BlockId> = BTreeSet::new();
    for l in &s.loops {
        if let Some(m) = l.merge {
            claimed.insert(m);
        }
        claimed.extend(l.latches.iter().copied());
        claimed.insert(l.header);
    }
    // Innermost selections first (largest RPO index of the header).
    let mut sels: Vec<_> = s
        .selections
        .iter()
        .filter(|x| !s.unstructured.contains(&x.header))
        .collect();
    sels.sort_by_key(|x| core::cmp::Reverse(s.dom.rpo_index(x.header.index()).unwrap_or(0)));
    for (i, sel) in sels.iter().enumerate() {
        let Some(m) = sel.merge else { continue };
        let shared_with_selection = sels.iter().skip(i + 1).any(|o| o.merge == Some(m));
        if shared_with_selection || claimed.contains(&m) {
            let n = forwarder(f, m);
            let mut sources: BTreeSet<BlockId> = sel.body.iter().copied().collect();
            sources.insert(sel.header);
            redirect(f, &sources, m, n);
            return true;
        }
    }
    false
}

/// Normalises `f` for structured emission.
///
/// # Errors
/// Fails on irreducible control flow, loops with several exit targets, or when the work budget is exhausted.
pub fn prepare(f: &mut Function) -> Result<(), StructurizeError> {
    for _ in 0..MAX_REWRITES {
        let s = structure::analyze(f);
        if s.irreducible {
            return Err(StructurizeError("irreducible control flow".into()));
        }
        if unify_latches(f, &s) || split_headers(f, &s) || unique_merges(f, &s) {
            continue;
        }
        if let Some(l) = s
            .loops
            .iter()
            .find(|l| l.merge.is_none() && !l.exits.is_empty())
        {
            return Err(StructurizeError(format!(
                "loop at {} exits to several blocks",
                l.header
            )));
        }
        if let Some(h) = s.unstructured.first() {
            return Err(StructurizeError(format!(
                "selection at {h} does not dominate its merge block"
            )));
        }
        return Ok(());
    }
    Err(StructurizeError("rewrite budget exhausted".into()))
}
