// SPDX-License-Identifier: GPL-3.0-or-later
//! Structured control-flow region reconstruction (`ARCHITECTURE.md` §4.1).
//!
//! Recovers the selection (`if`/`else`) and loop regions of a function from
//! its CFG, in the form SPIR-V structured control flow needs:
//!
//! * a **selection** is a conditional branch that is not loop control; its
//!   merge block is the immediate post-dominator of the header;
//! * a **loop** is a natural loop (header dominating every latch); its merge
//!   is the single exit target when there is one.
//!
//! A selection whose header does not dominate its merge, a loop with several
//! exit targets, and irreducible cycles are reported as unstructured: the
//! backend must restructure them before emission.
// SPEC: SPIRV-1.6, §2.11 "Structured Control Flow" (unverified section no.).

use std::collections::BTreeSet;

use crate::arena::EntityId;
use crate::dom::DomTree;
use crate::function::{BlockId, Function, ValueId};
use crate::inst::Terminator;

/// An `if`/`else` region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    /// Block ending in the conditional branch.
    pub header: BlockId,
    /// Branch condition.
    pub cond: ValueId,
    /// Target when the condition is true.
    pub then_entry: BlockId,
    /// Target when the condition is false.
    pub else_entry: BlockId,
    /// Reconvergence block (`None` if both arms end the program).
    pub merge: Option<BlockId>,
    /// Blocks strictly inside the region (neither header nor merge), sorted.
    pub body: Vec<BlockId>,
}

/// A natural loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopRegion {
    /// Header.
    pub header: BlockId,
    /// Blocks with a back edge to the header, sorted.
    pub latches: Vec<BlockId>,
    /// All blocks of the loop including the header, sorted.
    pub body: Vec<BlockId>,
    /// Exit edges `(exiting block, target outside the loop)`.
    pub exits: Vec<(BlockId, BlockId)>,
    /// The single exit target, if all exits agree.
    pub merge: Option<BlockId>,
}

/// Region structure of a function.
#[derive(Clone, Debug)]
pub struct Structure {
    /// Selections in block order.
    pub selections: Vec<Selection>,
    /// Loops in header order.
    pub loops: Vec<LoopRegion>,
    /// `true` if some cycle has more than one entry.
    pub irreducible: bool,
    /// Headers of regions that do not satisfy the structured rules.
    pub unstructured: Vec<BlockId>,
    /// Dominator tree used for the analysis.
    pub dom: DomTree,
    ipdom: Vec<Option<usize>>,
}

impl Structure {
    /// Immediate post-dominator of `b` (`None` if it is the program exit).
    #[must_use]
    pub fn ipdom(&self, b: BlockId) -> Option<BlockId> {
        self.ipdom
            .get(b.index())
            .copied()
            .flatten()
            .map(BlockId::from_index)
    }

    /// The innermost loop containing `b`, if any.
    #[must_use]
    pub fn innermost_loop(&self, b: BlockId) -> Option<&LoopRegion> {
        self.loops
            .iter()
            .filter(|l| l.body.binary_search(&b).is_ok())
            .min_by_key(|l| l.body.len())
    }
}

fn succ_lists(f: &Function) -> Vec<Vec<usize>> {
    f.blocks
        .keys()
        .map(|b| f.successors(b).into_iter().map(EntityId::index).collect())
        .collect()
}

/// Analyses the region structure of `f`.
#[must_use]
pub fn analyze(f: &Function) -> Structure {
    let n = f.blocks.len();
    let succs = succ_lists(f);
    let dom = DomTree::compute(n, f.entry.index(), &succs);

    // Post-dominators: reverse graph rooted at a virtual exit node `n`.
    let mut rev = vec![Vec::new(); n + 1];
    for (b, list) in succs.iter().enumerate() {
        if list.is_empty() {
            rev[n].push(b);
        }
        for &s in list {
            rev[s].push(b);
        }
    }
    let pdom = DomTree::compute(n + 1, n, &rev);
    let ipdom: Vec<Option<usize>> = (0..n).map(|b| pdom.idom(b).filter(|&p| p != n)).collect();

    // Loops.
    let preds = f.predecessors();
    let mut loops = Vec::new();
    let mut irreducible = false;
    let mut headers: Vec<usize> = Vec::new();
    for &u in dom.rpo() {
        for &h in &succs[u] {
            let back = dom.dominates(h, u);
            let retreating = dom.rpo_index(h) <= dom.rpo_index(u);
            if retreating && !back {
                irreducible = true;
            }
            if back && !headers.contains(&h) {
                headers.push(h);
            }
        }
    }
    headers.sort_unstable();
    for h in headers {
        let latches: Vec<usize> = (0..n)
            .filter(|&u| succs[u].contains(&h) && dom.dominates(h, u))
            .collect();
        let mut body: BTreeSet<usize> = BTreeSet::from([h]);
        let mut stack = latches.clone();
        while let Some(x) = stack.pop() {
            if body.insert(x) {
                stack.extend(preds[x].iter().map(|p| p.index()));
            }
        }
        let mut exits = Vec::new();
        for &b in &body {
            for &s in &succs[b] {
                if !body.contains(&s) {
                    exits.push((BlockId::from_index(b), BlockId::from_index(s)));
                }
            }
        }
        let targets: BTreeSet<BlockId> = exits.iter().map(|&(_, t)| t).collect();
        let merge = if targets.len() == 1 {
            targets.into_iter().next()
        } else {
            None
        };
        loops.push(LoopRegion {
            header: BlockId::from_index(h),
            latches: latches.into_iter().map(BlockId::from_index).collect(),
            body: body.into_iter().map(BlockId::from_index).collect(),
            exits,
            merge,
        });
    }

    let mut s = Structure {
        selections: Vec::new(),
        loops,
        irreducible,
        unstructured: Vec::new(),
        dom,
        ipdom,
    };

    // Selections: conditional branches that are not loop control.
    for (b, data) in f.blocks.iter() {
        let Some(Terminator::BrIf {
            cond,
            then_dest,
            else_dest,
            ..
        }) = &data.terminator
        else {
            continue;
        };
        if then_dest.block == else_dest.block {
            continue;
        }
        let loop_control = s.loops.iter().any(|l| {
            l.latches.contains(&b) && (then_dest.block == l.header || else_dest.block == l.header)
                || l.exits.iter().any(|&(e, _)| e == b)
        });
        if loop_control {
            continue;
        }
        let merge = s.ipdom(b);
        let mut body = BTreeSet::new();
        let mut stack = vec![then_dest.block, else_dest.block];
        while let Some(x) = stack.pop() {
            if Some(x) == merge || x == b || !s.dom.dominates(b.index(), x.index()) {
                continue;
            }
            if body.insert(x) {
                stack.extend(f.successors(x));
            }
        }
        if let Some(m) = merge {
            if !s.dom.dominates(b.index(), m.index()) {
                s.unstructured.push(b);
            }
        }
        s.selections.push(Selection {
            header: b,
            cond: *cond,
            then_entry: then_dest.block,
            else_entry: else_dest.block,
            merge,
            body: body.into_iter().collect(),
        });
    }
    for l in &s.loops {
        if l.merge.is_none() && !l.exits.is_empty() {
            s.unstructured.push(l.header);
        }
    }
    s.unstructured.sort_unstable();
    s.unstructured.dedup();
    s
}

/// Writes the regions of `s` as block annotations of `f` (replacing earlier region annotations).
pub fn annotate(f: &mut Function, s: &Structure) {
    const TAG: &str = "region: ";
    for b in f.blocks.keys().collect::<Vec<_>>() {
        f.blocks[b].annotations.retain(|a| !a.starts_with(TAG));
    }
    for sel in &s.selections {
        let merge = sel
            .merge
            .map_or_else(|| "<exit>".to_owned(), |m| m.to_string());
        let unstructured = if s.unstructured.contains(&sel.header) {
            " UNSTRUCTURED"
        } else {
            ""
        };
        let uni = f.values.get(sel.cond).map_or("?", |v| match v.uniformity {
            crate::types::Uniformity::Constant | crate::types::Uniformity::Uniform => "uniform",
            crate::types::Uniformity::QuadUniform => "quad_uniform",
            crate::types::Uniformity::Divergent => "divergent",
        });
        let text = format!(
            "{TAG}selection {uni} then={} else={} merge={merge}{unstructured}",
            sel.then_entry, sel.else_entry
        );
        f.blocks[sel.header].annotations.push(text);
    }
    for l in &s.loops {
        let latches: Vec<String> = l.latches.iter().map(ToString::to_string).collect();
        let merge = l
            .merge
            .map_or_else(|| "<multiple>".to_owned(), |m| m.to_string());
        let text = format!(
            "{TAG}loop latches=[{}] merge={merge} blocks={}",
            latches.join(", "),
            l.body.len()
        );
        f.blocks[l.header].annotations.push(text);
    }
    if s.irreducible {
        let e = f.entry;
        f.blocks[e]
            .annotations
            .push(format!("{TAG}irreducible control flow present"));
    }
}
