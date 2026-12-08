// SPDX-License-Identifier: GPL-3.0-or-later
//! Dominator trees over an abstract graph.
//!
//! Implements the iterative algorithm of Cooper, Harvey and Kennedy,
//! "A Simple, Fast Dominance Algorithm" (2001). Nodes are dense `usize`
//! indices so the same code serves IR functions and machine CFGs.

/// Dominator tree plus the reverse post-order used to compute it.
#[derive(Clone, Debug)]
pub struct DomTree {
    entry: usize,
    idom: Vec<Option<usize>>,
    rpo: Vec<usize>,
    rpo_index: Vec<Option<usize>>,
}

impl DomTree {
    /// Computes dominators of a graph with `n` nodes rooted at `entry`.
    ///
    /// `succs[i]` lists the successors of node `i`; out-of-range successors are
    /// ignored. Traversal is iterative, so deep graphs cannot overflow the stack.
    #[must_use]
    pub fn compute(n: usize, entry: usize, succs: &[Vec<usize>]) -> Self {
        let mut idom = vec![None; n];
        let mut rpo_index = vec![None; n];
        if entry >= n {
            return Self {
                entry,
                idom,
                rpo: Vec::new(),
                rpo_index,
            };
        }

        // Iterative DFS post-order.
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack: Vec<(usize, usize)> = vec![(entry, 0)];
        visited[entry] = true;
        while let Some(&mut (node, ref mut next)) = stack.last_mut() {
            let list = succs.get(node).map_or(&[][..], Vec::as_slice);
            if let Some(&s) = list.get(*next) {
                *next += 1;
                if s < n && !visited[s] {
                    visited[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(node);
                stack.pop();
            }
        }
        let rpo: Vec<usize> = post.into_iter().rev().collect();
        for (i, &b) in rpo.iter().enumerate() {
            rpo_index[b] = Some(i);
        }

        // Predecessor lists restricted to reachable nodes.
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs.get(b).map_or(&[][..], Vec::as_slice) {
                if s < n && rpo_index[s].is_some() && !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }

        idom[entry] = Some(entry);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<usize> = None;
                for &p in &preds[b] {
                    if idom[p].is_none() {
                        continue;
                    }
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(&idom, &rpo_index, p, cur),
                    });
                }
                if new_idom.is_some() && idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
        Self {
            entry,
            idom,
            rpo,
            rpo_index,
        }
    }

    /// Immediate dominator of `node` (`None` for the entry and unreachable nodes).
    #[must_use]
    pub fn idom(&self, node: usize) -> Option<usize> {
        if node == self.entry {
            return None;
        }
        self.idom.get(node).copied().flatten()
    }

    /// `true` if `node` is reachable from the entry.
    #[must_use]
    pub fn is_reachable(&self, node: usize) -> bool {
        self.rpo_index.get(node).copied().flatten().is_some()
    }

    /// `true` if `a` dominates `b` (reflexive). Unreachable `b` is dominated by nothing.
    #[must_use]
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        if !self.is_reachable(b) || !self.is_reachable(a) {
            return false;
        }
        let mut x = b;
        loop {
            if x == a {
                return true;
            }
            match self.idom(x) {
                Some(p) => x = p,
                None => return false,
            }
        }
    }

    /// Reachable nodes in reverse post-order.
    #[must_use]
    pub fn rpo(&self) -> &[usize] {
        &self.rpo
    }

    /// Position of `node` in reverse post-order.
    #[must_use]
    pub fn rpo_index(&self, node: usize) -> Option<usize> {
        self.rpo_index.get(node).copied().flatten()
    }
}

fn intersect(idom: &[Option<usize>], order: &[Option<usize>], mut a: usize, mut b: usize) -> usize {
    let pos = |x: usize| order[x].unwrap_or(usize::MAX);
    while a != b {
        while pos(a) > pos(b) {
            match idom[a] {
                Some(p) => a = p,
                None => return b,
            }
        }
        while pos(b) > pos(a) {
            match idom[b] {
                Some(p) => b = p,
                None => return a,
            }
        }
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diamond_and_loop() {
        // 0 -> 1, 2 ; 1 -> 3 ; 2 -> 3 ; 3 -> 1 (loop) ; 4 unreachable
        let succs = vec![vec![1, 2], vec![3], vec![3], vec![1], vec![0]];
        let dt = DomTree::compute(5, 0, &succs);
        assert_eq!(dt.idom(1), Some(0));
        assert_eq!(dt.idom(2), Some(0));
        assert_eq!(dt.idom(3), Some(0));
        assert!(dt.dominates(0, 3));
        assert!(!dt.dominates(1, 3));
        assert!(!dt.is_reachable(4));
        assert!(!dt.dominates(0, 4));
        assert_eq!(dt.rpo()[0], 0);
    }
}
