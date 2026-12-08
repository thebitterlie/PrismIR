// SPDX-License-Identifier: GPL-3.0-or-later
//! Machine CFG and EXEC-mask region reconstruction (`ARCHITECTURE.md` §3.3).
//!
//! GPU compilers lower structured, divergent control flow into scalar branches
//! plus EXEC manipulation. This module rebuilds basic blocks, dominators and
//! natural loops, then pattern-matches the EXEC idioms:
//!
//! ```text
//! if/else:  s_and_saveexec sX, cond ; [s_xor sX, exec, sX] ; s_cbranch_execz ELSE
//!           ELSE: s_or_saveexec sY, sX ; s_xor exec, exec, sY ; s_cbranch_execz END
//!           END:  s_or exec, exec, sY
//! loop:     LOOP: … s_andn2 exec, exec, sBRK ; s_cbranch_execnz LOOP
//! ```
//!
//! Recognised regions are reported, not yet rewritten: the lifter turns them
//! into block annotations and the Milestone 2 structuriser consumes them.

use core::fmt;
use std::collections::BTreeMap;

use prism_ir::{Diagnostic, DomTree, Severity};

use super::disasm::branch_target;
use super::inst::{Inst, InstKind};
use super::operand::Operand;

/// Maximum number of basic blocks accepted (work budget, `CONTRIBUTING.md` §9.1).
pub const MAX_BLOCKS: usize = 1 << 16;

/// Scalar branch condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BranchCond {
    /// `s_cbranch_scc0`.
    Scc0,
    /// `s_cbranch_scc1`.
    Scc1,
    /// `s_cbranch_vccz`.
    Vccz,
    /// `s_cbranch_vccnz`.
    Vccnz,
    /// `s_cbranch_execz`.
    Execz,
    /// `s_cbranch_execnz`.
    Execnz,
    /// Debugger branches (`s_cbranch_cdbg*`), opcode kept.
    Debug(u8),
}

/// How a block ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockEnd {
    /// Falls through into the next block.
    Fallthrough(usize),
    /// `s_branch`.
    Jump(usize),
    /// Conditional branch.
    Branch {
        /// Condition.
        cond: BranchCond,
        /// Target when the condition holds.
        taken: usize,
        /// Next block otherwise.
        fallthrough: usize,
    },
    /// `s_endpgm` family.
    EndProgram,
    /// `s_setpc_b64` / `s_rfe_b64`: unsupported indirect jump.
    Indirect,
    /// Execution runs off the end of the code.
    FallOffEnd,
}

impl BlockEnd {
    /// Successor blocks in slot order (taken first), duplicates kept.
    #[must_use]
    pub fn edges(self) -> Vec<usize> {
        match self {
            Self::Fallthrough(t) | Self::Jump(t) => vec![t],
            Self::Branch {
                taken, fallthrough, ..
            } => vec![taken, fallthrough],
            Self::EndProgram | Self::Indirect | Self::FallOffEnd => Vec::new(),
        }
    }
}

/// A machine basic block: instructions `start..end` of the decoded program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineBlock {
    /// First instruction index.
    pub start: usize,
    /// One past the last instruction index.
    pub end: usize,
    /// Terminator.
    pub term: BlockEnd,
    /// `true` if the last instruction is the terminator (branch/endpgm) rather than ordinary code.
    pub has_term_inst: bool,
}

/// A recognised EXEC-mask region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MaskRegion {
    /// `if (cond) { then }`.
    IfThen {
        /// Block containing the `saveexec` and `s_cbranch_execz`.
        cond: usize,
        /// First block of the `then` body.
        then_entry: usize,
        /// Reconvergence block (restores EXEC).
        merge: usize,
        /// Register pair/single holding the saved mask.
        save: Operand,
    },
    /// `if (cond) { then } else { else }`.
    IfElse {
        /// Block containing the `saveexec`.
        cond: usize,
        /// First block of the `then` body.
        then_entry: usize,
        /// Block containing `s_or_saveexec` that flips to the else lanes.
        else_entry: usize,
        /// Reconvergence block.
        merge: usize,
        /// Saved mask register.
        save: Operand,
    },
}

/// Loop classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopKind {
    /// No EXEC writes inside the loop: all lanes iterate together.
    Uniform,
    /// EXEC is narrowed inside the loop: lanes leave individually.
    Divergent,
}

/// A natural loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopInfo {
    /// Header block.
    pub header: usize,
    /// Blocks with a back edge to the header.
    pub latches: Vec<usize>,
    /// All blocks of the loop, sorted.
    pub body: Vec<usize>,
    /// Classification.
    pub kind: LoopKind,
    /// Break-mask register from `s_andn2 exec, exec, sX` in a latch.
    pub break_mask: Option<Operand>,
}

/// The reconstructed machine CFG.
#[derive(Clone, Debug)]
pub struct MachineCfg {
    /// Blocks in code order; block 0 is the entry.
    pub blocks: Vec<MachineBlock>,
    /// Recognised mask regions.
    pub regions: Vec<MaskRegion>,
    /// Natural loops.
    pub loops: Vec<LoopInfo>,
    /// `true` if some cycle has more than one entry.
    pub irreducible: bool,
    /// Findings.
    pub diagnostics: Vec<Diagnostic>,
    dom: DomTree,
}

/// A CFG construction error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CfgError {
    /// Empty program.
    Empty,
    /// Branch target outside the code or not on an instruction boundary.
    BadBranchTarget {
        /// Offset of the branch.
        offset: u32,
        /// Computed target.
        target: i64,
    },
    /// More than [`MAX_BLOCKS`] blocks.
    TooManyBlocks,
}

impl fmt::Display for CfgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("program contains no instructions"),
            Self::BadBranchTarget { offset, target } => write!(
                f,
                "branch at 0x{offset:x} targets 0x{target:x}, which is not an instruction boundary"
            ),
            Self::TooManyBlocks => write!(f, "program exceeds {MAX_BLOCKS} basic blocks"),
        }
    }
}

impl std::error::Error for CfgError {}

fn sopp_op(inst: &Inst) -> Option<u8> {
    match inst.kind {
        InstKind::Sopp { op, .. } => Some(op),
        _ => None,
    }
}

fn is_block_end(inst: &Inst) -> bool {
    matches!(sopp_op(inst), Some(1 | 2 | 4..=9 | 23..=27 | 30))
        || matches!(inst.kind, InstKind::Sop1 { op: 32 | 34, .. })
}

/// Writes EXEC (scalar register write to `exec`/`exec_lo`/`exec_hi`, saveexec, wrexec or `v_cmpx`).
fn writes_exec(inst: &Inst) -> bool {
    let exec_dst = |o: &Operand| matches!(o, Operand::ExecLo | Operand::ExecHi);
    match &inst.kind {
        InstKind::Sop2 { sdst, .. } | InstKind::Sopk { sdst, .. } => exec_dst(sdst),
        InstKind::Sop1 { op, sdst, .. } => {
            exec_dst(sdst) || matches!(op, 36..=43 | 55..=58 | 60..=71)
        }
        InstKind::Vopc { .. } | InstKind::Vop3(_) => inst
            .base_mnemonic()
            .is_some_and(|m| m.starts_with("v_cmpx")),
        _ => false,
    }
}

impl MachineCfg {
    /// Builds the CFG of a decoded program.
    ///
    /// # Errors
    /// See [`CfgError`].
    pub fn build(insts: &[Inst]) -> Result<Self, CfgError> {
        if insts.is_empty() {
            return Err(CfgError::Empty);
        }
        let index_of: BTreeMap<u32, usize> = insts
            .iter()
            .enumerate()
            .map(|(i, x)| (x.offset, i))
            .collect();
        let target_index = |inst: &Inst| -> Result<Option<usize>, CfgError> {
            let Some(t) = branch_target(inst) else {
                return Ok(None);
            };
            u32::try_from(t)
                .ok()
                .and_then(|t| index_of.get(&t).copied())
                .map(Some)
                .ok_or(CfgError::BadBranchTarget {
                    offset: inst.offset,
                    target: t,
                })
        };

        // Leaders.
        let mut leader = vec![false; insts.len() + 1];
        leader[0] = true;
        for (i, inst) in insts.iter().enumerate() {
            if let Some(t) = target_index(inst)? {
                leader[t] = true;
            }
            if is_block_end(inst) {
                leader[i + 1] = true;
            }
        }
        let starts: Vec<usize> = (0..insts.len()).filter(|&i| leader[i]).collect();
        if starts.len() > MAX_BLOCKS {
            return Err(CfgError::TooManyBlocks);
        }
        let mut block_of = vec![0usize; insts.len()];
        for (b, &s) in starts.iter().enumerate() {
            let e = starts.get(b + 1).copied().unwrap_or(insts.len());
            block_of[s..e].iter_mut().for_each(|x| *x = b);
        }

        let mut blocks = Vec::with_capacity(starts.len());
        for (b, &start) in starts.iter().enumerate() {
            let end = starts.get(b + 1).copied().unwrap_or(insts.len());
            let last = &insts[end - 1];
            let next = (b + 1 < starts.len()).then_some(b + 1);
            let fall = next.map_or(BlockEnd::FallOffEnd, BlockEnd::Fallthrough);
            let (term, has_term_inst) = match sopp_op(last) {
                Some(1 | 27 | 30) => (BlockEnd::EndProgram, true),
                Some(2) => (
                    BlockEnd::Jump(block_of[target_index(last)?.unwrap_or(0)]),
                    true,
                ),
                Some(op @ (4..=9 | 23..=26)) => {
                    let cond = match op {
                        4 => BranchCond::Scc0,
                        5 => BranchCond::Scc1,
                        6 => BranchCond::Vccz,
                        7 => BranchCond::Vccnz,
                        8 => BranchCond::Execz,
                        9 => BranchCond::Execnz,
                        other => BranchCond::Debug(other),
                    };
                    let taken = block_of[target_index(last)?.unwrap_or(0)];
                    match next {
                        Some(n) => (
                            BlockEnd::Branch {
                                cond,
                                taken,
                                fallthrough: n,
                            },
                            true,
                        ),
                        // A conditional branch as the very last instruction: the fallthrough runs off the end.
                        None => (BlockEnd::FallOffEnd, false),
                    }
                }
                _ if matches!(last.kind, InstKind::Sop1 { op: 32 | 34, .. }) => {
                    (BlockEnd::Indirect, false)
                }
                _ => (fall, false),
            };
            blocks.push(MachineBlock {
                start,
                end,
                term,
                has_term_inst,
            });
        }

        let succs: Vec<Vec<usize>> = blocks.iter().map(|b| b.term.edges()).collect();
        let dom = DomTree::compute(blocks.len(), 0, &succs);
        let mut cfg = Self {
            blocks,
            regions: Vec::new(),
            loops: Vec::new(),
            irreducible: false,
            diagnostics: Vec::new(),
            dom,
        };
        for (i, b) in cfg.blocks.iter().enumerate() {
            match b.term {
                BlockEnd::Indirect => cfg.diagnostics.push(Diagnostic::new(
                    "E-CFG-INDIRECT",
                    Severity::Error,
                    Some(insts[b.end - 1].offset),
                    "indirect jump (s_setpc_b64/s_rfe_b64) cannot be structured",
                )),
                BlockEnd::FallOffEnd => cfg.diagnostics.push(Diagnostic::new(
                    "W-CFG-FALLOFF",
                    Severity::Warning,
                    Some(insts[b.end - 1].offset),
                    format!("block {i} runs off the end of the code without s_endpgm"),
                )),
                _ => {}
            }
        }
        cfg.find_loops(insts);
        cfg.find_mask_regions(insts);
        Ok(cfg)
    }

    /// Dominator tree over blocks.
    #[must_use]
    pub fn dominators(&self) -> &DomTree {
        &self.dom
    }

    /// Predecessor edges of every block as `(pred, slot)`.
    #[must_use]
    pub fn incoming(&self) -> Vec<Vec<(usize, usize)>> {
        let mut inc = vec![Vec::new(); self.blocks.len()];
        for (p, b) in self.blocks.iter().enumerate() {
            for (slot, s) in b.term.edges().into_iter().enumerate() {
                inc[s].push((p, slot));
            }
        }
        inc
    }

    fn find_loops(&mut self, insts: &[Inst]) {
        let n = self.blocks.len();
        let preds = self.incoming();
        let mut by_header: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (u, b) in self.blocks.iter().enumerate() {
            for h in b.term.edges() {
                if self.dom.dominates(h, u) {
                    by_header.entry(h).or_default().push(u);
                }
            }
        }
        for (header, latches) in by_header {
            let mut in_body = vec![false; n];
            in_body[header] = true;
            let mut stack: Vec<usize> = latches.clone();
            while let Some(x) = stack.pop() {
                if !in_body[x] {
                    in_body[x] = true;
                    stack.extend(preds[x].iter().map(|&(p, _)| p));
                }
            }
            let body: Vec<usize> = (0..n).filter(|&i| in_body[i]).collect();
            let divergent = body.iter().any(|&b| {
                insts[self.blocks[b].start..self.blocks[b].end]
                    .iter()
                    .any(writes_exec)
            });
            let break_mask = latches.iter().find_map(|&l| {
                insts[self.blocks[l].start..self.blocks[l].end]
                    .iter()
                    .rev()
                    .find_map(|i| match i.kind {
                        InstKind::Sop2 {
                            op: 20 | 21,
                            sdst: Operand::ExecLo,
                            ssrc0: Operand::ExecLo,
                            ssrc1,
                        } => Some(ssrc1),
                        _ => None,
                    })
            });
            let mut latches = latches;
            latches.sort_unstable();
            latches.dedup();
            self.loops.push(LoopInfo {
                header,
                latches,
                body,
                kind: if divergent {
                    LoopKind::Divergent
                } else {
                    LoopKind::Uniform
                },
                break_mask,
            });
        }

        // Irreducibility: a DFS retreating edge whose target does not dominate its source.
        let mut state = vec![0u8; n]; // 0 = unvisited, 1 = on stack, 2 = done
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        state[0] = 1;
        while let Some(&mut (node, ref mut k)) = stack.last_mut() {
            let edges = self.blocks[node].term.edges();
            if let Some(&s) = edges.get(*k) {
                *k += 1;
                match state[s] {
                    0 => {
                        state[s] = 1;
                        stack.push((s, 0));
                    }
                    1 if !self.dom.dominates(s, node) => self.irreducible = true,
                    _ => {}
                }
            } else {
                state[node] = 2;
                stack.pop();
            }
        }
        if self.irreducible {
            self.diagnostics.push(Diagnostic::new(
                "W-CFG-IRREDUCIBLE",
                Severity::Warning,
                None,
                "irreducible control flow; the generic structuriser will be required",
            ));
        }
    }

    fn find_mask_regions(&mut self, insts: &[Inst]) {
        let block_insts = |b: usize| &insts[self.blocks[b].start..self.blocks[b].end];
        // Finds the first block at or after `from` (in code order) that restores EXEC from `save`.
        let find_restore = |from: usize, save: Operand| -> Option<usize> {
            (from..self.blocks.len()).find(|&b| {
                block_insts(b).iter().any(|i| match i.kind {
                    InstKind::Sop2 {
                        op: 16 | 17,
                        sdst: Operand::ExecLo,
                        ssrc0,
                        ssrc1,
                    } => {
                        (ssrc0 == Operand::ExecLo && ssrc1 == save)
                            || (ssrc1 == Operand::ExecLo && ssrc0 == save)
                    }
                    InstKind::Sop1 {
                        op: 3 | 4,
                        sdst: Operand::ExecLo,
                        ssrc0,
                    } => ssrc0 == save,
                    _ => false,
                })
            })
        };
        let mut else_blocks = Vec::new();
        let mut regions = Vec::new();
        let mut diags = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            let BlockEnd::Branch {
                cond: BranchCond::Execz,
                taken,
                fallthrough,
            } = block.term
            else {
                continue;
            };
            if else_blocks.contains(&b) {
                continue;
            }
            let body = block_insts(b);
            let save = body.iter().rev().find_map(|i| match i.kind {
                InstKind::Sop1 {
                    op: 36 | 60, sdst, ..
                } => Some(sdst),
                _ => None,
            });
            let Some(save) = save else {
                if body.iter().any(writes_exec) {
                    diags.push(Diagnostic::new(
                        "W-CFG-MASK-001",
                        Severity::Warning,
                        Some(insts[block.end - 1].offset),
                        "s_cbranch_execz after an EXEC write that is not s_and_saveexec; region left unstructured",
                    ));
                }
                continue;
            };
            let else_entry = block_insts(taken).iter().find_map(|i| match i.kind {
                InstKind::Sop1 {
                    op: 37 | 61,
                    sdst,
                    ssrc0,
                } if ssrc0 == save => Some(sdst),
                _ => None,
            });
            let region = if let Some(else_save) = else_entry {
                else_blocks.push(taken);
                find_restore(taken, else_save).map(|merge| MaskRegion::IfElse {
                    cond: b,
                    then_entry: fallthrough,
                    else_entry: taken,
                    merge,
                    save,
                })
            } else {
                find_restore(taken, save)
                    .filter(|&m| m == taken)
                    .map(|merge| MaskRegion::IfThen {
                        cond: b,
                        then_entry: fallthrough,
                        merge,
                        save,
                    })
            };
            match region {
                Some(r) => regions.push(r),
                None => diags.push(Diagnostic::new(
                    "W-CFG-MASK-001",
                    Severity::Warning,
                    Some(insts[block.end - 1].offset),
                    "saveexec region without a matching EXEC restore; region left unstructured",
                )),
            }
        }
        self.regions.extend(regions);
        self.diagnostics.extend(diags);
    }
}
