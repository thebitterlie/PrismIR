// SPDX-License-Identifier: GPL-3.0-or-later
//! Structural validator (`CONTRIBUTING.md` §8: run after every pass in debug builds and in all tests).
//!
//! Checks performed:
//! 1. The entry block has no parameters and is not a branch target.
//! 2. Every instruction is placed at most once; every operand is a valid value.
//! 3. Definition records are consistent (`ValueDef` points back at its site).
//! 4. Opcode signatures hold ([`check_signature`]); float flags only on float ops.
//! 5. Every block has a terminator; targets exist; argument count and types match parameters;
//!    branch conditions are `b1`.
//! 6. SSA dominance: every use in a reachable block is dominated by its definition.

use core::fmt;

use crate::arena::EntityId;
use crate::function::{BlockId, Function, InstId, ValueDef, ValueId};
use crate::inst::{check_signature, Terminator};
use crate::types::Type;

/// One verifier finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyError {
    /// Block the error was found in, if any.
    pub block: Option<BlockId>,
    /// Instruction the error was found in, if any.
    pub inst: Option<InstId>,
    /// Description.
    pub message: String,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.block, self.inst) {
            (Some(b), Some(i)) => write!(f, "{b}/{i}: {}", self.message),
            (Some(b), None) => write!(f, "{b}: {}", self.message),
            (None, Some(i)) => write!(f, "{i}: {}", self.message),
            (None, None) => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for VerifyError {}

struct Ctx<'f> {
    f: &'f Function,
    errors: Vec<VerifyError>,
}

impl Ctx<'_> {
    fn err(&mut self, block: Option<BlockId>, inst: Option<InstId>, message: impl Into<String>) {
        self.errors.push(VerifyError {
            block,
            inst,
            message: message.into(),
        });
    }

    fn value_ok(&mut self, block: BlockId, inst: Option<InstId>, v: ValueId) -> bool {
        if self.f.values.contains(v) {
            true
        } else {
            self.err(Some(block), inst, format!("operand {v} does not exist"));
            false
        }
    }
}

/// Verifies `f`.
///
/// # Errors
/// Returns every violation found, in deterministic order.
#[allow(clippy::too_many_lines)] // linear list of independent checks
pub fn verify(f: &Function) -> Result<(), Vec<VerifyError>> {
    let mut cx = Ctx {
        f,
        errors: Vec::new(),
    };

    if !f.blocks.contains(f.entry) {
        cx.err(None, None, "entry block does not exist");
        return Err(cx.errors);
    }
    if !f.blocks[f.entry].params.is_empty() {
        cx.err(Some(f.entry), None, "entry block must not have parameters");
    }

    // Function parameters.
    for (k, &p) in f.params.iter().enumerate() {
        match f.values.get(p) {
            Some(d) if d.def == ValueDef::Param(u32::try_from(k).unwrap_or(u32::MAX)) => {}
            _ => cx.err(
                None,
                None,
                format!("function parameter #{k} ({p}) has an inconsistent definition"),
            ),
        }
    }

    // Placement map.
    let mut placed: Vec<Option<(BlockId, usize)>> = vec![None; f.insts.len()];
    for (b, data) in f.blocks.iter() {
        for (pos, &i) in data.insts.iter().enumerate() {
            match placed.get_mut(i.index()) {
                None => cx.err(Some(b), Some(i), "instruction does not exist"),
                Some(Some(_)) => cx.err(Some(b), Some(i), "instruction placed more than once"),
                Some(slot @ None) => *slot = Some((b, pos)),
            }
        }
    }

    let dom = f.dominators();
    let def_site = |v: ValueId| -> Option<(Option<BlockId>, usize)> {
        // (block, position): block parameters sit at 0, the result of the instruction at index p at p + 1.
        match f.values.get(v)?.def {
            ValueDef::Param(_) => Some((None, 0)),
            ValueDef::BlockParam(b, _) => Some((Some(b), 0)),
            ValueDef::Result(i, _) => placed
                .get(i.index())
                .copied()
                .flatten()
                .map(|(b, p)| (Some(b), p + 1)),
        }
    };
    let check_use =
        |cx: &mut Ctx<'_>, ub: BlockId, upos: usize, inst: Option<InstId>, v: ValueId| {
            if !dom.is_reachable(ub.index()) {
                return;
            }
            match def_site(v) {
                None => cx.err(
                    Some(ub),
                    inst,
                    format!("use of {v} whose defining instruction is not placed"),
                ),
                Some((None, _)) => {}
                Some((Some(db), dpos)) => {
                    let ok = if db == ub {
                        dpos <= upos
                    } else {
                        dom.dominates(db.index(), ub.index())
                    };
                    if !ok {
                        cx.err(
                            Some(ub),
                            inst,
                            format!("use of {v} is not dominated by its definition"),
                        );
                    }
                }
            }
        };

    for (b, data) in f.blocks.iter() {
        for (k, &p) in data.params.iter().enumerate() {
            match f.values.get(p) {
                Some(d)
                    if d.def == ValueDef::BlockParam(b, u32::try_from(k).unwrap_or(u32::MAX)) => {}
                _ => cx.err(
                    Some(b),
                    None,
                    format!("block parameter #{k} ({p}) has an inconsistent definition"),
                ),
            }
        }

        for (pos, &i) in data.insts.iter().enumerate() {
            let Some(inst) = f.insts.get(i) else { continue };
            for (k, &r) in inst.results.iter().enumerate() {
                match f.values.get(r) {
                    Some(d)
                        if d.def == ValueDef::Result(i, u32::try_from(k).unwrap_or(u32::MAX)) => {}
                    _ => cx.err(
                        Some(b),
                        Some(i),
                        format!("result #{k} ({r}) has an inconsistent definition"),
                    ),
                }
            }
            let mut arg_tys = Vec::with_capacity(inst.args.len());
            let mut all_valid = true;
            for &a in &inst.args {
                if cx.value_ok(b, Some(i), a) {
                    arg_tys.push(f.values[a].ty);
                    // Uses are positioned at `pos + 1` so a definition at the same position is rejected.
                    check_use(&mut cx, b, pos, Some(i), a);
                } else {
                    all_valid = false;
                }
            }
            if all_valid {
                let res_tys: Vec<Type> = inst
                    .results
                    .iter()
                    .filter_map(|r| f.values.get(*r))
                    .map(|d| d.ty)
                    .collect();
                if let Err(msg) = check_signature(&inst.op, &arg_tys, &res_tys, f.wave) {
                    cx.err(Some(b), Some(i), format!("{}: {msg}", inst.op.name()));
                }
            }
            if !inst.flags.is_none() && !inst.op.is_float_op() {
                cx.err(
                    Some(b),
                    Some(i),
                    format!("float modifiers on non-float operation {}", inst.op.name()),
                );
            }
        }

        let term_pos = data.insts.len();
        match &data.terminator {
            None => cx.err(Some(b), None, "block has no terminator"),
            Some(t) => {
                if let Terminator::BrIf { cond, .. } = t {
                    if cx.value_ok(b, None, *cond) && f.values[*cond].ty != Type::BOOL {
                        cx.err(Some(b), None, format!("branch condition {cond} is not b1"));
                    }
                }
                for u in t.uses() {
                    if f.values.contains(u) {
                        check_use(&mut cx, b, term_pos, None, u);
                    }
                }
                for d in t.dests() {
                    let Some(target) = f.blocks.get(d.block) else {
                        cx.err(
                            Some(b),
                            None,
                            format!("branch to missing block {}", d.block),
                        );
                        continue;
                    };
                    if d.block == f.entry {
                        cx.err(Some(b), None, "branch to the entry block");
                    }
                    if d.args.len() != target.params.len() {
                        cx.err(
                            Some(b),
                            None,
                            format!(
                                "branch to {} passes {} argument(s) for {} parameter(s)",
                                d.block,
                                d.args.len(),
                                target.params.len()
                            ),
                        );
                        continue;
                    }
                    for (a, p) in d.args.iter().zip(&target.params) {
                        if cx.value_ok(b, None, *a)
                            && f.values.contains(*p)
                            && f.values[*a].ty != f.values[*p].ty
                        {
                            cx.err(
                                Some(b),
                                None,
                                format!(
                                    "argument {a}: {} does not match parameter {p}: {}",
                                    f.values[*a].ty, f.values[*p].ty
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    if cx.errors.is_empty() {
        Ok(())
    } else {
        Err(cx.errors)
    }
}
