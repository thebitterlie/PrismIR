// SPDX-License-Identifier: GPL-3.0-or-later
//! Lock-step wave simulator (`ARCHITECTURE.md` §11, semantic oracle for wave operations).
//!
//! Executes every lane of one wave together. The lane count is the
//! function's [`WaveWidth`](crate::WaveWidth): 64 for a logical Wave64 program, 32 for its
//! Wave32-lowered form. Logical-wave operations (`ballot`, `readlane`,
//! `mbcnt`, `wave.swizzle`, …) use the explicit EXEC operands; physical
//! subgroup operations (`subgroup.*`) span all lanes.
//!
//! Control flow must be wave-uniform (true for lifted RDNA code, where
//! divergence lives in EXEC data). Opaque machine operations without results
//! (exports, waits) are recorded as [`Event`]s, which is how tests observe
//! the program.

use std::collections::BTreeMap;

use crate::function::{Function, ValueId};
use crate::inst::{Opcode, ReduceOp, Terminator};
use crate::interp::{eval, InterpError};
use crate::types::Type;

/// Inputs of one wave.
#[derive(Clone, Debug, Default)]
pub struct WaveEnv {
    /// Per function parameter, one value per lane (raw bits).
    pub params: Vec<Vec<u64>>,
}

/// A recorded opaque side effect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    /// Machine mnemonic.
    pub mnemonic: String,
    /// `args[operand][lane]`.
    pub args: Vec<Vec<u64>>,
}

/// Result of a simulation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WaveOutcome {
    /// Opaque side effects in execution order.
    pub events: Vec<Event>,
}

fn err(m: impl Into<String>) -> InterpError {
    InterpError(m.into())
}

fn u(x: u64) -> u32 {
    u32::try_from(x & 0xFFFF_FFFF).unwrap_or(0)
}

fn uniform(v: &[u64], what: &str) -> Result<u64, InterpError> {
    let first = *v.first().ok_or_else(|| err("empty wave"))?;
    if v.iter().all(|x| *x == first) {
        Ok(first)
    } else {
        Err(err(format!("{what} is not wave-uniform")))
    }
}

fn exec_bit(words: &[u64], lane: usize) -> bool {
    words
        .get(lane / 32)
        .is_some_and(|w| (u(*w) >> (lane % 32)) & 1 != 0)
}

fn identity(op: ReduceOp) -> u64 {
    u64::from(match op {
        ReduceOp::IAdd | ReduceOp::UMax | ReduceOp::Or | ReduceOp::Xor => 0,
        ReduceOp::UMin | ReduceOp::And => u32::MAX,
        ReduceOp::IMin => 0x7FFF_FFFF,
        ReduceOp::IMax => 0x8000_0000,
        ReduceOp::FAdd => 0x8000_0000, // -0.0 is the exact additive identity
        ReduceOp::FMin => f32::INFINITY.to_bits(),
        ReduceOp::FMax => f32::NEG_INFINITY.to_bits(),
    })
}

/// Combines two values with a reduction operator.
#[must_use]
pub fn combine(op: ReduceOp, a: u64, b: u64) -> u64 {
    let (x, y) = (u(a), u(b));
    let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
    let (sx, sy) = (
        i32::from_le_bytes(x.to_le_bytes()),
        i32::from_le_bytes(y.to_le_bytes()),
    );
    u64::from(match op {
        ReduceOp::IAdd => x.wrapping_add(y),
        ReduceOp::UMin => x.min(y),
        ReduceOp::UMax => x.max(y),
        ReduceOp::IMin => u32::from_le_bytes(sx.min(sy).to_le_bytes()),
        ReduceOp::IMax => u32::from_le_bytes(sx.max(sy).to_le_bytes()),
        ReduceOp::And => x & y,
        ReduceOp::Or => x | y,
        ReduceOp::Xor => x ^ y,
        ReduceOp::FAdd => (fx + fy).to_bits(),
        ReduceOp::FMin => fx.min(fy).to_bits(),
        ReduceOp::FMax => fx.max(fy).to_bits(),
    })
}

/// Lane read by `wave.swizzle[pattern]` for lane `lane` (within its 32-lane group).
// SPEC: RDNA2-ISA, §"DS_SWIZZLE_B32": offset[15] = 1 → quad-perm (offset[7:0] = 4 × 2-bit selects);
// offset[15] = 0 → bit-mask (and = [4:0], or = [9:5], xor = [14:10]) (unverified section no.).
#[must_use]
pub fn swizzle_source(pattern: u16, lane: usize) -> usize {
    let group = lane & !31;
    let j = lane & 31;
    let p = usize::from(pattern);
    let src = if p & 0x8000 != 0 {
        (j & !3) | ((p >> (2 * (j & 3))) & 3)
    } else {
        let (and, or, xor) = (p & 0x1F, (p >> 5) & 0x1F, (p >> 10) & 0x1F);
        ((j & and) | or) ^ xor
    };
    group | (src & 31)
}

/// Lane read by `wave.permlane16` for lane `lane`.
#[must_use]
pub fn permlane16_source(sel_lo: u32, sel_hi: u32, lane: usize) -> usize {
    let i = lane & 15;
    let sel = if i < 8 {
        sel_lo >> (4 * i)
    } else {
        sel_hi >> (4 * (i - 8))
    };
    (lane & !15) | usize::try_from(sel & 15).unwrap_or(0)
}

/// Simulates one wave of `f`.
///
/// # Errors
/// Fails on divergent branches, unsupported operations, missing parameters or step-limit exhaustion.
#[allow(clippy::too_many_lines)] // one arm per cross-lane operation
pub fn simulate(f: &Function, env: &WaveEnv, max_steps: usize) -> Result<WaveOutcome, InterpError> {
    let lanes = usize::try_from(f.wave.lanes()).unwrap_or(32);
    let mut vals: BTreeMap<ValueId, Vec<u64>> = BTreeMap::new();
    for (k, &p) in f.params.iter().enumerate() {
        let v = env
            .params
            .get(k)
            .cloned()
            .ok_or_else(|| err(format!("missing parameter #{k}")))?;
        if v.len() != lanes {
            return Err(err(format!(
                "parameter #{k} has {} lanes, expected {lanes}",
                v.len()
            )));
        }
        vals.insert(p, v);
    }
    let get = |vals: &BTreeMap<ValueId, Vec<u64>>, v: ValueId| {
        vals.get(&v)
            .cloned()
            .ok_or_else(|| err(format!("{v} used before definition")))
    };
    let mut out = WaveOutcome::default();
    let mut block = f.entry;
    let mut steps = 0usize;
    loop {
        for &i in &f.blocks[block].insts {
            steps += 1;
            if steps > max_steps {
                return Err(err("step limit exceeded"));
            }
            let inst = &f.insts[i];
            let args: Vec<Vec<u64>> = inst
                .args
                .iter()
                .map(|&a| get(&vals, a))
                .collect::<Result<_, _>>()?;
            let ty = inst.results.first().map_or(Type::U32, |r| f.values[*r].ty);
            let per_lane = |g: &dyn Fn(usize) -> u64| -> Vec<u64> { (0..lanes).map(g).collect() };
            let results: Vec<Vec<u64>> = match &inst.op {
                Opcode::Machine(m) if inst.results.is_empty() => {
                    out.events.push(Event {
                        mnemonic: m.mnemonic.to_string(),
                        args,
                    });
                    Vec::new()
                }
                Opcode::Ballot => {
                    let words = f.wave.mask_words();
                    let exec: Vec<u64> = args[1..]
                        .iter()
                        .map(|w| uniform(w, "ballot exec"))
                        .collect::<Result<_, _>>()?;
                    (0..words)
                        .map(|k| {
                            let w = (0..32)
                                .filter(|&j| {
                                    exec_bit(&exec, 32 * k + j) && args[0][32 * k + j] != 0
                                })
                                .fold(0u32, |acc, j| acc | (1 << j));
                            vec![u64::from(w); lanes]
                        })
                        .collect()
                }
                Opcode::LaneBit => {
                    let words: Vec<u64> = args
                        .iter()
                        .map(|w| uniform(w, "lane_bit mask"))
                        .collect::<Result<_, _>>()?;
                    vec![per_lane(&|l| u64::from(exec_bit(&words, l)))]
                }
                Opcode::LaneMerge => {
                    let n = f.wave.mask_words();
                    let exec: Vec<u64> = args[..n]
                        .iter()
                        .map(|w| uniform(w, "lane_merge exec"))
                        .collect::<Result<_, _>>()?;
                    vec![per_lane(&|l| {
                        if exec_bit(&exec, l) {
                            args[n][l]
                        } else {
                            args[n + 1][l]
                        }
                    })]
                }
                Opcode::ReadLane => {
                    let lane = usize::try_from(u(uniform(&args[1], "readlane index")?))
                        .unwrap_or(0)
                        % lanes;
                    vec![vec![args[0][lane]; lanes]]
                }
                Opcode::ReadFirstLane => {
                    let exec: Vec<u64> = args[1..]
                        .iter()
                        .map(|w| uniform(w, "readfirstlane exec"))
                        .collect::<Result<_, _>>()?;
                    let lane = (0..lanes).find(|&l| exec_bit(&exec, l)).unwrap_or(0);
                    vec![vec![args[0][lane]; lanes]]
                }
                Opcode::WriteLane => {
                    let lane = usize::try_from(u(uniform(&args[2], "writelane index")?))
                        .unwrap_or(0)
                        % lanes;
                    let val = uniform(&args[1], "writelane value")?;
                    vec![per_lane(&|l| if l == lane { val } else { args[0][l] })]
                }
                Opcode::MbcntLo | Opcode::MbcntHi => {
                    let mask = u(uniform(&args[0], "mbcnt mask")?);
                    let hi = inst.op == Opcode::MbcntHi;
                    vec![per_lane(&|l| {
                        let n = if hi { l.saturating_sub(32) } else { l.min(32) };
                        let below = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
                        u64::from((mask & below).count_ones().wrapping_add(u(args[1][l])))
                    })]
                }
                Opcode::WaveSwizzle { pattern } => {
                    vec![per_lane(&|l| args[0][swizzle_source(*pattern, l) % lanes])]
                }
                Opcode::WavePermlane16 => {
                    let (lo, hi) = (
                        u(uniform(&args[1], "permlane16 select")?),
                        u(uniform(&args[2], "permlane16 select")?),
                    );
                    vec![per_lane(&|l| args[0][permlane16_source(lo, hi, l) % lanes])]
                }
                Opcode::WaveReduce(op) => {
                    let exec: Vec<u64> = args[1..]
                        .iter()
                        .map(|w| uniform(w, "reduce exec"))
                        .collect::<Result<_, _>>()?;
                    let r = (0..lanes)
                        .filter(|&l| exec_bit(&exec, l))
                        .fold(identity(*op), |acc, l| combine(*op, acc, args[0][l]));
                    vec![vec![r; lanes]]
                }
                Opcode::SgInvocationId => vec![per_lane(&|l| l as u64)],
                Opcode::SgBallot => {
                    let words = f.wave.mask_words();
                    (0..words)
                        .map(|k| {
                            let w = (0..32)
                                .filter(|&j| args[0].get(32 * k + j).is_some_and(|c| *c != 0))
                                .fold(0u32, |acc, j| acc | (1 << j));
                            vec![u64::from(w); lanes]
                        })
                        .collect()
                }
                Opcode::SgShuffle => vec![per_lane(&|l| {
                    args[0][usize::try_from(u(args[1][l])).unwrap_or(0) % lanes]
                })],
                Opcode::SgReduce(op) => {
                    let r = args[0]
                        .iter()
                        .fold(identity(*op), |acc, v| combine(*op, acc, *v));
                    vec![vec![r; lanes]]
                }
                op => {
                    let mut cols: Vec<Vec<u64>> =
                        vec![Vec::with_capacity(lanes); inst.results.len()];
                    for l in 0..lanes {
                        let lane_args: Vec<u64> = args.iter().map(|a| a[l]).collect();
                        let r = eval(op, &lane_args, ty)?;
                        for (c, v) in cols.iter_mut().zip(r) {
                            c.push(v);
                        }
                    }
                    cols
                }
            };
            for (r, v) in inst.results.iter().zip(results) {
                vals.insert(*r, v);
            }
        }
        let (target, args) = match &f.blocks[block].terminator {
            Some(Terminator::Return) => return Ok(out),
            Some(Terminator::Unreachable) | None => {
                return Err(err(format!("reached the end of {block}")))
            }
            Some(Terminator::Br(c)) => (c.block, c.args.clone()),
            Some(Terminator::BrIf {
                cond,
                then_dest,
                else_dest,
                ..
            }) => {
                let c = uniform(&get(&vals, *cond)?, "branch condition")?;
                let d = if c != 0 { then_dest } else { else_dest };
                (d.block, d.args.clone())
            }
        };
        let incoming: Vec<Vec<u64>> = args
            .iter()
            .map(|&a| get(&vals, a))
            .collect::<Result<_, _>>()?;
        for (p, v) in f.blocks[target].params.iter().zip(incoming) {
            vals.insert(*p, v);
        }
        block = target;
    }
}
