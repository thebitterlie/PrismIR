// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-lane reference interpreter (`ARCHITECTURE.md` §11, semantic oracle).
//!
//! Executes one invocation of a function with IEEE binary32 semantics as
//! defined by the opcode documentation. Wave and quad operations are out of
//! scope: derivatives evaluate to 0 (a lone lane has no neighbours) and
//! wave operations are rejected. Used by tests to show that repairs change
//! NaN-producing inputs and nothing else.

use core::fmt;
use std::collections::BTreeMap;

use crate::function::{BlockId, Function, ValueId};
use crate::inst::{ConstValue, FloatCC, IntCC, Opcode, Rounding, Terminator};
use crate::types::{ScalarType, Type};

/// Inputs of one invocation.
#[derive(Clone, Debug, Default)]
pub struct Env {
    /// Stage inputs keyed by `(signature id, row, column)`, as raw bits.
    pub inputs: BTreeMap<(u32, u32, u8), u32>,
    /// Constant-buffer rows keyed by `(range id, row)`, as raw bits.
    pub cbuffers: BTreeMap<(u32, u32), [u32; 4]>,
    /// Texel returned by every sample operation.
    pub texel: [f32; 4],
    /// Function parameters, as raw bits.
    pub params: Vec<u64>,
}

/// Observable results of one invocation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Stage outputs keyed by `(signature id, row, column)`, as raw bits.
    pub outputs: BTreeMap<(u32, u32, u8), u32>,
    /// `true` if a `discard` fired.
    pub discarded: bool,
}

impl Outcome {
    /// Output interpreted as binary32.
    #[must_use]
    pub fn output_f32(&self, sig: u32, row: u32, col: u8) -> Option<f32> {
        self.outputs
            .get(&(sig, row, col))
            .map(|b| f32::from_bits(*b))
    }
}

/// Interpreter failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterpError(pub String);

impl fmt::Display for InterpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "interpreter: {}", self.0)
    }
}

impl std::error::Error for InterpError {}

fn fbits(x: f32) -> u64 {
    u64::from(x.to_bits())
}

fn f(x: u64) -> f32 {
    f32::from_bits(u32::try_from(x & 0xFFFF_FFFF).unwrap_or(0))
}

fn u(x: u64) -> u32 {
    u32::try_from(x & 0xFFFF_FFFF).unwrap_or(0)
}

#[allow(clippy::float_cmp)] // IEEE equality is the modelled semantics
fn fcmp(cc: FloatCC, a: f32, b: f32) -> bool {
    let unordered = a.is_nan() || b.is_nan();
    let (lt, eq, gt) = (a < b, a == b, a > b);
    match cc {
        FloatCC::False => false,
        FloatCC::True => true,
        FloatCC::Oeq => eq,
        FloatCC::Ogt => gt,
        FloatCC::Oge => gt || eq,
        FloatCC::Olt => lt,
        FloatCC::Ole => lt || eq,
        FloatCC::One => lt || gt,
        FloatCC::Ord => !unordered,
        FloatCC::Ueq => unordered || eq,
        FloatCC::Ugt => unordered || gt,
        FloatCC::Uge => unordered || gt || eq,
        FloatCC::Ult => unordered || lt,
        FloatCC::Ule => unordered || lt || eq,
        FloatCC::Une => unordered || lt || gt,
        FloatCC::Uno => unordered,
    }
}

fn icmp(cc: IntCC, a: u32, b: u32) -> bool {
    let (sa, sb) = (
        i32::from_le_bytes(a.to_le_bytes()),
        i32::from_le_bytes(b.to_le_bytes()),
    );
    match cc {
        IntCC::Eq => a == b,
        IntCC::Ne => a != b,
        IntCC::Slt => sa < sb,
        IntCC::Sle => sa <= sb,
        IntCC::Sgt => sa > sb,
        IntCC::Sge => sa >= sb,
        IntCC::Ult => a < b,
        IntCC::Ule => a <= b,
        IntCC::Ugt => a > b,
        IntCC::Uge => a >= b,
    }
}

fn med3(a: f32, b: f32, c: f32) -> f32 {
    a.min(b).max(a.max(b).min(c))
}

/// Evaluates one pure operation on raw operand bits.
#[allow(
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
// Exact IEEE comparisons and Rust's saturating float→int casts are the semantics being modelled.
pub(crate) fn eval(op: &Opcode, a: &[u64], ty: Type) -> Result<Vec<u64>, InterpError> {
    let x = || f(a[0]);
    let y = || f(a[1]);
    let z = || f(a[2]);
    let one = |v: f32| Ok(vec![fbits(v)]);
    let int = |v: u32| Ok(vec![u64::from(v)]);
    let b1 = |v: bool| Ok(vec![u64::from(v)]);
    match op {
        Opcode::Const(c) => Ok(vec![match *c {
            ConstValue::Bool(v) => u64::from(v),
            ConstValue::U32(v) | ConstValue::F32(v) => u64::from(v),
            ConstValue::U64(v) => v,
            ConstValue::F16(v) => u64::from(v),
        }]),
        Opcode::Undef => Ok(vec![0]),
        Opcode::FAdd => one(x() + y()),
        Opcode::FSub => one(x() - y()),
        Opcode::FMul => one(x() * y()),
        Opcode::FDiv => one(x() / y()),
        Opcode::FMulLegacy => one(if x() == 0.0 || y() == 0.0 {
            0.0
        } else {
            x() * y()
        }),
        Opcode::FMin => one(x().min(y())),
        Opcode::FMax => one(x().max(y())),
        Opcode::Fma => one(x().mul_add(y(), z())),
        Opcode::FMad => one(x() * y() + z()),
        Opcode::FMed3 => one(med3(x(), y(), z())),
        Opcode::FRcp => one(1.0 / x()),
        Opcode::FRsq => one(1.0 / x().sqrt()),
        Opcode::FSqrt => one(x().sqrt()),
        Opcode::FExp2 => one(x().exp2()),
        Opcode::FLog2 => one(x().log2()),
        Opcode::FFloor => one(x().floor()),
        Opcode::FCeil => one(x().ceil()),
        Opcode::FTrunc => one(x().trunc()),
        Opcode::FFract => one(x() - x().floor()),
        Opcode::FRoundEven => one(x().round_ties_even()),
        Opcode::FAbs => one(x().abs()),
        Opcode::FSaturate => one(if x().is_nan() {
            0.0
        } else {
            x().clamp(0.0, 1.0)
        }),
        Opcode::FSin => one(x().sin()),
        Opcode::FCos => one(x().cos()),
        Opcode::FFlushDenorm => one(if x().is_subnormal() {
            0.0_f32.copysign(x())
        } else {
            x()
        }),
        Opcode::FCvt(Rounding::Rte) if ty == Type::F32 => Ok(vec![a[0]]),
        Opcode::DdxCoarse | Opcode::DdyCoarse | Opcode::DdxFine | Opcode::DdyFine => one(0.0),
        Opcode::FCmp(cc) => b1(fcmp(*cc, x(), y())),
        Opcode::ICmp(cc) => b1(icmp(*cc, u(a[0]), u(a[1]))),
        Opcode::Select => Ok(vec![if a[0] != 0 { a[1] } else { a[2] }]),
        Opcode::Bitcast => Ok(vec![a[0]]),
        Opcode::IAdd => int(u(a[0]).wrapping_add(u(a[1]))),
        Opcode::ISub => int(u(a[0]).wrapping_sub(u(a[1]))),
        Opcode::IMul => int(u(a[0]).wrapping_mul(u(a[1]))),
        Opcode::And | Opcode::Or | Opcode::Xor if ty == Type::BOOL => {
            let (p, q) = (a[0] != 0, a[1] != 0);
            b1(match op {
                Opcode::And => p && q,
                Opcode::Or => p || q,
                _ => p != q,
            })
        }
        Opcode::And => int(u(a[0]) & u(a[1])),
        Opcode::Or => int(u(a[0]) | u(a[1])),
        Opcode::Xor => int(u(a[0]) ^ u(a[1])),
        Opcode::Not if ty == Type::BOOL => b1(a[0] == 0),
        Opcode::Not => int(!u(a[0])),
        Opcode::Shl => int(u(a[0]).wrapping_shl(u(a[1]))),
        Opcode::AShr => int(u32::from_le_bytes(
            (i32::from_le_bytes(u(a[0]).to_le_bytes()).wrapping_shr(u(a[1]))).to_le_bytes(),
        )),
        Opcode::UMin => int(u(a[0]).min(u(a[1]))),
        Opcode::UMax => int(u(a[0]).max(u(a[1]))),
        Opcode::IMin | Opcode::IMax => {
            let (x, y) = (
                i32::from_le_bytes(u(a[0]).to_le_bytes()),
                i32::from_le_bytes(u(a[1]).to_le_bytes()),
            );
            let r = if *op == Opcode::IMin {
                x.min(y)
            } else {
                x.max(y)
            };
            int(u32::from_le_bytes(r.to_le_bytes()))
        }
        Opcode::BitCount => int(u(a[0]).count_ones()),
        Opcode::FindLsb => int(if u(a[0]) == 0 {
            u32::MAX
        } else {
            u(a[0]).trailing_zeros()
        }),
        // SPEC: RDNA2-ISA, §"S_WQM_B64" (unverified section no.).
        Opcode::Wqm => int((0..8).fold(0u32, |acc, n| {
            if (u(a[0]) >> (4 * n)) & 0xF != 0 {
                acc | (0xF << (4 * n))
            } else {
                acc
            }
        })),
        Opcode::LShr => int(u(a[0]).wrapping_shr(u(a[1]))),
        Opcode::U2F => one(u(a[0]) as f32),
        Opcode::I2F => one(i32::from_le_bytes(u(a[0]).to_le_bytes()) as f32),
        Opcode::F2U => int(x() as u32),
        Opcode::F2I => int(u32::from_le_bytes((x() as i32).to_le_bytes())),
        other => Err(InterpError(format!(
            "operation {} is not supported",
            other.name()
        ))),
    }
}

/// Runs `func` for one lane.
///
/// # Errors
/// Fails on unsupported operations, missing inputs or more than `max_steps` executed instructions.
pub fn run(func: &Function, env: &Env, max_steps: usize) -> Result<Outcome, InterpError> {
    let mut vals: BTreeMap<ValueId, u64> = BTreeMap::new();
    for (k, &p) in func.params.iter().enumerate() {
        vals.insert(p, env.params.get(k).copied().unwrap_or(0));
    }
    let mut out = Outcome::default();
    let mut block: BlockId = func.entry;
    let mut steps = 0usize;
    let get = |vals: &BTreeMap<ValueId, u64>, v: ValueId| {
        vals.get(&v)
            .copied()
            .ok_or_else(|| InterpError(format!("{v} used before definition")))
    };
    loop {
        for &i in &func.blocks[block].insts {
            steps += 1;
            if steps > max_steps {
                return Err(InterpError("step limit exceeded".into()));
            }
            let inst = &func.insts[i];
            let args: Vec<u64> = inst
                .args
                .iter()
                .map(|&v| get(&vals, v))
                .collect::<Result<_, _>>()?;
            let results: Vec<u64> = match &inst.op {
                Opcode::LoadInput { sig, row, col } => {
                    vec![u64::from(*env.inputs.get(&(*sig, *row, *col)).ok_or_else(
                        || InterpError(format!("missing input ({sig},{row},{col})")),
                    )?)]
                }
                Opcode::StoreOutput { sig, row, col } => {
                    if !out.discarded {
                        out.outputs.insert((*sig, *row, *col), u(args[0]));
                    }
                    Vec::new()
                }
                Opcode::Discard => {
                    out.discarded |= args[0] != 0;
                    Vec::new()
                }
                Opcode::CreateHandle { range, .. } => vec![u64::from(*range)],
                Opcode::CreateHandleFromHeap { .. } => vec![args[0]],
                Opcode::CBufferLoad {
                    elem: ScalarType::F32 | ScalarType::U32 | ScalarType::I32,
                } => {
                    let range = u(args[0]);
                    let row = env.cbuffers.get(&(range, u(args[1]))).ok_or_else(|| {
                        InterpError(format!("missing cbuffer row ({range},{})", u(args[1])))
                    })?;
                    row.iter().map(|w| u64::from(*w)).collect()
                }
                Opcode::Sample { .. } => {
                    let mut r: Vec<u64> = env.texel.iter().map(|t| fbits(*t)).collect();
                    r.push(0);
                    r
                }
                op => {
                    let ty = inst
                        .results
                        .first()
                        .map_or(Type::F32, |r| func.values[*r].ty);
                    eval(op, &args, ty)?
                }
            };
            for (r, v) in inst.results.iter().zip(results) {
                vals.insert(*r, v);
            }
        }
        let (target, args) = match &func.blocks[block].terminator {
            Some(Terminator::Return) => return Ok(out),
            Some(Terminator::Unreachable) | None => {
                return Err(InterpError(format!("reached the end of {block}")))
            }
            Some(Terminator::Br(c)) => (c.block, c.args.clone()),
            Some(Terminator::BrIf {
                cond,
                then_dest,
                else_dest,
                ..
            }) => {
                let c = if get(&vals, *cond)? != 0 {
                    then_dest
                } else {
                    else_dest
                };
                (c.block, c.args.clone())
            }
        };
        let incoming: Vec<u64> = args
            .iter()
            .map(|&v| get(&vals, v))
            .collect::<Result<_, _>>()?;
        for (p, v) in func.blocks[target].params.iter().zip(incoming) {
            vals.insert(*p, v);
        }
        block = target;
    }
}
