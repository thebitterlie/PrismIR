// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-ir` — GPU-specific SSA IR with explicit EXEC-mask semantics.
//!
//! The IR is specified in `ARCHITECTURE.md` §4. Milestone 1 provides:
//!
//! * [`arena`] — typed, dense entity storage;
//! * [`types`] — the type system, uniformity lattice and wave width;
//! * [`inst`] / [`function`] — instructions, blocks with block parameters, functions;
//! * [`verify()`] — the structural validator;
//! * [`print`](mod@print) — the deterministic textual form;
//! * [`passes`] — clean-up passes used by the frontends.
//!
//! In lifted machine code EXEC is ordinary SSA data: VALU writes under a
//! partial EXEC become [`Opcode::LaneMerge`], wave operations take the EXEC
//! words as operands, and `s_cbranch_exec*` become [`BranchKind`]-tagged branches.

#![forbid(unsafe_code)]

pub mod arena;
pub mod bindless;
pub mod diag;
pub mod dom;
pub mod function;
pub mod inst;
pub mod interp;
pub mod passes;
pub mod print;
pub mod repair;
pub mod structure;
pub mod structurize;
pub mod types;
pub mod uniformity;
pub mod verify;
pub mod wavesim;

pub use arena::{Arena, EntityId};
pub use diag::{Diagnostic, Severity};
pub use dom::DomTree;
pub use function::{BlockData, BlockId, Function, InstId, ValueData, ValueDef, ValueId};
pub use inst::{
    check_signature, BlockCall, BranchKind, ConstValue, FloatCC, FloatFlags, InstData, IntCC,
    MachineOp, Omod, Opcode, Origin, ReduceOp, ResourceClass, Rounding, SampleKind, Terminator,
};
pub use print::print_function;
pub use types::{DenormMode, FloatMode, ScalarType, Type, Uniformity, WaveWidth};
pub use verify::{verify, VerifyError};

/// Crate version, exposed for diagnostics and `.psoc` provenance records.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
