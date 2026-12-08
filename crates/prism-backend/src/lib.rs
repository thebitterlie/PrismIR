// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-backend` — code generation from `prism-ir`.
//!
//! Milestone 4 provides a self-contained SPIR-V 1.6 backend ([`spirv`]): a
//! word emitter and module builder, the IR lowering (structured control flow,
//! resources, stage I/O, wave/subgroup operations), and an internal
//! structural verifier so the test suite runs without external tools.
//!
//! [`dxil`] emits LLVM 3.7 bitcode in a DXBC container, and [`sched`]
//! analyses register pressure and schedules long-latency loads.

#![forbid(unsafe_code)]

pub mod dxil;
pub mod sched;
pub mod spirv;
pub mod ubershader;

/// Crate version, exposed for diagnostics and `.psoc` provenance records.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
