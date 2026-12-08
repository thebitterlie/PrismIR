// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-frontend` — multi-ISA bytecode readers and structural CFG reconstruction.
//!
//! * [`rdna2`] — AMD RDNA 2 decoder, encoder, disassembler, EXEC-mask CFG
//!   reconstructor and lifter to `prism-ir`.
//! * [`dxil`] — DXBC container, DXIL program header and LLVM bitstream reader.
//! * [`hexfile`] — text form for hand-authored machine code.
//!
//! All readers treat their input as hostile (`CONTRIBUTING.md` §9.1): every access is
//! bounds-checked, every size is validated before use and every recursion is
//! bounded.

#![forbid(unsafe_code)]

pub mod dxil;
pub mod hexfile;
pub mod rdna2;

/// Crate version, exposed for diagnostics and `.psoc` provenance records.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
