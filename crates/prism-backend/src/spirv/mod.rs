// SPDX-License-Identifier: GPL-3.0-or-later
//! SPIR-V 1.6 backend: word-level builder, IR lowering, verifier, disassembler.

pub mod disasm;
pub mod emit;
pub mod module;
pub mod spec;
pub mod verify;

pub use disasm::disassemble;
pub use emit::{emit, BindingInfo, EmitError, SpirvModule, SpirvOptions, Stage};
pub use module::to_bytes;
pub use verify::{verify, SpvError};
