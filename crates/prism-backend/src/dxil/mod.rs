// SPDX-License-Identifier: GPL-3.0-or-later
//! DXIL backend: LLVM 3.7 module writer and the `prism-ir` lowering.

pub mod emit;
pub mod writer;

pub use emit::{emit_dxil, DxilEmitError, DxilModule, DxilOptions};
