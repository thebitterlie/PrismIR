// SPDX-License-Identifier: GPL-3.0-or-later
//! DXIL frontend: DXBC container → DXIL program header → LLVM bitstream → module summary.

pub mod bitstream;
pub mod bitwriter;
pub mod builder;
pub mod container;
pub mod lift;
pub mod module;
pub mod torture;

use core::fmt;

pub use bitstream::{parse_bitcode, BitError, Bitstream};
pub use container::{
    parse_container, parse_program, ContainerError, DxContainer, DxilProgram, ShaderKind,
};
pub use lift::{lift_module, DxilLiftError, LiftedDxil};
pub use module::{summarize, ModuleError, ModuleSummary};

/// Any DXIL frontend error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DxilError {
    /// Container or program header.
    Container(ContainerError),
    /// Bitstream.
    Bitstream(BitError),
    /// Module structure.
    Module(ModuleError),
    /// The container has no `DXIL` part.
    NoDxilPart,
}

impl fmt::Display for DxilError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Container(e) => e.fmt(f),
            Self::Bitstream(e) => e.fmt(f),
            Self::Module(e) => e.fmt(f),
            Self::NoDxilPart => f.write_str("container has no DXIL part"),
        }
    }
}

impl std::error::Error for DxilError {}

impl From<ContainerError> for DxilError {
    fn from(e: ContainerError) -> Self {
        Self::Container(e)
    }
}
impl From<BitError> for DxilError {
    fn from(e: BitError) -> Self {
        Self::Bitstream(e)
    }
}
impl From<ModuleError> for DxilError {
    fn from(e: ModuleError) -> Self {
        Self::Module(e)
    }
}

/// A fully read DXIL shader.
#[derive(Clone, Debug)]
pub struct DxilShader {
    /// Part names in file order.
    pub parts: Vec<String>,
    /// Shader stage.
    pub kind: ShaderKind,
    /// Shader model `(major, minor)`.
    pub shader_model: (u8, u8),
    /// DXIL version word.
    pub dxil_version: u32,
    /// Module summary.
    pub module: ModuleSummary,
    /// Parsed bitstream (input to [`lift_module`]).
    pub stream: Bitstream,
}

/// Reads a DXBC container with a DXIL part.
///
/// # Errors
/// See [`DxilError`].
pub fn read_container(bytes: &[u8]) -> Result<DxilShader, DxilError> {
    let c = parse_container(bytes)?;
    let part = c.part(b"DXIL").ok_or(DxilError::NoDxilPart)?;
    let prog = parse_program(part.data)?;
    let stream = parse_bitcode(prog.bitcode)?;
    let module = summarize(&stream)?;
    Ok(DxilShader {
        stream,
        parts: c.parts.iter().map(container::Part::name).collect(),
        kind: prog.kind,
        shader_model: (prog.major, prog.minor),
        dxil_version: prog.dxil_version,
        module,
    })
}
