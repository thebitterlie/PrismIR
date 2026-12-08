// SPDX-License-Identifier: GPL-3.0-or-later
//! DXBC container and DXIL program header.
//!
//! ```text
//! container: "DXBC" | digest[16] | major:u16 | minor:u16 | file_size:u32 | part_count:u32 | part_offset:u32[part_count]
//! part:      fourcc[4] | size:u32 | data[size]
//! DXIL part: program_version:u32 | size_in_dwords:u32 | "DXIL" | dxil_version:u32 | bitcode_offset:u32 | bitcode_size:u32 | …
//!            (bitcode_offset is relative to the "DXIL" magic field)
//! ```
// SPEC: DXIL, §"DXIL Container Format" and §"Program Header" in docs/DXIL.rst (unverified section no.).

use core::fmt;

/// Container header size in bytes.
pub const HEADER_SIZE: usize = 32;
/// Maximum number of parts accepted.
pub const MAX_PARTS: u32 = 1024;

/// A container or program-header error with the byte offset it was detected at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerError {
    /// Byte offset.
    pub offset: usize,
    /// Description.
    pub message: String,
}

impl ContainerError {
    fn new(offset: usize, message: impl Into<String>) -> Self {
        Self {
            offset,
            message: message.into(),
        }
    }
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DXBC container @0x{:x}: {}", self.offset, self.message)
    }
}

impl std::error::Error for ContainerError {}

fn u32_at(b: &[u8], at: usize) -> Result<u32, ContainerError> {
    let end = at
        .checked_add(4)
        .ok_or_else(|| ContainerError::new(at, "offset overflow"))?;
    let s = b
        .get(at..end)
        .ok_or_else(|| ContainerError::new(at, "unexpected end of data"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn u16_at(b: &[u8], at: usize) -> Result<u16, ContainerError> {
    let end = at
        .checked_add(2)
        .ok_or_else(|| ContainerError::new(at, "offset overflow"))?;
    let s = b
        .get(at..end)
        .ok_or_else(|| ContainerError::new(at, "unexpected end of data"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn usize_of(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// One container part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part<'a> {
    /// Four-character code, e.g. `DXIL`, `ISG1`, `PSV0`.
    pub fourcc: [u8; 4],
    /// Byte offset of the part header.
    pub offset: usize,
    /// Part payload.
    pub data: &'a [u8],
}

impl Part<'_> {
    /// The fourcc as text (non-printable bytes replaced by `?`).
    #[must_use]
    pub fn name(&self) -> String {
        self.fourcc
            .iter()
            .map(|&b| {
                if b.is_ascii_graphic() {
                    char::from(b)
                } else {
                    '?'
                }
            })
            .collect()
    }
}

/// A parsed DXBC container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxContainer<'a> {
    /// Content digest (not validated).
    pub digest: [u8; 16],
    /// Container version.
    pub version: (u16, u16),
    /// Parts in file order.
    pub parts: Vec<Part<'a>>,
}

impl<'a> DxContainer<'a> {
    /// First part with the given fourcc.
    #[must_use]
    pub fn part(&self, fourcc: &[u8; 4]) -> Option<&Part<'a>> {
        self.parts.iter().find(|p| &p.fourcc == fourcc)
    }
}

/// `true` if `bytes` start with the DXBC magic.
#[must_use]
pub fn is_container(bytes: &[u8]) -> bool {
    bytes.starts_with(b"DXBC")
}

/// Parses a DXBC container.
///
/// # Errors
/// Fails on a bad magic, inconsistent sizes, too many parts or a part outside the file.
pub fn parse_container(bytes: &[u8]) -> Result<DxContainer<'_>, ContainerError> {
    if !is_container(bytes) {
        return Err(ContainerError::new(0, "missing DXBC magic"));
    }
    if bytes.len() < HEADER_SIZE {
        return Err(ContainerError::new(
            bytes.len(),
            "file shorter than the container header",
        ));
    }
    let mut digest = [0u8; 16];
    digest.copy_from_slice(&bytes[4..20]);
    let version = (u16_at(bytes, 20)?, u16_at(bytes, 22)?);
    let file_size = usize_of(u32_at(bytes, 24)?);
    if file_size > bytes.len() || file_size < HEADER_SIZE {
        return Err(ContainerError::new(
            24,
            format!(
                "declared size {file_size} does not match the {} available bytes",
                bytes.len()
            ),
        ));
    }
    let data = &bytes[..file_size];
    let count = u32_at(data, 28)?;
    let max_by_size = u32::try_from((file_size - HEADER_SIZE) / 4).unwrap_or(u32::MAX);
    if count > MAX_PARTS || count > max_by_size {
        return Err(ContainerError::new(
            28,
            format!("part count {count} exceeds the limit"),
        ));
    }
    let mut parts = Vec::new();
    for i in 0..usize_of(count) {
        let table = HEADER_SIZE + 4 * i;
        let off = usize_of(u32_at(data, table)?);
        let payload = off
            .checked_add(8)
            .ok_or_else(|| ContainerError::new(table, "part offset overflow"))?;
        let fourcc_bytes = data.get(off..off.saturating_add(4)).ok_or_else(|| {
            ContainerError::new(
                table,
                format!("part {i} offset 0x{off:x} is outside the file"),
            )
        })?;
        let mut fourcc = [0u8; 4];
        fourcc.copy_from_slice(fourcc_bytes);
        let size = usize_of(u32_at(data, off + 4)?);
        let end = payload
            .checked_add(size)
            .ok_or_else(|| ContainerError::new(off + 4, "part size overflow"))?;
        let body = data.get(payload..end).ok_or_else(|| {
            ContainerError::new(
                off + 4,
                format!("part {i} ({size} bytes) extends past the end of the file"),
            )
        })?;
        parts.push(Part {
            fourcc,
            offset: off,
            data: body,
        });
    }
    Ok(DxContainer {
        digest,
        version,
        parts,
    })
}

/// Shader stage encoded in the program version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderKind {
    /// Pixel.
    Pixel,
    /// Vertex.
    Vertex,
    /// Geometry.
    Geometry,
    /// Hull.
    Hull,
    /// Domain.
    Domain,
    /// Compute.
    Compute,
    /// Library.
    Library,
    /// Mesh.
    Mesh,
    /// Amplification.
    Amplification,
    /// Any other value.
    Other(u16),
}

impl ShaderKind {
    fn from_raw(v: u16) -> Self {
        match v {
            0 => Self::Pixel,
            1 => Self::Vertex,
            2 => Self::Geometry,
            3 => Self::Hull,
            4 => Self::Domain,
            5 => Self::Compute,
            6 => Self::Library,
            13 => Self::Mesh,
            14 => Self::Amplification,
            other => Self::Other(other),
        }
    }

    /// Profile prefix (`ps`, `vs`, …).
    #[must_use]
    pub fn prefix(self) -> &'static str {
        match self {
            Self::Pixel => "ps",
            Self::Vertex => "vs",
            Self::Geometry => "gs",
            Self::Hull => "hs",
            Self::Domain => "ds",
            Self::Compute => "cs",
            Self::Library => "lib",
            Self::Mesh => "ms",
            Self::Amplification => "as",
            Self::Other(_) => "unknown",
        }
    }
}

/// The DXIL program header of a `DXIL` part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxilProgram<'a> {
    /// Shader stage.
    pub kind: ShaderKind,
    /// Shader model major version.
    pub major: u8,
    /// Shader model minor version.
    pub minor: u8,
    /// DXIL version word.
    pub dxil_version: u32,
    /// LLVM bitcode.
    pub bitcode: &'a [u8],
}

/// Parses the program header of a `DXIL` part.
///
/// # Errors
/// Fails if the header is truncated, the magic is wrong or the bitcode range is outside the part.
pub fn parse_program(part: &[u8]) -> Result<DxilProgram<'_>, ContainerError> {
    let version = u32_at(part, 0)?;
    let size_dwords = usize_of(u32_at(part, 4)?);
    if size_dwords.checked_mul(4).is_none_or(|s| s > part.len()) {
        return Err(ContainerError::new(4, "program size exceeds the part"));
    }
    if part.get(8..12) != Some(b"DXIL") {
        return Err(ContainerError::new(
            8,
            "missing DXIL magic in program header",
        ));
    }
    let dxil_version = u32_at(part, 12)?;
    let off = usize_of(u32_at(part, 16)?);
    let size = usize_of(u32_at(part, 20)?);
    let start = 8usize
        .checked_add(off)
        .ok_or_else(|| ContainerError::new(16, "bitcode offset overflow"))?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| ContainerError::new(20, "bitcode size overflow"))?;
    let bitcode = part
        .get(start..end)
        .ok_or_else(|| ContainerError::new(16, "bitcode range outside the part"))?;
    Ok(DxilProgram {
        kind: ShaderKind::from_raw(u16::try_from(version >> 16).unwrap_or(u16::MAX)),
        major: u8::try_from((version >> 4) & 0xF).unwrap_or(0),
        minor: u8::try_from(version & 0xF).unwrap_or(0),
        dxil_version,
        bitcode,
    })
}
