// SPDX-License-Identifier: GPL-3.0-or-later
//! Zero-trust RDNA 2 decoder (`CONTRIBUTING.md` §9.1).
//!
//! * Every dword read is bounds-checked; truncated input is an error, never a panic.
//! * Reserved bits must be zero, so every accepted encoding is re-encodable bit-exactly.
//! * Unsupported encodings (FLAT/GLOBAL/SCRATCH, VINTRP) are reported with their offset.
// SPEC: RDNA2-ISA, §"Microcode Formats" — encoding identifiers and field layouts (unverified section no.).

use core::fmt;

use super::inst::{
    needs_literal, Buffer, Ds, Exp, Format, Inst, InstKind, Mimg, Smem, Vop3, Vop3p,
};
use super::opcodes;
use super::operand::Operand;

/// Maximum code size accepted in one blob (16 MiB).
pub const MAX_CODE_BYTES: usize = 16 << 20;

/// Why decoding failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeErrorKind {
    /// The instruction extends past the end of the input.
    Truncated,
    /// The input length is not a multiple of four bytes.
    UnalignedLength,
    /// The input exceeds [`MAX_CODE_BYTES`].
    TooLarge,
    /// The encoding identifier is not supported.
    UnsupportedEncoding(&'static str),
    /// Bits the format reserves are set.
    ReservedBitsSet(u64),
}

/// A decoding error with the byte offset of the offending instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeError {
    /// Byte offset.
    pub offset: usize,
    /// Cause.
    pub kind: DecodeErrorKind,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            DecodeErrorKind::Truncated => {
                write!(f, "instruction at 0x{:x} is truncated", self.offset)
            }
            DecodeErrorKind::UnalignedLength => {
                write!(f, "code length {} is not a multiple of 4", self.offset)
            }
            DecodeErrorKind::TooLarge => write!(
                f,
                "code blob of {} bytes exceeds the {MAX_CODE_BYTES}-byte limit",
                self.offset
            ),
            DecodeErrorKind::UnsupportedEncoding(name) => {
                write!(f, "unsupported {name} encoding at 0x{:x}", self.offset)
            }
            DecodeErrorKind::ReservedBitsSet(mask) => write!(
                f,
                "reserved bits 0x{mask:x} set in instruction at 0x{:x}",
                self.offset
            ),
        }
    }
}

impl std::error::Error for DecodeError {}

// --- bit-field helpers -------------------------------------------------------

#[allow(clippy::cast_possible_truncation)] // masked to `width` <= 8 bits
const fn f8(w: u64, lo: u32, width: u32) -> u8 {
    ((w >> lo) & ((1 << width) - 1)) as u8
}

#[allow(clippy::cast_possible_truncation)] // masked to `width` <= 16 bits
const fn f16(w: u64, lo: u32, width: u32) -> u16 {
    ((w >> lo) & ((1 << width) - 1)) as u16
}

#[allow(clippy::cast_possible_truncation)] // masked to `width` <= 32 bits
const fn f32b(w: u64, lo: u32, width: u32) -> u32 {
    ((w >> lo) & ((1 << width) - 1)) as u32
}

const fn flag(w: u64, bit: u32) -> bool {
    (w >> bit) & 1 != 0
}

fn dword(code: &[u8], at: usize) -> Option<u32> {
    let end = at.checked_add(4)?;
    let b = code.get(at..end)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Identifies the microcode format from the first dword.
///
/// # Errors
/// Returns the name of an unsupported or unknown encoding family.
pub fn classify(w: u32) -> Result<Format, &'static str> {
    if w >> 31 == 0 {
        return Ok(match w >> 25 {
            0x3E => Format::Vopc,
            0x3F => Format::Vop1,
            _ => Format::Vop2,
        });
    }
    if w >> 30 == 0b10 {
        return Ok(match w >> 23 {
            0x17D => Format::Sop1,
            0x17E => Format::Sopc,
            0x17F => Format::Sopp,
            _ if w >> 28 == 0b1011 => Format::Sopk,
            _ => Format::Sop2,
        });
    }
    match w >> 26 {
        0x35 => Ok(Format::Vop3),
        0x33 if w >> 23 == 0x198 => Ok(Format::Vop3p),
        0x36 => Ok(Format::Ds),
        0x38 => Ok(Format::Mubuf),
        0x3A => Ok(Format::Mtbuf),
        0x3C => Ok(Format::Mimg),
        0x3D => Ok(Format::Smem),
        0x3E => Ok(Format::Exp),
        0x32 => Err("VINTRP"),
        0x37 => Err("FLAT/GLOBAL/SCRATCH"),
        _ => Err("unknown"),
    }
}

/// Reserved-bit masks of the 64-bit formats.
pub(crate) const RESERVED_SMEM: u64 = (1 << 13) | (1 << 15) | (1 << 17) | (0xF << 53);
pub(crate) const RESERVED_DS: u64 = 1 << 16;
pub(crate) const RESERVED_MUBUF: u64 = (1 << 17) | (1 << 53);
pub(crate) const RESERVED_MIMG: u64 = (1 << 6) | (1 << 14) | (0xF << 58);
pub(crate) const RESERVED_EXP: u64 = 0x1FFF << 13;

/// Decodes the instruction starting at `offset`.
///
/// # Errors
/// See [`DecodeErrorKind`].
#[allow(clippy::too_many_lines)] // one arm per microcode format
pub fn decode_one(code: &[u8], offset: usize) -> Result<Inst, DecodeError> {
    let err = |kind| DecodeError { offset, kind };
    let read = |at: usize| {
        dword(code, at).ok_or(DecodeError {
            offset,
            kind: DecodeErrorKind::Truncated,
        })
    };
    let w0 = read(offset)?;
    let format = classify(w0).map_err(|name| err(DecodeErrorKind::UnsupportedEncoding(name)))?;
    let mut pos = offset + 4;
    let w32 = u64::from(w0);

    let wide = |pos: &mut usize| -> Result<u64, DecodeError> {
        let w1 = read(*pos)?;
        *pos += 4;
        Ok(w32 | (u64::from(w1) << 32))
    };
    let reserved = |w: u64, mask: u64| -> Result<(), DecodeError> {
        if w & mask == 0 {
            Ok(())
        } else {
            Err(err(DecodeErrorKind::ReservedBitsSet(w & mask)))
        }
    };
    let src9 = |w: u64, lo: u32| Operand::from_code(f16(w, lo, 9));
    let src8 = |w: u64, lo: u32| Operand::from_code(f16(w, lo, 8));
    let src7 = |w: u64, lo: u32| Operand::from_code(f16(w, lo, 7));

    let kind = match format {
        Format::Sop2 => InstKind::Sop2 {
            op: f8(w32, 23, 7),
            sdst: src7(w32, 16),
            ssrc1: src8(w32, 8),
            ssrc0: src8(w32, 0),
        },
        Format::Sopk => InstKind::Sopk {
            op: f8(w32, 23, 5),
            sdst: src7(w32, 16),
            simm16: f16(w32, 0, 16),
        },
        Format::Sop1 => InstKind::Sop1 {
            sdst: src7(w32, 16),
            op: f8(w32, 8, 8),
            ssrc0: src8(w32, 0),
        },
        Format::Sopc => InstKind::Sopc {
            op: f8(w32, 16, 7),
            ssrc1: src8(w32, 8),
            ssrc0: src8(w32, 0),
        },
        Format::Sopp => InstKind::Sopp {
            op: f8(w32, 16, 7),
            simm16: f16(w32, 0, 16),
        },
        Format::Vop2 => InstKind::Vop2 {
            op: f8(w32, 25, 6),
            vdst: f8(w32, 17, 8),
            vsrc1: f8(w32, 9, 8),
            src0: src9(w32, 0),
            ext: None,
        },
        Format::Vop1 => InstKind::Vop1 {
            vdst: f8(w32, 17, 8),
            op: f8(w32, 9, 8),
            src0: src9(w32, 0),
            ext: None,
        },
        Format::Vopc => InstKind::Vopc {
            op: f8(w32, 17, 8),
            vsrc1: f8(w32, 9, 8),
            src0: src9(w32, 0),
            ext: None,
        },
        Format::Vop3 => {
            let w = wide(&mut pos)?;
            let op = f16(w, 16, 10);
            let vop3b = opcodes::vop3_is_vop3b(op);
            InstKind::Vop3(Vop3 {
                op,
                vdst: f8(w, 0, 8),
                sdst: vop3b.then(|| f8(w, 8, 7)),
                abs: if vop3b { 0 } else { f8(w, 8, 3) },
                opsel: if vop3b { 0 } else { f8(w, 11, 4) },
                clamp: flag(w, 15),
                src0: src9(w, 32),
                src1: src9(w, 41),
                src2: src9(w, 50),
                omod: f8(w, 59, 2),
                neg: f8(w, 61, 3),
            })
        }
        Format::Vop3p => {
            let w = wide(&mut pos)?;
            InstKind::Vop3p(Vop3p {
                op: f8(w, 16, 7),
                vdst: f8(w, 0, 8),
                neg_hi: f8(w, 8, 3),
                opsel: f8(w, 11, 3),
                opsel_hi: f8(w, 59, 2) | (u8::from(flag(w, 14)) << 2),
                clamp: flag(w, 15),
                src0: src9(w, 32),
                src1: src9(w, 41),
                src2: src9(w, 50),
                neg: f8(w, 61, 3),
            })
        }
        Format::Smem => {
            let w = wide(&mut pos)?;
            reserved(w, RESERVED_SMEM)?;
            InstKind::Smem(Smem {
                op: f8(w, 18, 8),
                sbase: f8(w, 0, 6),
                sdata: src7(w, 6),
                glc: flag(w, 16),
                dlc: flag(w, 14),
                offset: f32b(w, 32, 21),
                soffset: src7(w, 57),
            })
        }
        Format::Ds => {
            let w = wide(&mut pos)?;
            reserved(w, RESERVED_DS)?;
            InstKind::Ds(Ds {
                op: f8(w, 18, 8),
                offset0: f8(w, 0, 8),
                offset1: f8(w, 8, 8),
                gds: flag(w, 17),
                addr: f8(w, 32, 8),
                data0: f8(w, 40, 8),
                data1: f8(w, 48, 8),
                vdst: f8(w, 56, 8),
            })
        }
        Format::Mubuf | Format::Mtbuf => {
            let w = wide(&mut pos)?;
            let mtbuf = format == Format::Mtbuf;
            if !mtbuf {
                reserved(w, RESERVED_MUBUF)?;
            }
            let buf = Buffer {
                op: if mtbuf {
                    f8(w, 16, 3) | (u8::from(flag(w, 53)) << 3)
                } else {
                    f8(w, 18, 7) | (u8::from(flag(w, 25)) << 7)
                },
                offset: f16(w, 0, 12),
                offen: flag(w, 12),
                idxen: flag(w, 13),
                glc: flag(w, 14),
                dlc: flag(w, 15),
                lds: !mtbuf && flag(w, 16),
                format: if mtbuf { f8(w, 19, 7) } else { 0 },
                vaddr: f8(w, 32, 8),
                vdata: f8(w, 40, 8),
                srsrc: f8(w, 48, 5),
                slc: flag(w, 54),
                tfe: flag(w, 55),
                soffset: src8(w, 56),
            };
            if mtbuf {
                InstKind::Mtbuf(buf)
            } else {
                InstKind::Mubuf(buf)
            }
        }
        Format::Mimg => {
            let w = wide(&mut pos)?;
            reserved(w, RESERVED_MIMG)?;
            let nsa = f8(w, 1, 2);
            let mut nsa_addrs = Vec::new();
            for _ in 0..nsa {
                let d = read(pos)?;
                pos += 4;
                nsa_addrs.extend_from_slice(&d.to_le_bytes());
            }
            InstKind::Mimg(Mimg {
                op: f8(w, 18, 7) | (u8::from(flag(w, 0)) << 7),
                nsa,
                dim: f8(w, 3, 3),
                dlc: flag(w, 7),
                dmask: f8(w, 8, 4),
                unorm: flag(w, 12),
                glc: flag(w, 13),
                r128: flag(w, 15),
                tfe: flag(w, 16),
                lwe: flag(w, 17),
                slc: flag(w, 25),
                vaddr: f8(w, 32, 8),
                vdata: f8(w, 40, 8),
                srsrc: f8(w, 48, 5),
                ssamp: f8(w, 53, 5),
                a16: flag(w, 62),
                d16: flag(w, 63),
                nsa_addrs,
            })
        }
        Format::Exp => {
            let w = wide(&mut pos)?;
            reserved(w, RESERVED_EXP)?;
            InstKind::Exp(Exp {
                en: f8(w, 0, 4),
                tgt: f8(w, 4, 6),
                compr: flag(w, 10),
                done: flag(w, 11),
                vm: flag(w, 12),
                vsrc: [f8(w, 32, 8), f8(w, 40, 8), f8(w, 48, 8), f8(w, 56, 8)],
            })
        }
    };

    let mut kind = kind;
    // DPP/SDWA extension dword (VOP1/VOP2/VOPC only).
    if let InstKind::Vop2 { src0, ext, .. }
    | InstKind::Vop1 { src0, ext, .. }
    | InstKind::Vopc { src0, ext, .. } = &mut kind
    {
        if src0.is_extension_marker() {
            *ext = Some(read(pos)?);
            pos += 4;
        }
    }
    let literal = if needs_literal(&kind) {
        Some(read(pos)?)
    } else {
        None
    };

    Ok(Inst {
        offset: u32::try_from(offset).map_err(|_| err(DecodeErrorKind::TooLarge))?,
        kind,
        literal,
    })
}

/// Decodes a whole code blob.
///
/// # Errors
/// Fails on the first undecodable instruction, an unaligned length, or input above [`MAX_CODE_BYTES`].
pub fn decode_all(code: &[u8]) -> Result<Vec<Inst>, DecodeError> {
    if code.len() > MAX_CODE_BYTES {
        return Err(DecodeError {
            offset: code.len(),
            kind: DecodeErrorKind::TooLarge,
        });
    }
    if code.len() % 4 != 0 {
        return Err(DecodeError {
            offset: code.len(),
            kind: DecodeErrorKind::UnalignedLength,
        });
    }
    let mut out = Vec::new();
    let mut offset = 0;
    while offset < code.len() {
        let inst = decode_one(code, offset)?;
        offset += inst.size();
        out.push(inst);
    }
    Ok(out)
}
