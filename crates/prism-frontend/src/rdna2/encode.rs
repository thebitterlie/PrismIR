// SPDX-License-Identifier: GPL-3.0-or-later
//! RDNA 2 encoder: the exact inverse of [`super::decode`].
//!
//! Used by round-trip tests, the torture-shader builders and (later) the
//! instruction rewriter. Every field is range-checked before it is packed.

use core::fmt;

use super::inst::{needs_literal, Format, Inst, InstKind};
use super::opcodes;
use super::operand::Operand;

/// Why an instruction cannot be encoded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// A field value does not fit its bit width.
    FieldOverflow {
        /// Field name.
        field: &'static str,
        /// Offending value.
        value: u64,
    },
    /// The operand cannot appear in this field.
    InvalidOperand {
        /// Field name.
        field: &'static str,
        /// Operand.
        operand: Operand,
    },
    /// `literal` is present without a literal operand, or missing with one.
    LiteralMismatch,
    /// The DPP/SDWA extension dword does not match the `src0` marker.
    ExtensionMismatch,
    /// VOP3A/VOP3B layout does not match the opcode, or MIMG NSA bytes do not match `nsa`.
    LayoutMismatch(&'static str),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FieldOverflow { field, value } => {
                write!(f, "value {value} does not fit field `{field}`")
            }
            Self::InvalidOperand { field, operand } => {
                write!(f, "operand {operand:?} is not valid in field `{field}`")
            }
            Self::LiteralMismatch => {
                f.write_str("literal dword does not match the literal operands")
            }
            Self::ExtensionMismatch => f.write_str("DPP/SDWA extension dword does not match src0"),
            Self::LayoutMismatch(what) => write!(f, "layout mismatch: {what}"),
        }
    }
}

impl std::error::Error for EncodeError {}

struct Word(u64);

impl Word {
    fn put(
        &mut self,
        field: &'static str,
        value: u64,
        lo: u32,
        width: u32,
    ) -> Result<(), EncodeError> {
        if value >> width != 0 {
            return Err(EncodeError::FieldOverflow { field, value });
        }
        self.0 |= value << lo;
        Ok(())
    }

    fn flag(&mut self, value: bool, bit: u32) {
        self.0 |= u64::from(value) << bit;
    }

    fn operand(
        &mut self,
        field: &'static str,
        op: Operand,
        lo: u32,
        width: u32,
    ) -> Result<(), EncodeError> {
        let code = op
            .code()
            .ok_or(EncodeError::InvalidOperand { field, operand: op })?;
        if u32::from(code) >> width != 0 {
            return Err(EncodeError::InvalidOperand { field, operand: op });
        }
        self.0 |= u64::from(code) << lo;
        Ok(())
    }
}

fn push32(out: &mut Vec<u8>, w: u64) {
    out.extend_from_slice(&w.to_le_bytes()[..4]);
}

fn push64(out: &mut Vec<u8>, w: u64) {
    out.extend_from_slice(&w.to_le_bytes());
}

/// Appends the encoding of `inst` to `out`.
///
/// # Errors
/// See [`EncodeError`]; nothing is appended on error.
#[allow(clippy::too_many_lines)] // one arm per microcode format
pub fn encode(inst: &Inst, out: &mut Vec<u8>) -> Result<(), EncodeError> {
    if needs_literal(&inst.kind) != inst.literal.is_some() {
        return Err(EncodeError::LiteralMismatch);
    }
    let mut buf = Vec::with_capacity(inst.size());
    let mut w = Word(0);
    match &inst.kind {
        InstKind::Sop2 {
            op,
            sdst,
            ssrc0,
            ssrc1,
        } => {
            w.put("enc", 0b10, 30, 2)?;
            w.put("op", u64::from(*op), 23, 7)?;
            if u64::from(*op) >> 5 == 0b11 {
                return Err(EncodeError::FieldOverflow {
                    field: "op",
                    value: u64::from(*op),
                });
            }
            w.operand("sdst", *sdst, 16, 7)?;
            w.operand("ssrc1", *ssrc1, 8, 8)?;
            w.operand("ssrc0", *ssrc0, 0, 8)?;
            push32(&mut buf, w.0);
        }
        InstKind::Sopk { op, sdst, simm16 } => {
            if *op >= 29 {
                return Err(EncodeError::FieldOverflow {
                    field: "op",
                    value: u64::from(*op),
                });
            }
            w.put("enc", 0b1011, 28, 4)?;
            w.put("op", u64::from(*op), 23, 5)?;
            w.operand("sdst", *sdst, 16, 7)?;
            w.put("simm16", u64::from(*simm16), 0, 16)?;
            push32(&mut buf, w.0);
        }
        InstKind::Sop1 { op, sdst, ssrc0 } => {
            w.put("enc", 0x17D, 23, 9)?;
            w.operand("sdst", *sdst, 16, 7)?;
            w.put("op", u64::from(*op), 8, 8)?;
            w.operand("ssrc0", *ssrc0, 0, 8)?;
            push32(&mut buf, w.0);
        }
        InstKind::Sopc { op, ssrc0, ssrc1 } => {
            w.put("enc", 0x17E, 23, 9)?;
            w.put("op", u64::from(*op), 16, 7)?;
            w.operand("ssrc1", *ssrc1, 8, 8)?;
            w.operand("ssrc0", *ssrc0, 0, 8)?;
            push32(&mut buf, w.0);
        }
        InstKind::Sopp { op, simm16 } => {
            w.put("enc", 0x17F, 23, 9)?;
            w.put("op", u64::from(*op), 16, 7)?;
            w.put("simm16", u64::from(*simm16), 0, 16)?;
            push32(&mut buf, w.0);
        }
        InstKind::Vop2 {
            op,
            vdst,
            src0,
            vsrc1,
            ext,
        } => {
            if *op >= 0x3E {
                return Err(EncodeError::FieldOverflow {
                    field: "op",
                    value: u64::from(*op),
                });
            }
            w.put("op", u64::from(*op), 25, 6)?;
            w.put("vdst", u64::from(*vdst), 17, 8)?;
            w.put("vsrc1", u64::from(*vsrc1), 9, 8)?;
            w.operand("src0", *src0, 0, 9)?;
            push32(&mut buf, w.0);
            push_ext(&mut buf, *src0, *ext)?;
        }
        InstKind::Vop1 {
            op,
            vdst,
            src0,
            ext,
        } => {
            w.put("enc", 0x3F, 25, 7)?;
            w.put("vdst", u64::from(*vdst), 17, 8)?;
            w.put("op", u64::from(*op), 9, 8)?;
            w.operand("src0", *src0, 0, 9)?;
            push32(&mut buf, w.0);
            push_ext(&mut buf, *src0, *ext)?;
        }
        InstKind::Vopc {
            op,
            src0,
            vsrc1,
            ext,
        } => {
            w.put("enc", 0x3E, 25, 7)?;
            w.put("op", u64::from(*op), 17, 8)?;
            w.put("vsrc1", u64::from(*vsrc1), 9, 8)?;
            w.operand("src0", *src0, 0, 9)?;
            push32(&mut buf, w.0);
            push_ext(&mut buf, *src0, *ext)?;
        }
        InstKind::Vop3(v) => {
            w.put("enc", 0x35, 26, 6)?;
            w.put("op", u64::from(v.op), 16, 10)?;
            w.put("vdst", u64::from(v.vdst), 0, 8)?;
            match (opcodes::vop3_is_vop3b(v.op), v.sdst) {
                (true, Some(sdst)) if v.abs == 0 && v.opsel == 0 => {
                    w.put("sdst", u64::from(sdst), 8, 7)?
                }
                (false, None) => {
                    w.put("abs", u64::from(v.abs), 8, 3)?;
                    w.put("opsel", u64::from(v.opsel), 11, 4)?;
                }
                _ => {
                    return Err(EncodeError::LayoutMismatch(
                        "VOP3A/VOP3B fields do not match the opcode",
                    ))
                }
            }
            w.flag(v.clamp, 15);
            w.operand("src0", v.src0, 32, 9)?;
            w.operand("src1", v.src1, 41, 9)?;
            w.operand("src2", v.src2, 50, 9)?;
            w.put("omod", u64::from(v.omod), 59, 2)?;
            w.put("neg", u64::from(v.neg), 61, 3)?;
            push64(&mut buf, w.0);
        }
        InstKind::Vop3p(v) => {
            w.put("enc", 0x198, 23, 9)?;
            w.put("op", u64::from(v.op), 16, 7)?;
            w.put("vdst", u64::from(v.vdst), 0, 8)?;
            w.put("neg_hi", u64::from(v.neg_hi), 8, 3)?;
            w.put("opsel", u64::from(v.opsel), 11, 3)?;
            if v.opsel_hi >> 3 != 0 {
                return Err(EncodeError::FieldOverflow {
                    field: "opsel_hi",
                    value: u64::from(v.opsel_hi),
                });
            }
            // `opsel_hi` bits 0-1 live at 59-60, bit 2 at bit 14.
            w.put("opsel_hi", u64::from(v.opsel_hi & 0b11), 59, 2)?;
            w.flag(v.opsel_hi & 0b100 != 0, 14);
            w.flag(v.clamp, 15);
            w.operand("src0", v.src0, 32, 9)?;
            w.operand("src1", v.src1, 41, 9)?;
            w.operand("src2", v.src2, 50, 9)?;
            w.put("neg", u64::from(v.neg), 61, 3)?;
            push64(&mut buf, w.0);
        }
        InstKind::Smem(s) => {
            w.put("enc", 0x3D, 26, 6)?;
            w.put("sbase", u64::from(s.sbase), 0, 6)?;
            w.operand("sdata", s.sdata, 6, 7)?;
            w.flag(s.dlc, 14);
            w.flag(s.glc, 16);
            w.put("op", u64::from(s.op), 18, 8)?;
            w.put("offset", u64::from(s.offset), 32, 21)?;
            w.operand("soffset", s.soffset, 57, 7)?;
            push64(&mut buf, w.0);
        }
        InstKind::Ds(d) => {
            w.put("enc", 0x36, 26, 6)?;
            w.put("offset0", u64::from(d.offset0), 0, 8)?;
            w.put("offset1", u64::from(d.offset1), 8, 8)?;
            w.flag(d.gds, 17);
            w.put("op", u64::from(d.op), 18, 8)?;
            w.put("addr", u64::from(d.addr), 32, 8)?;
            w.put("data0", u64::from(d.data0), 40, 8)?;
            w.put("data1", u64::from(d.data1), 48, 8)?;
            w.put("vdst", u64::from(d.vdst), 56, 8)?;
            push64(&mut buf, w.0);
        }
        InstKind::Mubuf(b) | InstKind::Mtbuf(b) => {
            let mtbuf = inst.format() == Format::Mtbuf;
            w.put("enc", if mtbuf { 0x3A } else { 0x38 }, 26, 6)?;
            w.put("offset", u64::from(b.offset), 0, 12)?;
            w.flag(b.offen, 12);
            w.flag(b.idxen, 13);
            w.flag(b.glc, 14);
            w.flag(b.dlc, 15);
            if mtbuf {
                if b.lds {
                    return Err(EncodeError::LayoutMismatch("MTBUF has no LDS bit"));
                }
                w.put("op", u64::from(b.op & 0b111), 16, 3)?;
                w.put("op[3]", u64::from(b.op >> 3), 53, 1)?;
                w.put("format", u64::from(b.format), 19, 7)?;
            } else {
                if b.format != 0 {
                    return Err(EncodeError::LayoutMismatch("MUBUF has no format field"));
                }
                w.flag(b.lds, 16);
                w.put("op", u64::from(b.op & 0x7F), 18, 7)?;
                w.flag(b.op >> 7 != 0, 25);
            }
            w.put("vaddr", u64::from(b.vaddr), 32, 8)?;
            w.put("vdata", u64::from(b.vdata), 40, 8)?;
            w.put("srsrc", u64::from(b.srsrc), 48, 5)?;
            w.flag(b.slc, 54);
            w.flag(b.tfe, 55);
            w.operand("soffset", b.soffset, 56, 8)?;
            push64(&mut buf, w.0);
        }
        InstKind::Mimg(m) => {
            if m.nsa_addrs.len() != 4 * usize::from(m.nsa) {
                return Err(EncodeError::LayoutMismatch(
                    "NSA address bytes must be 4 * nsa",
                ));
            }
            w.put("enc", 0x3C, 26, 6)?;
            w.flag(m.op >> 7 != 0, 0);
            w.put("nsa", u64::from(m.nsa), 1, 2)?;
            w.put("dim", u64::from(m.dim), 3, 3)?;
            w.flag(m.dlc, 7);
            w.put("dmask", u64::from(m.dmask), 8, 4)?;
            w.flag(m.unorm, 12);
            w.flag(m.glc, 13);
            w.flag(m.r128, 15);
            w.flag(m.tfe, 16);
            w.flag(m.lwe, 17);
            w.put("op", u64::from(m.op & 0x7F), 18, 7)?;
            w.flag(m.slc, 25);
            w.put("vaddr", u64::from(m.vaddr), 32, 8)?;
            w.put("vdata", u64::from(m.vdata), 40, 8)?;
            w.put("srsrc", u64::from(m.srsrc), 48, 5)?;
            w.put("ssamp", u64::from(m.ssamp), 53, 5)?;
            w.flag(m.a16, 62);
            w.flag(m.d16, 63);
            push64(&mut buf, w.0);
            buf.extend_from_slice(&m.nsa_addrs);
        }
        InstKind::Exp(e) => {
            w.put("enc", 0x3E, 26, 6)?;
            w.put("en", u64::from(e.en), 0, 4)?;
            w.put("tgt", u64::from(e.tgt), 4, 6)?;
            w.flag(e.compr, 10);
            w.flag(e.done, 11);
            w.flag(e.vm, 12);
            for (i, &v) in e.vsrc.iter().enumerate() {
                w.0 |= u64::from(v) << (32 + 8 * i);
            }
            push64(&mut buf, w.0);
        }
    }
    if let Some(lit) = inst.literal {
        buf.extend_from_slice(&lit.to_le_bytes());
    }
    out.extend_from_slice(&buf);
    Ok(())
}

fn push_ext(buf: &mut Vec<u8>, src0: Operand, ext: Option<u32>) -> Result<(), EncodeError> {
    match (src0.is_extension_marker(), ext) {
        (true, Some(e)) => {
            buf.extend_from_slice(&e.to_le_bytes());
            Ok(())
        }
        (false, None) => Ok(()),
        _ => Err(EncodeError::ExtensionMismatch),
    }
}

/// Encodes a sequence of instructions.
///
/// # Errors
/// Fails on the first instruction that cannot be encoded.
pub fn encode_all(insts: &[Inst]) -> Result<Vec<u8>, EncodeError> {
    let mut out = Vec::new();
    for i in insts {
        encode(i, &mut out)?;
    }
    Ok(out)
}
