// SPDX-License-Identifier: GPL-3.0-or-later
//! Decoded RDNA 2 instructions.
//!
//! Every field of every supported microcode format is represented, so
//! `encode(decode(bytes)) == bytes` holds for any accepted input. Literal
//! constants are stored once per instruction ([`Inst::literal`]) because all
//! literal operands of one instruction share the same trailing dword.
// SPEC: RDNA2-ISA, §"Microcode Formats" (unverified section no.).

use std::borrow::Cow;

use super::opcodes;
use super::operand::Operand;

/// Microcode format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// Scalar ALU, two sources.
    Sop2,
    /// Scalar ALU with 16-bit immediate.
    Sopk,
    /// Scalar ALU, one source.
    Sop1,
    /// Scalar compare.
    Sopc,
    /// Scalar program control.
    Sopp,
    /// Scalar memory.
    Smem,
    /// Vector ALU, two sources.
    Vop2,
    /// Vector ALU, one source.
    Vop1,
    /// Vector compare.
    Vopc,
    /// Vector ALU, 64-bit encoding (VOP3A / VOP3B).
    Vop3,
    /// Packed-math vector ALU.
    Vop3p,
    /// LDS / GDS.
    Ds,
    /// Untyped buffer memory.
    Mubuf,
    /// Typed buffer memory.
    Mtbuf,
    /// Image memory.
    Mimg,
    /// Export.
    Exp,
}

impl Format {
    /// Lower-case format name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sop2 => "sop2",
            Self::Sopk => "sopk",
            Self::Sop1 => "sop1",
            Self::Sopc => "sopc",
            Self::Sopp => "sopp",
            Self::Smem => "smem",
            Self::Vop2 => "vop2",
            Self::Vop1 => "vop1",
            Self::Vopc => "vopc",
            Self::Vop3 => "vop3",
            Self::Vop3p => "vop3p",
            Self::Ds => "ds",
            Self::Mubuf => "mubuf",
            Self::Mtbuf => "mtbuf",
            Self::Mimg => "mimg",
            Self::Exp => "exp",
        }
    }
}

/// SMEM fields.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Smem {
    /// Opcode (8 bits).
    pub op: u8,
    /// Base address SGPR pair index divided by two (6 bits).
    pub sbase: u8,
    /// Destination (7-bit scalar code).
    pub sdata: Operand,
    /// Globally coherent.
    pub glc: bool,
    /// Device-level coherent.
    pub dlc: bool,
    /// Byte offset (21 bits, signed for `s_load`).
    pub offset: u32,
    /// Offset SGPR (7-bit scalar code; `null` when unused).
    pub soffset: Operand,
}

/// VOP3A / VOP3B fields.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Vop3 {
    /// Opcode (10 bits).
    pub op: u16,
    /// Destination field (VGPR number, or scalar code for compares / `v_readlane`).
    pub vdst: u8,
    /// VOP3B scalar destination (7-bit code); `None` for VOP3A.
    pub sdst: Option<u8>,
    /// Absolute-value modifiers per source (VOP3A).
    pub abs: u8,
    /// Operand-select bits (VOP3A, 4 bits).
    pub opsel: u8,
    /// Clamp.
    pub clamp: bool,
    /// Source 0.
    pub src0: Operand,
    /// Source 1.
    pub src1: Operand,
    /// Source 2.
    pub src2: Operand,
    /// Output modifier (2 bits).
    pub omod: u8,
    /// Negation modifiers per source (3 bits).
    pub neg: u8,
}

/// VOP3P fields.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Vop3p {
    /// Opcode (7 bits).
    pub op: u8,
    /// Destination VGPR.
    pub vdst: u8,
    /// Negate the high halves.
    pub neg_hi: u8,
    /// Low-half operand selects (3 bits).
    pub opsel: u8,
    /// High-half operand selects (3 bits).
    pub opsel_hi: u8,
    /// Clamp.
    pub clamp: bool,
    /// Source 0.
    pub src0: Operand,
    /// Source 1.
    pub src1: Operand,
    /// Source 2.
    pub src2: Operand,
    /// Negate the low halves.
    pub neg: u8,
}

/// DS fields.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ds {
    /// Opcode (8 bits).
    pub op: u8,
    /// First offset.
    pub offset0: u8,
    /// Second offset.
    pub offset1: u8,
    /// Use GDS instead of LDS.
    pub gds: bool,
    /// Address VGPR.
    pub addr: u8,
    /// First data VGPR.
    pub data0: u8,
    /// Second data VGPR.
    pub data1: u8,
    /// Destination VGPR.
    pub vdst: u8,
}

/// Buffer (MUBUF / MTBUF) fields.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Buffer {
    /// Opcode (MUBUF: 8 bits, MTBUF: 4 bits).
    pub op: u8,
    /// Unsigned byte offset (12 bits).
    pub offset: u16,
    /// Address VGPR supplies an offset.
    pub offen: bool,
    /// Address VGPR supplies an index.
    pub idxen: bool,
    /// Globally coherent / return pre-op value for atomics.
    pub glc: bool,
    /// Device-level coherent.
    pub dlc: bool,
    /// MUBUF only: load into LDS.
    pub lds: bool,
    /// MTBUF only: unified buffer format (7 bits).
    pub format: u8,
    /// Address VGPR(s).
    pub vaddr: u8,
    /// Data VGPR(s).
    pub vdata: u8,
    /// Resource descriptor SGPR quad index divided by four (5 bits).
    pub srsrc: u8,
    /// System-level coherent.
    pub slc: bool,
    /// Texture-fail enable.
    pub tfe: bool,
    /// Offset operand (8-bit scalar code).
    pub soffset: Operand,
}

/// MIMG fields.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Mimg {
    /// Opcode (8 bits).
    pub op: u8,
    /// Number of extra NSA address dwords (2 bits).
    pub nsa: u8,
    /// Resource dimensionality (3 bits).
    pub dim: u8,
    /// Device-level coherent.
    pub dlc: bool,
    /// Component mask (4 bits).
    pub dmask: u8,
    /// Unnormalised coordinates.
    pub unorm: bool,
    /// Globally coherent.
    pub glc: bool,
    /// 128-bit resource descriptor.
    pub r128: bool,
    /// Texture-fail enable.
    pub tfe: bool,
    /// LOD-warning enable.
    pub lwe: bool,
    /// System-level coherent.
    pub slc: bool,
    /// First address VGPR.
    pub vaddr: u8,
    /// First data VGPR.
    pub vdata: u8,
    /// Resource SGPR index divided by four (5 bits).
    pub srsrc: u8,
    /// Sampler SGPR index divided by four (5 bits).
    pub ssamp: u8,
    /// 16-bit addresses.
    pub a16: bool,
    /// 16-bit data.
    pub d16: bool,
    /// Non-sequential address VGPRs (4 per extra dword, padding included).
    pub nsa_addrs: Vec<u8>,
}

/// EXP fields.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Exp {
    /// Component enable mask (4 bits).
    pub en: u8,
    /// Target (6 bits).
    pub tgt: u8,
    /// Compressed (16-bit) export.
    pub compr: bool,
    /// Last export of this type.
    pub done: bool,
    /// EXEC is the valid mask.
    pub vm: bool,
    /// Source VGPRs.
    pub vsrc: [u8; 4],
}

/// Format-specific instruction fields.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum InstKind {
    /// SOP2.
    Sop2 {
        /// Opcode (7 bits).
        op: u8,
        /// Destination (7-bit scalar code).
        sdst: Operand,
        /// Source 0.
        ssrc0: Operand,
        /// Source 1.
        ssrc1: Operand,
    },
    /// SOPK.
    Sopk {
        /// Opcode (5 bits).
        op: u8,
        /// Destination / source (7-bit scalar code).
        sdst: Operand,
        /// 16-bit immediate.
        simm16: u16,
    },
    /// SOP1.
    Sop1 {
        /// Opcode (8 bits).
        op: u8,
        /// Destination (7-bit scalar code).
        sdst: Operand,
        /// Source.
        ssrc0: Operand,
    },
    /// SOPC.
    Sopc {
        /// Opcode (7 bits).
        op: u8,
        /// Source 0.
        ssrc0: Operand,
        /// Source 1.
        ssrc1: Operand,
    },
    /// SOPP.
    Sopp {
        /// Opcode (7 bits).
        op: u8,
        /// 16-bit immediate (branch displacement in dwords for branches).
        simm16: u16,
    },
    /// SMEM.
    Smem(Smem),
    /// VOP2.
    Vop2 {
        /// Opcode (6 bits).
        op: u8,
        /// Destination VGPR.
        vdst: u8,
        /// Source 0 (9-bit code).
        src0: Operand,
        /// Source 1 VGPR.
        vsrc1: u8,
        /// DPP/SDWA extension dword when `src0` is a marker.
        ext: Option<u32>,
    },
    /// VOP1.
    Vop1 {
        /// Opcode (8 bits).
        op: u8,
        /// Destination field.
        vdst: u8,
        /// Source 0.
        src0: Operand,
        /// DPP/SDWA extension dword.
        ext: Option<u32>,
    },
    /// VOPC.
    Vopc {
        /// Opcode (8 bits).
        op: u8,
        /// Source 0.
        src0: Operand,
        /// Source 1 VGPR.
        vsrc1: u8,
        /// DPP/SDWA extension dword.
        ext: Option<u32>,
    },
    /// VOP3A / VOP3B.
    Vop3(Vop3),
    /// VOP3P.
    Vop3p(Vop3p),
    /// DS.
    Ds(Ds),
    /// MUBUF.
    Mubuf(Buffer),
    /// MTBUF.
    Mtbuf(Buffer),
    /// MIMG.
    Mimg(Mimg),
    /// EXP.
    Exp(Exp),
}

/// A decoded instruction.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Inst {
    /// Byte offset in the code blob.
    pub offset: u32,
    /// Format-specific fields.
    pub kind: InstKind,
    /// Trailing literal dword, present iff [`needs_literal`] is true.
    pub literal: Option<u32>,
}

/// Opcode ranges of VOPC / VOP2 / VOP1 instructions promoted to VOP3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vop3Class {
    /// VOPC promoted (`op < 0x100`).
    Vopc(u8),
    /// VOP2 promoted (`0x100 + op`).
    Vop2(u8),
    /// VOP1 promoted (`0x180 + op`).
    Vop1(u8),
    /// Native VOP3 opcode.
    Native(u16),
}

/// Splits a VOP3 opcode into its promoted class.
#[must_use]
pub fn vop3_class(op: u16) -> Vop3Class {
    let lo = u8::try_from(op & 0xFF).unwrap_or(0);
    match op {
        0x000..=0x0FF => Vop3Class::Vopc(lo),
        0x100..=0x13F => Vop3Class::Vop2(lo),
        0x180..=0x1FF => Vop3Class::Vop1(u8::try_from(op - 0x180).unwrap_or(0)),
        _ => Vop3Class::Native(op),
    }
}

/// `true` if the instruction carries a trailing literal dword.
#[must_use]
pub fn needs_literal(kind: &InstKind) -> bool {
    let lit = |o: &Operand| *o == Operand::Literal;
    match kind {
        InstKind::Sop2 { ssrc0, ssrc1, .. } | InstKind::Sopc { ssrc0, ssrc1, .. } => {
            lit(ssrc0) || lit(ssrc1)
        }
        InstKind::Sop1 { ssrc0, .. } => lit(ssrc0),
        InstKind::Sopk { op, .. } => *op == 21,
        InstKind::Vop2 { op, src0, .. } => lit(src0) || opcodes::vop2_has_mandatory_literal(*op),
        InstKind::Vop1 { src0, .. } | InstKind::Vopc { src0, .. } => lit(src0),
        InstKind::Vop3(v) => lit(&v.src0) || lit(&v.src1) || lit(&v.src2),
        InstKind::Vop3p(v) => lit(&v.src0) || lit(&v.src1) || lit(&v.src2),
        InstKind::Sopp { .. }
        | InstKind::Smem(_)
        | InstKind::Ds(_)
        | InstKind::Mubuf(_)
        | InstKind::Mtbuf(_)
        | InstKind::Mimg(_)
        | InstKind::Exp(_) => false,
    }
}

impl Inst {
    /// Microcode format.
    #[must_use]
    pub fn format(&self) -> Format {
        match self.kind {
            InstKind::Sop2 { .. } => Format::Sop2,
            InstKind::Sopk { .. } => Format::Sopk,
            InstKind::Sop1 { .. } => Format::Sop1,
            InstKind::Sopc { .. } => Format::Sopc,
            InstKind::Sopp { .. } => Format::Sopp,
            InstKind::Smem(_) => Format::Smem,
            InstKind::Vop2 { .. } => Format::Vop2,
            InstKind::Vop1 { .. } => Format::Vop1,
            InstKind::Vopc { .. } => Format::Vopc,
            InstKind::Vop3(_) => Format::Vop3,
            InstKind::Vop3p(_) => Format::Vop3p,
            InstKind::Ds(_) => Format::Ds,
            InstKind::Mubuf(_) => Format::Mubuf,
            InstKind::Mtbuf(_) => Format::Mtbuf,
            InstKind::Mimg(_) => Format::Mimg,
            InstKind::Exp(_) => Format::Exp,
        }
    }

    /// Encoded size in bytes.
    #[must_use]
    pub fn size(&self) -> usize {
        let base = match self.format() {
            Format::Sop2
            | Format::Sopk
            | Format::Sop1
            | Format::Sopc
            | Format::Sopp
            | Format::Vop2
            | Format::Vop1
            | Format::Vopc => 4,
            _ => 8,
        };
        let ext = match &self.kind {
            InstKind::Vop2 { ext: Some(_), .. }
            | InstKind::Vop1 { ext: Some(_), .. }
            | InstKind::Vopc { ext: Some(_), .. } => 4,
            InstKind::Mimg(m) => 4 * usize::from(m.nsa),
            _ => 0,
        };
        base + ext + if self.literal.is_some() { 4 } else { 0 }
    }

    /// Opcode number within its format.
    #[must_use]
    pub fn opcode(&self) -> u16 {
        match &self.kind {
            InstKind::Sop2 { op, .. }
            | InstKind::Sopk { op, .. }
            | InstKind::Sop1 { op, .. }
            | InstKind::Sopc { op, .. }
            | InstKind::Sopp { op, .. }
            | InstKind::Vop2 { op, .. }
            | InstKind::Vop1 { op, .. }
            | InstKind::Vopc { op, .. } => u16::from(*op),
            InstKind::Smem(s) => u16::from(s.op),
            InstKind::Vop3(v) => v.op,
            InstKind::Vop3p(v) => u16::from(v.op),
            InstKind::Ds(d) => u16::from(d.op),
            InstKind::Mubuf(b) | InstKind::Mtbuf(b) => u16::from(b.op),
            InstKind::Mimg(m) => u16::from(m.op),
            InstKind::Exp(_) => 0,
        }
    }

    /// Mnemonic without encoding suffix, or `None` for an opcode missing from the tables.
    #[must_use]
    pub fn base_mnemonic(&self) -> Option<Cow<'static, str>> {
        let b = |s: Option<&'static str>| s.map(Cow::Borrowed);
        match &self.kind {
            InstKind::Sop2 { op, .. } => b(opcodes::sop2(*op)),
            InstKind::Sopk { op, .. } => b(opcodes::sopk(*op)),
            InstKind::Sop1 { op, .. } => b(opcodes::sop1(*op)),
            InstKind::Sopc { op, .. } => b(opcodes::sopc(*op)),
            InstKind::Sopp { op, .. } => b(opcodes::sopp(*op)),
            InstKind::Smem(s) => b(opcodes::smem(s.op)),
            InstKind::Vop2 { op, .. } => b(opcodes::vop2(*op)),
            InstKind::Vop1 { op, .. } => b(opcodes::vop1(*op)),
            InstKind::Vopc { op, .. } => opcodes::vopc(*op).map(Cow::Owned),
            InstKind::Vop3(v) => match vop3_class(v.op) {
                Vop3Class::Vopc(op) => opcodes::vopc(op).map(Cow::Owned),
                Vop3Class::Vop2(op) => b(opcodes::vop2(op)),
                Vop3Class::Vop1(op) => b(opcodes::vop1(op)),
                Vop3Class::Native(op) => b(opcodes::vop3_only(op)),
            },
            InstKind::Vop3p(v) => b(opcodes::vop3p(v.op)),
            InstKind::Ds(d) => b(opcodes::ds(d.op)),
            InstKind::Mubuf(m) => b(opcodes::mubuf(m.op)),
            InstKind::Mtbuf(m) => b(opcodes::mtbuf(m.op)),
            InstKind::Mimg(m) => b(opcodes::mimg(m.op)),
            InstKind::Exp(_) => Some(Cow::Borrowed("exp")),
        }
    }

    /// `true` if the opcode is in the mnemonic tables.
    #[must_use]
    pub fn is_known(&self) -> bool {
        self.base_mnemonic().is_some()
    }

    /// Printable mnemonic: VOP1/VOP2/VOPC promoted to VOP3 get an `_e64` suffix;
    /// unknown opcodes render as `<format>_op_0xNN`.
    #[must_use]
    pub fn mnemonic(&self) -> String {
        match self.base_mnemonic() {
            Some(m) => match &self.kind {
                InstKind::Vop3(v) if !matches!(vop3_class(v.op), Vop3Class::Native(_)) => {
                    format!("{m}_e64")
                }
                _ => m.into_owned(),
            },
            None => format!("{}_op_0x{:x}", self.format().name(), self.opcode()),
        }
    }
}
