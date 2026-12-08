// SPDX-License-Identifier: GPL-3.0-or-later
//! RDNA 2 source/destination operand encoding.
//!
//! One 9-bit code space is shared by VOP sources (`0..=511`); scalar fields use
//! its low 8 bits (sources) or 7 bits (destinations).
// SPEC: RDNA2-ISA, §"Microcode Formats", operand encoding table for SSRC/SRC0 (unverified section no.).

use core::fmt;

/// Inline floating-point constants (codes 240..=248).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InlineFloat {
    /// 0.5
    Half,
    /// -0.5
    NegHalf,
    /// 1.0
    One,
    /// -1.0
    NegOne,
    /// 2.0
    Two,
    /// -2.0
    NegTwo,
    /// 4.0
    Four,
    /// -4.0
    NegFour,
    /// 1 / (2π)
    InvTwoPi,
}

impl InlineFloat {
    const ALL: [Self; 9] = [
        Self::Half,
        Self::NegHalf,
        Self::One,
        Self::NegOne,
        Self::Two,
        Self::NegTwo,
        Self::Four,
        Self::NegFour,
        Self::InvTwoPi,
    ];

    /// Binary32 encoding of the constant.
    #[must_use]
    pub const fn f32_bits(self) -> u32 {
        match self {
            Self::Half => 0x3F00_0000,
            Self::NegHalf => 0xBF00_0000,
            Self::One => 0x3F80_0000,
            Self::NegOne => 0xBF80_0000,
            Self::Two => 0x4000_0000,
            Self::NegTwo => 0xC000_0000,
            Self::Four => 0x4080_0000,
            Self::NegFour => 0xC080_0000,
            Self::InvTwoPi => 0x3E22_F983,
        }
    }

    const fn text(self) -> &'static str {
        match self {
            Self::Half => "0.5",
            Self::NegHalf => "-0.5",
            Self::One => "1.0",
            Self::NegOne => "-1.0",
            Self::Two => "2.0",
            Self::NegTwo => "-2.0",
            Self::Four => "4.0",
            Self::NegFour => "-4.0",
            Self::InvTwoPi => "0.15915494",
        }
    }
}

/// A decoded operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operand {
    /// `s0`..`s105`.
    Sgpr(u8),
    /// `vcc_lo` (106); with width 2 the pair `vcc`.
    VccLo,
    /// `vcc_hi` (107).
    VccHi,
    /// Trap temporaries `ttmp0`..`ttmp15` (108..=123).
    Ttmp(u8),
    /// `m0` (124).
    M0,
    /// `null` (125): reads 0, writes are discarded.
    Null,
    /// `exec_lo` (126); with width 2 the pair `exec`.
    ExecLo,
    /// `exec_hi` (127).
    ExecHi,
    /// Inline integer constant −16..=64 (128..=208).
    Int(i8),
    /// Inline float constant (240..=248).
    Float(InlineFloat),
    /// `src_shared_base` (235).
    SharedBase,
    /// `src_shared_limit` (236).
    SharedLimit,
    /// `src_private_base` (237).
    PrivateBase,
    /// `src_private_limit` (238).
    PrivateLimit,
    /// `src_pops_exiting_wave_id` (239).
    PopsExitingWaveId,
    /// DPP8 marker (233): an extension dword follows.
    Dpp8,
    /// DPP8 with fetch-inactive (234).
    Dpp8Fi,
    /// SDWA marker (249).
    Sdwa,
    /// DPP16 marker (250).
    Dpp16,
    /// `src_vccz` (251).
    Vccz,
    /// `src_execz` (252).
    Execz,
    /// `src_scc` (253).
    Scc,
    /// `src_lds_direct` (254).
    LdsDirect,
    /// 32-bit literal (255); the value is stored once per instruction.
    Literal,
    /// `v0`..`v255` (256..=511).
    Vgpr(u8),
    /// A code with no defined meaning; kept so decoding round-trips exactly.
    Reserved(u16),
}

impl Operand {
    /// Decodes a 9-bit operand code (scalar fields pass their 7/8-bit value).
    #[must_use]
    pub fn from_code(code: u16) -> Self {
        match code {
            0..=105 => Self::Sgpr(low8(code)),
            106 => Self::VccLo,
            107 => Self::VccHi,
            108..=123 => Self::Ttmp(low8(code - 108)),
            124 => Self::M0,
            125 => Self::Null,
            126 => Self::ExecLo,
            127 => Self::ExecHi,
            128..=192 => Self::Int(i8::try_from(code - 128).unwrap_or(0)),
            193..=208 => Self::Int(-i8::try_from(code - 192).unwrap_or(0)),
            233 => Self::Dpp8,
            234 => Self::Dpp8Fi,
            235 => Self::SharedBase,
            236 => Self::SharedLimit,
            237 => Self::PrivateBase,
            238 => Self::PrivateLimit,
            239 => Self::PopsExitingWaveId,
            240..=248 => Self::Float(InlineFloat::ALL[usize::from(code - 240)]),
            249 => Self::Sdwa,
            250 => Self::Dpp16,
            251 => Self::Vccz,
            252 => Self::Execz,
            253 => Self::Scc,
            254 => Self::LdsDirect,
            255 => Self::Literal,
            256..=511 => Self::Vgpr(low8(code - 256)),
            _ => Self::Reserved(code),
        }
    }

    /// Encodes the operand back to its code, or `None` if it is not representable.
    #[must_use]
    pub fn code(self) -> Option<u16> {
        Some(match self {
            Self::Sgpr(n) if n <= 105 => u16::from(n),
            Self::Sgpr(_) => return None,
            Self::VccLo => 106,
            Self::VccHi => 107,
            Self::Ttmp(n) if n <= 15 => 108 + u16::from(n),
            Self::Ttmp(_) => return None,
            Self::M0 => 124,
            Self::Null => 125,
            Self::ExecLo => 126,
            Self::ExecHi => 127,
            Self::Int(i) if (0..=64).contains(&i) => 128 + u16::try_from(i).ok()?,
            Self::Int(i) if (-16..=-1).contains(&i) => 192 + u16::try_from(-i16::from(i)).ok()?,
            Self::Int(_) => return None,
            Self::Dpp8 => 233,
            Self::Dpp8Fi => 234,
            Self::SharedBase => 235,
            Self::SharedLimit => 236,
            Self::PrivateBase => 237,
            Self::PrivateLimit => 238,
            Self::PopsExitingWaveId => 239,
            Self::Float(f) => {
                240 + u16::try_from(InlineFloat::ALL.iter().position(|x| *x == f)?).ok()?
            }
            Self::Sdwa => 249,
            Self::Dpp16 => 250,
            Self::Vccz => 251,
            Self::Execz => 252,
            Self::Scc => 253,
            Self::LdsDirect => 254,
            Self::Literal => 255,
            Self::Vgpr(n) => 256 + u16::from(n),
            Self::Reserved(c) => c,
        })
    }

    /// `true` for the DPP/SDWA markers that introduce an extension dword.
    #[must_use]
    pub const fn is_extension_marker(self) -> bool {
        matches!(self, Self::Dpp8 | Self::Dpp8Fi | Self::Sdwa | Self::Dpp16)
    }

    /// `true` for registers (SGPR, VCC, TTMP, M0, EXEC, VGPR).
    #[must_use]
    pub const fn is_register(self) -> bool {
        matches!(
            self,
            Self::Sgpr(_)
                | Self::VccLo
                | Self::VccHi
                | Self::Ttmp(_)
                | Self::M0
                | Self::ExecLo
                | Self::ExecHi
                | Self::Vgpr(_)
        )
    }

    /// Formats the operand as `width` consecutive 32-bit registers; `literal`
    /// supplies the value of [`Operand::Literal`].
    #[must_use]
    pub fn display(self, width: u8, literal: Option<u32>) -> OperandDisplay {
        OperandDisplay {
            op: self,
            width: width.max(1),
            literal,
        }
    }
}

/// Helper returned by [`Operand::display`].
#[derive(Clone, Copy, Debug)]
pub struct OperandDisplay {
    op: Operand,
    width: u8,
    literal: Option<u32>,
}

fn range(f: &mut fmt::Formatter<'_>, prefix: &str, first: u8, width: u8) -> fmt::Result {
    if width == 1 {
        write!(f, "{prefix}{first}")
    } else {
        write!(
            f,
            "{prefix}[{first}:{}]",
            u16::from(first) + u16::from(width) - 1
        )
    }
}

impl fmt::Display for OperandDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let w = self.width;
        match self.op {
            Operand::Sgpr(n) => range(f, "s", n, w),
            Operand::Vgpr(n) => range(f, "v", n, w),
            Operand::Ttmp(n) => range(f, "ttmp", n, w),
            Operand::VccLo => f.write_str(if w >= 2 { "vcc" } else { "vcc_lo" }),
            Operand::VccHi => f.write_str("vcc_hi"),
            Operand::ExecLo => f.write_str(if w >= 2 { "exec" } else { "exec_lo" }),
            Operand::ExecHi => f.write_str("exec_hi"),
            Operand::M0 => f.write_str("m0"),
            Operand::Null => f.write_str("null"),
            Operand::Int(i) => write!(f, "{i}"),
            Operand::Float(x) => f.write_str(x.text()),
            Operand::SharedBase => f.write_str("src_shared_base"),
            Operand::SharedLimit => f.write_str("src_shared_limit"),
            Operand::PrivateBase => f.write_str("src_private_base"),
            Operand::PrivateLimit => f.write_str("src_private_limit"),
            Operand::PopsExitingWaveId => f.write_str("src_pops_exiting_wave_id"),
            Operand::Dpp8 => f.write_str("<dpp8>"),
            Operand::Dpp8Fi => f.write_str("<dpp8fi>"),
            Operand::Sdwa => f.write_str("<sdwa>"),
            Operand::Dpp16 => f.write_str("<dpp16>"),
            Operand::Vccz => f.write_str("src_vccz"),
            Operand::Execz => f.write_str("src_execz"),
            Operand::Scc => f.write_str("src_scc"),
            Operand::LdsDirect => f.write_str("src_lds_direct"),
            Operand::Literal => match self.literal {
                Some(v) => write!(f, "0x{v:x}"),
                None => f.write_str("<literal>"),
            },
            Operand::Reserved(c) => write!(f, "<reserved:{c}>"),
        }
    }
}

#[allow(clippy::cast_possible_truncation)] // callers pass values already range-checked by the match arm
const fn low8(v: u16) -> u8 {
    (v & 0xFF) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_code_round_trips() {
        for code in 0..512u16 {
            assert_eq!(Operand::from_code(code).code(), Some(code), "code {code}");
        }
    }

    #[test]
    fn known_codes() {
        assert_eq!(Operand::from_code(106), Operand::VccLo);
        assert_eq!(Operand::from_code(128), Operand::Int(0));
        assert_eq!(Operand::from_code(192), Operand::Int(64));
        assert_eq!(Operand::from_code(193), Operand::Int(-1));
        assert_eq!(Operand::from_code(208), Operand::Int(-16));
        assert_eq!(Operand::from_code(242), Operand::Float(InlineFloat::One));
        assert_eq!(Operand::from_code(257), Operand::Vgpr(1));
        assert_eq!(Operand::Sgpr(4).display(2, None).to_string(), "s[4:5]");
        assert_eq!(Operand::VccLo.display(2, None).to_string(), "vcc");
        assert_eq!(
            Operand::Literal.display(1, Some(0x3f80_0000)).to_string(),
            "0x3f800000"
        );
    }
}
