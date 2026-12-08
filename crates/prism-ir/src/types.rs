// SPDX-License-Identifier: GPL-3.0-or-later
//! IR type system and the uniformity lattice (`ARCHITECTURE.md` §4.2).

use core::fmt;

/// Scalar element types. Signedness is part of the type because both DXIL
/// and SPIR-V need it at emission time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarType {
    /// Per-lane boolean.
    Bool,
    /// Signed 16-bit integer.
    I16,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer (also the canonical type of raw 32-bit registers).
    U32,
    /// Unsigned 64-bit integer.
    U64,
    /// IEEE-754 binary16.
    F16,
    /// IEEE-754 binary32.
    F32,
    /// IEEE-754 binary64.
    F64,
}

impl ScalarType {
    /// Width in bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::Bool => 1,
            Self::I16 | Self::U16 | Self::F16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
        }
    }

    /// `true` for signed and unsigned integers (not `Bool`).
    #[must_use]
    pub const fn is_int(self) -> bool {
        matches!(
            self,
            Self::I16 | Self::I32 | Self::I64 | Self::U16 | Self::U32 | Self::U64
        )
    }

    /// `true` for IEEE floating-point types.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    /// Textual name used by the printer.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "b1",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }
}

/// An IR value type.
///
/// Wave-wide lane masks are `wave_width / 32` separate `u32` words (mirroring
/// `EXEC_LO`/`EXEC_HI`). Resources are referenced through opaque [`Type::Handle`]
/// values; pointer types arrive with `prism-bindless`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Type {
    /// A scalar.
    Scalar(ScalarType),
    /// A short vector; `vec<f16, 2>` is the canonical packed type for `v_pk_*`.
    Vector {
        /// Element type.
        elem: ScalarType,
        /// Lane count, 2..=4.
        len: u8,
    },
    /// Opaque resource / sampler handle (DXIL `%dx.types.Handle`).
    Handle,
}

impl Type {
    /// `b1`.
    pub const BOOL: Self = Self::Scalar(ScalarType::Bool);
    /// `i32`.
    pub const I32: Self = Self::Scalar(ScalarType::I32);
    /// `u32`.
    pub const U32: Self = Self::Scalar(ScalarType::U32);
    /// `u64`.
    pub const U64: Self = Self::Scalar(ScalarType::U64);
    /// `f16`.
    pub const F16: Self = Self::Scalar(ScalarType::F16);
    /// `f32`.
    pub const F32: Self = Self::Scalar(ScalarType::F32);
    /// `f64`.
    pub const F64: Self = Self::Scalar(ScalarType::F64);

    /// Element (or scalar) type; `None` for handles.
    #[must_use]
    pub const fn elem(self) -> Option<ScalarType> {
        match self {
            Self::Scalar(s) | Self::Vector { elem: s, .. } => Some(s),
            Self::Handle => None,
        }
    }

    /// Total width in bits (0 for handles, which cannot be reinterpreted).
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::Scalar(s) => s.bits(),
            Self::Vector { elem, len } => elem.bits() * len as u32,
            Self::Handle => 0,
        }
    }

    /// `true` if the (element) type is an integer.
    #[must_use]
    pub const fn is_int(self) -> bool {
        matches!(self.elem(), Some(s) if s.is_int())
    }

    /// `true` if the (element) type is floating point.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self.elem(), Some(s) if s.is_float())
    }

    /// `true` for scalar `b1`.
    #[must_use]
    pub const fn is_bool(self) -> bool {
        matches!(self, Self::Scalar(ScalarType::Bool))
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(s) => f.write_str(s.name()),
            Self::Vector { elem, len } => write!(f, "vec{len}<{}>", elem.name()),
            Self::Handle => f.write_str("handle"),
        }
    }
}

/// Uniformity lattice: `Constant ⊑ Uniform ⊑ QuadUniform ⊑ Divergent`.
///
/// Lower is "more uniform". For machine-code input every SGPR-resident value
/// is seeded `Uniform`: scalar registers are shared by the whole wavefront.
// SPEC: RDNA2-ISA, §"Scalar ALU Operations" (unverified section no.) — SGPRs hold one value per wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Uniformity {
    /// Compile-time constant.
    Constant,
    /// Same value in every lane of the wave.
    Uniform,
    /// Same value in every lane of each 2×2 quad.
    QuadUniform,
    /// May differ per lane.
    Divergent,
}

impl Uniformity {
    /// Least upper bound.
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        self.max(other)
    }
}

/// Denormal handling required by the source program for one float width.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DenormMode {
    /// Either behaviour is acceptable (DXIL `"any"`).
    #[default]
    Any,
    /// Denormals are preserved (IEEE gradual underflow).
    Preserve,
    /// Denormal inputs and results are flushed to signed zero.
    FlushToZero,
}

impl DenormMode {
    /// Printer name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::Preserve => "preserve",
            Self::FlushToZero => "ftz",
        }
    }
}

/// Floating-point environment the source program assumes.
// SPEC: SPIRV-1.6, §3.31 "Execution Mode" DenormPreserve / DenormFlushToZero (unverified section no.).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FloatMode {
    /// binary32 denormal handling.
    pub f32: DenormMode,
    /// binary16 denormal handling.
    pub f16: DenormMode,
}

/// Wavefront width the program was compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WaveWidth {
    /// 32 lanes (`EXEC_LO` only).
    Wave32,
    /// 64 lanes (`EXEC_LO` + `EXEC_HI`).
    Wave64,
}

impl WaveWidth {
    /// Number of lanes.
    #[must_use]
    pub const fn lanes(self) -> u32 {
        match self {
            Self::Wave32 => 32,
            Self::Wave64 => 64,
        }
    }

    /// Number of 32-bit words in a lane mask.
    #[must_use]
    pub const fn mask_words(self) -> usize {
        match self {
            Self::Wave32 => 1,
            Self::Wave64 => 2,
        }
    }
}

impl fmt::Display for WaveWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Wave32 => "wave32",
            Self::Wave64 => "wave64",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_and_names() {
        assert_eq!(Type::F32.bits(), 32);
        assert_eq!(
            Type::Vector {
                elem: ScalarType::F16,
                len: 2
            }
            .bits(),
            32
        );
        assert_eq!(
            Type::Vector {
                elem: ScalarType::F16,
                len: 2
            }
            .to_string(),
            "vec2<f16>"
        );
        assert!(Type::U32.is_int() && !Type::U32.is_float());
        assert!(Type::BOOL.is_bool() && !Type::BOOL.is_int());
    }

    #[test]
    fn uniformity_join_is_max() {
        assert_eq!(
            Uniformity::Constant.join(Uniformity::Uniform),
            Uniformity::Uniform
        );
        assert_eq!(
            Uniformity::Divergent.join(Uniformity::Uniform),
            Uniformity::Divergent
        );
    }
}
