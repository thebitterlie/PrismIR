// SPDX-License-Identifier: GPL-3.0-or-later
//! Instruction set of `prism-ir` (`ARCHITECTURE.md` §4.4).
//!
//! Milestone 1 implements the subset required to lift RDNA 2 ALU and wave
//! code. Everything the lifter does not model yet is carried as an opaque
//! [`Opcode::Machine`] instruction with exact register def/use, so lifting is
//! total and later milestones can replace opaque operations incrementally.

use core::fmt;
use std::borrow::Cow;

use crate::function::{BlockId, ValueId};
use crate::types::{ScalarType, Type, WaveWidth};

/// A compile-time constant. Floats are stored as raw bits so constants are
/// `Eq`/`Hash` and never depend on host floating-point behaviour (`CONTRIBUTING.md` §6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstValue {
    /// `b1`.
    Bool(bool),
    /// `u32`.
    U32(u32),
    /// `u64`.
    U64(u64),
    /// `f16` bit pattern.
    F16(u16),
    /// `f32` bit pattern.
    F32(u32),
}

impl ConstValue {
    /// Type of the constant.
    #[must_use]
    pub const fn ty(self) -> Type {
        match self {
            Self::Bool(_) => Type::BOOL,
            Self::U32(_) => Type::U32,
            Self::U64(_) => Type::U64,
            Self::F16(_) => Type::F16,
            Self::F32(_) => Type::F32,
        }
    }
}

impl fmt::Display for ConstValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Bool(b) => write!(f, "{b}"),
            Self::U32(v) if v < 0x1_0000 => write!(f, "{v}"),
            Self::U32(v) => write!(f, "0x{v:08x}"),
            Self::U64(v) => write!(f, "0x{v:016x}"),
            Self::F16(bits) => write!(f, "f16:0x{bits:04x}"),
            Self::F32(bits) => write!(f, "{:?} (0x{bits:08x})", f32::from_bits(bits)),
        }
    }
}

/// Integer comparison predicates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntCC {
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// signed `<`
    Slt,
    /// signed `<=`
    Sle,
    /// signed `>`
    Sgt,
    /// signed `>=`
    Sge,
    /// unsigned `<`
    Ult,
    /// unsigned `<=`
    Ule,
    /// unsigned `>`
    Ugt,
    /// unsigned `>=`
    Uge,
}

impl IntCC {
    /// Printer name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Slt => "slt",
            Self::Sle => "sle",
            Self::Sgt => "sgt",
            Self::Sge => "sge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
        }
    }
}

/// Floating-point comparison predicates (ordered `o*`, unordered `u*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatCC {
    /// Always false.
    False,
    /// Ordered and equal.
    Oeq,
    /// Ordered and greater.
    Ogt,
    /// Ordered and greater or equal.
    Oge,
    /// Ordered and less.
    Olt,
    /// Ordered and less or equal.
    Ole,
    /// Ordered and not equal.
    One,
    /// Both operands are not NaN.
    Ord,
    /// Unordered or equal.
    Ueq,
    /// Unordered or greater.
    Ugt,
    /// Unordered or greater or equal.
    Uge,
    /// Unordered or less.
    Ult,
    /// Unordered or less or equal.
    Ule,
    /// Unordered or not equal.
    Une,
    /// Either operand is NaN.
    Uno,
    /// Always true.
    True,
}

impl FloatCC {
    /// Printer name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::False => "false",
            Self::Oeq => "oeq",
            Self::Ogt => "ogt",
            Self::Oge => "oge",
            Self::Olt => "olt",
            Self::Ole => "ole",
            Self::One => "one",
            Self::Ord => "ord",
            Self::Ueq => "ueq",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Une => "une",
            Self::Uno => "uno",
            Self::True => "true",
        }
    }
}

/// Output modifier (`omod`) applied after the operation, before `clamp`.
// SPEC: RDNA2-ISA, §"VOP3" output modifiers (unverified section no.).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Omod {
    /// No scaling.
    #[default]
    None,
    /// Multiply by 2.
    Mul2,
    /// Multiply by 4.
    Mul4,
    /// Divide by 2.
    Div2,
}

/// IEEE-754 modifier flags carried by float instructions (`ARCHITECTURE.md` §4.4).
///
/// `abs`/`neg` are per-operand bit masks (bit *i* = operand *i*) and stay as
/// source modifiers until the backend. `clamp` is the ISA output clamp to
/// `[0, 1]` **with NaN → 0**, which differs from SPIR-V `FClamp`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FloatFlags {
    /// Per-operand absolute-value input modifier.
    pub abs: u8,
    /// Per-operand negation input modifier (applied after `abs`).
    pub neg: u8,
    /// Clamp the result to `[0, 1]` (NaN → 0).
    pub clamp: bool,
    /// Output scaling.
    pub omod: Omod,
}

impl FloatFlags {
    /// No modifiers.
    pub const NONE: Self = Self {
        abs: 0,
        neg: 0,
        clamp: false,
        omod: Omod::None,
    };

    /// `true` if no modifier is set.
    #[must_use]
    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }
}

/// An opaque machine operation carried through the IR unchanged.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MachineOp {
    /// Source mnemonic, e.g. `buffer_load_dword`.
    pub mnemonic: Box<str>,
    /// Memory, synchronisation or other observable effects: never removed or reordered.
    pub side_effects: bool,
}

/// Rounding of a float-to-float conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rounding {
    /// Round to nearest, ties to even.
    Rte,
    /// Round toward zero (`v_cvt_pkrtz_f16_f32`).
    Rtz,
}

/// Texture sampling variants (`ARCHITECTURE.md` §5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleKind {
    /// Implicit LOD from screen-space derivatives.
    Implicit,
    /// Implicit LOD plus bias: extra `f32 bias`.
    Bias,
    /// Explicit LOD: extra `f32 lod`.
    Level,
    /// Explicit gradients: extra `ddx[dims]`, `ddy[dims]`.
    Grad,
    /// Depth compare with implicit LOD: extra `f32 reference`.
    Cmp,
    /// Depth compare at LOD 0: extra `f32 reference`.
    CmpLevelZero,
    /// Depth compare with explicit gradients: extra `f32 reference`, `ddx[dims]`, `ddy[dims]`.
    CmpGrad,
}

impl SampleKind {
    /// `true` if the LOD is derived from implicit screen-space derivatives.
    #[must_use]
    pub const fn uses_implicit_derivatives(self) -> bool {
        matches!(self, Self::Implicit | Self::Bias | Self::Cmp)
    }

    /// Number of extra `f32` operands after the coordinates.
    #[must_use]
    pub const fn extra_operands(self, dims: u8) -> usize {
        let d = dims as usize;
        match self {
            Self::Implicit => 0,
            Self::Bias | Self::Level | Self::Cmp | Self::CmpLevelZero => 1,
            Self::Grad => 2 * d,
            Self::CmpGrad => 1 + 2 * d,
        }
    }

    /// Printer name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Implicit => "implicit",
            Self::Bias => "bias",
            Self::Level => "level",
            Self::Grad => "grad",
            Self::Cmp => "cmp",
            Self::CmpLevelZero => "cmp_lz",
            Self::CmpGrad => "cmp_grad",
        }
    }
}

/// Resource class of a handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceClass {
    /// Shader resource view (read-only texture/buffer).
    Srv,
    /// Unordered access view.
    Uav,
    /// Constant buffer.
    Cbv,
    /// Sampler.
    Sampler,
}

impl ResourceClass {
    /// From the DXIL encoding (0 = SRV, 1 = UAV, 2 = CBV, 3 = sampler).
    #[must_use]
    pub const fn from_dxil(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Srv),
            1 => Some(Self::Uav),
            2 => Some(Self::Cbv),
            3 => Some(Self::Sampler),
            _ => None,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Srv => "srv",
            Self::Uav => "uav",
            Self::Cbv => "cbv",
            Self::Sampler => "sampler",
        }
    }
}

/// Reduction operators of wave/subgroup reductions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    /// Wrapping integer add.
    IAdd,
    /// Unsigned minimum.
    UMin,
    /// Unsigned maximum.
    UMax,
    /// Signed minimum.
    IMin,
    /// Signed maximum.
    IMax,
    /// Bitwise and.
    And,
    /// Bitwise or.
    Or,
    /// Bitwise xor.
    Xor,
    /// Float add (association order is implementation-defined).
    FAdd,
    /// Float `minNum`.
    FMin,
    /// Float `maxNum`.
    FMax,
}

impl ReduceOp {
    /// Printer name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::IAdd => "iadd",
            Self::UMin => "umin",
            Self::UMax => "umax",
            Self::IMin => "imin",
            Self::IMax => "imax",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::FAdd => "fadd",
            Self::FMin => "fmin",
            Self::FMax => "fmax",
        }
    }

    /// `true` for float reductions.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::FAdd | Self::FMin | Self::FMax)
    }
}

/// IR operations.
///
/// Semantics are defined per variant; signatures are enforced by
/// [`check_signature`] and therefore by [`crate::verify()`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Opcode {
    /// Constant value: `() -> T`.
    Const(ConstValue),
    /// Undefined value (read of a register that has no definition on some path): `() -> T`.
    Undef,

    /// Wrapping integer add: `(T, T) -> T`.
    IAdd,
    /// Wrapping integer subtract: `(T, T) -> T`.
    ISub,
    /// Low half of the integer product: `(T, T) -> T`.
    IMul,
    /// High half of the unsigned product: `(T, T) -> T`.
    IMulHiU,
    /// High half of the signed product: `(T, T) -> T`.
    IMulHiS,
    /// Signed minimum on the bit pattern: `(T, T) -> T`.
    IMin,
    /// Signed maximum on the bit pattern: `(T, T) -> T`.
    IMax,
    /// Unsigned minimum: `(T, T) -> T`.
    UMin,
    /// Unsigned maximum: `(T, T) -> T`.
    UMax,
    /// Bitwise/logical AND: `(T, T) -> T`, `T` integer or `b1`.
    And,
    /// Bitwise/logical OR.
    Or,
    /// Bitwise/logical XOR.
    Xor,
    /// Bitwise/logical NOT: `(T) -> T`.
    Not,
    /// Shift left; the amount is taken modulo the bit width (hardware semantics).
    // SPEC: RDNA2-ISA, §"S_LSHL_B32" / §"V_LSHLREV_B32" (unverified section no.) — shift amount masked to log2(width) bits.
    Shl,
    /// Logical shift right; amount modulo bit width.
    LShr,
    /// Arithmetic shift right; amount modulo bit width.
    AShr,
    /// Add with carry: `(T, T[, b1 carry_in]) -> (T, b1 carry_out)`.
    IAddCarry,
    /// Subtract with borrow: `(T, T[, b1 borrow_in]) -> (T, b1 borrow_out)`.
    ISubBorrow,
    /// Unsigned bit-field extract: `(T value, u32 offset, u32 width) -> T`.
    UBfe,
    /// Signed bit-field extract: `(T value, u32 offset, u32 width) -> T`.
    SBfe,
    /// Bit-field insert `(mask & a) | (!mask & b)`: `(T mask, T a, T b) -> T`.
    Bfi,
    /// Population count: `(T) -> u32`.
    BitCount,
    /// Bit reversal: `(T) -> T`.
    BitReverse,

    /// IEEE add.
    FAdd,
    /// IEEE subtract.
    FSub,
    /// IEEE multiply.
    FMul,
    /// DX9 "legacy" multiply: `±0 × x = +0` for every `x`, including Inf and NaN.
    // SPEC: RDNA2-ISA, §"VOP2 Instructions" V_MUL_LEGACY_F32 (unverified section no.).
    FMulLegacy,
    /// IEEE-754-2008 `minNum`: a NaN operand yields the other operand.
    // SPEC: RDNA2-ISA, §"VOP2 Instructions" V_MIN_F32, IEEE mode (unverified section no.).
    FMin,
    /// IEEE-754-2008 `maxNum`: a NaN operand yields the other operand.
    FMax,
    /// Fused multiply-add (single rounding): `(a, b, c) -> a*b + c`.
    Fma,
    /// Unfused multiply-add (product rounded, then sum rounded).
    FMad,
    /// NaN-aware median of three.
    FMed3,
    /// Reciprocal (hardware approximation, ≤ 1 ULP).
    FRcp,
    /// Reciprocal square root (hardware approximation; `rsq(0) = +Inf`).
    FRsq,
    /// Square root.
    FSqrt,
    /// Base-2 exponential.
    FExp2,
    /// Base-2 logarithm.
    FLog2,
    /// Round toward −∞.
    FFloor,
    /// Round toward +∞.
    FCeil,
    /// Round toward zero.
    FTrunc,
    /// `x - floor(x)`.
    FFract,
    /// Round to nearest even.
    FRoundEven,
    /// IEEE divide.
    FDiv,
    /// Absolute value.
    FAbs,
    /// Clamp to `[0, 1]`; NaN → 0 (DXIL `Saturate`, ISA output clamp).
    // SPEC: DXIL, §"Saturate" — NaN input returns 0 (unverified section no.).
    FSaturate,
    /// Sine of an angle in radians.
    FSin,
    /// Cosine of an angle in radians.
    FCos,
    /// Float-to-float conversion with explicit rounding (`f16 ⇄ f32 ⇄ f64`).
    FCvt(Rounding),
    /// Flush a denormal to signed zero; other values (incl. NaN/Inf) pass through.
    FFlushDenorm,
    /// Coarse screen-space derivative along x (one value per 2×2 quad).
    DdxCoarse,
    /// Coarse screen-space derivative along y.
    DdyCoarse,
    /// Fine screen-space derivative along x (per pixel row of the quad).
    DdxFine,
    /// Fine screen-space derivative along y.
    DdyFine,

    /// Integer comparison: `(T, T) -> b1`.
    ICmp(IntCC),
    /// Float comparison: `(T, T) -> b1`.
    FCmp(FloatCC),
    /// Lane-wise select: `(b1, T, T) -> T`.
    Select,
    /// Reinterpret bits: `(A) -> B` with equal widths.
    Bitcast,
    /// Float to signed integer (round toward zero).
    F2I,
    /// Float to unsigned integer (round toward zero).
    F2U,
    /// Signed integer to float.
    I2F,
    /// Unsigned integer to float.
    U2F,

    /// Wave ballot over active lanes: `(b1, exec words…) -> mask words…`.
    /// Lanes inactive in the given EXEC contribute 0.
    Ballot,
    /// Test this lane's bit of a mask: `(mask words…) -> b1`.
    LaneBit,
    /// Predicated write: `(exec words…, new, old) -> T`, per lane `exec ? new : old`.
    /// This is how a VALU write under a partial EXEC is expressed in SSA.
    LaneMerge,
    /// Read one lane (ignores EXEC): `(T value, u32 lane) -> T` (uniform result).
    // SPEC: RDNA2-ISA, §"V_READLANE_B32" (unverified section no.).
    ReadLane,
    /// Read the first active lane: `(T value, exec words…) -> T`.
    ReadFirstLane,
    /// Write one lane (ignores EXEC): `(T old, T value, u32 lane) -> T`.
    WriteLane,
    /// `acc + popcount(mask & ((1 << min(lane, 32)) - 1))`: `(u32 mask, u32 acc) -> u32`.
    // SPEC: RDNA2-ISA, §"V_MBCNT_LO_U32_B32" (unverified section no.).
    MbcntLo,
    /// `acc + popcount(mask & ((1 << max(lane - 32, 0)) - 1))`: `(u32 mask, u32 acc) -> u32`.
    MbcntHi,

    /// Conditional discard with demote-to-helper semantics: `(b1) -> ()`.
    /// The lane stops writing outputs but keeps participating in derivatives.
    Discard,
    /// Read a stage input: `() -> T`.
    LoadInput {
        /// Signature element id.
        sig: u32,
        /// Row within the element.
        row: u32,
        /// Component.
        col: u8,
    },
    /// Write a stage output: `(T) -> ()`.
    StoreOutput {
        /// Signature element id.
        sig: u32,
        /// Row within the element.
        row: u32,
        /// Component.
        col: u8,
    },
    /// Bind a resource from a declared range: `(u32 index) -> handle`.
    CreateHandle {
        /// Resource class.
        class: ResourceClass,
        /// Range id.
        range: u32,
        /// The index may differ between lanes (`NonUniformResourceIndex`).
        non_uniform: bool,
    },
    /// SM 6.6 dynamic resource from the descriptor heap: `(u32 heap index) -> handle`.
    CreateHandleFromHeap {
        /// Index into the sampler heap instead of the resource heap.
        sampler: bool,
        /// The index may differ between lanes.
        non_uniform: bool,
    },
    /// Scalar (wave-uniform) memory load of `dwords` dwords: `(u32 base_lo, u32 base_hi[, u32 soffset]) -> dwords × u32`.
    /// Used for RDNA descriptor-table fetches (`s_load_dwordx4/x8`).
    ScalarLoad {
        /// Number of dwords loaded (1..=16).
        dwords: u8,
        /// Immediate byte offset.
        offset: u32,
    },
    /// Whole-quad mode of a 32-bit mask word: each 4-bit nibble becomes `0xF` if any bit is set.
    // SPEC: RDNA2-ISA, §"S_WQM_B64" (unverified section no.).
    Wqm,
    /// Index of the lowest set bit, `0xFFFF_FFFF` for zero: `(T) -> u32`.
    FindLsb,

    /// Logical-wave `ds_swizzle_b32`: `(T) -> T`; lane groups of 32 (bit-mask mode) or quads (quad-perm mode).
    /// Source lanes are read regardless of EXEC.
    // SPEC: RDNA2-ISA, §"DS_SWIZZLE_B32" offset encoding (unverified section no.).
    WaveSwizzle {
        /// 16-bit swizzle pattern (`offset1:offset0`).
        pattern: u16,
    },
    /// Logical-wave `v_permlane16_b32`: `(T value, u32 sel_lo, u32 sel_hi) -> T`; per row of 16 lanes,
    /// lane *i* reads lane `sel[i]` (4-bit selects, lanes 0–7 from `sel_lo`, 8–15 from `sel_hi`).
    // SPEC: RDNA2-ISA, §"V_PERMLANE16_B32" (unverified section no.).
    WavePermlane16,
    /// Logical-wave reduction over active lanes: `(T, exec words…) -> T` (uniform).
    WaveReduce(ReduceOp),

    /// Physical subgroup: `SubgroupLocalInvocationId` — `() -> u32`.
    // SPEC: VK-1.3, §"Built-In Variables" SubgroupLocalInvocationId; SPIRV-1.6, §3.32.24 "Non-Uniform Instructions" (unverified section no.).
    SgInvocationId,
    /// Physical subgroup ballot over all invocations: `(b1) -> wave words` (`OpGroupNonUniformBallot`).
    SgBallot,
    /// Physical subgroup shuffle: `(T value, u32 index) -> T` (`OpGroupNonUniformShuffle`).
    SgShuffle,
    /// Physical subgroup reduction over all invocations: `(T) -> T` (`OpGroupNonUniform*` `Reduce`).
    SgReduce(ReduceOp),
    /// Legacy 16-byte constant-buffer row load: `(handle, u32 row) -> 4 × elem`.
    CBufferLoad {
        /// Element type of the row.
        elem: ScalarType,
    },
    /// Texture sample: `(handle tex, handle sampler, f32 coords[dims], extras…) -> (4 × f32, u32 status)`.
    Sample {
        /// Variant.
        kind: SampleKind,
        /// Number of coordinates (1..=4).
        dims: u8,
    },
    /// Buffer load: `(handle, u32 index, u32 offset) -> (4 × elem, u32 status)`.
    BufferLoad {
        /// Element type.
        elem: ScalarType,
    },
    /// Buffer store: `(handle, u32 index, u32 offset, 4 × elem) -> ()`.
    BufferStore {
        /// Element type.
        elem: ScalarType,
        /// Component write mask.
        mask: u8,
    },

    /// Opaque machine operation with exact register def/use.
    Machine(MachineOp),
}

impl Opcode {
    /// Printer name.
    #[must_use]
    pub fn name(&self) -> Cow<'static, str> {
        let s = match self {
            Self::Const(_) => "const",
            Self::Undef => "undef",
            Self::IAdd => "iadd",
            Self::ISub => "isub",
            Self::IMul => "imul",
            Self::IMulHiU => "imul_hi.u",
            Self::IMulHiS => "imul_hi.s",
            Self::IMin => "imin",
            Self::IMax => "imax",
            Self::UMin => "umin",
            Self::UMax => "umax",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Not => "not",
            Self::Shl => "shl",
            Self::LShr => "lshr",
            Self::AShr => "ashr",
            Self::IAddCarry => "iadd_carry",
            Self::ISubBorrow => "isub_borrow",
            Self::UBfe => "ubfe",
            Self::SBfe => "sbfe",
            Self::Bfi => "bfi",
            Self::BitCount => "bitcount",
            Self::BitReverse => "bitreverse",
            Self::FAdd => "fadd",
            Self::FSub => "fsub",
            Self::FMul => "fmul",
            Self::FMulLegacy => "fmul.legacy",
            Self::FMin => "fmin",
            Self::FMax => "fmax",
            Self::Fma => "fma",
            Self::FMad => "fmad",
            Self::FMed3 => "fmed3",
            Self::FRcp => "frcp",
            Self::FRsq => "frsq",
            Self::FSqrt => "fsqrt",
            Self::FExp2 => "fexp2",
            Self::FLog2 => "flog2",
            Self::FFloor => "ffloor",
            Self::FCeil => "fceil",
            Self::FTrunc => "ftrunc",
            Self::FFract => "ffract",
            Self::FRoundEven => "fround_even",
            Self::FDiv => "fdiv",
            Self::FAbs => "fabs",
            Self::FSaturate => "fsaturate",
            Self::FSin => "fsin",
            Self::FCos => "fcos",
            Self::FCvt(Rounding::Rte) => "fcvt.rte",
            Self::FCvt(Rounding::Rtz) => "fcvt.rtz",
            Self::FFlushDenorm => "fflush_denorm",
            Self::DdxCoarse => "ddx.coarse",
            Self::DdyCoarse => "ddy.coarse",
            Self::DdxFine => "ddx.fine",
            Self::DdyFine => "ddy.fine",
            Self::Discard => "discard",
            Self::LoadInput { sig, row, col } => {
                return Cow::Owned(format!("load_input[{sig},{row},{col}]"))
            }
            Self::StoreOutput { sig, row, col } => {
                return Cow::Owned(format!("store_output[{sig},{row},{col}]"))
            }
            Self::CreateHandle {
                class,
                range,
                non_uniform,
            } => {
                let nu = if *non_uniform { ",non_uniform" } else { "" };
                return Cow::Owned(format!("create_handle[{},{range}{nu}]", class.name()));
            }
            Self::CreateHandleFromHeap {
                sampler,
                non_uniform,
            } => {
                let heap = if *sampler { "sampler" } else { "resource" };
                let nu = if *non_uniform { ",non_uniform" } else { "" };
                return Cow::Owned(format!("create_handle_from_heap[{heap}{nu}]"));
            }
            Self::ScalarLoad { dwords, offset } => {
                return Cow::Owned(format!("scalar_load.x{dwords}[+0x{offset:x}]"))
            }
            Self::Wqm => "wqm",
            Self::FindLsb => "find_lsb",
            Self::WaveSwizzle { pattern } => {
                return Cow::Owned(format!("wave.swizzle[0x{pattern:04x}]"))
            }
            Self::WavePermlane16 => "wave.permlane16",
            Self::WaveReduce(op) => return Cow::Owned(format!("wave.reduce.{}", op.name())),
            Self::SgInvocationId => "subgroup.invocation_id",
            Self::SgBallot => "subgroup.ballot",
            Self::SgShuffle => "subgroup.shuffle",
            Self::SgReduce(op) => return Cow::Owned(format!("subgroup.reduce.{}", op.name())),
            Self::CBufferLoad { elem } => {
                return Cow::Owned(format!("cbuffer_load.{}", elem.name()))
            }
            Self::Sample { kind, dims } => {
                return Cow::Owned(format!("sample.{}[{dims}]", kind.name()))
            }
            Self::BufferLoad { elem } => return Cow::Owned(format!("buffer_load.{}", elem.name())),
            Self::BufferStore { elem, mask } => {
                return Cow::Owned(format!("buffer_store.{}[mask=0x{mask:x}]", elem.name()))
            }
            Self::ICmp(cc) => return Cow::Owned(format!("icmp.{}", cc.name())),
            Self::FCmp(cc) => return Cow::Owned(format!("fcmp.{}", cc.name())),
            Self::Select => "select",
            Self::Bitcast => "bitcast",
            Self::F2I => "f2i",
            Self::F2U => "f2u",
            Self::I2F => "i2f",
            Self::U2F => "u2f",
            Self::Ballot => "ballot",
            Self::LaneBit => "lane_bit",
            Self::LaneMerge => "lane_merge",
            Self::ReadLane => "readlane",
            Self::ReadFirstLane => "readfirstlane",
            Self::WriteLane => "writelane",
            Self::MbcntLo => "mbcnt.lo",
            Self::MbcntHi => "mbcnt.hi",
            Self::Machine(m) => return Cow::Owned(format!("isa.{}", m.mnemonic)),
        };
        Cow::Borrowed(s)
    }

    /// `true` if the operation must never be removed or reordered.
    #[must_use]
    pub fn has_side_effects(&self) -> bool {
        match self {
            Self::Machine(m) => m.side_effects,
            Self::Discard | Self::StoreOutput { .. } | Self::BufferStore { .. } => true,
            _ => false,
        }
    }

    /// `true` for operations whose result depends on neighbouring lanes of the 2×2 quad.
    #[must_use]
    pub fn uses_implicit_derivatives(&self) -> bool {
        match self {
            Self::DdxCoarse | Self::DdyCoarse | Self::DdxFine | Self::DdyFine => true,
            Self::Sample { kind, .. } => kind.uses_implicit_derivatives(),
            _ => false,
        }
    }

    /// `true` if the operation is sensitive to the float modifier flags.
    #[must_use]
    pub fn is_float_op(&self) -> bool {
        matches!(
            self,
            Self::FAdd
                | Self::FSub
                | Self::FMul
                | Self::FMulLegacy
                | Self::FMin
                | Self::FMax
                | Self::Fma
                | Self::FMad
                | Self::FMed3
                | Self::FRcp
                | Self::FRsq
                | Self::FSqrt
                | Self::FExp2
                | Self::FLog2
                | Self::FFloor
                | Self::FCeil
                | Self::FTrunc
                | Self::FFract
                | Self::FRoundEven
                | Self::FDiv
                | Self::FAbs
                | Self::FSaturate
                | Self::FSin
                | Self::FCos
                | Self::FCmp(_)
        )
    }
}

/// Where an instruction came from in the source binary.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Origin {
    /// Byte offset of the source instruction.
    pub offset: u32,
    /// Disassembly of the source instruction.
    pub text: Box<str>,
}

/// An instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstData {
    /// Operation.
    pub op: Opcode,
    /// Operands.
    pub args: Vec<ValueId>,
    /// Results (SSA values defined by this instruction).
    pub results: Vec<ValueId>,
    /// Float modifiers (must be [`FloatFlags::NONE`] for non-float ops).
    pub flags: FloatFlags,
    /// Source location, if lifted from machine code.
    pub origin: Option<Origin>,
}

/// A branch target with its block arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCall {
    /// Target block.
    pub block: BlockId,
    /// Arguments bound to the target's block parameters.
    pub args: Vec<ValueId>,
}

impl BlockCall {
    /// Branch to `block` with no arguments.
    #[must_use]
    pub const fn new(block: BlockId) -> Self {
        Self {
            block,
            args: Vec::new(),
        }
    }
}

/// Provenance of a conditional branch, used by the structuriser.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BranchKind {
    /// Scalar (wave-uniform) condition.
    Uniform,
    /// Taken when no lane is active (`s_cbranch_execz`).
    ExecZero,
    /// Taken while some lane is active (`s_cbranch_execnz`).
    ExecNonZero,
}

/// Block terminator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Terminator {
    /// Unconditional branch.
    Br(BlockCall),
    /// Two-way branch on a `b1` condition.
    BrIf {
        /// Condition.
        cond: ValueId,
        /// Taken when `cond` is true.
        then_dest: BlockCall,
        /// Taken when `cond` is false.
        else_dest: BlockCall,
        /// Provenance.
        kind: BranchKind,
    },
    /// End of program.
    Return,
    /// Control never reaches this point (or leaves through an unsupported indirect jump).
    Unreachable,
}

impl Terminator {
    /// Branch destinations in slot order (`then` = slot 0, `else` = slot 1).
    #[must_use]
    pub fn dests(&self) -> Vec<&BlockCall> {
        match self {
            Self::Br(c) => vec![c],
            Self::BrIf {
                then_dest,
                else_dest,
                ..
            } => vec![then_dest, else_dest],
            Self::Return | Self::Unreachable => Vec::new(),
        }
    }

    /// Mutable access to the destination in `slot`.
    pub fn dest_mut(&mut self, slot: usize) -> Option<&mut BlockCall> {
        match (self, slot) {
            (Self::Br(c), 0) => Some(c),
            (Self::BrIf { then_dest, .. }, 0) => Some(then_dest),
            (Self::BrIf { else_dest, .. }, 1) => Some(else_dest),
            _ => None,
        }
    }

    /// Every value used by the terminator (condition first, then arguments).
    #[must_use]
    pub fn uses(&self) -> Vec<ValueId> {
        let mut out = Vec::new();
        if let Self::BrIf { cond, .. } = self {
            out.push(*cond);
        }
        for d in self.dests() {
            out.extend_from_slice(&d.args);
        }
        out
    }

    /// Applies `f` to every used value.
    pub fn map_uses(&mut self, mut f: impl FnMut(ValueId) -> ValueId) {
        match self {
            Self::Br(c) => c.args.iter_mut().for_each(|a| *a = f(*a)),
            Self::BrIf {
                cond,
                then_dest,
                else_dest,
                ..
            } => {
                *cond = f(*cond);
                then_dest.args.iter_mut().for_each(|a| *a = f(*a));
                else_dest.args.iter_mut().for_each(|a| *a = f(*a));
            }
            Self::Return | Self::Unreachable => {}
        }
    }
}

fn list(tys: &[Type]) -> String {
    tys.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Checks operand and result types of `op` (see each [`Opcode`] variant).
///
/// # Errors
/// Returns a description of the first violated rule.
#[allow(clippy::too_many_lines)] // one arm per opcode class keeps the rules auditable in one place
pub fn check_signature(
    op: &Opcode,
    args: &[Type],
    results: &[Type],
    wave: WaveWidth,
) -> Result<(), String> {
    let w = wave.mask_words();
    let count = |na: usize, nr: usize| -> Result<(), String> {
        if args.len() != na {
            return Err(format!("expected {na} operand(s), found {}", args.len()));
        }
        if results.len() != nr {
            return Err(format!("expected {nr} result(s), found {}", results.len()));
        }
        Ok(())
    };
    let same = |tys: &[Type]| -> Result<Type, String> {
        let first = *tys.first().ok_or_else(|| "missing operand".to_owned())?;
        if tys.iter().all(|t| *t == first) {
            Ok(first)
        } else {
            Err(format!("operand types differ: ({})", list(tys)))
        }
    };
    let eq = |found: Type, expected: Type| -> Result<(), String> {
        if found == expected {
            Ok(())
        } else {
            Err(format!("expected {expected}, found {found}"))
        }
    };
    let is = |t: Type, ok: bool, what: &str| -> Result<(), String> {
        if ok {
            Ok(())
        } else {
            Err(format!("expected {what} type, found {t}"))
        }
    };
    let words = |tys: &[Type]| -> Result<(), String> {
        match tys.iter().find(|t| **t != Type::U32) {
            None => Ok(()),
            Some(t) => Err(format!("mask words must be u32, found {t}")),
        }
    };

    match op {
        Opcode::Const(c) => {
            count(0, 1)?;
            eq(results[0], c.ty())
        }
        Opcode::Undef => count(0, 1),
        Opcode::IAdd
        | Opcode::ISub
        | Opcode::IMul
        | Opcode::IMulHiU
        | Opcode::IMulHiS
        | Opcode::IMin
        | Opcode::IMax
        | Opcode::UMin
        | Opcode::UMax
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr => {
            count(2, 1)?;
            let t = same(args)?;
            is(t, t.is_int(), "integer")?;
            eq(results[0], t)
        }
        Opcode::And | Opcode::Or | Opcode::Xor => {
            count(2, 1)?;
            let t = same(args)?;
            is(t, t.is_int() || t.is_bool(), "integer or b1")?;
            eq(results[0], t)
        }
        Opcode::Not => {
            count(1, 1)?;
            is(
                args[0],
                args[0].is_int() || args[0].is_bool(),
                "integer or b1",
            )?;
            eq(results[0], args[0])
        }
        Opcode::BitReverse => {
            count(1, 1)?;
            is(args[0], args[0].is_int(), "integer")?;
            eq(results[0], args[0])
        }
        Opcode::BitCount => {
            count(1, 1)?;
            is(args[0], args[0].is_int(), "integer")?;
            eq(results[0], Type::U32)
        }
        Opcode::IAddCarry | Opcode::ISubBorrow => {
            if args.len() == 3 {
                eq(args[2], Type::BOOL)?;
            } else if args.len() != 2 {
                return Err(format!("expected 2 or 3 operands, found {}", args.len()));
            }
            if results.len() != 2 {
                return Err(format!("expected 2 results, found {}", results.len()));
            }
            let t = same(&args[..2])?;
            is(t, t.is_int(), "integer")?;
            eq(results[0], t)?;
            eq(results[1], Type::BOOL)
        }
        Opcode::UBfe | Opcode::SBfe => {
            count(3, 1)?;
            is(args[0], args[0].is_int(), "integer")?;
            eq(args[1], Type::U32)?;
            eq(args[2], Type::U32)?;
            eq(results[0], args[0])
        }
        Opcode::Bfi => {
            count(3, 1)?;
            let t = same(args)?;
            is(t, t.is_int(), "integer")?;
            eq(results[0], t)
        }
        Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FMulLegacy
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FDiv => {
            count(2, 1)?;
            let t = same(args)?;
            is(t, t.is_float(), "float")?;
            eq(results[0], t)
        }
        Opcode::Fma | Opcode::FMad | Opcode::FMed3 => {
            count(3, 1)?;
            let t = same(args)?;
            is(t, t.is_float(), "float")?;
            eq(results[0], t)
        }
        Opcode::FRcp
        | Opcode::FRsq
        | Opcode::FSqrt
        | Opcode::FExp2
        | Opcode::FLog2
        | Opcode::FFloor
        | Opcode::FCeil
        | Opcode::FTrunc
        | Opcode::FFract
        | Opcode::FRoundEven
        | Opcode::FAbs
        | Opcode::FSaturate
        | Opcode::FSin
        | Opcode::FCos
        | Opcode::FFlushDenorm
        | Opcode::DdxCoarse
        | Opcode::DdyCoarse
        | Opcode::DdxFine
        | Opcode::DdyFine => {
            count(1, 1)?;
            is(args[0], args[0].is_float(), "float")?;
            eq(results[0], args[0])
        }
        Opcode::ICmp(_) => {
            count(2, 1)?;
            let t = same(args)?;
            is(t, t.is_int(), "integer")?;
            eq(results[0], Type::BOOL)
        }
        Opcode::FCmp(_) => {
            count(2, 1)?;
            let t = same(args)?;
            is(t, t.is_float(), "float")?;
            eq(results[0], Type::BOOL)
        }
        Opcode::Select => {
            count(3, 1)?;
            eq(args[0], Type::BOOL)?;
            eq(args[2], args[1])?;
            eq(results[0], args[1])
        }
        Opcode::Bitcast => {
            count(1, 1)?;
            if args[0].bits() == results[0].bits() {
                Ok(())
            } else {
                Err(format!(
                    "bitcast changes width: {} -> {}",
                    args[0], results[0]
                ))
            }
        }
        Opcode::F2I | Opcode::F2U => {
            count(1, 1)?;
            is(args[0], args[0].is_float(), "float")?;
            is(results[0], results[0].is_int(), "integer")
        }
        Opcode::I2F | Opcode::U2F => {
            count(1, 1)?;
            is(args[0], args[0].is_int(), "integer")?;
            is(results[0], results[0].is_float(), "float")
        }
        Opcode::Ballot => {
            count(1 + w, w)?;
            eq(args[0], Type::BOOL)?;
            words(&args[1..])?;
            words(results)
        }
        Opcode::LaneBit => {
            count(w, 1)?;
            words(args)?;
            eq(results[0], Type::BOOL)
        }
        Opcode::LaneMerge => {
            count(w + 2, 1)?;
            words(&args[..w])?;
            eq(args[w + 1], args[w])?;
            eq(results[0], args[w])
        }
        Opcode::ReadLane => {
            count(2, 1)?;
            eq(args[1], Type::U32)?;
            eq(results[0], args[0])
        }
        Opcode::ReadFirstLane => {
            count(1 + w, 1)?;
            words(&args[1..])?;
            eq(results[0], args[0])
        }
        Opcode::WriteLane => {
            count(3, 1)?;
            eq(args[1], args[0])?;
            eq(args[2], Type::U32)?;
            eq(results[0], args[0])
        }
        Opcode::MbcntLo | Opcode::MbcntHi => {
            count(2, 1)?;
            words(args)?;
            words(results)
        }
        Opcode::FCvt(_) => {
            count(1, 1)?;
            is(args[0], args[0].is_float(), "float")?;
            is(results[0], results[0].is_float(), "float")
        }
        Opcode::Discard => {
            count(1, 0)?;
            eq(args[0], Type::BOOL)
        }
        Opcode::LoadInput { .. } => {
            count(0, 1)?;
            is(results[0], results[0] != Type::Handle, "non-handle")
        }
        Opcode::StoreOutput { .. } => {
            count(1, 0)?;
            is(args[0], args[0] != Type::Handle, "non-handle")
        }
        Opcode::CreateHandleFromHeap { .. } => {
            count(1, 1)?;
            eq(args[0], Type::U32)?;
            eq(results[0], Type::Handle)
        }
        Opcode::ScalarLoad { dwords, .. } => {
            if !(2..=3).contains(&args.len()) {
                return Err(format!("expected 2 or 3 operands, found {}", args.len()));
            }
            args.iter().try_for_each(|a| eq(*a, Type::U32))?;
            if results.len() != usize::from(*dwords) || !(1..=16).contains(dwords) {
                return Err(format!(
                    "scalar_load.x{dwords} with {} results",
                    results.len()
                ));
            }
            words(results)
        }
        Opcode::Wqm => {
            count(1, 1)?;
            eq(args[0], Type::U32)?;
            eq(results[0], Type::U32)
        }
        Opcode::FindLsb => {
            count(1, 1)?;
            is(args[0], args[0].is_int(), "integer")?;
            eq(results[0], Type::U32)
        }
        Opcode::SgShuffle => {
            count(2, 1)?;
            is(args[0], args[0].bits() == 32, "32-bit")?;
            eq(args[1], Type::U32)?;
            eq(results[0], args[0])
        }
        Opcode::WaveSwizzle { .. } => {
            count(1, 1)?;
            is(args[0], args[0].bits() == 32, "32-bit")?;
            eq(results[0], args[0])
        }
        Opcode::WavePermlane16 => {
            count(3, 1)?;
            is(args[0], args[0].bits() == 32, "32-bit")?;
            eq(args[1], Type::U32)?;
            eq(args[2], Type::U32)?;
            eq(results[0], args[0])
        }
        Opcode::WaveReduce(r) => {
            count(1 + w, 1)?;
            is(
                args[0],
                if r.is_float() {
                    args[0].is_float()
                } else {
                    args[0].is_int()
                },
                if r.is_float() { "float" } else { "integer" },
            )?;
            words(&args[1..])?;
            eq(results[0], args[0])
        }
        Opcode::SgInvocationId => {
            count(0, 1)?;
            eq(results[0], Type::U32)
        }
        Opcode::SgBallot => {
            count(1, w)?;
            eq(args[0], Type::BOOL)?;
            words(results)
        }
        Opcode::SgReduce(r) => {
            count(1, 1)?;
            is(
                args[0],
                if r.is_float() {
                    args[0].is_float()
                } else {
                    args[0].is_int()
                },
                if r.is_float() { "float" } else { "integer" },
            )?;
            eq(results[0], args[0])
        }
        Opcode::CreateHandle { .. } => {
            count(1, 1)?;
            eq(args[0], Type::U32)?;
            eq(results[0], Type::Handle)
        }
        Opcode::CBufferLoad { elem } => {
            count(2, 4)?;
            eq(args[0], Type::Handle)?;
            eq(args[1], Type::U32)?;
            results.iter().try_for_each(|r| eq(*r, Type::Scalar(*elem)))
        }
        Opcode::Sample { kind, dims } => {
            let d = usize::from(*dims);
            if !(1..=4).contains(&d) {
                return Err(format!("sample with {d} coordinates"));
            }
            count(2 + d + kind.extra_operands(*dims), 5)?;
            eq(args[0], Type::Handle)?;
            eq(args[1], Type::Handle)?;
            args[2..].iter().try_for_each(|a| eq(*a, Type::F32))?;
            results[..4].iter().try_for_each(|r| eq(*r, Type::F32))?;
            eq(results[4], Type::U32)
        }
        Opcode::BufferLoad { elem } => {
            count(3, 5)?;
            eq(args[0], Type::Handle)?;
            eq(args[1], Type::U32)?;
            eq(args[2], Type::U32)?;
            results[..4]
                .iter()
                .try_for_each(|r| eq(*r, Type::Scalar(*elem)))?;
            eq(results[4], Type::U32)
        }
        Opcode::BufferStore { elem, .. } => {
            count(7, 0)?;
            eq(args[0], Type::Handle)?;
            eq(args[1], Type::U32)?;
            eq(args[2], Type::U32)?;
            args[3..]
                .iter()
                .try_for_each(|a| eq(*a, Type::Scalar(*elem)))
        }
        Opcode::Machine(_) => Ok(()),
    }
}
