// SPDX-License-Identifier: GPL-3.0-or-later
//! SPIR-V 1.6 numbers and the operand schema of every instruction the backend emits.
//!
//! Hand-authored from the Khronos SPIR-V 1.6 specification (§3 "Binary Form")
//! and the GLSL.std.450 extended instruction set. The schema drives both the
//! verifier and the disassembler, so a mismatch between emitter and schema is
//! caught by tests.
// SPEC: SPIRV-1.6, §3.32 "Instructions" opcode table; §3.20 "Decoration"; §3.31 "Capability" (unverified section no.).

/// `0x07230203`.
pub const MAGIC: u32 = 0x0723_0203;
/// Version 1.6.
pub const VERSION_1_6: u32 = 0x0001_0600;

/// Opcodes.
#[allow(missing_docs)]
pub mod op {
    pub const NOP: u16 = 0;
    pub const UNDEF: u16 = 1;
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const SPEC_CONSTANT: u16 = 50;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const VECTOR_TIMES_SCALAR: u16 = 142;
    pub const DOT: u16 = 148;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COPY_OBJECT: u16 = 83;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const F_DIV: u16 = 136;
    pub const I_ADD_CARRY: u16 = 149;
    pub const I_SUB_BORROW: u16 = 150;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const IS_NAN: u16 = 156;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const DPDX_FINE: u16 = 210;
    pub const DPDY_FINE: u16 = 211;
    pub const DPDX_COARSE: u16 = 213;
    pub const DPDY_COARSE: u16 = 214;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    pub const UNREACHABLE: u16 = 255;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_I_ADD: u16 = 349;
    pub const GROUP_NON_UNIFORM_F_ADD: u16 = 350;
    pub const GROUP_NON_UNIFORM_S_MIN: u16 = 353;
    pub const GROUP_NON_UNIFORM_U_MIN: u16 = 354;
    pub const GROUP_NON_UNIFORM_F_MIN: u16 = 355;
    pub const GROUP_NON_UNIFORM_S_MAX: u16 = 356;
    pub const GROUP_NON_UNIFORM_U_MAX: u16 = 357;
    pub const GROUP_NON_UNIFORM_F_MAX: u16 = 358;
    pub const GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
    pub const GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
    pub const GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
    pub const DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
}

/// Capabilities.
#[allow(missing_docs)]
pub mod cap {
    pub const SHADER: u32 = 1;
    pub const FLOAT16: u32 = 9;
    pub const FLOAT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const INT16: u32 = 22;
    pub const DERIVATIVE_CONTROL: u32 = 51;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    pub const GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const DENORM_PRESERVE: u32 = 4464;
    pub const DENORM_FLUSH_TO_ZERO: u32 = 4465;
    pub const SHADER_NON_UNIFORM: u32 = 5301;
    pub const RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    pub const SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
}

/// Addressing / memory models.
#[allow(missing_docs)]
pub mod model {
    pub const ADDRESSING_LOGICAL: u32 = 0;
    pub const ADDRESSING_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
    pub const MEMORY_GLSL450: u32 = 1;
    pub const EXEC_FRAGMENT: u32 = 4;
    pub const EXEC_GL_COMPUTE: u32 = 5;
}

/// Execution modes.
#[allow(missing_docs)]
pub mod mode {
    pub const ORIGIN_UPPER_LEFT: u32 = 7;
    pub const LOCAL_SIZE: u32 = 17;
    pub const DENORM_PRESERVE: u32 = 4459;
    pub const DENORM_FLUSH_TO_ZERO: u32 = 4460;
}

/// Storage classes.
#[allow(missing_docs)]
pub mod storage {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const FUNCTION: u32 = 7;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

/// Decorations.
#[allow(missing_docs)]
pub mod deco {
    pub const SPEC_ID: u32 = 1;
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const FLAT: u32 = 14;
    pub const NON_WRITABLE: u32 = 24;
    pub const LOCATION: u32 = 30;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
    pub const NON_UNIFORM: u32 = 5300;
}

/// Built-ins.
#[allow(missing_docs)]
pub mod builtin {
    pub const LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
}

/// `Scope` values.
pub const SCOPE_SUBGROUP: u32 = 3;
/// `GroupOperation::Reduce`.
pub const GROUP_OP_REDUCE: u32 = 0;
/// Image operand bits.
#[allow(missing_docs)]
pub mod image_operand {
    pub const BIAS: u32 = 0x1;
    pub const LOD: u32 = 0x2;
    pub const GRAD: u32 = 0x4;
}
/// Memory-access operand `Aligned`.
pub const MEMORY_ACCESS_ALIGNED: u32 = 0x2;

/// GLSL.std.450 extended instructions.
#[allow(missing_docs)]
pub mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const POW: u32 = 26;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const F_MIX: u32 = 46;
    pub const FMA: u32 = 50;
    pub const NORMALIZE: u32 = 69;
    pub const FIND_I_LSB: u32 = 73;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;
}

/// Operand kinds of the instruction schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Result-type id.
    ResultType,
    /// Result id.
    Result,
    /// One id operand.
    Id,
    /// Optional id operand.
    OptId,
    /// One literal word.
    Lit,
    /// A nul-terminated string.
    Str,
    /// All remaining words are ids.
    Ids,
    /// All remaining words are literals.
    Lits,
    /// Remaining words are `(id, label id)` pairs (`OpPhi`).
    PhiPairs,
    /// An image-operands mask followed by its id operands.
    ImageOperands,
    /// An optional memory-access mask followed by literals.
    MemoryAccess,
    /// `OpDecorate` decoration with literals.
    Decoration,
    /// Remaining words of an `OpExtInst`: instruction literal then ids.
    ExtInstOperands,
}

/// `(name, operand kinds)` for an opcode, or `None` if the backend never emits it.
#[must_use]
#[allow(clippy::too_many_lines)] // one row per opcode
pub fn schema(opcode: u16) -> Option<(&'static str, &'static [Kind])> {
    use Kind::{
        Decoration, ExtInstOperands, Id, Ids, ImageOperands, Lit, Lits, MemoryAccess, OptId,
        PhiPairs, Result, ResultType, Str,
    };
    const BINARY: &[Kind] = &[ResultType, Result, Id, Id];
    const UNARY: &[Kind] = &[ResultType, Result, Id];
    Some(match opcode {
        op::NOP => ("OpNop", &[]),
        op::UNDEF => ("OpUndef", &[ResultType, Result]),
        op::NAME => ("OpName", &[Id, Str]),
        op::MEMBER_NAME => ("OpMemberName", &[Id, Lit, Str]),
        op::EXTENSION => ("OpExtension", &[Str]),
        op::EXT_INST_IMPORT => ("OpExtInstImport", &[Result, Str]),
        op::EXT_INST => ("OpExtInst", &[ResultType, Result, Id, ExtInstOperands]),
        op::MEMORY_MODEL => ("OpMemoryModel", &[Lit, Lit]),
        op::ENTRY_POINT => ("OpEntryPoint", &[Lit, Id, Str, Ids]),
        op::EXECUTION_MODE => ("OpExecutionMode", &[Id, Lit, Lits]),
        op::CAPABILITY => ("OpCapability", &[Lit]),
        op::TYPE_VOID => ("OpTypeVoid", &[Result]),
        op::TYPE_BOOL => ("OpTypeBool", &[Result]),
        op::TYPE_INT => ("OpTypeInt", &[Result, Lit, Lit]),
        op::TYPE_FLOAT => ("OpTypeFloat", &[Result, Lit]),
        op::TYPE_VECTOR => ("OpTypeVector", &[Result, Id, Lit]),
        op::TYPE_IMAGE => ("OpTypeImage", &[Result, Id, Lit, Lit, Lit, Lit, Lit, Lit]),
        op::TYPE_SAMPLER => ("OpTypeSampler", &[Result]),
        op::TYPE_SAMPLED_IMAGE => ("OpTypeSampledImage", &[Result, Id]),
        op::TYPE_ARRAY => ("OpTypeArray", &[Result, Id, Id]),
        op::TYPE_RUNTIME_ARRAY => ("OpTypeRuntimeArray", &[Result, Id]),
        op::TYPE_STRUCT => ("OpTypeStruct", &[Result, Ids]),
        op::TYPE_POINTER => ("OpTypePointer", &[Result, Lit, Id]),
        op::TYPE_FUNCTION => ("OpTypeFunction", &[Result, Id, Ids]),
        op::CONSTANT_TRUE => ("OpConstantTrue", &[ResultType, Result]),
        op::CONSTANT_FALSE => ("OpConstantFalse", &[ResultType, Result]),
        op::CONSTANT => ("OpConstant", &[ResultType, Result, Lits]),
        op::CONSTANT_COMPOSITE => ("OpConstantComposite", &[ResultType, Result, Ids]),
        op::SPEC_CONSTANT => ("OpSpecConstant", &[ResultType, Result, Lits]),
        op::VECTOR_SHUFFLE => ("OpVectorShuffle", &[ResultType, Result, Id, Id, Lits]),
        op::VECTOR_TIMES_SCALAR => ("OpVectorTimesScalar", BINARY),
        op::DOT => ("OpDot", BINARY),
        op::FUNCTION => ("OpFunction", &[ResultType, Result, Lit, Id]),
        op::FUNCTION_END => ("OpFunctionEnd", &[]),
        op::VARIABLE => ("OpVariable", &[ResultType, Result, Lit, OptId]),
        op::LOAD => ("OpLoad", &[ResultType, Result, Id, MemoryAccess]),
        op::STORE => ("OpStore", &[Id, Id, MemoryAccess]),
        op::ACCESS_CHAIN => ("OpAccessChain", &[ResultType, Result, Id, Ids]),
        op::DECORATE => ("OpDecorate", &[Id, Decoration]),
        op::MEMBER_DECORATE => ("OpMemberDecorate", &[Id, Lit, Decoration]),
        op::COMPOSITE_CONSTRUCT => ("OpCompositeConstruct", &[ResultType, Result, Ids]),
        op::COPY_OBJECT => ("OpCopyObject", UNARY),
        op::COMPOSITE_EXTRACT => ("OpCompositeExtract", &[ResultType, Result, Id, Lits]),
        op::SAMPLED_IMAGE => ("OpSampledImage", BINARY),
        op::IMAGE_SAMPLE_IMPLICIT_LOD => (
            "OpImageSampleImplicitLod",
            &[ResultType, Result, Id, Id, ImageOperands],
        ),
        op::IMAGE_SAMPLE_EXPLICIT_LOD => (
            "OpImageSampleExplicitLod",
            &[ResultType, Result, Id, Id, ImageOperands],
        ),
        op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD => (
            "OpImageSampleDrefImplicitLod",
            &[ResultType, Result, Id, Id, Id, ImageOperands],
        ),
        op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD => (
            "OpImageSampleDrefExplicitLod",
            &[ResultType, Result, Id, Id, Id, ImageOperands],
        ),
        op::CONVERT_F_TO_U => ("OpConvertFToU", UNARY),
        op::CONVERT_F_TO_S => ("OpConvertFToS", UNARY),
        op::CONVERT_S_TO_F => ("OpConvertSToF", UNARY),
        op::CONVERT_U_TO_F => ("OpConvertUToF", UNARY),
        op::U_CONVERT => ("OpUConvert", UNARY),
        op::F_CONVERT => ("OpFConvert", UNARY),
        op::CONVERT_U_TO_PTR => ("OpConvertUToPtr", UNARY),
        op::BITCAST => ("OpBitcast", UNARY),
        op::F_NEGATE => ("OpFNegate", UNARY),
        op::I_ADD => ("OpIAdd", BINARY),
        op::F_ADD => ("OpFAdd", BINARY),
        op::I_SUB => ("OpISub", BINARY),
        op::F_SUB => ("OpFSub", BINARY),
        op::I_MUL => ("OpIMul", BINARY),
        op::F_MUL => ("OpFMul", BINARY),
        op::F_DIV => ("OpFDiv", BINARY),
        op::I_ADD_CARRY => ("OpIAddCarry", BINARY),
        op::I_SUB_BORROW => ("OpISubBorrow", BINARY),
        op::U_MUL_EXTENDED => ("OpUMulExtended", BINARY),
        op::S_MUL_EXTENDED => ("OpSMulExtended", BINARY),
        op::LOGICAL_NOT_EQUAL => ("OpLogicalNotEqual", BINARY),
        op::LOGICAL_OR => ("OpLogicalOr", BINARY),
        op::LOGICAL_AND => ("OpLogicalAnd", BINARY),
        op::LOGICAL_NOT => ("OpLogicalNot", UNARY),
        op::SELECT => ("OpSelect", &[ResultType, Result, Id, Id, Id]),
        op::I_EQUAL => ("OpIEqual", BINARY),
        op::I_NOT_EQUAL => ("OpINotEqual", BINARY),
        op::U_GREATER_THAN => ("OpUGreaterThan", BINARY),
        op::S_GREATER_THAN => ("OpSGreaterThan", BINARY),
        op::U_GREATER_THAN_EQUAL => ("OpUGreaterThanEqual", BINARY),
        op::S_GREATER_THAN_EQUAL => ("OpSGreaterThanEqual", BINARY),
        op::U_LESS_THAN => ("OpULessThan", BINARY),
        op::S_LESS_THAN => ("OpSLessThan", BINARY),
        op::U_LESS_THAN_EQUAL => ("OpULessThanEqual", BINARY),
        op::S_LESS_THAN_EQUAL => ("OpSLessThanEqual", BINARY),
        op::F_ORD_EQUAL => ("OpFOrdEqual", BINARY),
        op::F_UNORD_EQUAL => ("OpFUnordEqual", BINARY),
        op::F_ORD_NOT_EQUAL => ("OpFOrdNotEqual", BINARY),
        op::F_UNORD_NOT_EQUAL => ("OpFUnordNotEqual", BINARY),
        op::F_ORD_LESS_THAN => ("OpFOrdLessThan", BINARY),
        op::F_UNORD_LESS_THAN => ("OpFUnordLessThan", BINARY),
        op::F_ORD_GREATER_THAN => ("OpFOrdGreaterThan", BINARY),
        op::F_UNORD_GREATER_THAN => ("OpFUnordGreaterThan", BINARY),
        op::F_ORD_LESS_THAN_EQUAL => ("OpFOrdLessThanEqual", BINARY),
        op::F_UNORD_LESS_THAN_EQUAL => ("OpFUnordLessThanEqual", BINARY),
        op::F_ORD_GREATER_THAN_EQUAL => ("OpFOrdGreaterThanEqual", BINARY),
        op::F_UNORD_GREATER_THAN_EQUAL => ("OpFUnordGreaterThanEqual", BINARY),
        op::IS_NAN => ("OpIsNan", UNARY),
        op::SHIFT_RIGHT_LOGICAL => ("OpShiftRightLogical", BINARY),
        op::SHIFT_RIGHT_ARITHMETIC => ("OpShiftRightArithmetic", BINARY),
        op::SHIFT_LEFT_LOGICAL => ("OpShiftLeftLogical", BINARY),
        op::BITWISE_OR => ("OpBitwiseOr", BINARY),
        op::BITWISE_XOR => ("OpBitwiseXor", BINARY),
        op::BITWISE_AND => ("OpBitwiseAnd", BINARY),
        op::NOT => ("OpNot", UNARY),
        op::BIT_FIELD_S_EXTRACT => ("OpBitFieldSExtract", &[ResultType, Result, Id, Id, Id]),
        op::BIT_FIELD_U_EXTRACT => ("OpBitFieldUExtract", &[ResultType, Result, Id, Id, Id]),
        op::BIT_REVERSE => ("OpBitReverse", UNARY),
        op::BIT_COUNT => ("OpBitCount", UNARY),
        op::DPDX_FINE => ("OpDPdxFine", UNARY),
        op::DPDY_FINE => ("OpDPdyFine", UNARY),
        op::DPDX_COARSE => ("OpDPdxCoarse", UNARY),
        op::DPDY_COARSE => ("OpDPdyCoarse", UNARY),
        op::PHI => ("OpPhi", &[ResultType, Result, PhiPairs]),
        op::LOOP_MERGE => ("OpLoopMerge", &[Id, Id, Lit, Lits]),
        op::SELECTION_MERGE => ("OpSelectionMerge", &[Id, Lit]),
        op::LABEL => ("OpLabel", &[Result]),
        op::BRANCH => ("OpBranch", &[Id]),
        op::BRANCH_CONDITIONAL => ("OpBranchConditional", &[Id, Id, Id, Lits]),
        op::RETURN => ("OpReturn", &[]),
        op::UNREACHABLE => ("OpUnreachable", &[]),
        op::GROUP_NON_UNIFORM_BALLOT => ("OpGroupNonUniformBallot", &[ResultType, Result, Id, Id]),
        op::GROUP_NON_UNIFORM_SHUFFLE => (
            "OpGroupNonUniformShuffle",
            &[ResultType, Result, Id, Id, Id],
        ),
        op::GROUP_NON_UNIFORM_I_ADD
        | op::GROUP_NON_UNIFORM_F_ADD
        | op::GROUP_NON_UNIFORM_S_MIN
        | op::GROUP_NON_UNIFORM_U_MIN
        | op::GROUP_NON_UNIFORM_F_MIN
        | op::GROUP_NON_UNIFORM_S_MAX
        | op::GROUP_NON_UNIFORM_U_MAX
        | op::GROUP_NON_UNIFORM_F_MAX
        | op::GROUP_NON_UNIFORM_BITWISE_AND
        | op::GROUP_NON_UNIFORM_BITWISE_OR
        | op::GROUP_NON_UNIFORM_BITWISE_XOR => (
            group_name(opcode),
            &[ResultType, Result, Id, Lit, Id, OptId],
        ),
        op::DEMOTE_TO_HELPER_INVOCATION => ("OpDemoteToHelperInvocation", &[]),
        _ => return None,
    })
}

fn group_name(opcode: u16) -> &'static str {
    match opcode {
        op::GROUP_NON_UNIFORM_I_ADD => "OpGroupNonUniformIAdd",
        op::GROUP_NON_UNIFORM_F_ADD => "OpGroupNonUniformFAdd",
        op::GROUP_NON_UNIFORM_S_MIN => "OpGroupNonUniformSMin",
        op::GROUP_NON_UNIFORM_U_MIN => "OpGroupNonUniformUMin",
        op::GROUP_NON_UNIFORM_F_MIN => "OpGroupNonUniformFMin",
        op::GROUP_NON_UNIFORM_S_MAX => "OpGroupNonUniformSMax",
        op::GROUP_NON_UNIFORM_U_MAX => "OpGroupNonUniformUMax",
        op::GROUP_NON_UNIFORM_F_MAX => "OpGroupNonUniformFMax",
        op::GROUP_NON_UNIFORM_BITWISE_AND => "OpGroupNonUniformBitwiseAnd",
        op::GROUP_NON_UNIFORM_BITWISE_OR => "OpGroupNonUniformBitwiseOr",
        _ => "OpGroupNonUniformBitwiseXor",
    }
}

/// `true` for block terminators.
#[must_use]
pub const fn is_terminator(opcode: u16) -> bool {
    matches!(
        opcode,
        op::BRANCH | op::BRANCH_CONDITIONAL | op::RETURN | op::UNREACHABLE
    )
}

/// Capability an opcode requires beyond `Shader`, if any.
#[must_use]
pub const fn required_capability(opcode: u16) -> Option<u32> {
    match opcode {
        op::GROUP_NON_UNIFORM_BALLOT => Some(cap::GROUP_NON_UNIFORM_BALLOT),
        op::GROUP_NON_UNIFORM_SHUFFLE => Some(cap::GROUP_NON_UNIFORM_SHUFFLE),
        op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_BITWISE_XOR => {
            Some(cap::GROUP_NON_UNIFORM_ARITHMETIC)
        }
        op::DPDX_FINE | op::DPDY_FINE | op::DPDX_COARSE | op::DPDY_COARSE => {
            Some(cap::DERIVATIVE_CONTROL)
        }
        op::DEMOTE_TO_HELPER_INVOCATION => Some(cap::DEMOTE_TO_HELPER_INVOCATION),
        op::CONVERT_U_TO_PTR => Some(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES),
        _ => None,
    }
}
