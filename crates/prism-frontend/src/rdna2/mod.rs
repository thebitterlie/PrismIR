// SPDX-License-Identifier: GPL-3.0-or-later
//! AMD RDNA 2 (GFX10.3) machine-code frontend.
//!
//! Pipeline: [`decode::decode_all`] → [`cfg::MachineCfg::build`] → [`lift::lift`].
//! [`encode::encode`] is the exact inverse of the decoder and
//! [`disasm::format_inst`] renders LLVM-like assembly.
//!
//! Encodings covered: SOP2, SOPK, SOP1, SOPC, SOPP, SMEM, VOP1, VOP2, VOPC
//! (incl. DPP16/DPP8/SDWA extension dwords), VOP3A/B, VOP3P, DS, MUBUF, MTBUF,
//! MIMG (incl. NSA) and EXP. FLAT/GLOBAL/SCRATCH and VINTRP are rejected with
//! a precise error until a later milestone.

pub mod cfg;
pub mod decode;
pub mod disasm;
pub mod encode;
pub mod inst;
pub mod lift;
pub mod opcodes;
pub mod operand;
pub mod regs;

pub use cfg::{MachineCfg, MaskRegion};
pub use decode::{decode_all, decode_one, DecodeError};
pub use disasm::{format_inst, listing};
pub use encode::{encode, encode_all, EncodeError};
pub use inst::{Inst, InstKind};
pub use lift::{lift, LiftOptions, Lifted, LiveInAbi};
pub use operand::Operand;
