// SPDX-License-Identifier: GPL-3.0-or-later
//! Operand shapes and register def/use of RDNA 2 instructions.
//!
//! [`alu_shape`] gives the explicit destination/source operands of ALU
//! instructions in syntax order (shared by the disassembler and the lifter);
//! [`def_use`] gives the exact set of 32-bit registers read and written.
//!
//! Rule used throughout: **reads may over-approximate, writes must be exact.**
//! An extra read only adds an SSA operand; an extra write would clobber a live value.

use super::inst::{vop3_class, Inst, InstKind, Vop3Class};
use super::opcodes;
use super::operand::Operand;
use prism_ir::WaveWidth;

/// A 32-bit architectural register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reg {
    /// SGPR.
    Sgpr(u8),
    /// `vcc_lo`.
    VccLo,
    /// `vcc_hi`.
    VccHi,
    /// Trap temporary.
    Ttmp(u8),
    /// `m0`.
    M0,
    /// `exec_lo`.
    ExecLo,
    /// `exec_hi`.
    ExecHi,
    /// Scalar condition code (1 bit).
    Scc,
    /// VGPR.
    Vgpr(u8),
}

impl Reg {
    /// `true` for VGPRs.
    #[must_use]
    pub const fn is_vector(self) -> bool {
        matches!(self, Self::Vgpr(_))
    }

    /// Assembly name.
    #[must_use]
    pub fn name(self) -> String {
        match self {
            Self::Sgpr(n) => format!("s{n}"),
            Self::VccLo => "vcc_lo".into(),
            Self::VccHi => "vcc_hi".into(),
            Self::Ttmp(n) => format!("ttmp{n}"),
            Self::M0 => "m0".into(),
            Self::ExecLo => "exec_lo".into(),
            Self::ExecHi => "exec_hi".into(),
            Self::Scc => "scc".into(),
            Self::Vgpr(n) => format!("v{n}"),
        }
    }
}

/// Registers covered by `op` interpreted as `width` consecutive dwords.
/// Constants, literals and `null` cover none.
#[must_use]
pub fn operand_regs(op: Operand, width: u8, wave: WaveWidth) -> Vec<Reg> {
    let w = u16::from(width.max(1));
    let span = |first: u8, limit: u16, mk: fn(u8) -> Reg| -> Vec<Reg> {
        (u16::from(first)..(u16::from(first) + w).min(limit + 1))
            .filter_map(|i| u8::try_from(i).ok())
            .map(mk)
            .collect()
    };
    match op {
        Operand::Sgpr(n) => span(n, 105, Reg::Sgpr),
        Operand::Vgpr(n) => span(n, 255, Reg::Vgpr),
        Operand::Ttmp(n) => span(n, 15, Reg::Ttmp),
        Operand::VccLo => {
            if w >= 2 {
                vec![Reg::VccLo, Reg::VccHi]
            } else {
                vec![Reg::VccLo]
            }
        }
        Operand::ExecLo => {
            if w >= 2 {
                vec![Reg::ExecLo, Reg::ExecHi]
            } else {
                vec![Reg::ExecLo]
            }
        }
        Operand::VccHi => vec![Reg::VccHi],
        Operand::ExecHi => vec![Reg::ExecHi],
        Operand::M0 => vec![Reg::M0],
        Operand::Vccz => mask_regs(Reg::VccLo, wave),
        Operand::Execz => mask_regs(Reg::ExecLo, wave),
        Operand::Scc => vec![Reg::Scc],
        _ => Vec::new(),
    }
}

/// The wave-width mask register(s) starting at `VccLo` or `ExecLo`.
#[must_use]
pub fn mask_regs(lo: Reg, wave: WaveWidth) -> Vec<Reg> {
    let hi = if lo == Reg::VccLo {
        Reg::VccHi
    } else {
        Reg::ExecHi
    };
    match wave {
        WaveWidth::Wave32 => vec![lo],
        WaveWidth::Wave64 => vec![lo, hi],
    }
}

/// An explicit operand slot: an operand interpreted as `width` dwords.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    /// Operand.
    pub operand: Operand,
    /// Width in dwords.
    pub width: u8,
}

const fn slot(operand: Operand, width: u8) -> Slot {
    Slot { operand, width }
}

/// Explicit and implicit operands of an ALU instruction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AluShape {
    /// Destinations in syntax order.
    pub dsts: Vec<Slot>,
    /// Sources in syntax order (VOP3 modifier bit *i* applies to `srcs[i]`).
    pub srcs: Vec<Slot>,
    /// Reads SCC implicitly.
    pub reads_scc: bool,
    /// Writes SCC implicitly.
    pub writes_scc: bool,
    /// Reads EXEC implicitly (all VALU instructions).
    pub reads_exec: bool,
    /// Writes EXEC implicitly (`*_saveexec`, `*_wrexec`).
    pub writes_exec: bool,
    /// Destination is also an input (`v_mac`, `s_cmovk`, …).
    pub tied: bool,
    /// Reads registers only known at run time (`m0`-relative moves).
    pub indirect: bool,
    /// Affects control flow (`s_setpc_b64`, `s_swappc_b64`, …).
    pub control: bool,
    /// Other observable side effects.
    pub side_effects: bool,
    /// Vector instruction.
    pub vector: bool,
    /// Additional implicit reads (e.g. VCC of `v_div_fmas_f32`).
    pub implicit_reads: Vec<Slot>,
}

/// Bit widths of the type tokens (`b32`, `f64`, `u16`, …) in a mnemonic.
fn type_bits(name: &str) -> Vec<u32> {
    name.split('_')
        .filter_map(|t| {
            let (head, digits) = t.split_at(t.len().min(1));
            if !matches!(head, "b" | "f" | "i" | "u") {
                return None;
            }
            match digits {
                "8" => Some(8),
                "16" => Some(16),
                "32" => Some(32),
                "64" => Some(64),
                "96" => Some(96),
                "128" => Some(128),
                _ => None,
            }
        })
        .collect()
}

fn regs_for_bits(bits: u32) -> u8 {
    u8::try_from(bits.div_ceil(32).max(1)).unwrap_or(1)
}

/// `(destination, source)` widths in dwords from the mnemonic's type tokens:
/// the destination uses the first token, sources use the last.
#[must_use]
pub fn dst_src_widths(name: &str) -> (u8, u8) {
    let t = type_bits(name);
    match (t.first(), t.last()) {
        (Some(&d), Some(&s)) => (regs_for_bits(d), regs_for_bits(s)),
        _ => (1, 1),
    }
}

fn v(n: u8) -> Operand {
    Operand::Vgpr(n)
}

fn scalar(code: u8) -> Operand {
    Operand::from_code(u16::from(code))
}

/// Resolves the real `src0` of a VOP1/VOP2/VOPC instruction that carries a DPP/SDWA extension dword.
// SPEC: RDNA2-ISA, §"DPP16" / §"SDWA" extension dword layouts (unverified section no.).
#[must_use]
pub fn resolve_src0(src0: Operand, ext: Option<u32>) -> Operand {
    match (src0, ext) {
        (Operand::Sdwa, Some(e)) if e & (1 << 23) != 0 => {
            Operand::from_code(u16::try_from(e & 0xFF).unwrap_or(0))
        }
        (m, Some(e)) if m.is_extension_marker() => {
            Operand::Vgpr(u8::try_from(e & 0xFF).unwrap_or(0))
        }
        (op, _) => op,
    }
}

/// Operand shape of an ALU instruction (`None` for memory, export and program-control formats).
#[must_use]
#[allow(clippy::too_many_lines)] // per-format tables are clearer inline
pub fn alu_shape(inst: &Inst, wave: WaveWidth) -> Option<AluShape> {
    let words = u8::try_from(wave.mask_words()).unwrap_or(2);
    let base = inst.base_mnemonic();
    let name = base.as_deref().unwrap_or("");
    let (wd, ws) = dst_src_widths(name);
    let mut s = AluShape::default();
    match &inst.kind {
        InstKind::Sop2 {
            op,
            sdst,
            ssrc0,
            ssrc1,
        } => {
            let (w0, w1, wdst) = match *op {
                31 | 33 | 35 | 41 | 42 => (2, 1, 2), // 64-bit shifts and bit-field extracts take a 32-bit amount
                37 => (1, 1, 2),                     // s_bfm_b64
                _ => (ws, ws, wd),
            };
            s.dsts.push(slot(*sdst, wdst));
            s.srcs = vec![slot(*ssrc0, w0), slot(*ssrc1, w1)];
            s.reads_scc = matches!(op, 4 | 5 | 10 | 11);
            s.writes_scc = !matches!(op, 10 | 11 | 36 | 37 | 38 | 50..=54);
        }
        InstKind::Sopk { op, sdst, .. } => match op {
            0 | 18 => s.dsts.push(slot(*sdst, 1)),
            2 => {
                s.dsts.push(slot(*sdst, 1));
                s.tied = true;
                s.reads_scc = true;
            }
            3..=14 => {
                s.srcs.push(slot(*sdst, 1));
                s.writes_scc = true;
            }
            15 => {
                s.dsts.push(slot(*sdst, 1));
                s.tied = true;
                s.writes_scc = true;
            }
            16 => {
                s.dsts.push(slot(*sdst, 1));
                s.tied = true;
            }
            19 | 23..=26 => {
                s.srcs.push(slot(*sdst, 1));
                s.side_effects = true;
            }
            22 => {
                s.dsts.push(slot(*sdst, 2));
                s.control = true;
            }
            _ => s.side_effects = true,
        },
        InstKind::Sop1 { op, sdst, ssrc0 } => match op {
            31 => s.dsts.push(slot(*sdst, 2)),
            32 | 34 => {
                s.srcs.push(slot(*ssrc0, 2));
                s.control = true;
            }
            33 => {
                s.dsts.push(slot(*sdst, 2));
                s.srcs.push(slot(*ssrc0, 2));
                s.control = true;
            }
            36..=43 | 55..=58 | 60..=71 => {
                s.dsts.push(slot(*sdst, wd));
                s.srcs.push(slot(*ssrc0, ws));
                s.reads_exec = true;
                s.writes_exec = true;
                s.writes_scc = true;
            }
            46..=49 | 73 => {
                s.dsts.push(slot(*sdst, wd));
                s.srcs.push(slot(*ssrc0, ws));
                s.implicit_reads.push(slot(Operand::M0, 1));
                s.indirect = true;
                s.side_effects = true;
            }
            5 | 6 => {
                s.dsts.push(slot(*sdst, wd));
                s.srcs.push(slot(*ssrc0, ws));
                s.tied = true;
                s.reads_scc = true;
            }
            _ => {
                s.dsts.push(slot(*sdst, wd));
                s.srcs.push(slot(*ssrc0, ws));
                s.writes_scc = matches!(op, 7..=10 | 13..=16 | 44 | 45 | 52);
            }
        },
        InstKind::Sopc { ssrc0, ssrc1, op } => {
            let w1 = if matches!(op, 14 | 15) { 1 } else { ws };
            s.srcs = vec![slot(*ssrc0, ws), slot(*ssrc1, w1)];
            s.writes_scc = true;
        }
        InstKind::Vop2 {
            op,
            vdst,
            src0,
            vsrc1,
            ext,
        } => {
            s.vector = true;
            s.reads_exec = true;
            let src0 = resolve_src0(*src0, *ext);
            vop2_shape(
                &mut s,
                name,
                *op,
                slot(v(*vdst), wd),
                slot(src0, ws),
                slot(v(*vsrc1), ws),
                None,
                None,
                words,
            );
        }
        InstKind::Vop1 {
            vdst, src0, ext, ..
        } => {
            s.vector = true;
            s.reads_exec = true;
            let src0 = resolve_src0(*src0, *ext);
            vop1_shape(&mut s, name, *vdst, slot(src0, ws), wd);
        }
        InstKind::Vopc {
            src0, vsrc1, ext, ..
        } => {
            s.vector = true;
            s.reads_exec = true;
            let src0 = resolve_src0(*src0, *ext);
            vopc_shape(
                &mut s,
                name,
                None,
                slot(src0, ws),
                slot(v(*vsrc1), ws),
                words,
            );
        }
        InstKind::Vop3(x) => {
            s.vector = true;
            s.reads_exec = true;
            match vop3_class(x.op) {
                Vop3Class::Vopc(_) => vopc_shape(
                    &mut s,
                    name,
                    Some(scalar(x.vdst)),
                    slot(x.src0, ws),
                    slot(x.src1, ws),
                    words,
                ),
                Vop3Class::Vop2(op) => vop2_shape(
                    &mut s,
                    name,
                    op,
                    slot(v(x.vdst), wd),
                    slot(x.src0, ws),
                    slot(x.src1, ws),
                    Some(slot(x.src2, words)),
                    x.sdst.map(|c| slot(scalar(c), words)),
                    words,
                ),
                Vop3Class::Vop1(_) => vop1_shape(&mut s, name, x.vdst, slot(x.src0, ws), wd),
                Vop3Class::Native(_) => {
                    match name {
                        "v_readlane_b32" => {
                            s.dsts.push(slot(scalar(x.vdst), 1));
                            s.srcs = vec![slot(x.src0, 1), slot(x.src1, 1)];
                        }
                        "v_writelane_b32" => {
                            s.dsts.push(slot(v(x.vdst), 1));
                            s.srcs = vec![slot(x.src0, 1), slot(x.src1, 1)];
                            s.tied = true;
                        }
                        "v_mad_u64_u32" | "v_mad_i64_i32" => {
                            s.dsts.push(slot(v(x.vdst), 2));
                            s.srcs = vec![slot(x.src0, 1), slot(x.src1, 1), slot(x.src2, 2)];
                        }
                        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                            s.dsts.push(slot(v(x.vdst), 2));
                            s.srcs = vec![slot(x.src0, 1), slot(x.src1, 2)];
                        }
                        _ => {
                            s.dsts.push(slot(v(x.vdst), wd));
                            s.srcs = vec![slot(x.src0, ws), slot(x.src1, ws)];
                            if !opcodes::vop3_only_two_sources(name) {
                                s.srcs.push(slot(x.src2, ws));
                            }
                        }
                    }
                    if let Some(c) = x.sdst {
                        s.dsts.push(slot(scalar(c), words));
                    }
                    if name.starts_with("v_div_fmas") {
                        s.implicit_reads.push(slot(Operand::VccLo, words));
                    }
                }
            }
        }
        InstKind::Vop3p(x) => {
            s.vector = true;
            s.reads_exec = true;
            s.dsts.push(slot(v(x.vdst), 1));
            s.srcs = vec![slot(x.src0, 1), slot(x.src1, 1)];
            if opcodes::vop3p_three_sources(name) {
                s.srcs.push(slot(x.src2, 1));
            }
            if name.starts_with("v_fma_mix") {
                s.tied = name.contains("mixlo") || name.contains("mixhi");
            }
        }
        InstKind::Sopp { .. }
        | InstKind::Smem(_)
        | InstKind::Ds(_)
        | InstKind::Mubuf(_)
        | InstKind::Mtbuf(_)
        | InstKind::Mimg(_)
        | InstKind::Exp(_) => return None,
    }
    Some(s)
}

#[allow(clippy::too_many_arguments)] // mirrors the VOP2 field list
fn vop2_shape(
    s: &mut AluShape,
    name: &str,
    op: u8,
    dst: Slot,
    src0: Slot,
    src1: Slot,
    src2: Option<Slot>,
    sdst: Option<Slot>,
    words: u8,
) {
    let vcc = slot(Operand::VccLo, words);
    match name {
        "v_cndmask_b32" => {
            s.dsts.push(dst);
            s.srcs = vec![src0, src1, src2.unwrap_or(vcc)];
        }
        "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
            s.dsts = vec![dst, sdst.unwrap_or(vcc)];
            s.srcs = vec![src0, src1, src2.unwrap_or(vcc)];
        }
        _ if opcodes::vop2_has_mandatory_literal(op) => {
            s.dsts.push(dst);
            let k = slot(Operand::Literal, 1);
            // madmk/fmamk: D = S0 * K + S1 ; madak/fmaak: D = S0 * S1 + K
            s.srcs = if name.contains("mk") {
                vec![src0, k, src1]
            } else {
                vec![src0, src1, k]
            };
        }
        _ => {
            s.dsts.push(dst);
            s.srcs = vec![src0, src1];
            s.tied = matches!(
                name,
                "v_mac_f32"
                    | "v_mac_legacy_f32"
                    | "v_fmac_f32"
                    | "v_fmac_f16"
                    | "v_pk_fmac_f16"
                    | "v_dot2c_f32_f16"
                    | "v_dot4c_i32_i8"
            );
        }
    }
}

fn vop1_shape(s: &mut AluShape, name: &str, vdst: u8, src0: Slot, wd: u8) {
    match name {
        "v_nop" | "v_pipeflush" | "v_clrexcp" => {}
        "v_readfirstlane_b32" => {
            s.dsts.push(slot(scalar(vdst), 1));
            s.srcs.push(src0);
        }
        "v_swap_b32" => {
            s.dsts = vec![slot(v(vdst), 1), src0];
            s.srcs = vec![slot(v(vdst), 1), src0];
        }
        _ => {
            s.dsts.push(slot(v(vdst), wd));
            s.srcs.push(src0);
            if name.starts_with("v_movrel") || name.starts_with("v_swaprel") {
                s.implicit_reads.push(slot(Operand::M0, 1));
                s.indirect = true;
                s.side_effects = true;
            }
        }
    }
}

fn vopc_shape(
    s: &mut AluShape,
    name: &str,
    sdst: Option<Operand>,
    src0: Slot,
    src1: Slot,
    words: u8,
) {
    if name.starts_with("v_cmpx") {
        s.dsts.push(slot(Operand::ExecLo, words));
        s.writes_exec = true;
    } else {
        s.dsts.push(slot(sdst.unwrap_or(Operand::VccLo), words));
    }
    let src1 = if name.contains("class") {
        Slot { width: 1, ..src1 }
    } else {
        src1
    };
    s.srcs = vec![src0, src1];
}

/// Registers read and written by an instruction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DefUse {
    /// Registers read (may over-approximate).
    pub reads: Vec<Reg>,
    /// Registers written (exact).
    pub writes: Vec<Reg>,
    /// Observable effects beyond the registers written.
    pub side_effects: bool,
    /// Vector instruction (executes per lane under EXEC).
    pub vector: bool,
    /// Reads registers selected at run time (`m0`-relative).
    pub indirect: bool,
}

impl DefUse {
    fn read(&mut self, regs: impl IntoIterator<Item = Reg>) {
        for r in regs {
            if !self.reads.contains(&r) {
                self.reads.push(r);
            }
        }
    }

    fn write(&mut self, regs: impl IntoIterator<Item = Reg>) {
        for r in regs {
            if !self.writes.contains(&r) {
                self.writes.push(r);
            }
        }
    }
}

/// Number of data dwords of a memory mnemonic.
fn mem_dwords(name: &str) -> u8 {
    let n: u8 = if name.contains("x16") {
        16
    } else if name.contains("x8") {
        8
    } else if name.contains("xyzw")
        || name.contains("x4")
        || name.contains("b128")
        || name.contains("read2_b64")
        || name.contains("read2st64_b64")
    {
        4
    } else if name.contains("xyz") || name.contains("x3") || name.contains("b96") {
        3
    } else if name.contains("_xy")
        || name.contains("x2")
        || name.contains("b64")
        || name.contains("u64")
        || name.contains("i64")
        || name.contains("read2")
        || name.contains("cmpswap")
        || name.contains("wrxchg2")
    {
        2
    } else {
        1
    };
    if name.contains("d16") {
        n.div_ceil(2)
    } else {
        n
    }
}

/// Address dwords consumed by a MIMG instruction (non-NSA form).
// SPEC: RDNA2-ISA, §"Image Instructions" address VGPR layout (unverified section no.).
#[must_use]
pub fn mimg_address_dwords(name: &str, dim: u8, a16: bool) -> u8 {
    let coords: u8 = [1, 2, 3, 3, 2, 3, 3, 4][usize::from(dim & 7)];
    let grad: u8 = [1, 2, 3, 3, 1, 2, 2, 2][usize::from(dim & 7)];
    let tokens: Vec<&str> = name.split('_').skip(2).collect();
    let has = |t: &str| tokens.contains(&t);
    let n = if name == "image_get_resinfo" {
        1
    } else if name.starts_with("image_sample")
        || name.starts_with("image_gather4")
        || name == "image_get_lod"
    {
        coords
            + u8::from(has("o"))
            + u8::from(has("b"))
            + u8::from(has("c"))
            + if has("d") { 2 * grad } else { 0 }
            + u8::from(has("l"))
            + u8::from(has("cl"))
    } else {
        coords + u8::from(has("mip"))
    };
    if a16 {
        n.div_ceil(2)
    } else {
        n
    }
}

fn vrange(first: u8, n: u8) -> impl Iterator<Item = Reg> {
    (u16::from(first)..(u16::from(first) + u16::from(n)).min(256))
        .filter_map(|i| u8::try_from(i).ok())
        .map(Reg::Vgpr)
}

fn srange(first: u16, n: u16) -> impl Iterator<Item = Reg> {
    (first..(first + n).min(106))
        .filter_map(|i| u8::try_from(i).ok())
        .map(Reg::Sgpr)
}

/// Exact register def/use of `inst`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn def_use(inst: &Inst, wave: WaveWidth) -> DefUse {
    let mut du = DefUse::default();
    let base = inst.base_mnemonic();
    let name = base.as_deref().unwrap_or("");
    if let Some(shape) = alu_shape(inst, wave) {
        for s in shape.srcs.iter().chain(&shape.implicit_reads) {
            du.read(operand_regs(s.operand, s.width, wave));
        }
        if shape.tied {
            for s in &shape.dsts {
                du.read(operand_regs(s.operand, s.width, wave));
            }
        }
        if shape.reads_scc {
            du.read([Reg::Scc]);
        }
        if shape.reads_exec {
            du.read(mask_regs(Reg::ExecLo, wave));
        }
        for s in &shape.dsts {
            du.write(operand_regs(s.operand, s.width, wave));
        }
        if shape.writes_exec {
            du.write(mask_regs(Reg::ExecLo, wave));
        }
        if shape.writes_scc {
            du.write([Reg::Scc]);
        }
        du.side_effects = shape.side_effects || shape.control;
        du.vector = shape.vector;
        du.indirect = shape.indirect;
        // DPP and SDWA can read inactive lanes / preserve destination bits.
        if let InstKind::Vop2 {
            ext: Some(_), vdst, ..
        }
        | InstKind::Vop1 {
            ext: Some(_), vdst, ..
        } = &inst.kind
        {
            du.read([Reg::Vgpr(*vdst)]);
        }
        return du;
    }
    match &inst.kind {
        InstKind::Sopp { op, .. } => {
            match op {
                4 | 5 => du.read([Reg::Scc]),
                6 | 7 => du.read(mask_regs(Reg::VccLo, wave)),
                8 | 9 => du.read(mask_regs(Reg::ExecLo, wave)),
                _ => {}
            }
            du.side_effects = !matches!(op, 0 | 31 | 32 | 33);
        }
        InstKind::Smem(s) => {
            let base_regs: u16 = if name.starts_with("s_buffer") { 4 } else { 2 };
            if !matches!(
                name,
                "s_memtime" | "s_memrealtime" | "s_gl1_inv" | "s_dcache_inv"
            ) {
                du.read(srange(u16::from(s.sbase) * 2, base_regs));
                du.read(operand_regs(s.soffset, 1, wave));
            }
            if name.contains("load") || name.starts_with("s_mem") {
                let n = if name.starts_with("s_mem") {
                    2
                } else {
                    mem_dwords(name)
                };
                du.write(operand_regs(s.sdata, n, wave));
            }
            du.side_effects = true;
        }
        InstKind::Ds(d) => {
            du.vector = true;
            du.read(mask_regs(Reg::ExecLo, wave));
            du.read([Reg::Vgpr(d.addr)]);
            let n = mem_dwords(name);
            let returns = name.contains("read")
                || name.contains("_rtn")
                || matches!(
                    name,
                    "ds_swizzle_b32"
                        | "ds_permute_b32"
                        | "ds_bpermute_b32"
                        | "ds_consume"
                        | "ds_append"
                );
            let data_n =
                if name.contains("read2") || name.contains("wrxchg2") || name.contains("cmpst") {
                    n.div_ceil(2)
                } else {
                    n
                };
            if !name.starts_with("ds_read")
                && !matches!(name, "ds_consume" | "ds_append" | "ds_nop")
            {
                du.read(vrange(d.data0, data_n));
                if name.contains("write2")
                    || name.contains("cmpst")
                    || name.contains("mskor")
                    || name.contains("wrxchg2")
                {
                    du.read(vrange(d.data1, data_n));
                }
            }
            if matches!(name, "ds_consume" | "ds_append" | "ds_ordered_count") || d.gds {
                du.read([Reg::M0]);
            }
            if returns {
                du.write(vrange(
                    d.vdst,
                    if name.contains("read2") || name.contains("wrxchg2") {
                        n
                    } else {
                        data_n.max(1)
                    },
                ));
            }
            du.side_effects = true;
        }
        InstKind::Mubuf(b) | InstKind::Mtbuf(b) => {
            du.vector = true;
            du.read(mask_regs(Reg::ExecLo, wave));
            du.read(vrange(b.vaddr, u8::from(b.offen) + u8::from(b.idxen)));
            du.read(srange(u16::from(b.srsrc) * 4, 4));
            du.read(operand_regs(b.soffset, 1, wave));
            let n = mem_dwords(name);
            let store = name.contains("store");
            let atomic = name.contains("atomic");
            if store || atomic {
                du.read(vrange(b.vdata, n));
            }
            if (!store && !atomic && !name.contains("inv") && !b.lds) || (atomic && b.glc) {
                let out = if atomic && name.contains("cmpswap") {
                    n / 2
                } else {
                    n
                };
                du.write(vrange(b.vdata, out + u8::from(b.tfe)));
            }
            du.side_effects = true;
        }
        InstKind::Mimg(m) => {
            du.vector = true;
            du.read(mask_regs(Reg::ExecLo, wave));
            if m.nsa == 0 {
                du.read(vrange(m.vaddr, mimg_address_dwords(name, m.dim, m.a16)));
            } else {
                du.read([Reg::Vgpr(m.vaddr)]);
                let extra = mimg_address_dwords(name, m.dim, m.a16).saturating_sub(1);
                du.read(
                    m.nsa_addrs
                        .iter()
                        .take(usize::from(extra))
                        .map(|&r| Reg::Vgpr(r)),
                );
            }
            du.read(srange(u16::from(m.srsrc) * 4, if m.r128 { 4 } else { 8 }));
            if name.starts_with("image_sample")
                || name.starts_with("image_gather4")
                || name == "image_get_lod"
            {
                du.read(srange(u16::from(m.ssamp) * 4, 4));
            }
            let comps = if name.starts_with("image_gather4") {
                4
            } else {
                m.dmask.count_ones().max(1)
            };
            let comps = u8::try_from(comps).unwrap_or(4);
            let data = if m.d16 { comps.div_ceil(2) } else { comps };
            let store = name.starts_with("image_store");
            let atomic = name.starts_with("image_atomic");
            if store || atomic {
                du.read(vrange(m.vdata, data));
            }
            if (!store && !atomic) || (atomic && m.glc) {
                du.write(vrange(m.vdata, data + u8::from(m.tfe || m.lwe)));
            }
            du.side_effects = true;
        }
        InstKind::Exp(e) => {
            du.vector = true;
            du.read(mask_regs(Reg::ExecLo, wave));
            for (i, &r) in e.vsrc.iter().enumerate() {
                let enabled = if e.compr {
                    e.en & (0b11 << (2 * (i % 2))) != 0 && i < 2
                } else {
                    e.en & (1 << i) != 0
                };
                if enabled {
                    du.read([Reg::Vgpr(r)]);
                }
            }
            du.side_effects = true;
        }
        _ => du.side_effects = true,
    }
    du
}
