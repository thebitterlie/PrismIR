// SPDX-License-Identifier: GPL-3.0-or-later
//! RDNA 2 disassembler (LLVM-like syntax).
//!
//! The output is for humans and golden tests. Encoding choices that the text
//! must preserve (VOP3 promotion) are made explicit with an `_e64` suffix.

use core::fmt::Write as _;

use super::inst::{Inst, InstKind};
use super::opcodes;
use super::operand::Operand;
use super::regs::{alu_shape, mimg_address_dwords, AluShape};
use prism_ir::WaveWidth;

/// Branch target byte offset of a SOPP branch (`PC + 4 + simm16 * 4`).
// SPEC: RDNA2-ISA, §"S_BRANCH" — target = PC_next + SIMM16 * 4, SIMM16 signed (unverified section no.).
#[must_use]
pub fn branch_target(inst: &Inst) -> Option<i64> {
    match inst.kind {
        InstKind::Sopp {
            op: 2 | 4..=9 | 23..=26,
            simm16,
        } => Some(
            i64::from(inst.offset) + 4 + 4 * i64::from(i16::from_le_bytes(simm16.to_le_bytes())),
        ),
        _ => None,
    }
}

fn join(parts: &[String]) -> String {
    parts.join(", ")
}

fn fmt_src(s: &super::regs::Slot, lit: Option<u32>, abs: bool, neg: bool) -> String {
    let mut t = s.operand.display(s.width, lit).to_string();
    if abs {
        t = format!("|{t}|");
    }
    if neg {
        t = format!("-{t}");
    }
    t
}

fn alu_text(inst: &Inst, shape: &AluShape) -> String {
    let lit = inst.literal;
    let (abs, neg) = match &inst.kind {
        InstKind::Vop3(v) => (v.abs, v.neg),
        InstKind::Vop3p(v) => (0, v.neg),
        _ => (0, 0),
    };
    let mut parts: Vec<String> = shape
        .dsts
        .iter()
        .map(|d| d.operand.display(d.width, lit).to_string())
        .collect();
    for (i, s) in shape.srcs.iter().enumerate() {
        parts.push(fmt_src(s, lit, abs & (1 << i) != 0, neg & (1 << i) != 0));
    }
    let mut out = inst.mnemonic();
    if !parts.is_empty() {
        out.push(' ');
        out.push_str(&join(&parts));
    }
    if let InstKind::Sopk { op, simm16, .. } = &inst.kind {
        if *op == 21 {
            let _ = write!(out, " 0x{:x}, 0x{simm16:x}", lit.unwrap_or(0));
        } else {
            let _ = write!(
                out,
                "{}0x{simm16:x}",
                if parts.is_empty() { " " } else { ", " }
            );
        }
    }
    match &inst.kind {
        InstKind::Vop3(v) => {
            if v.opsel != 0 {
                let _ = write!(out, " op_sel:0x{:x}", v.opsel);
            }
            if v.clamp {
                out.push_str(" clamp");
            }
            match v.omod {
                1 => out.push_str(" mul:2"),
                2 => out.push_str(" mul:4"),
                3 => out.push_str(" div:2"),
                _ => {}
            }
        }
        InstKind::Vop3p(v) => {
            let _ = write!(out, " op_sel:0x{:x} op_sel_hi:0x{:x}", v.opsel, v.opsel_hi);
            if v.neg_hi != 0 {
                let _ = write!(out, " neg_hi:0x{:x}", v.neg_hi);
            }
            if v.clamp {
                out.push_str(" clamp");
            }
        }
        InstKind::Vop2 {
            ext: Some(e), src0, ..
        }
        | InstKind::Vop1 {
            ext: Some(e), src0, ..
        }
        | InstKind::Vopc {
            ext: Some(e), src0, ..
        } => {
            let tag = match src0 {
                Operand::Sdwa => "sdwa",
                Operand::Dpp8 | Operand::Dpp8Fi => "dpp8",
                _ => "dpp",
            };
            let _ = write!(out, " {tag}:0x{e:08x}");
        }
        _ => {}
    }
    out
}

fn waitcnt_text(simm: u16) -> String {
    // SPEC: RDNA2-ISA, §"S_WAITCNT" — vmcnt = {SIMM16[15:14], SIMM16[3:0]}, expcnt = SIMM16[6:4], lgkmcnt = SIMM16[13:8] (unverified section no.).
    let vm = (simm & 0xF) | ((simm >> 10) & 0x30);
    let exp = (simm >> 4) & 0x7;
    let lgkm = (simm >> 8) & 0x3F;
    format!("s_waitcnt vmcnt({vm}) expcnt({exp}) lgkmcnt({lgkm})")
}

fn vregs(first: u8, n: u8) -> String {
    Operand::Vgpr(first).display(n.max(1), None).to_string()
}

fn sregs(first: u16, n: u8) -> String {
    match u8::try_from(first) {
        Ok(f) if first <= 105 => Operand::Sgpr(f).display(n, None).to_string(),
        _ => format!("s[{first}:{}]", first + u16::from(n) - 1),
    }
}

/// Formats one instruction.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn format_inst(inst: &Inst, wave: WaveWidth) -> String {
    if let Some(shape) = alu_shape(inst, wave) {
        return alu_text(inst, &shape);
    }
    let m = inst.mnemonic();
    let base = inst.base_mnemonic();
    let name = base.as_deref().unwrap_or("");
    let mut out = m.clone();
    match &inst.kind {
        InstKind::Sopp { op, simm16 } => {
            if let Some(t) = branch_target(inst) {
                let _ = write!(out, " 0x{t:04x}");
            } else if *op == 12 {
                out = waitcnt_text(*simm16);
            } else if *simm16 != 0 || !matches!(op, 1 | 10 | 27 | 30 | 31) {
                let _ = write!(out, " 0x{simm16:x}");
            }
        }
        InstKind::Smem(s) => {
            let base_regs = if name.starts_with("s_buffer") { 4 } else { 2 };
            let data = if name.contains("x16") {
                16
            } else if name.contains("x8") {
                8
            } else if name.contains("x4") {
                4
            } else if name.contains("x2") || name.starts_with("s_mem") {
                2
            } else {
                1
            };
            if name.contains("load") || name.starts_with("s_mem") {
                let _ = write!(out, " {}", s.sdata.display(data, None));
            }
            if name.contains("load") || name.contains("probe") {
                let _ = write!(
                    out,
                    ", {}, 0x{:x}",
                    sregs(u16::from(s.sbase) * 2, base_regs),
                    s.offset
                );
                if s.soffset != Operand::Null {
                    let _ = write!(out, ", {}", s.soffset.display(1, None));
                }
            }
            if s.glc {
                out.push_str(" glc");
            }
            if s.dlc {
                out.push_str(" dlc");
            }
        }
        InstKind::Ds(d) => {
            let reads = name.starts_with("ds_read");
            let returns = reads
                || name.contains("_rtn")
                || matches!(
                    name,
                    "ds_swizzle_b32"
                        | "ds_permute_b32"
                        | "ds_bpermute_b32"
                        | "ds_consume"
                        | "ds_append"
                );
            let mut parts = Vec::new();
            if returns {
                parts.push(format!("v{}", d.vdst));
            }
            if !matches!(name, "ds_consume" | "ds_append" | "ds_nop") {
                parts.push(format!("v{}", d.addr));
            }
            if !reads && !matches!(name, "ds_consume" | "ds_append" | "ds_nop") {
                parts.push(format!("v{}", d.data0));
                if name.contains("write2")
                    || name.contains("cmpst")
                    || name.contains("mskor")
                    || name.contains("wrxchg2")
                {
                    parts.push(format!("v{}", d.data1));
                }
            }
            if !parts.is_empty() {
                let _ = write!(out, " {}", join(&parts));
            }
            if name.contains("read2") || name.contains("write2") || name.contains("wrxchg2") {
                let _ = write!(out, " offset0:{} offset1:{}", d.offset0, d.offset1);
            } else {
                let off = u16::from(d.offset0) | (u16::from(d.offset1) << 8);
                if off != 0 {
                    let _ = write!(out, " offset:{off}");
                }
            }
            if d.gds {
                out.push_str(" gds");
            }
        }
        InstKind::Mubuf(b) | InstKind::Mtbuf(b) => {
            let addr = u8::from(b.offen) + u8::from(b.idxen);
            let _ = write!(
                out,
                " v{}, {}, {}, {}",
                b.vdata,
                if addr == 0 {
                    "off".to_owned()
                } else {
                    vregs(b.vaddr, addr)
                },
                sregs(u16::from(b.srsrc) * 4, 4),
                b.soffset.display(1, None)
            );
            if matches!(inst.kind, InstKind::Mtbuf(_)) {
                let _ = write!(out, " format:{}", b.format);
            }
            for (on, t) in [(b.offen, "offen"), (b.idxen, "idxen")] {
                if on {
                    let _ = write!(out, " {t}");
                }
            }
            if b.offset != 0 {
                let _ = write!(out, " offset:{}", b.offset);
            }
            for (on, t) in [
                (b.glc, "glc"),
                (b.slc, "slc"),
                (b.dlc, "dlc"),
                (b.lds, "lds"),
                (b.tfe, "tfe"),
            ] {
                if on {
                    let _ = write!(out, " {t}");
                }
            }
        }
        InstKind::Mimg(mi) => {
            let comps = if name.starts_with("image_gather4") {
                4
            } else {
                mi.dmask.count_ones().max(1)
            };
            let comps = u8::try_from(comps).unwrap_or(4);
            let data = if mi.d16 { comps.div_ceil(2) } else { comps } + u8::from(mi.tfe || mi.lwe);
            let addr = if mi.nsa == 0 {
                vregs(mi.vaddr, mimg_address_dwords(name, mi.dim, mi.a16))
            } else {
                let n = usize::from(mimg_address_dwords(name, mi.dim, mi.a16).saturating_sub(1));
                let mut list = vec![format!("v{}", mi.vaddr)];
                list.extend(mi.nsa_addrs.iter().take(n).map(|r| format!("v{r}")));
                format!("[{}]", join(&list))
            };
            let _ = write!(
                out,
                " {}, {addr}, {}",
                vregs(mi.vdata, data),
                sregs(u16::from(mi.srsrc) * 4, if mi.r128 { 4 } else { 8 })
            );
            if name.starts_with("image_sample")
                || name.starts_with("image_gather4")
                || name == "image_get_lod"
            {
                let _ = write!(out, ", {}", sregs(u16::from(mi.ssamp) * 4, 4));
            }
            let dims = [
                "1d",
                "2d",
                "3d",
                "cube",
                "1d_array",
                "2d_array",
                "2d_msaa",
                "2d_msaa_array",
            ];
            let _ = write!(
                out,
                " dmask:0x{:x} dim:{}",
                mi.dmask,
                dims[usize::from(mi.dim & 7)]
            );
            for (on, t) in [
                (mi.unorm, "unorm"),
                (mi.glc, "glc"),
                (mi.slc, "slc"),
                (mi.dlc, "dlc"),
                (mi.r128, "r128"),
                (mi.tfe, "tfe"),
                (mi.lwe, "lwe"),
                (mi.a16, "a16"),
                (mi.d16, "d16"),
            ] {
                if on {
                    let _ = write!(out, " {t}");
                }
            }
        }
        InstKind::Exp(e) => {
            let srcs: Vec<String> = e
                .vsrc
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    if e.en & (1 << i) != 0 {
                        format!("v{r}")
                    } else {
                        "off".to_owned()
                    }
                })
                .collect();
            let _ = write!(out, " {} {}", opcodes::exp_target(e.tgt), join(&srcs));
            for (on, t) in [(e.done, "done"), (e.compr, "compr"), (e.vm, "vm")] {
                if on {
                    let _ = write!(out, " {t}");
                }
            }
        }
        _ => {}
    }
    out
}

/// Formats a listing: `offset: words  text` per instruction.
#[must_use]
pub fn listing(insts: &[Inst], code: &[u8], wave: WaveWidth) -> String {
    let mut out = String::new();
    for inst in insts {
        let start = inst.offset as usize;
        let words: Vec<String> = code
            .get(start..start + inst.size())
            .unwrap_or(&[])
            .chunks_exact(4)
            .map(|c| format!("{:08X}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect();
        let _ = writeln!(
            out,
            "  0x{:04x}: {:<28} {}",
            inst.offset,
            words.join(" "),
            format_inst(inst, wave)
        );
    }
    out
}
