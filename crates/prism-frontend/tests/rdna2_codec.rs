// SPDX-License-Identifier: GPL-3.0-or-later
//! RDNA 2 decoder / encoder / disassembler tests.
//!
//! * golden decodes of hand-computed encodings;
//! * encode(decode(x)) == x on a constructed corpus covering every format;
//! * a deterministic pseudo-random sweep: every accepted word sequence must
//!   re-encode bit-exactly, and no input may panic.

use prism_frontend::rdna2::inst::{Buffer, Ds, Exp, Mimg, Smem, Vop3, Vop3p};
use prism_frontend::rdna2::{
    decode_all, decode_one, encode, encode_all, format_inst, Inst, InstKind, Operand,
};
use prism_ir::WaveWidth;

fn words(ws: &[u32]) -> Vec<u8> {
    ws.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn disasm(ws: &[u32]) -> Vec<String> {
    decode_all(&words(ws))
        .expect("decodes")
        .iter()
        .map(|i| format_inst(i, WaveWidth::Wave64))
        .collect()
}

/// Hand-computed encodings.
// SPEC: RDNA2-ISA, §"Microcode Formats" (unverified section no.).
#[test]
fn golden_disassembly() {
    let cases: &[(&[u32], &str)] = &[
        (&[0xBF81_0000], "s_endpgm"),
        (&[0xBF80_0000], "s_nop 0x0"),
        (&[0x7E00_0301], "v_mov_b32 v0, v1"),
        (&[0xBE80_0301], "s_mov_b32 s0, s1"),
        (&[0xBE80_246A], "s_and_saveexec_b64 s[0:1], vcc"),
        (&[0x0604_0300], "v_add_f32 v2, v0, v1"),
        (&[0x7C08_0300], "v_cmp_gt_f32 vcc, v0, v1"),
        (&[0x89FE_007E], "s_xor_b64 exec, exec, s[0:1]"),
        (&[0xBE82_0480], "s_mov_b64 s[2:3], 0"),
        (&[0x0608_08FF, 0x3F00_0000], "v_add_f32 v4, 0x3f000000, v4"),
        (&[0xD503_0005, 0x4002_0903], "v_add_f32_e64 v5, v3, -v4"),
        (&[0xD760_000A, 0x0001_7F05], "v_readlane_b32 s10, v5, 63"),
        (
            &[0xF800_180F, 0x0202_0202],
            "exp mrt0 v2, v2, v2, v2 done vm",
        ),
    ];
    for (ws, text) in cases {
        assert_eq!(disasm(ws), vec![(*text).to_owned()], "words {ws:08X?}");
    }
}

#[test]
fn branch_targets_are_resolved() {
    // s_cbranch_execz with simm16 = 1 at offset 0 targets 0x8; s_branch -1 at 0x4 targets itself.
    let text = disasm(&[0xBF88_0001, 0xBF82_FFFF]);
    assert_eq!(text, ["s_cbranch_execz 0x0008", "s_branch 0x0004"]);
}

#[test]
fn waitcnt_fields() {
    // vmcnt = 0x3F (bits 3:0 + 15:14), expcnt = 7, lgkmcnt = 0x3F.
    assert_eq!(
        disasm(&[0xBF8C_FF7F]),
        ["s_waitcnt vmcnt(63) expcnt(7) lgkmcnt(63)"]
    );
}

fn corpus() -> Vec<Inst> {
    let s = Operand::Sgpr;
    let v = Operand::Vgpr;
    let mk = |kind, literal| Inst {
        offset: 0,
        kind,
        literal,
    };
    vec![
        mk(
            InstKind::Sop2 {
                op: 0,
                sdst: s(4),
                ssrc0: s(5),
                ssrc1: Operand::Literal,
            },
            Some(0xDEAD_BEEF),
        ),
        mk(
            InstKind::Sopk {
                op: 21,
                sdst: s(0),
                simm16: 0x1234,
            },
            Some(7),
        ),
        mk(
            InstKind::Sopk {
                op: 3,
                sdst: s(9),
                simm16: 0xFFFF,
            },
            None,
        ),
        mk(
            InstKind::Sop1 {
                op: 37,
                sdst: s(2),
                ssrc0: Operand::Int(-1),
            },
            None,
        ),
        mk(
            InstKind::Sopc {
                op: 4,
                ssrc0: Operand::M0,
                ssrc1: Operand::Float(prism_frontend::rdna2::operand::InlineFloat::InvTwoPi),
            },
            None,
        ),
        mk(
            InstKind::Sopp {
                op: 12,
                simm16: 0x0070,
            },
            None,
        ),
        mk(
            InstKind::Smem(Smem {
                op: 2,
                sbase: 3,
                sdata: s(8),
                glc: true,
                dlc: false,
                offset: 0x1F_FFFF,
                soffset: Operand::Null,
            }),
            None,
        ),
        mk(
            InstKind::Vop2 {
                op: 32,
                vdst: 1,
                src0: v(2),
                vsrc1: 3,
                ext: None,
            },
            Some(0x4000_0000),
        ),
        mk(
            InstKind::Vop2 {
                op: 3,
                vdst: 1,
                src0: Operand::Dpp16,
                vsrc1: 3,
                ext: Some(0xFF08_1102),
            },
            None,
        ),
        mk(
            InstKind::Vop1 {
                op: 1,
                vdst: 7,
                src0: Operand::Sdwa,
                ext: Some(0x0006_0605),
            },
            None,
        ),
        mk(
            InstKind::Vopc {
                op: 0x85,
                src0: Operand::Dpp8,
                vsrc1: 1,
                ext: Some(0xFAC6_8800),
            },
            None,
        ),
        mk(
            InstKind::Vop3(Vop3 {
                op: 0x14b,
                vdst: 9,
                sdst: None,
                abs: 0b101,
                opsel: 0,
                clamp: true,
                src0: v(1),
                src1: Operand::Literal,
                src2: s(3),
                omod: 2,
                neg: 0b010,
            }),
            Some(0x3F80_0000),
        ),
        mk(
            InstKind::Vop3(Vop3 {
                op: 0x30f,
                vdst: 1,
                sdst: Some(106),
                abs: 0,
                opsel: 0,
                clamp: false,
                src0: v(1),
                src1: v(2),
                src2: Operand::Int(0),
                omod: 0,
                neg: 0,
            }),
            None,
        ),
        mk(
            InstKind::Vop3p(Vop3p {
                op: 14,
                vdst: 3,
                neg_hi: 0b001,
                opsel: 0b010,
                opsel_hi: 0b111,
                clamp: false,
                src0: v(0),
                src1: v(1),
                src2: v(2),
                neg: 0b100,
            }),
            None,
        ),
        mk(
            InstKind::Ds(Ds {
                op: 55,
                offset0: 1,
                offset1: 9,
                gds: false,
                addr: 4,
                data0: 0,
                data1: 0,
                vdst: 10,
            }),
            None,
        ),
        mk(
            InstKind::Mubuf(Buffer {
                op: 28,
                offset: 0xFFF,
                offen: true,
                idxen: false,
                glc: true,
                dlc: true,
                lds: false,
                format: 0,
                vaddr: 1,
                vdata: 2,
                srsrc: 3,
                slc: true,
                tfe: false,
                soffset: Operand::Int(0),
            }),
            None,
        ),
        mk(
            InstKind::Mtbuf(Buffer {
                op: 11,
                offset: 16,
                offen: false,
                idxen: true,
                glc: false,
                dlc: false,
                lds: false,
                format: 0x4A,
                vaddr: 5,
                vdata: 6,
                srsrc: 1,
                slc: false,
                tfe: true,
                soffset: s(12),
            }),
            None,
        ),
        mk(
            InstKind::Mimg(Mimg {
                op: 34,
                nsa: 1,
                dim: 1,
                dlc: false,
                dmask: 0xF,
                unorm: false,
                glc: false,
                r128: false,
                tfe: false,
                lwe: false,
                slc: false,
                vaddr: 4,
                vdata: 0,
                srsrc: 2,
                ssamp: 3,
                a16: false,
                d16: true,
                nsa_addrs: vec![9, 12, 13, 0],
            }),
            None,
        ),
        mk(
            InstKind::Exp(Exp {
                en: 0b0011,
                tgt: 12,
                compr: true,
                done: false,
                vm: false,
                vsrc: [1, 2, 0, 0],
            }),
            None,
        ),
    ]
}

#[test]
fn corpus_round_trips_bit_exactly() {
    let mut offset = 0u32;
    let insts: Vec<Inst> = corpus()
        .into_iter()
        .map(|mut i| {
            i.offset = offset;
            offset += u32::try_from(i.size()).unwrap();
            i
        })
        .collect();
    let bytes = encode_all(&insts).expect("encodes");
    let decoded = decode_all(&bytes).expect("decodes");
    assert_eq!(decoded, insts);
    assert_eq!(encode_all(&decoded).unwrap(), bytes);
    // Every corpus instruction also disassembles to a known mnemonic.
    for i in &decoded {
        assert!(i.is_known(), "{}", i.mnemonic());
        assert!(!format_inst(i, WaveWidth::Wave32).is_empty());
    }
}

#[test]
fn encoder_rejects_inconsistent_instructions() {
    let lit_missing = Inst {
        offset: 0,
        kind: InstKind::Sop1 {
            op: 3,
            sdst: Operand::Sgpr(0),
            ssrc0: Operand::Literal,
        },
        literal: None,
    };
    assert!(encode(&lit_missing, &mut Vec::new()).is_err());
    let ext_missing = Inst {
        offset: 0,
        kind: InstKind::Vop1 {
            op: 1,
            vdst: 0,
            src0: Operand::Dpp16,
            ext: None,
        },
        literal: None,
    };
    assert!(encode(&ext_missing, &mut Vec::new()).is_err());
    let bad_sgpr = Inst {
        offset: 0,
        kind: InstKind::Sop1 {
            op: 3,
            sdst: Operand::Sgpr(120),
            ssrc0: Operand::Sgpr(0),
        },
        literal: None,
    };
    assert!(encode(&bad_sgpr, &mut Vec::new()).is_err());
}

#[test]
fn malformed_input_is_rejected_with_offsets() {
    // Truncated VOP3 (only the first dword).
    let e = decode_all(&words(&[0xBF81_0000, 0xD503_0005])).unwrap_err();
    assert_eq!(e.offset, 4);
    // Unaligned length.
    assert!(decode_all(&[0, 0, 0]).is_err());
    // FLAT encoding is reported as unsupported, not misdecoded.
    let e = decode_one(&words(&[0xDC00_0000, 0]), 0).unwrap_err();
    assert!(e.to_string().contains("FLAT"), "{e}");
    // EXP with reserved bits set.
    assert!(decode_one(&words(&[0xF800_280F, 0]), 0).is_err());
}

/// xorshift64* — deterministic, dependency-free pseudo-random source.
fn rng(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[test]
fn random_words_never_panic_and_accepted_words_round_trip() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut accepted = 0usize;
    for _ in 0..20_000 {
        let n = 1 + usize::try_from(rng(&mut state) % 4).unwrap();
        let ws: Vec<u32> = (0..n)
            .map(|_| u32::try_from(rng(&mut state) >> 32).unwrap())
            .collect();
        let bytes = words(&ws);
        if let Ok(inst) = decode_one(&bytes, 0) {
            accepted += 1;
            let mut out = Vec::new();
            encode(&inst, &mut out).unwrap_or_else(|e| {
                panic!("{ws:08X?} decoded as {inst:?} but failed to encode: {e}")
            });
            assert_eq!(out, bytes[..inst.size()], "round trip of {ws:08X?}");
            let _ = format_inst(&inst, WaveWidth::Wave64);
        }
    }
    assert!(
        accepted > 5_000,
        "only {accepted} random encodings accepted"
    );
}
