// SPDX-License-Identifier: GPL-3.0-or-later
//! CFG reconstruction and lifting of the hand-authored torture programs.

use std::path::PathBuf;

use prism_frontend::hexfile::parse_hex_words;
use prism_frontend::rdna2::cfg::{LoopKind, MachineCfg, MaskRegion};
use prism_frontend::rdna2::{decode_all, lift, LiftOptions, LiveInAbi, Operand};
use prism_ir::{print_function, verify, BranchKind, Opcode, Terminator, WaveWidth};

fn torture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/torture/rdna2")
        .join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    parse_hex_words(&text).expect("valid hex")
}

fn opts(name: &str) -> LiftOptions {
    LiftOptions {
        name: name.into(),
        wave: WaveWidth::Wave64,
        abi: None,
    }
}

fn count_ops(f: &prism_ir::Function, pred: impl Fn(&Opcode) -> bool) -> usize {
    f.placed_insts()
        .filter(|&(_, i)| pred(&f.insts[i].op))
        .count()
}

#[test]
fn if_else_region_is_reconstructed() {
    let code = torture("if_else_exec.hex");
    let insts = decode_all(&code).unwrap();
    let cfg = MachineCfg::build(&insts).unwrap();
    assert_eq!(cfg.blocks.len(), 5);
    assert_eq!(
        cfg.regions,
        vec![MaskRegion::IfElse {
            cond: 0,
            then_entry: 1,
            else_entry: 2,
            merge: 4,
            save: Operand::Sgpr(0)
        }]
    );
    assert!(cfg.loops.is_empty());
    assert!(!cfg.irreducible);
    assert!(cfg.diagnostics.is_empty(), "{:?}", cfg.diagnostics);
}

#[test]
fn if_else_lifts_with_explicit_lane_merges() {
    let code = torture("if_else_exec.hex");
    let insts = decode_all(&code).unwrap();
    let cfg = MachineCfg::build(&insts).unwrap();
    let lifted = lift(&insts, &cfg, &opts("if_else")).unwrap();
    let f = &lifted.function;
    verify(f).unwrap();
    // Both arms write v2 under a narrowed EXEC: their writes must be predicated.
    assert_eq!(
        count_ops(f, |o| *o == Opcode::LaneMerge),
        2,
        "{}",
        print_function(f)
    );
    assert_eq!(count_ops(f, |o| *o == Opcode::FAdd), 1);
    assert_eq!(count_ops(f, |o| *o == Opcode::FMul), 1);
    assert_eq!(count_ops(f, |o| *o == Opcode::Ballot), 1);
    let execz = f
        .blocks
        .iter()
        .filter(|(_, b)| {
            matches!(
                b.terminator,
                Some(Terminator::BrIf {
                    kind: BranchKind::ExecZero,
                    ..
                })
            )
        })
        .count();
    assert_eq!(execz, 2);
    let text = print_function(f);
    assert!(
        text.contains("if.masked then=bb2 else=bb3 merge=bb5 save=s[0:1]"),
        "{text}"
    );
    assert!(text.contains("isa.exp"), "{text}");
    // Deterministic output.
    let again = lift(&insts, &cfg, &opts("if_else")).unwrap();
    assert_eq!(text, print_function(&again.function));
}

#[test]
fn divergent_loop_is_classified() {
    let code = torture("divergent_loop.hex");
    let insts = decode_all(&code).unwrap();
    let cfg = MachineCfg::build(&insts).unwrap();
    assert_eq!(cfg.loops.len(), 1);
    let l = &cfg.loops[0];
    assert_eq!(
        (l.header, l.latches.as_slice(), l.kind),
        (1, &[1][..], LoopKind::Divergent)
    );
    assert_eq!(l.break_mask, Some(Operand::Sgpr(2)));
    let lifted = lift(&insts, &cfg, &opts("loop")).unwrap();
    let f = &lifted.function;
    verify(f).unwrap();
    let text = print_function(f);
    assert!(
        text.contains("loop.divergent latches=[bb2] break_mask=s[2:3]"),
        "{text}"
    );
    assert!(text.contains("[execnz]"), "{text}");
    // The loop-carried v0 and break mask become block parameters of the header.
    let header = prism_ir::BlockId::from_index(2);
    assert!(f.blocks[header].params.len() >= 3, "{text}");
}

#[test]
fn straight_line_code_has_no_lane_merges() {
    let code = torture("legacy_mul_wave.hex");
    let insts = decode_all(&code).unwrap();
    let cfg = MachineCfg::build(&insts).unwrap();
    let lifted = lift(&insts, &cfg, &opts("legacy")).unwrap();
    let f = &lifted.function;
    verify(f).unwrap();
    let text = print_function(f);
    assert_eq!(count_ops(f, |o| *o == Opcode::LaneMerge), 0, "{text}");
    assert_eq!(count_ops(f, |o| *o == Opcode::FMulLegacy), 1, "{text}");
    assert_eq!(count_ops(f, |o| *o == Opcode::MbcntLo), 1);
    assert_eq!(count_ops(f, |o| *o == Opcode::MbcntHi), 1);
    assert_eq!(count_ops(f, |o| *o == Opcode::ReadLane), 1);
    assert!(
        text.contains("fadd %") && text.contains("[neg(1)]"),
        "{text}"
    );
    assert!(text.contains("const 0.5 (0x3f000000)"), "{text}");
}

#[test]
fn abi_reports_uninitialised_registers() {
    let code = torture("legacy_mul_wave.hex");
    let insts = decode_all(&code).unwrap();
    let cfg = MachineCfg::build(&insts).unwrap();
    // Declare only v0 as a live-in: v1 and v4 are read before being written.
    let o = LiftOptions {
        abi: Some(LiveInAbi { sgprs: 0, vgprs: 1 }),
        ..opts("abi")
    };
    let lifted = lift(&insts, &cfg, &o).unwrap();
    let codes: Vec<&str> = lifted.diagnostics.iter().map(|d| d.code).collect();
    assert_eq!(
        codes.iter().filter(|c| **c == "E-UNINIT-VGPR").count(),
        2,
        "{:?}",
        lifted.diagnostics
    );
}

#[test]
fn bad_branch_target_is_an_error() {
    // s_branch into the middle of a 64-bit instruction.
    let words: Vec<u8> = [0xBF82_0000u32, 0xD503_0005, 0x4002_0903, 0xBF81_0000]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let mut code = words;
    // Patch the branch to target offset 0x8 (second dword of the VOP3).
    code[0..4].copy_from_slice(&0xBF82_0001u32.to_le_bytes());
    let insts = decode_all(&code).unwrap();
    assert!(MachineCfg::build(&insts).is_err());
}

use prism_ir::EntityId as _;
