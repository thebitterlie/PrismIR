// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end tests of `prism inspect` on the in-repo torture shaders.

use std::path::PathBuf;
use std::process::{Command, Output};

fn torture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/torture/rdna2")
        .join(name)
}

fn prism(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_prism"))
        .args(args)
        .output()
        .expect("runs prism")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

#[test]
fn dump_ir_on_if_else() {
    let path = torture("if_else_exec.hex");
    let o = prism(&[
        "inspect",
        path.to_str().unwrap(),
        "--disasm",
        "--cfg",
        "--dump-ir",
    ]);
    let text = stdout(&o);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{text}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(text.contains("0x0004: BE80246A"), "{text}");
    assert!(text.contains("s_and_saveexec_b64 s[0:1], vcc"), "{text}");
    assert!(
        text.contains("region if/else: cond=B0 then=B1 else=B2 merge=B4 save=s[0:1]"),
        "{text}"
    );
    assert!(text.contains("func @if_else_exec wave64 {"), "{text}");
    assert!(text.contains("lane_merge"), "{text}");
}

#[test]
fn default_output_is_disasm_and_cfg() {
    let path = torture("divergent_loop.hex");
    let o = prism(&["inspect", path.to_str().unwrap()]);
    let text = stdout(&o);
    assert_eq!(o.status.code(), Some(0), "{text}");
    assert!(text.contains("== disassembly =="));
    assert!(
        text.contains("loop divergent: header=B1 body=[B1] break_mask=s[2:3]"),
        "{text}"
    );
    assert!(!text.contains("== ir =="));
}

#[test]
fn uninitialised_registers_set_error_exit_code() {
    let path = torture("legacy_mul_wave.hex");
    let o = prism(&[
        "inspect",
        path.to_str().unwrap(),
        "--dump-ir",
        "--live-in-vgprs",
        "1",
        "--live-in-sgprs",
        "0",
    ]);
    let text = stdout(&o);
    assert_eq!(o.status.code(), Some(11), "{text}");
    assert!(text.contains("error[E-UNINIT-VGPR]"), "{text}");
}

#[test]
fn wave32_mode_changes_mask_width() {
    let path = torture("if_else_exec.hex");
    let o = prism(&[
        "inspect",
        path.to_str().unwrap(),
        "--dump-ir",
        "--wave-mode",
        "wave32",
    ]);
    let text = stdout(&o);
    assert!(text.contains("func @if_else_exec wave32 {"), "{text}");
    // Wave32 compares write only vcc_lo.
    assert!(text.contains("v_cmp_gt_f32 vcc_lo, v0, v1"), "{text}");
}

#[test]
fn usage_errors() {
    assert_eq!(prism(&["inspect"]).status.code(), Some(64));
    assert_eq!(
        prism(&["inspect", "x", "--wave-mode", "wave16"])
            .status
            .code(),
        Some(64)
    );
    assert_eq!(
        prism(&["inspect", "does-not-exist.hex"]).status.code(),
        Some(1)
    );
    assert_eq!(prism(&["bogus"]).status.code(), Some(64));
}

fn torture_file(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed); // uniqueness only; no ordering needed
    let path = std::env::temp_dir().join(format!("prism-{}-{n}-{name}.dxbc", std::process::id()));
    let o = prism(&["torture", name, "-o", path.to_str().unwrap()]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    path
}

#[test]
fn dxil_foliage_check_and_repair() {
    let path = torture_file("foliage_alpha_test");
    let p = path.to_str().unwrap();

    let check = prism(&["inspect", p, "--check-divergence"]);
    let text = stdout(&check);
    assert_eq!(check.status.code(), Some(10), "{text}");
    assert!(text.contains("warning[W-DERIV-003]"), "{text}");

    let fixed = prism(&["inspect", p, "--dump-ir", "--repair"]);
    let text = stdout(&fixed);
    assert_eq!(fixed.status.code(), Some(0), "{text}");
    assert!(text.contains("sample.implicit[2]"), "{text}");
    let repaired = text
        .split("== ir (repaired) ==")
        .nth(1)
        .and_then(|r| r.split("== diagnostics ==").next())
        .expect("repaired section");
    assert!(
        repaired.contains("sample.grad[2]") && !repaired.contains("sample.implicit"),
        "{repaired}"
    );
    assert!(text.contains("info[I-DERIV-FIXED]"), "{text}");
    let _ = std::fs::remove_file(path);
}

#[test]
fn dxil_pbr_nan_check_and_strict_mode() {
    let path = torture_file("pbr_nan_lighting");
    let p = path.to_str().unwrap();

    let check = prism(&["inspect", p, "--check-nans"]);
    let text = stdout(&check);
    assert_eq!(check.status.code(), Some(10), "{text}");
    assert!(text.matches("warning[W-NAN-001]").count() >= 4, "{text}");

    let strict = prism(&["inspect", p, "--repair", "--strict-precision"]);
    let text = stdout(&strict);
    assert_eq!(strict.status.code(), Some(0), "{text}");
    assert!(
        text.contains("== ir (repaired, strict precision) =="),
        "{text}"
    );
    assert!(!text.contains("I-NAN"), "{text}");
    let _ = std::fs::remove_file(path);
}

#[test]
fn torture_usage_errors() {
    assert_eq!(prism(&["torture"]).status.code(), Some(64));
    assert_eq!(
        prism(&["torture", "nope", "-o", "x"]).status.code(),
        Some(64)
    );
}

#[test]
fn wave64_lowering_to_wave32() {
    let path = torture("wave64_lane_ops.hex");
    let o = prism(&[
        "inspect",
        path.to_str().unwrap(),
        "--dump-ir",
        "--target-wave-size",
        "32",
    ]);
    let text = stdout(&o);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{text}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(
        text.contains("; transformations: wave64 -> wave32 lowering"),
        "{text}"
    );
    assert!(text.contains("func @wave64_lane_ops wave32 {"), "{text}");
    for op in [
        "subgroup.invocation_id",
        "subgroup.ballot",
        "subgroup.shuffle",
        "isa.exp.pair64",
    ] {
        assert!(text.contains(op), "missing {op}: {text}");
    }
    for gone in [
        "= ballot",
        "= lane_merge",
        "= readlane",
        "= readfirstlane",
        "= writelane",
        "= mbcnt",
        "= wave.swizzle",
        "= wave.permlane16",
    ] {
        let ir = text
            .split("== ir ==")
            .nth(1)
            .unwrap()
            .split("== diagnostics ==")
            .next()
            .unwrap();
        assert!(!ir.contains(gone), "logical op {gone} survived: {ir}");
    }
    assert!(text.contains("info[I-WAVE-MODE-P]"), "{text}");
    assert_eq!(
        prism(&[
            "inspect",
            path.to_str().unwrap(),
            "--target-wave-size",
            "16"
        ])
        .status
        .code(),
        Some(64)
    );
}

#[test]
fn bindless_material_is_bounded() {
    let path = torture_file("bindless_material");
    let p = path.to_str().unwrap();
    let o = prism(&[
        "inspect",
        p,
        "--dump-ir",
        "--bindless",
        "--descriptor-count",
        "64",
    ]);
    let text = stdout(&o);
    assert_eq!(o.status.code(), Some(10), "{text}");
    assert_eq!(text.matches("warning[W-BINDLESS-002]").count(), 2, "{text}");
    assert_eq!(text.matches("info[I-BINDLESS-GUARD]").count(), 2, "{text}");
    assert!(text.contains("create_handle[srv,0,non_uniform]"), "{text}");
    let unbounded = prism(&["inspect", p, "--bindless"]);
    assert!(stdout(&unbounded).contains("warning[W-BINDLESS-001]"));
    assert_eq!(
        prism(&["inspect", p, "--bindless", "--descriptor-table", "x0:1"])
            .status
            .code(),
        Some(64)
    );
    let _ = std::fs::remove_file(path);
}

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("prism-{}-{name}", std::process::id()))
}

fn spv_words(path: &PathBuf) -> Vec<u32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn compile_dxil_foliage_to_spirv() {
    let input = torture_file("foliage_alpha_test");
    let out = tmp("foliage.spv");
    let o = prism(&[
        "compile",
        input.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--repair",
        "--emit-asm",
    ]);
    let text = stdout(&o);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{text}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(
        text.contains("OpImageSampleExplicitLod") && text.contains("verified"),
        "{text}"
    );
    let words = spv_words(&out);
    assert_eq!(words[0], 0x0723_0203);
    prism_backend::spirv::verify(&words).expect("written module verifies");
    let _ = std::fs::remove_file(out);
    let _ = std::fs::remove_file(input);
}

#[test]
fn compile_rdna_wave64_for_wave32_devices() {
    let out = tmp("lanes.spv");
    let path = torture("wave64_lane_ops.hex");
    let o = prism(&[
        "compile",
        path.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--repair",
        "--strict-precision",
        "--target-wave-size",
        "32",
    ]);
    let text = stdout(&o);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{text}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(text.contains("set 1 binding 1: PrismTrace"), "{text}");
    prism_backend::spirv::verify(&spv_words(&out)).expect("written module verifies");
    let _ = std::fs::remove_file(out);

    let bindless = torture_file("bindless_material");
    let out = tmp("bindless.spv");
    let o = prism(&[
        "compile",
        bindless.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--bindless",
        "--descriptor-count",
        "64",
    ]);
    assert_eq!(
        o.status.code(),
        Some(10),
        "W-BINDLESS-002 warnings expected: {}",
        stdout(&o)
    );
    prism_backend::spirv::verify(&spv_words(&out)).expect("written module verifies");
    let _ = std::fs::remove_file(out);
    let _ = std::fs::remove_file(bindless);

    assert_eq!(
        prism(&["compile", path.to_str().unwrap()]).status.code(),
        Some(64)
    );
}

#[test]
fn compile_to_dxil_with_scheduling() {
    let input = torture_file("pbr_nan_lighting");
    let out = tmp("pbr.dxbc");
    let o = prism(&[
        "compile",
        input.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--target",
        "dxil",
        "--repair",
        "--schedule",
        "--vgpr-budget",
        "32",
    ]);
    let text = stdout(&o);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{text}\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(
        text.contains("round-trip verified") && text.contains("scheduled with a 32-VGPR budget"),
        "{text}"
    );
    assert!(
        text.contains("before: peak") && text.contains("after : peak"),
        "{text}"
    );
    let bytes = std::fs::read(&out).unwrap();
    assert!(bytes.starts_with(b"DXBC"));
    let _ = std::fs::remove_file(out);
    let _ = std::fs::remove_file(input);

    let rdna = torture("if_else_exec.hex");
    let o = prism(&[
        "compile",
        rdna.to_str().unwrap(),
        "-o",
        tmp("x.dxbc").to_str().unwrap(),
        "--target",
        "dxil",
    ]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("pixel shaders"));
    let p = prism(&[
        "compile",
        rdna.to_str().unwrap(),
        "-o",
        tmp("p.spv").to_str().unwrap(),
        "--report-pressure",
    ]);
    assert!(
        stdout(&p).contains("register pressure: peak"),
        "{}",
        stdout(&p)
    );
    assert_eq!(
        prism(&[
            "compile",
            rdna.to_str().unwrap(),
            "-o",
            "x",
            "--target",
            "metal"
        ])
        .status
        .code(),
        Some(64)
    );
}
