// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end: torture shaders → lift → repair → (Wave64→Wave32) → SPIR-V 1.6 → internal verifier.

use std::path::PathBuf;

use prism_backend::spirv::{disassemble, emit, verify, SpirvOptions, Stage};
use prism_frontend::dxil::{lift_module, read_container, torture};
use prism_frontend::hexfile::parse_hex_words;
use prism_frontend::rdna2::{decode_all, lift, LiftOptions, MachineCfg};
use prism_ir::bindless::{lower_bindless, BindingLayout, DescriptorRange};
use prism_ir::repair::{repair, RepairOptions};
use prism_ir::{Function, ResourceClass, WaveWidth};

fn dxil(name: &str) -> Function {
    let bytes = torture::build(name).unwrap();
    let s = read_container(&bytes).unwrap();
    lift_module(&s.stream, &s.module).unwrap().function
}

fn rdna(name: &str) -> Function {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/torture/rdna2")
        .join(name);
    let code = parse_hex_words(&std::fs::read_to_string(path).unwrap()).unwrap();
    let insts = decode_all(&code).unwrap();
    let cfg = MachineCfg::build(&insts).unwrap();
    lift(
        &insts,
        &cfg,
        &LiftOptions {
            name: name.trim_end_matches(".hex").into(),
            wave: WaveWidth::Wave64,
            abi: None,
        },
    )
    .unwrap()
    .function
}

fn fragment() -> SpirvOptions {
    SpirvOptions {
        stage: Stage::Fragment,
        entry_point: "main".into(),
    }
}

fn compute(lanes: u32) -> SpirvOptions {
    SpirvOptions {
        stage: Stage::Compute {
            local_size: [lanes, 1, 1],
        },
        entry_point: "main".into(),
    }
}

fn compile(f: &Function, opts: &SpirvOptions) -> (Vec<u32>, String) {
    let m = emit(f, opts).unwrap_or_else(|e| panic!("{e}\n{}", prism_ir::print_function(f)));
    verify(&m.words).unwrap_or_else(|e| panic!("{e:?}\n{}", disassemble(&m.words)));
    let text = disassemble(&m.words);
    (m.words, text)
}

#[test]
fn foliage_repaired_uses_explicit_gradients() {
    let mut f = dxil("foliage_alpha_test");
    repair(&mut f, &RepairOptions::REPAIR).unwrap();
    let (_, text) = compile(&f, &fragment());
    for needle in [
        "OpImageSampleExplicitLod",
        "OpDPdxFine",
        "OpDPdyFine",
        "OpDemoteToHelperInvocation",
        "OpSelectionMerge",
        "OpPhi",
        "OpEntryPoint 4",
    ] {
        assert!(text.contains(needle), "missing {needle}:\n{text}");
    }
    assert!(!text.contains("OpImageSampleImplicitLod"), "{text}");

    // Unrepaired: still valid SPIR-V, with the original implicit-LOD sample.
    let (_, raw) = compile(&dxil("foliage_alpha_test"), &fragment());
    assert!(raw.contains("OpImageSampleImplicitLod"), "{raw}");
}

#[test]
fn pbr_repaired_compiles() {
    let mut f = dxil("pbr_nan_lighting");
    repair(&mut f, &RepairOptions::REPAIR).unwrap();
    let (_, text) = compile(&f, &fragment());
    assert!(text.contains("OpExtInstImport \"GLSL.std.450\""), "{text}");
    assert!(text.contains("OpExtInst"), "{text}");
}

#[test]
fn bindless_material_uses_non_uniform_runtime_arrays() {
    let mut f = dxil("bindless_material");
    let layout = BindingLayout {
        ranges: vec![
            DescriptorRange {
                class: ResourceClass::Srv,
                range: 0,
                count: Some(64),
            },
            DescriptorRange {
                class: ResourceClass::Sampler,
                range: 0,
                count: Some(1),
            },
        ],
        resource_heap: Some(1024),
        ..BindingLayout::default()
    };
    lower_bindless(&mut f, &layout);
    let m = emit(&f, &fragment()).unwrap();
    verify(&m.words).unwrap();
    let text = disassemble(&m.words);
    for needle in [
        "OpTypeRuntimeArray",
        "OpDecorate",
        "OpCapability 5302",
        "OpCapability 5301",
    ] {
        assert!(text.contains(needle), "missing {needle}:\n{text}");
    }
    // NonUniform (5300) on the per-lane material index chain.
    assert!(
        text.lines()
            .any(|l| l.contains("OpDecorate") && l.trim_end().ends_with(" 5300")),
        "{text}"
    );
    assert_eq!(m.bindings.len(), 3, "{:?}", m.bindings);
}

#[test]
fn rdna_torture_shaders_compile_native_and_lowered() {
    for name in [
        "if_else_exec.hex",
        "divergent_loop.hex",
        "legacy_mul_wave.hex",
        "wave64_lane_ops.hex",
    ] {
        let mut f = rdna(name);
        repair(&mut f, &RepairOptions::STRICT).unwrap();
        // Native Wave64 (e.g. RDNA in wave64 mode).
        let (_, native) = compile(&f, &compute(64));
        assert!(native.contains("OpEntryPoint 5"), "{name}: {native}");
        // Lane-paired for Wave32 devices.
        let lowered = prism_wave::lower(&f, WaveWidth::Wave32).unwrap().function;
        let (_, text) = compile(&lowered, &compute(32));
        assert!(
            text.contains("OpStore"),
            "{name}: exports must reach the trace buffer\n{text}"
        );
        if name == "divergent_loop.hex" {
            assert!(text.contains("OpLoopMerge"), "{text}");
        }
        if name == "wave64_lane_ops.hex" {
            for needle in ["OpGroupNonUniformBallot", "OpGroupNonUniformShuffle"] {
                assert!(text.contains(needle), "{needle} missing\n{text}");
            }
        }
        if name == "if_else_exec.hex" {
            assert!(text.contains("OpSelectionMerge"), "{text}");
        }
    }
}

#[test]
fn emission_is_deterministic() {
    let mut f = dxil("foliage_alpha_test");
    repair(&mut f, &RepairOptions::REPAIR).unwrap();
    let a = emit(&f, &fragment()).unwrap().words;
    let b = emit(&f.clone(), &fragment()).unwrap().words;
    assert_eq!(a, b);
}

// --- the verifier rejects broken modules --------------------------------------------------------

fn valid() -> Vec<u32> {
    let mut f = dxil("foliage_alpha_test");
    repair(&mut f, &RepairOptions::REPAIR).unwrap();
    emit(&f, &fragment()).unwrap().words
}

fn instructions(words: &[u32]) -> Vec<(usize, u16, usize)> {
    let (_, insts) = prism_backend::spirv::verify::parse(words).unwrap();
    insts
        .iter()
        .map(|p| (p.word, p.opcode, p.operands.len() + 1))
        .collect()
}

fn without(words: &[u32], at: usize, len: usize) -> Vec<u32> {
    let mut w = words.to_vec();
    w.drain(at..at + len);
    w
}

#[test]
fn verifier_rejects_missing_selection_merge() {
    let words = valid();
    let (at, _, len) = *instructions(&words)
        .iter()
        .find(|i| i.1 == prism_backend::spirv::spec::op::SELECTION_MERGE)
        .unwrap();
    let errs = verify(&without(&words, at, len)).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.message.contains("without OpSelectionMerge")),
        "{errs:?}"
    );
}

#[test]
fn verifier_rejects_bad_ids_types_and_dominance() {
    let words = valid();
    // Id outside the bound.
    let mut w = words.clone();
    w[3] = 2;
    assert!(verify(&w).is_err());
    // Bad magic.
    let mut w = words.clone();
    w[0] = 0;
    assert!(verify(&w).is_err());
    // An OpFAdd/OpFMul whose result type is made `bool`.
    let insts = instructions(&words);
    let (at, _, _) = *insts
        .iter()
        .find(|i| {
            i.1 == prism_backend::spirv::spec::op::F_MUL
                || i.1 == prism_backend::spirv::spec::op::F_ADD
        })
        .unwrap();
    let bool_ty = insts
        .iter()
        .find(|i| i.1 == prism_backend::spirv::spec::op::TYPE_BOOL)
        .map(|i| words[i.0 + 1])
        .unwrap();
    let mut w = words.clone();
    w[at + 1] = bool_ty;
    assert!(verify(&w)
        .unwrap_err()
        .iter()
        .any(|e| e.message.contains("float result type")));
    // Dominance: move the first OpDPdxFine's operand to a value defined later in the block.
    let (dx, _, _) = *insts
        .iter()
        .find(|i| i.1 == prism_backend::spirv::spec::op::DPDX_FINE)
        .unwrap();
    let later = insts
        .iter()
        .filter(|i| i.0 > dx && i.1 == prism_backend::spirv::spec::op::DPDY_FINE)
        .map(|i| words[i.0 + 2])
        .next()
        .unwrap();
    let mut w = words;
    w[dx + 3] = later;
    assert!(verify(&w)
        .unwrap_err()
        .iter()
        .any(|e| e.message.contains("not dominated")));
}

#[test]
#[ignore = "prints a disassembly for manual review"]
fn print_foliage() {
    let mut f = dxil("foliage_alpha_test");
    repair(&mut f, &RepairOptions::REPAIR).unwrap();
    println!("{}", compile(&f, &fragment()).1);
}

/// Zero-trust: the verifier must reject or accept arbitrary corruptions without panicking.
#[test]
fn verifier_never_panics_on_corrupted_modules() {
    let base = valid();
    let mut state = 0x5EED_1234_ABCD_9876u64;
    let mut next = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let mut rejected = 0;
    for _ in 0..4_000 {
        let mut w = base.clone();
        for _ in 0..1 + next() % 3 {
            let i = usize::try_from(next() % u64::try_from(w.len()).unwrap()).unwrap();
            match next() % 3 {
                0 => w[i] ^= 1 << (next() % 32),
                1 => w[i] = u32::try_from(next() >> 40).unwrap(),
                _ => {
                    w.truncate(i.max(5));
                }
            }
        }
        if verify(&w).is_err() {
            rejected += 1;
        }
        let _ = disassemble(&w);
    }
    assert!(rejected > 3_000, "only {rejected} corruptions detected");
}

#[test]
fn ubershader_is_valid_and_covers_the_material_permutations() {
    let u = prism_backend::ubershader::generate().expect("generated and verified");
    verify(&u.words).unwrap();
    let text = disassemble(&u.words);
    for needle in [
        "OpSpecConstant",
        "OpDecorate %", // SpecId / Block / bindings
        "OpVariable",   // push constants and textures
        "OpImageSampleImplicitLod",
        "OpDemoteToHelperInvocation",
        "OpSelectionMerge",
        "OpEntryPoint 4",
        "\"PrismMaterial\"",
        "\"PRISM_FEATURE_MASK\"",
    ] {
        assert!(text.contains(needle), "missing {needle}:\n{text}");
    }
    // Push constants live in storage class 9.
    assert!(
        text.lines()
            .any(|l| l.contains("OpVariable") && l.trim_end().ends_with(" 9")),
        "{text}"
    );
    assert_eq!(u.bindings.len(), 4);
    // Fast to compile: a small, straight-line module.
    assert!(u.words.len() < 1500, "{} words", u.words.len());
    assert_eq!(
        prism_backend::ubershader::generate().unwrap().words,
        u.words,
        "deterministic"
    );
    // Only the alpha clip branches.
    assert_eq!(text.matches("OpBranchConditional").count(), 1);
}
