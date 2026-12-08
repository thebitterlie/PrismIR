// SPDX-License-Identifier: GPL-3.0-or-later
//! DXIL lifting and artifact-repair tests on the authored torture shaders.
//!
//! Golden IR files live in `tests/golden/`; regenerate them after an
//! intentional change with `PRISM_BLESS=1 cargo test -p prism-frontend`.

use std::path::PathBuf;

use prism_frontend::dxil::{lift_module, read_container, torture};
use prism_ir::interp::{run, Env};
use prism_ir::repair::{repair, RepairOptions};
use prism_ir::{
    print_function, structure, uniformity, verify, Function, Opcode, SampleKind, Uniformity,
};

fn golden(name: &str, actual: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name);
    if std::env::var_os("PRISM_BLESS").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("{} missing: run with PRISM_BLESS=1", path.display()));
    assert_eq!(
        expected.replace("\r\n", "\n"),
        actual,
        "golden mismatch for {name}"
    );
}

fn lift(name: &str) -> Function {
    let bytes = torture::build(name).expect("known torture shader");
    let shader = read_container(&bytes).expect("container");
    let lifted = lift_module(&shader.stream, &shader.module).expect("lifts");
    verify(&lifted.function).expect("verifies");
    lifted.function
}

fn count(f: &Function, pred: impl Fn(&Opcode) -> bool) -> usize {
    f.placed_insts()
        .filter(|&(_, i)| pred(&f.insts[i].op))
        .count()
}

fn bits(x: f32) -> u32 {
    x.to_bits()
}

// --- foliage: divergent derivatives -----------------------------------------------

fn foliage_env(wind: f32) -> Env {
    let mut env = Env::default();
    env.inputs.insert((0, 0, 0), bits(0.25));
    env.inputs.insert((0, 0, 1), bits(0.75));
    env.inputs.insert((1, 0, 0), bits(wind));
    env.cbuffers.insert((0, 0), [bits(0.5), 0, 0, 0]);
    env.texel = [0.2, 0.6, 0.1, 0.9];
    env
}

#[test]
fn foliage_lifts_with_a_divergent_selection() {
    let mut f = lift("foliage_alpha_test");
    assert_eq!(
        count(&f, |o| *o
            == Opcode::Sample {
                kind: SampleKind::Implicit,
                dims: 2
            }),
        1
    );
    assert_eq!(count(&f, |o| *o == Opcode::Discard), 1);
    let s = structure::analyze(&f);
    uniformity::analyze(&mut f, &s);
    assert_eq!(s.selections.len(), 1);
    let sel = &s.selections[0];
    assert_eq!(
        (sel.header.as_u32(), sel.merge.map(|m| m.as_u32())),
        (0, Some(2))
    );
    assert_eq!(f.values[sel.cond].uniformity, Uniformity::Divergent);
    assert!(s.loops.is_empty() && s.unstructured.is_empty() && !s.irreducible);
    golden("foliage_alpha_test.before.ir", &print_function(&f));
}

#[test]
fn foliage_derivatives_are_hoisted_into_uniform_flow() {
    let before = lift("foliage_alpha_test");
    let mut after = before.clone();
    let diags = repair(&mut after, &RepairOptions::STRICT).expect("repair verifies");
    assert!(diags.iter().any(|d| d.code == "I-DERIV-FIXED"), "{diags:?}");
    assert!(
        !diags.iter().any(|d| d.code.starts_with("W-DERIV")),
        "{diags:?}"
    );

    assert_eq!(
        count(
            &after,
            |o| matches!(o, Opcode::Sample { kind, .. } if kind.uses_implicit_derivatives())
        ),
        0
    );
    assert_eq!(
        count(&after, |o| *o
            == Opcode::Sample {
                kind: SampleKind::Grad,
                dims: 2
            }),
        1
    );
    // Derivatives live in the entry block, before any divergence.
    let entry = &after.blocks[after.entry];
    let entry_ops: Vec<&Opcode> = entry.insts.iter().map(|&i| &after.insts[i].op).collect();
    assert_eq!(
        entry_ops.iter().filter(|o| ***o == Opcode::DdxFine).count(),
        2
    );
    assert_eq!(
        entry_ops.iter().filter(|o| ***o == Opcode::DdyFine).count(),
        2
    );
    golden("foliage_alpha_test.after.ir", &print_function(&after));

    // Single-lane semantics are unchanged on both sides of the branch.
    for wind in [0.9, 0.1] {
        let env = foliage_env(wind);
        assert_eq!(
            run(&before, &env, 10_000).unwrap(),
            run(&after, &env, 10_000).unwrap(),
            "wind = {wind}"
        );
    }
    let taken = run(&after, &foliage_env(0.9), 10_000).unwrap();
    assert_eq!(taken.output_f32(0, 0, 3), Some(0.9));
    assert!(!taken.discarded);
}

// --- PBR: NaN / Inf --------------------------------------------------------------------

fn pbr_env(n: [f32; 3], l: [f32; 3]) -> Env {
    let mut env = Env::default();
    for (k, v) in n.iter().enumerate() {
        env.inputs
            .insert((0, 0, u8::try_from(k).unwrap()), bits(*v));
    }
    for (k, v) in l.iter().enumerate() {
        env.inputs
            .insert((1, 0, u8::try_from(k).unwrap()), bits(*v));
    }
    env.cbuffers
        .insert((0, 0), [bits(1.0), bits(0.8), bits(0.6), bits(4.0)]);
    env.cbuffers.insert((0, 1), [bits(0.5), 0, 0, 0]);
    env
}

fn rgb(f: &Function, env: &Env) -> [f32; 3] {
    let out = run(f, env, 10_000).unwrap();
    [0, 1, 2].map(|c| out.output_f32(0, 0, c).unwrap())
}

#[test]
fn pbr_nan_sources_are_sanitized() {
    let before = lift("pbr_nan_lighting");
    golden("pbr_nan_lighting.before.ir", &print_function(&before));
    let mut after = before.clone();
    let diags = repair(&mut after, &RepairOptions::REPAIR).expect("repair verifies");
    let codes: Vec<&str> = diags.iter().map(|d| d.code).collect();
    for code in [
        "I-NAN-LOG",
        "I-NAN-RSQ",
        "I-NAN-SQRT",
        "I-NAN-MUL0",
        "I-NAN-OUTPUT",
        "I-IEEE-LEGACY-MUL",
    ] {
        assert!(codes.contains(&code), "missing {code} in {codes:?}");
    }
    assert_eq!(
        count(&after, |o| *o == Opcode::FMulLegacy),
        0,
        "legacy multiplies must be lowered"
    );
    golden("pbr_nan_lighting.after.ir", &print_function(&after));

    // Back-facing light and a zero-length light vector: NaN before, finite after.
    let back_facing = pbr_env([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]);
    let zero_light = pbr_env([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]);
    for env in [&back_facing, &zero_light] {
        assert!(
            rgb(&before, env).iter().any(|c| c.is_nan()),
            "expected NaN before repair"
        );
        assert!(
            rgb(&after, env).iter().all(|c| c.is_finite()),
            "expected finite after repair: {:?}",
            rgb(&after, env)
        );
    }
    // A well-lit pixel is bit-identical.
    let lit = pbr_env([0.0, 0.6, 0.8], [0.0, 0.0, 1.0]);
    let (b, a) = (rgb(&before, &lit), rgb(&after, &lit));
    assert_eq!(b.map(f32::to_bits), a.map(f32::to_bits));
    assert!(b.iter().all(|c| c.is_finite() && *c > 0.0));
}

#[test]
fn strict_precision_preserves_nan_semantics() {
    let before = lift("pbr_nan_lighting");
    let mut strict = before.clone();
    let diags = repair(&mut strict, &RepairOptions::STRICT).unwrap();
    assert!(
        diags.iter().all(|d| !d.code.starts_with("I-NAN")),
        "{diags:?}"
    );
    let env = pbr_env([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]);
    assert_eq!(
        rgb(&before, &env).map(f32::to_bits),
        rgb(&strict, &env).map(f32::to_bits)
    );
}

/// Zero-trust: corrupted torture shaders must be rejected or lifted to verified IR, never panic.
#[test]
fn mutated_shaders_never_panic_in_lifting_or_repair() {
    let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
    let mut next = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let mut lifted = 0;
    for name in torture::NAMES {
        let base = torture::build(name).unwrap();
        for _ in 0..1_500 {
            let mut b = base.clone();
            for _ in 0..1 + next() % 4 {
                let i = usize::try_from(next() % u64::try_from(b.len()).unwrap()).unwrap();
                b[i] ^= u8::try_from(next() & 0xFF).unwrap().max(1);
            }
            let Ok(shader) = read_container(&b) else {
                continue;
            };
            if let Ok(l) = lift_module(&shader.stream, &shader.module) {
                lifted += 1;
                let mut f = l.function;
                repair(&mut f, &RepairOptions::REPAIR).expect("repair keeps lifted IR valid");
            }
        }
    }
    assert!(lifted > 0);
}
