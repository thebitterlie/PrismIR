// SPDX-License-Identifier: GPL-3.0-or-later
//! DXIL emission round trips (IR → DXIL → PrismIR's DXIL frontend → IR) and
//! register-pressure / scheduling tests.

use prism_backend::dxil::{emit_dxil, DxilOptions};
use prism_backend::sched::{analyze_pressure, schedule, OccupancyModel, ScheduleOptions};
use prism_frontend::dxil::{lift_module, read_container, torture};
use prism_ir::bindless::{lower_bindless, BindingLayout, DescriptorRange};
use prism_ir::interp::{run, Env, Outcome};
use prism_ir::repair::{repair, RepairOptions};
use prism_ir::{
    verify, ConstValue, FloatFlags, Function, Opcode, ResourceClass, SampleKind, ScalarType,
    Terminator, Type, Uniformity, WaveWidth,
};

fn lift_bytes(bytes: &[u8]) -> Function {
    let s = read_container(bytes).expect("container");
    let l = lift_module(&s.stream, &s.module).expect("lifts back");
    verify(&l.function).expect("lifted IR verifies");
    l.function
}

fn torture_ir(name: &str) -> Function {
    lift_bytes(&torture::build(name).unwrap())
}

fn roundtrip(f: &Function) -> Function {
    let m = emit_dxil(f, &DxilOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{}", prism_ir::print_function(f)));
    lift_bytes(&m.container)
}

fn bits(x: f32) -> u32 {
    x.to_bits()
}

fn foliage_env(wind: f32) -> Env {
    let mut env = Env::default();
    env.inputs.insert((0, 0, 0), bits(0.25));
    env.inputs.insert((0, 0, 1), bits(0.75));
    env.inputs.insert((1, 0, 0), bits(wind));
    env.cbuffers.insert((0, 0), [bits(0.5), 0, 0, 0]);
    env.texel = [0.2, 0.6, 0.1, 0.9];
    env
}

fn pbr_env(n: [f32; 3], l: [f32; 3]) -> Env {
    let mut env = Env::default();
    for k in 0..3u8 {
        env.inputs.insert((0, 0, k), bits(n[usize::from(k)]));
        env.inputs.insert((1, 0, k), bits(l[usize::from(k)]));
    }
    env.cbuffers
        .insert((0, 0), [bits(1.0), bits(0.8), bits(0.6), bits(4.0)]);
    env.cbuffers.insert((0, 1), [bits(0.5), 0, 0, 0]);
    env
}

fn same(a: &Function, b: &Function, env: &Env) {
    let (x, y): (Outcome, Outcome) = (run(a, env, 100_000).unwrap(), run(b, env, 100_000).unwrap());
    assert_eq!(x, y);
}

fn count(f: &Function, pred: impl Fn(&Opcode) -> bool) -> usize {
    f.placed_insts()
        .filter(|&(_, i)| pred(&f.insts[i].op))
        .count()
}

#[test]
fn foliage_round_trips_before_and_after_repair() {
    let raw = torture_ir("foliage_alpha_test");
    let mut fixed = raw.clone();
    repair(&mut fixed, &RepairOptions::REPAIR).unwrap();
    for f in [&raw, &fixed] {
        let back = roundtrip(f);
        for wind in [0.9, 0.1] {
            same(f, &back, &foliage_env(wind));
        }
        for op in [Opcode::Discard, Opcode::DdxFine, Opcode::DdyFine] {
            assert_eq!(count(f, |o| *o == op), count(&back, |o| *o == op), "{op:?}");
        }
    }
    let back = roundtrip(&fixed);
    assert_eq!(
        count(&back, |o| *o
            == Opcode::Sample {
                kind: SampleKind::Grad,
                dims: 2
            }),
        1
    );
    assert_eq!(
        count(
            &back,
            |o| matches!(o, Opcode::Sample { kind, .. } if kind.uses_implicit_derivatives())
        ),
        0
    );
}

#[test]
fn pbr_round_trips_with_identical_nan_behaviour() {
    let raw = torture_ir("pbr_nan_lighting");
    let mut fixed = raw.clone();
    repair(&mut fixed, &RepairOptions::REPAIR).unwrap();
    let envs = [
        pbr_env([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),
        pbr_env([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
        pbr_env([0.0, 0.6, 0.8], [0.0, 0.0, 1.0]),
    ];
    for f in [&raw, &fixed] {
        let back = roundtrip(f);
        for env in &envs {
            same(f, &back, env);
        }
    }
}

#[test]
fn bindless_round_trips_heap_and_non_uniform_handles() {
    let mut f = torture_ir("bindless_material");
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
    let m = emit_dxil(&f, &DxilOptions::default()).unwrap();
    assert_eq!(
        m.shader_model,
        (6, 6),
        "the heap requires SM 6.6: {:?}",
        m.diagnostics
    );
    let back = lift_bytes(&m.container);
    let text = prism_ir::print_function(&back);
    assert!(
        text.contains("create_handle[srv,0,non_uniform]")
            && text.contains("create_handle_from_heap[resource,non_uniform]"),
        "{text}"
    );
    let mut env = Env::default();
    env.inputs.insert((0, 0, 0), bits(0.1));
    env.inputs.insert((0, 0, 1), bits(0.2));
    env.inputs.insert((1, 0, 0), 900);
    env.texel = [0.5, 0.25, 1.0, 1.0];
    same(&f, &back, &env);
}

#[test]
fn second_round_trip_is_a_fixpoint() {
    let mut f = torture_ir("foliage_alpha_test");
    repair(&mut f, &RepairOptions::REPAIR).unwrap();
    let once = emit_dxil(&roundtrip(&f), &DxilOptions::default())
        .unwrap()
        .container;
    let twice = emit_dxil(&lift_bytes(&once), &DxilOptions::default())
        .unwrap()
        .container;
    assert_eq!(once, twice);
}

#[test]
fn unsupported_operations_are_reported() {
    let mut f = Function::new("waves", WaveWidth::Wave32);
    let e = f.entry;
    let id = f.append_inst(e, Opcode::SgInvocationId, vec![], &[Type::U32]);
    let id = f.results(id)[0];
    f.append_inst(
        e,
        Opcode::StoreOutput {
            sig: 0,
            row: 0,
            col: 0,
        },
        vec![id],
        &[],
    );
    f.set_terminator(e, Terminator::Return);
    let err = emit_dxil(&f, &DxilOptions::default()).unwrap_err();
    assert!(err.to_string().contains("subgroup.invocation_id"), "{err}");
}

// --- register pressure and scheduling ----------------------------------------------------------

fn input(f: &mut Function, col: u8) -> prism_ir::ValueId {
    let e = f.entry;
    let i = f.append_inst(
        e,
        Opcode::LoadInput {
            sig: 0,
            row: 0,
            col,
        },
        vec![],
        &[Type::F32],
    );
    f.results(i)[0]
}

fn op(f: &mut Function, o: Opcode, args: Vec<prism_ir::ValueId>, ty: Type) -> prism_ir::ValueId {
    let e = f.entry;
    let i = f.append_inst(e, o, args, &[ty]);
    f.results(i)[0]
}

#[test]
fn pressure_of_a_hand_computed_block() {
    // a, b, c live together at c's definition: 3 VGPRs; the handle is 8 SGPRs (uniform).
    let mut f = Function::new("p", WaveWidth::Wave32);
    let a = input(&mut f, 0);
    let b = input(&mut f, 1);
    let c = input(&mut f, 2);
    let d = op(&mut f, Opcode::FAdd, vec![a, b], Type::F32);
    let x = op(&mut f, Opcode::FMul, vec![d, c], Type::F32);
    let e = f.entry;
    f.append_inst(
        e,
        Opcode::StoreOutput {
            sig: 0,
            row: 0,
            col: 0,
        },
        vec![x],
        &[],
    );
    f.set_terminator(e, Terminator::Return);
    let r = analyze_pressure(&f, &OccupancyModel::RDNA2_WAVE32);
    assert_eq!((r.peak_vgprs, r.peak_sgprs), (3, 0));
    assert_eq!(r.peak_at.1, 2);
    assert_eq!(r.waves_per_simd, 16);
    let m = OccupancyModel::RDNA2_WAVE32;
    assert_eq!((m.waves(64), m.waves(128), m.waves(257)), (16, 8, 0));
    assert_eq!(m.vgprs_for_waves(8), 128);
}

/// Four independent texture samples followed by a long ALU chain, written in the
/// worst order for latency: each sample is consumed immediately.
fn samples_fn() -> Function {
    let mut f = Function::new("s", WaveWidth::Wave32);
    let e = f.entry;
    let zero = op(&mut f, Opcode::Const(ConstValue::U32(0)), vec![], Type::U32);
    let tex = op(
        &mut f,
        Opcode::CreateHandle {
            class: ResourceClass::Srv,
            range: 0,
            non_uniform: false,
        },
        vec![zero],
        Type::Handle,
    );
    let smp = op(
        &mut f,
        Opcode::CreateHandle {
            class: ResourceClass::Sampler,
            range: 0,
            non_uniform: false,
        },
        vec![zero],
        Type::Handle,
    );
    let mut acc = input(&mut f, 3);
    for k in 0..4u8 {
        let u = input(&mut f, k);
        // A dependent ALU chain before each sample's consumer.
        let mut t = acc;
        for _ in 0..6 {
            t = op(&mut f, Opcode::FMul, vec![t, t], Type::F32);
        }
        let s = f.append_inst(
            e,
            Opcode::Sample {
                kind: SampleKind::Level,
                dims: 2,
            },
            vec![tex, smp, u, u, u],
            &[Type::F32, Type::F32, Type::F32, Type::F32, Type::U32],
        );
        let r = f.results(s)[0];
        acc = op(&mut f, Opcode::FAdd, vec![t, r], Type::F32);
    }
    f.append_inst(
        e,
        Opcode::StoreOutput {
            sig: 0,
            row: 0,
            col: 0,
        },
        vec![acc],
        &[],
    );
    f.set_terminator(e, Terminator::Return);
    let _ = (FloatFlags::NONE, ScalarType::F32, Uniformity::Divergent);
    verify(&f).unwrap();
    f
}

fn env_inputs() -> Env {
    let mut env = Env::default();
    for k in 0..4u8 {
        env.inputs.insert((0, 0, k), bits(0.5 + f32::from(k) * 0.1));
    }
    env.texel = [0.25, 0.5, 0.75, 1.0];
    env
}

#[test]
fn scheduler_hoists_texture_loads_when_registers_allow() {
    let original = samples_fn();
    let mut f = original.clone();
    let report = schedule(
        &mut f,
        &ScheduleOptions { vgpr_budget: 128 },
        &OccupancyModel::RDNA2_WAVE32,
    );
    verify(&f).unwrap();
    assert!(report.hoisted_loads >= 3, "{report:?}");
    // All four samples are issued before the first ALU chain result is consumed.
    let order: Vec<&Opcode> = f.blocks[f.entry]
        .insts
        .iter()
        .map(|&i| &f.insts[i].op)
        .collect();
    let last_sample = order
        .iter()
        .rposition(|o| matches!(o, Opcode::Sample { .. }))
        .unwrap();
    let first_fadd = order.iter().position(|o| **o == Opcode::FAdd).unwrap();
    assert!(last_sample < first_fadd, "{}", prism_ir::print_function(&f));
    same(&original, &f, &env_inputs());
}

#[test]
fn scheduler_respects_a_tight_budget() {
    let original = samples_fn();
    let mut wide = original.clone();
    let wide_report = schedule(
        &mut wide,
        &ScheduleOptions { vgpr_budget: 128 },
        &OccupancyModel::RDNA2_WAVE32,
    );
    let mut tight = original.clone();
    let tight_report = schedule(
        &mut tight,
        &ScheduleOptions { vgpr_budget: 6 },
        &OccupancyModel::RDNA2_WAVE32,
    );
    verify(&tight).unwrap();
    assert!(
        wide_report.after.peak_vgprs > wide_report.before.peak_vgprs,
        "hoisting trades registers for latency: {wide_report:?}"
    );
    assert!(
        tight_report.after.peak_vgprs <= wide_report.after.peak_vgprs,
        "{tight_report:?} vs {wide_report:?}"
    );
    assert!(
        tight_report.after.peak_vgprs <= tight_report.before.peak_vgprs.max(6),
        "{tight_report:?}"
    );
    same(&original, &tight, &env_inputs());
}

#[test]
fn scheduling_preserves_side_effect_order_on_torture_shaders() {
    for name in ["foliage_alpha_test", "pbr_nan_lighting"] {
        let mut f = torture_ir(name);
        repair(&mut f, &RepairOptions::REPAIR).unwrap();
        let original = f.clone();
        schedule(
            &mut f,
            &ScheduleOptions { vgpr_budget: 64 },
            &OccupancyModel::RDNA2_WAVE32,
        );
        verify(&f).unwrap();
        let effects = |g: &Function| -> Vec<String> {
            g.placed_insts()
                .filter(|&(_, i)| g.insts[i].op.has_side_effects())
                .map(|(_, i)| g.insts[i].op.name().into_owned())
                .collect()
        };
        assert_eq!(effects(&original), effects(&f), "{name}");
        let env = if name.starts_with("foliage") {
            foliage_env(0.9)
        } else {
            pbr_env([0.0, 0.6, 0.8], [0.0, 0.0, 1.0])
        };
        same(&original, &f, &env);
    }
}
