// SPDX-License-Identifier: GPL-3.0-or-later
//! Region reconstruction, uniformity, and precision/IEEE pass tests on hand-built IR.

use prism_ir::interp::{run, Env};
use prism_ir::repair::{legalize, sanitize, FloatCaps, NanPolicy};
use prism_ir::EntityId;
use prism_ir::{
    structure, uniformity, verify, BlockCall, BranchKind, ConstValue, DenormMode, FloatCC,
    Function, Opcode, Terminator, Type, Uniformity, WaveWidth,
};

/// `bb0 -> bb1 (loop header) -> bb2 (body) -> bb1 | bb3 (exit)`, with a divergent exit condition.
fn loop_fn() -> Function {
    let mut f = Function::new("loop", WaveWidth::Wave32);
    let header = f.add_block();
    let body = f.add_block();
    let exit = f.add_block();
    let e = f.entry;
    let x = f.append_inst(
        e,
        Opcode::LoadInput {
            sig: 0,
            row: 0,
            col: 0,
        },
        vec![],
        &[Type::F32],
    );
    let x = f.results(x)[0];
    let zero = f.append_inst(e, Opcode::Const(ConstValue::F32(0)), vec![], &[Type::F32]);
    let zero = f.results(zero)[0];
    f.set_terminator(
        e,
        Terminator::Br(BlockCall {
            block: header,
            args: vec![zero],
        }),
    );
    let acc = f.add_block_param(header, Type::F32, Uniformity::Constant);
    f.set_terminator(header, Terminator::Br(BlockCall::new(body)));
    let next = f.append_inst(body, Opcode::FAdd, vec![acc, x], &[Type::F32]);
    let next = f.results(next)[0];
    let done = f.append_inst(
        body,
        Opcode::FCmp(FloatCC::Oge),
        vec![next, x],
        &[Type::BOOL],
    );
    let done = f.results(done)[0];
    f.set_terminator(
        body,
        Terminator::BrIf {
            cond: done,
            then_dest: BlockCall {
                block: exit,
                args: vec![next],
            },
            else_dest: BlockCall {
                block: header,
                args: vec![next],
            },
            kind: BranchKind::Uniform,
        },
    );
    let out = f.add_block_param(exit, Type::F32, Uniformity::Constant);
    f.append_inst(
        exit,
        Opcode::StoreOutput {
            sig: 0,
            row: 0,
            col: 0,
        },
        vec![out],
        &[],
    );
    f.set_terminator(exit, Terminator::Return);
    verify(&f).unwrap();
    f
}

#[test]
fn loop_region_and_temporal_divergence() {
    let mut f = loop_fn();
    let s = structure::analyze(&f);
    assert_eq!(s.loops.len(), 1);
    let l = &s.loops[0];
    assert_eq!(l.header.as_u32(), 1);
    assert_eq!(
        l.latches.iter().map(|b| b.as_u32()).collect::<Vec<_>>(),
        [2]
    );
    assert_eq!(l.merge.map(|m| m.as_u32()), Some(3));
    assert!(
        s.selections.is_empty(),
        "loop-exit branches are loop control, not selections"
    );
    uniformity::analyze(&mut f, &s);
    let header = prism_ir::BlockId::from_index(1);
    let exit = prism_ir::BlockId::from_index(3);
    // The accumulator is loop-carried under a divergent exit; the exit value too.
    assert_eq!(
        f.values[f.blocks[header].params[0]].uniformity,
        Uniformity::Divergent
    );
    assert_eq!(
        f.values[f.blocks[exit].params[0]].uniformity,
        Uniformity::Divergent
    );
    let div = uniformity::divergent_blocks(&f, &s, true);
    assert_eq!(div, [false, true, true, false]);
    structure::annotate(&mut f, &s);
    assert!(
        f.blocks[header]
            .annotations
            .iter()
            .any(|a| a == "region: loop latches=[bb2] merge=bb3 blocks=2"),
        "{:?}",
        f.blocks[header].annotations
    );
}

#[test]
fn uniform_branch_on_constant_buffer_is_not_divergent() {
    let mut f = Function::new("uniform", WaveWidth::Wave32);
    let then_b = f.add_block();
    let merge = f.add_block();
    let e = f.entry;
    let idx = f.append_inst(e, Opcode::Const(ConstValue::U32(0)), vec![], &[Type::U32]);
    let idx = f.results(idx)[0];
    let h = f.append_inst(
        e,
        Opcode::CreateHandle {
            class: prism_ir::ResourceClass::Cbv,
            range: 0,
            non_uniform: false,
        },
        vec![idx],
        &[Type::Handle],
    );
    let h = f.results(h)[0];
    let row = f.append_inst(
        e,
        Opcode::CBufferLoad {
            elem: prism_ir::ScalarType::F32,
        },
        vec![h, idx],
        &[Type::F32; 4],
    );
    let v = f.results(row)[0];
    let zero = f.append_inst(e, Opcode::Const(ConstValue::F32(0)), vec![], &[Type::F32]);
    let zero = f.results(zero)[0];
    let c = f.append_inst(e, Opcode::FCmp(FloatCC::Ogt), vec![v, zero], &[Type::BOOL]);
    let c = f.results(c)[0];
    f.set_terminator(
        e,
        Terminator::BrIf {
            cond: c,
            then_dest: BlockCall::new(then_b),
            else_dest: BlockCall::new(merge),
            kind: BranchKind::Uniform,
        },
    );
    f.set_terminator(then_b, Terminator::Br(BlockCall::new(merge)));
    f.set_terminator(merge, Terminator::Return);
    let s = structure::analyze(&f);
    uniformity::analyze(&mut f, &s);
    assert!(f.values[c].uniformity <= Uniformity::Uniform);
    assert!(uniformity::divergent_blocks(&f, &s, false)
        .iter()
        .all(|d| !d));
}

/// `out = a * b` in f16, plus a legacy multiply in f32.
fn precision_fn(mode: DenormMode) -> Function {
    let mut f = Function::new("prec", WaveWidth::Wave32);
    f.float_mode.f32 = mode;
    let e = f.entry;
    let a = f.append_inst(
        e,
        Opcode::LoadInput {
            sig: 0,
            row: 0,
            col: 0,
        },
        vec![],
        &[Type::F16],
    );
    let a = f.results(a)[0];
    let b = f.append_inst(
        e,
        Opcode::LoadInput {
            sig: 0,
            row: 0,
            col: 1,
        },
        vec![],
        &[Type::F16],
    );
    let b = f.results(b)[0];
    let m = f.append_inst(e, Opcode::FMul, vec![a, b], &[Type::F16]);
    let m = f.results(m)[0];
    f.append_inst(
        e,
        Opcode::StoreOutput {
            sig: 0,
            row: 0,
            col: 0,
        },
        vec![m],
        &[],
    );
    let x = f.append_inst(
        e,
        Opcode::LoadInput {
            sig: 1,
            row: 0,
            col: 0,
        },
        vec![],
        &[Type::F32],
    );
    let x = f.results(x)[0];
    let y = f.append_inst(
        e,
        Opcode::LoadInput {
            sig: 1,
            row: 0,
            col: 1,
        },
        vec![],
        &[Type::F32],
    );
    let y = f.results(y)[0];
    let l = f.append_inst(e, Opcode::FMulLegacy, vec![x, y], &[Type::F32]);
    let l = f.results(l)[0];
    f.append_inst(
        e,
        Opcode::StoreOutput {
            sig: 1,
            row: 0,
            col: 0,
        },
        vec![l],
        &[],
    );
    f.set_terminator(e, Terminator::Return);
    verify(&f).unwrap();
    f
}

fn ops(f: &Function) -> Vec<String> {
    f.placed_insts()
        .map(|(_, i)| f.insts[i].op.name().into_owned())
        .collect()
}

#[test]
fn f16_is_widened_exactly_on_devices_without_native_half() {
    let mut f = precision_fn(DenormMode::Any);
    let diags = legalize(&mut f, FloatCaps::MINIMAL);
    verify(&f).unwrap();
    assert!(diags.iter().any(|d| d.code == "I-FP16-WIDEN"));
    let f16_arith = f
        .placed_insts()
        .filter(|&(_, i)| {
            f.insts[i].op == Opcode::FMul
                && f.insts[i]
                    .results
                    .iter()
                    .any(|r| f.values[*r].ty == Type::F16)
        })
        .count();
    assert_eq!(f16_arith, 0, "{:?}", ops(&f));
    assert_eq!(
        ops(&f).iter().filter(|o| *o == "fcvt.rte").count(),
        3,
        "{:?}",
        ops(&f)
    );
}

#[test]
fn ftz_is_emulated_when_the_device_lacks_it() {
    let mut f = precision_fn(DenormMode::FlushToZero);
    let diags = legalize(
        &mut f,
        FloatCaps {
            native_f16: true,
            ..FloatCaps::MINIMAL
        },
    );
    verify(&f).unwrap();
    assert!(
        diags.iter().any(|d| d.code == "I-FP-FTZ-EMULATED"),
        "{diags:?}"
    );
    // Two f32 inputs and the legacy product are flushed.
    assert_eq!(
        ops(&f).iter().filter(|o| *o == "fflush_denorm").count(),
        3,
        "{:?}",
        ops(&f)
    );

    let mut g = precision_fn(DenormMode::Preserve);
    let diags = legalize(
        &mut g,
        FloatCaps {
            native_f16: true,
            ..FloatCaps::MINIMAL
        },
    );
    assert!(diags.iter().any(|d| d.code == "W-FP-DENORM"), "{diags:?}");
    let mut h = precision_fn(DenormMode::FlushToZero);
    let diags = legalize(&mut h, FloatCaps::FULL);
    assert!(diags.iter().any(|d| d.code == "I-FP-MODE"));
    assert!(!ops(&h).contains(&"fflush_denorm".to_owned()));
}

fn legacy_out(mode: DenormMode, x: f32, y: f32) -> f32 {
    let mut f = precision_fn(mode);
    sanitize(&mut f, NanPolicy::STRICT);
    verify(&f).unwrap();
    assert!(!ops(&f).contains(&"fmul.legacy".to_owned()));
    let mut env = Env::default();
    env.inputs.insert((0, 0, 0), 0);
    env.inputs.insert((0, 0, 1), 0);
    env.inputs.insert((1, 0, 0), x.to_bits());
    env.inputs.insert((1, 0, 1), y.to_bits());
    // The f16 half of the function is not evaluated by the f32 interpreter: drop it.
    f.blocks[f.entry].insts.retain(|&i| {
        !matches!(f.insts[i].op, Opcode::FMul) || f.values[f.insts[i].results[0]].ty != Type::F16
    });
    f.blocks[f.entry]
        .insts
        .retain(|&i| !matches!(f.insts[i].op, Opcode::StoreOutput { sig: 0, .. }));
    run(&f, &env, 1000).unwrap().output_f32(1, 0, 0).unwrap()
}

/// `v_mul_legacy_f32`: 0 × Inf = +0, and under FTZ a denormal operand counts as 0.
// SPEC: RDNA2-ISA, §"VOP2 Instructions" V_MUL_LEGACY_F32 (unverified section no.).
#[test]
fn legacy_multiply_lowering_honours_ftz() {
    let denorm = f32::from_bits(1);
    assert_eq!(legacy_out(DenormMode::Any, 0.0, f32::INFINITY).to_bits(), 0);
    assert_eq!(legacy_out(DenormMode::Any, f32::NAN, 0.0).to_bits(), 0);
    assert_eq!(
        legacy_out(DenormMode::Any, 2.0, 3.0).to_bits(),
        6.0f32.to_bits()
    );
    // IEEE mode: denormal × Inf = Inf.
    assert!(legacy_out(DenormMode::Any, denorm, f32::INFINITY).is_infinite());
    // FTZ mode: the denormal is a hardware zero, so the legacy rule yields +0.
    assert_eq!(
        legacy_out(DenormMode::FlushToZero, denorm, f32::INFINITY).to_bits(),
        0
    );
}
