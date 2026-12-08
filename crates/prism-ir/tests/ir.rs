// SPDX-License-Identifier: GPL-3.0-or-later
//! Builder, verifier, printer and pass tests for `prism-ir`.

use prism_ir::passes::{dead_code_elimination, fold_full_exec_lane_merges, simplify_block_params};
use prism_ir::EntityId;
use prism_ir::{
    print_function, verify, BlockCall, BranchKind, ConstValue, FloatFlags, Function, Opcode,
    Origin, Terminator, Type, Uniformity, WaveWidth,
};

/// `bb0 -> bb1(%x) / bb2 -> bb3(phi)` diamond with a float add in one arm.
fn diamond() -> Function {
    let mut f = Function::new("diamond", WaveWidth::Wave64);
    let a = f.add_param(Type::F32, Uniformity::Divergent, Some("v0"));
    let b = f.add_param(Type::F32, Uniformity::Divergent, Some("v1"));
    let then_b = f.add_block();
    let else_b = f.add_block();
    let merge = f.add_block();
    let phi = f.add_block_param(merge, Type::F32, Uniformity::Divergent);

    let entry = f.entry;
    let cmp = f.append_inst(
        entry,
        Opcode::FCmp(prism_ir::FloatCC::Olt),
        vec![a, b],
        &[Type::BOOL],
    );
    let c = f.results(cmp)[0];
    f.set_terminator(
        entry,
        Terminator::BrIf {
            cond: c,
            then_dest: BlockCall::new(then_b),
            else_dest: BlockCall::new(else_b),
            kind: BranchKind::Uniform,
        },
    );
    let add = f.create_inst(
        Opcode::FAdd,
        vec![a, b],
        &[Type::F32],
        FloatFlags {
            neg: 0b10,
            ..FloatFlags::NONE
        },
        Some(Origin {
            offset: 0x10,
            text: "v_add_f32 v2, v0, -v1".into(),
        }),
    );
    f.blocks[then_b].insts.push(add);
    let sum = f.results(add)[0];
    f.set_terminator(
        then_b,
        Terminator::Br(BlockCall {
            block: merge,
            args: vec![sum],
        }),
    );
    f.set_terminator(
        else_b,
        Terminator::Br(BlockCall {
            block: merge,
            args: vec![a],
        }),
    );
    let _ = phi;
    f.set_terminator(merge, Terminator::Return);
    f
}

#[test]
fn diamond_verifies_and_prints_deterministically() {
    let f = diamond();
    verify(&f).expect("valid function");
    let text = print_function(&f);
    assert_eq!(text, print_function(&f.clone()));
    let expected = "\
func @diamond wave64 {
  param %0: f32 \"v0\"
  param %1: f32 \"v1\"
bb0:
  %3: b1 = fcmp.olt %0, %1
  br_if %3, bb1(), bb2()
bb1:
  %4: f32 = fadd %0, %1 [neg(1)]                ; 0x0010  v_add_f32 v2, v0, -v1
  br bb3(%4)
bb2:
  br bb3(%0)
bb3(%2: f32):
  ret
}
";
    assert_eq!(text, expected);
}

#[test]
fn verifier_rejects_argument_count_mismatch() {
    let mut f = diamond();
    let else_b = prism_ir::BlockId::from_index(2);
    f.set_terminator(
        else_b,
        Terminator::Br(BlockCall::new(prism_ir::BlockId::from_index(3))),
    );
    let errs = verify(&f).unwrap_err();
    assert!(
        errs.iter().any(|e| e
            .message
            .contains("passes 0 argument(s) for 1 parameter(s)")),
        "{errs:?}"
    );
}

#[test]
fn verifier_rejects_type_errors_and_missing_terminator() {
    let mut f = Function::new("bad", WaveWidth::Wave32);
    let x = f.add_param(Type::U32, Uniformity::Uniform, None);
    let entry = f.entry;
    f.append_inst(entry, Opcode::FAdd, vec![x, x], &[Type::F32]);
    let errs = verify(&f).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.message.contains("expected float type")),
        "{errs:?}"
    );
    assert!(
        errs.iter().any(|e| e.message.contains("no terminator")),
        "{errs:?}"
    );
}

#[test]
fn verifier_rejects_use_before_definition() {
    let mut f = Function::new("order", WaveWidth::Wave32);
    let entry = f.entry;
    let k = f.create_inst(
        Opcode::Const(ConstValue::U32(1)),
        vec![],
        &[Type::U32],
        FloatFlags::NONE,
        None,
    );
    let kv = f.results(k)[0];
    let add = f.create_inst(
        Opcode::IAdd,
        vec![kv, kv],
        &[Type::U32],
        FloatFlags::NONE,
        None,
    );
    // Place the use before the definition.
    f.blocks[entry].insts.push(add);
    f.blocks[entry].insts.push(k);
    f.set_terminator(entry, Terminator::Return);
    let errs = verify(&f).unwrap_err();
    assert!(
        errs.iter().any(|e| e.message.contains("not dominated")),
        "{errs:?}"
    );
}

#[test]
fn verifier_rejects_float_flags_on_integer_op() {
    let mut f = Function::new("flags", WaveWidth::Wave32);
    let x = f.add_param(Type::U32, Uniformity::Uniform, None);
    let entry = f.entry;
    let i = f.create_inst(
        Opcode::IAdd,
        vec![x, x],
        &[Type::U32],
        FloatFlags {
            clamp: true,
            ..FloatFlags::NONE
        },
        None,
    );
    f.blocks[entry].insts.push(i);
    f.set_terminator(entry, Terminator::Return);
    let errs = verify(&f).unwrap_err();
    assert!(
        errs.iter().any(|e| e.message.contains("float modifiers")),
        "{errs:?}"
    );
}

#[test]
fn wave_op_signatures_follow_wave_width() {
    let mut f = Function::new("wave", WaveWidth::Wave64);
    let c = f.add_param(Type::BOOL, Uniformity::Divergent, None);
    let lo = f.add_param(Type::U32, Uniformity::Uniform, None);
    let hi = f.add_param(Type::U32, Uniformity::Uniform, None);
    let entry = f.entry;
    let ballot = f.append_inst(
        entry,
        Opcode::Ballot,
        vec![c, lo, hi],
        &[Type::U32, Type::U32],
    );
    let r = f.results(ballot).to_vec();
    let bit = f.append_inst(entry, Opcode::LaneBit, vec![r[0], r[1]], &[Type::BOOL]);
    assert_eq!(f.values[r[0]].uniformity, Uniformity::Uniform);
    assert_eq!(
        f.values[f.results(bit)[0]].uniformity,
        Uniformity::Divergent
    );
    f.set_terminator(entry, Terminator::Return);
    verify(&f).expect("valid");

    // A wave32 ballot must not produce two words.
    let mut g = Function::new("wave32", WaveWidth::Wave32);
    let c = g.add_param(Type::BOOL, Uniformity::Divergent, None);
    let lo = g.add_param(Type::U32, Uniformity::Uniform, None);
    let e = g.entry;
    g.append_inst(e, Opcode::Ballot, vec![c, lo], &[Type::U32, Type::U32]);
    g.set_terminator(e, Terminator::Return);
    assert!(verify(&g).is_err());
}

#[test]
fn trivial_block_params_and_lane_merges_are_removed() {
    // bb0 -> bb1(%v) ; bb1 -> bb1(%p) | bb2(%p): %p is trivially %v.
    let mut f = Function::new("loop", WaveWidth::Wave32);
    let v = f.add_param(Type::U32, Uniformity::Divergent, None);
    let exec = f.add_param(Type::U32, Uniformity::Uniform, Some("exec_lo"));
    let c = f.add_param(Type::BOOL, Uniformity::Uniform, None);
    let header = f.add_block();
    let exit = f.add_block();
    let p = f.add_block_param(header, Type::U32, Uniformity::Divergent);
    let entry = f.entry;
    f.set_terminator(
        entry,
        Terminator::Br(BlockCall {
            block: header,
            args: vec![v],
        }),
    );
    let merge = f.append_inst(header, Opcode::LaneMerge, vec![exec, p, p], &[Type::U32]);
    let m = f.results(merge)[0];
    f.set_terminator(
        header,
        Terminator::BrIf {
            cond: c,
            then_dest: BlockCall {
                block: header,
                args: vec![p],
            },
            else_dest: BlockCall::new(exit),
            kind: BranchKind::Uniform,
        },
    );
    let use_m = f.append_inst(
        exit,
        Opcode::Machine(prism_ir::MachineOp {
            mnemonic: "exp".into(),
            side_effects: true,
        }),
        vec![m],
        &[],
    );
    let _ = use_m;
    f.set_terminator(exit, Terminator::Return);
    // `exit` uses `m` defined in `header`, which dominates it.
    verify(&f).expect("valid before simplification");

    assert_eq!(simplify_block_params(&mut f), 1);
    assert!(f.blocks[header].params.is_empty());
    assert_eq!(fold_full_exec_lane_merges(&mut f, &[exec]), 1);
    assert_eq!(dead_code_elimination(&mut f), 1);
    verify(&f).expect("valid after passes");
    assert!(f.blocks[header].insts.is_empty());
    assert_eq!(f.insts[f.blocks[exit].insts[0]].args, vec![v]);
}
