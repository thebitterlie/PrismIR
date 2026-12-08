// SPDX-License-Identifier: GPL-3.0-or-later
//! Wave64 ↔ Wave32-lowered equivalence, checked by lock-step simulation.
//!
//! The same RDNA 2 program is simulated as a 64-lane logical wave and, after
//! lane-pairing lowering, as a 32-lane physical subgroup. Every exported value
//! must match for every logical lane, under full and partial EXEC.

use prism_frontend::rdna2::inst::{Ds, Exp, Vop3};
use prism_frontend::rdna2::{
    decode_all, encode_all, lift, Inst, InstKind, LiftOptions, MachineCfg, Operand,
};
use prism_ir::wavesim::{simulate, WaveEnv, WaveOutcome};
use prism_ir::{
    verify, BlockCall, Function, MachineOp, Opcode, ReduceOp, Terminator, Type, Uniformity,
    WaveWidth,
};
use prism_wave::{lower, PAIRED_SUFFIX};

const S: fn(u8) -> Operand = Operand::Sgpr;
const V: fn(u8) -> Operand = Operand::Vgpr;

fn i(kind: InstKind, literal: Option<u32>) -> Inst {
    Inst {
        offset: 0,
        kind,
        literal,
    }
}

fn vop3(op: u16, vdst: u8, src0: Operand, src1: Operand, src2: Operand) -> Inst {
    i(
        InstKind::Vop3(Vop3 {
            op,
            vdst,
            sdst: None,
            abs: 0,
            opsel: 0,
            clamp: false,
            src0,
            src1,
            src2,
            omod: 0,
            neg: 0,
        }),
        None,
    )
}

fn swizzle(vdst: u8, addr: u8, pattern: u16) -> Inst {
    let [offset0, offset1] = pattern.to_le_bytes();
    i(
        InstKind::Ds(Ds {
            op: 53,
            offset0,
            offset1,
            gds: false,
            addr,
            data0: 0,
            data1: 0,
            vdst,
        }),
        None,
    )
}

fn mov_s_to_v(vdst: u8, s: u8) -> Inst {
    i(
        InstKind::Vop1 {
            op: 1,
            vdst,
            src0: S(s),
            ext: None,
        },
        None,
    )
}

fn exp(tgt: u8, vsrc: [u8; 4]) -> Inst {
    i(
        InstKind::Exp(Exp {
            en: 0xF,
            tgt,
            compr: false,
            done: false,
            vm: false,
            vsrc,
        }),
        None,
    )
}

/// Every Wave64 cross-lane idiom the lowering handles, ending in three exports.
fn wave64_program() -> Vec<Inst> {
    vec![
        // v_cmp_gt_u32 vcc, v0, v1           (ballot into VCC)
        i(
            InstKind::Vopc {
                op: 0xC4,
                src0: V(0),
                vsrc1: 1,
                ext: None,
            },
            None,
        ),
        // s_and_saveexec_b64 s[0:1], vcc     (narrow EXEC)
        i(
            InstKind::Sop1 {
                op: 36,
                sdst: S(0),
                ssrc0: Operand::VccLo,
            },
            None,
        ),
        // v_mbcnt_lo/hi v2, -1, 0 / v2       (logical lane index under partial EXEC)
        vop3(0x365, 2, Operand::Int(-1), Operand::Int(0), Operand::Int(0)),
        vop3(0x366, 2, Operand::Int(-1), V(2), Operand::Int(0)),
        // ds_swizzle_b32 v4, v0 xor:1  /  v8, v1 quad_perm:[1,0,3,2]
        swizzle(4, 0, 0x041F),
        swizzle(8, 1, 0x80B1),
        // s_or_b64 exec, exec, s[0:1]        (restore EXEC)
        i(
            InstKind::Sop2 {
                op: 17,
                sdst: Operand::ExecLo,
                ssrc0: Operand::ExecLo,
                ssrc1: S(0),
            },
            None,
        ),
        // v_readlane_b32 s4, v0, 40          (upper-half lane: a Wave64 assumption)
        vop3(0x360, 4, V(0), Operand::Int(40), Operand::Int(0)),
        // v_readfirstlane_b32 s5, v1
        i(
            InstKind::Vop1 {
                op: 2,
                vdst: 5,
                src0: V(1),
                ext: None,
            },
            None,
        ),
        // v_writelane_b32 v3, s4, 37
        vop3(0x361, 3, S(4), Operand::Int(37), Operand::Int(0)),
        // v_permlane16_b32 v5, v0, s10, s11
        vop3(0x377, 5, V(0), S(10), S(11)),
        // s_wqm_b64 s[8:9], vcc
        i(
            InstKind::Sop1 {
                op: 10,
                sdst: S(8),
                ssrc0: Operand::VccLo,
            },
            None,
        ),
        mov_s_to_v(6, 5),
        mov_s_to_v(7, 8),
        mov_s_to_v(9, 9),
        mov_s_to_v(10, 4),
        exp(0, [2, 3, 4, 5]),
        exp(1, [6, 7, 8, 9]),
        exp(2, [10, 10, 10, 10]),
        i(InstKind::Sopp { op: 1, simm16: 0 }, None),
    ]
}

fn lift64(insts: &[Inst]) -> Function {
    let code = encode_all(insts).expect("encodes");
    let insts = decode_all(&code).expect("decodes");
    let cfg = MachineCfg::build(&insts).expect("cfg");
    let lifted = lift(
        &insts,
        &cfg,
        &LiftOptions {
            name: "wave64".into(),
            wave: WaveWidth::Wave64,
            abi: None,
        },
    )
    .expect("lifts");
    lifted.function
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        u32::try_from(self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32).unwrap()
    }
}

/// Logical inputs: per-lane values for VGPR parameters, wave-uniform values for everything else.
fn logical_inputs(f: &Function, rng: &mut Rng, exec: (u32, u32)) -> Vec<(String, Vec<u64>)> {
    f.params
        .iter()
        .map(|&p| {
            let name = f.values[p].name.as_deref().unwrap_or("").to_owned();
            let lanes: Vec<u64> = match name.as_str() {
                "exec_lo" => vec![u64::from(exec.0); 64],
                "exec_hi" => vec![u64::from(exec.1); 64],
                n if n.starts_with('v') => (0..64).map(|_| u64::from(rng.next() % 1000)).collect(),
                _ => vec![u64::from(rng.next()); 64],
            };
            (name, lanes)
        })
        .collect()
}

fn env64(inputs: &[(String, Vec<u64>)]) -> WaveEnv {
    WaveEnv {
        params: inputs.iter().map(|(_, v)| v.clone()).collect(),
    }
}

/// Maps logical inputs onto the lowered parameters (`x.lo` = lanes 0–31, `x.hi` = lanes 32–63).
fn env32(lowered: &Function, inputs: &[(String, Vec<u64>)]) -> WaveEnv {
    let find = |n: &str| {
        inputs
            .iter()
            .find(|(name, _)| name == n)
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| panic!("no input {n}"))
    };
    let params = lowered
        .params
        .iter()
        .map(|&p| {
            let name = lowered.values[p].name.as_deref().unwrap_or("");
            if let Some(base) = name.strip_suffix(".lo") {
                find(base)[..32].to_vec()
            } else if let Some(base) = name.strip_suffix(".hi") {
                find(base)[32..].to_vec()
            } else {
                find(name)[..32].to_vec()
            }
        })
        .collect();
    WaveEnv { params }
}

fn assert_equivalent(wave64: &WaveOutcome, wave32: &WaveOutcome) {
    assert_eq!(wave64.events.len(), wave32.events.len());
    for (e64, e32) in wave64.events.iter().zip(&wave32.events) {
        if let Some(base) = e32.mnemonic.strip_suffix(PAIRED_SUFFIX) {
            assert_eq!(base, e64.mnemonic);
            assert_eq!(e32.args.len(), 2 * e64.args.len(), "{}", e64.mnemonic);
            for (j, arg) in e64.args.iter().enumerate() {
                for (l, &want) in arg.iter().enumerate() {
                    let got = if l < 32 {
                        e32.args[2 * j][l]
                    } else {
                        e32.args[2 * j + 1][l - 32]
                    };
                    assert_eq!(got, want, "{} operand {j}, logical lane {l}", e64.mnemonic);
                }
            }
        } else {
            assert_eq!(e32.mnemonic, e64.mnemonic);
            for (j, (a64, a32)) in e64.args.iter().zip(&e32.args).enumerate() {
                assert_eq!(a64[0], a32[0], "{} uniform operand {j}", e64.mnemonic);
            }
        }
    }
}

fn logical_wave_ops(f: &Function) -> usize {
    f.placed_insts()
        .filter(|&(_, i)| {
            matches!(
                f.insts[i].op,
                Opcode::Ballot
                    | Opcode::LaneBit
                    | Opcode::LaneMerge
                    | Opcode::ReadLane
                    | Opcode::ReadFirstLane
                    | Opcode::WriteLane
                    | Opcode::MbcntLo
                    | Opcode::MbcntHi
                    | Opcode::WaveSwizzle { .. }
                    | Opcode::WavePermlane16
                    | Opcode::WaveReduce(_)
            )
        })
        .count()
}

#[test]
fn lane_ops_are_identical_after_lowering() {
    let f64 = lift64(&wave64_program());
    assert!(
        logical_wave_ops(&f64) >= 8,
        "{}",
        prism_ir::print_function(&f64)
    );
    let lowered = lower(&f64, WaveWidth::Wave32).expect("lowers");
    let f32w = &lowered.function;
    verify(f32w).unwrap();
    assert_eq!(f32w.wave, WaveWidth::Wave32);
    assert_eq!(
        logical_wave_ops(f32w),
        0,
        "{}",
        prism_ir::print_function(f32w)
    );
    let count = |op: fn(&Opcode) -> bool| {
        f32w.placed_insts()
            .filter(|&(_, i)| op(&f32w.insts[i].op))
            .count()
    };
    assert!(count(|o| *o == Opcode::SgShuffle) >= 4);
    assert!(count(|o| *o == Opcode::SgBallot) >= 2);
    assert!(lowered.diagnostics.iter().any(|d| d.code == "I-WAVE64-001"));

    let mut rng = Rng(0x0123_4567_89AB_CDEF);
    for exec in [
        (u32::MAX, u32::MAX),
        (0xF0F0_F0F0, 0x0FF0_0FF0),
        (0x8000_0001, 0),
        (0, 0xFFFF_0000),
    ] {
        for _ in 0..8 {
            let inputs = logical_inputs(&f64, &mut rng, exec);
            let a = simulate(&f64, &env64(&inputs), 100_000).expect("wave64 simulation");
            let b = simulate(f32w, &env32(f32w, &inputs), 100_000).expect("wave32 simulation");
            assert_eq!(a.events.len(), 3);
            assert_equivalent(&a, &b);
        }
    }
}

/// Builds `exp(wave.reduce.op(v, exec))` directly in IR.
fn reduce_fn(op: ReduceOp, ty: Type) -> Function {
    let mut f = Function::new("reduce", WaveWidth::Wave64);
    let v = f.add_param(ty, Uniformity::Divergent, Some("v0"));
    let lo = f.add_param(Type::U32, Uniformity::Uniform, Some("exec_lo"));
    let hi = f.add_param(Type::U32, Uniformity::Uniform, Some("exec_hi"));
    let e = f.entry;
    let r = f.append_inst(e, Opcode::WaveReduce(op), vec![v, lo, hi], &[ty]);
    let r = f.results(r)[0];
    f.append_inst(
        e,
        Opcode::Machine(MachineOp {
            mnemonic: "exp".into(),
            side_effects: true,
        }),
        vec![r, v],
        &[],
    );
    f.set_terminator(e, Terminator::Return);
    let _ = BlockCall::new(e);
    verify(&f).unwrap();
    f
}

#[test]
fn reductions_are_identical_after_lowering() {
    let mut rng = Rng(0xFEED_FACE_0BAD_F00D);
    let cases = [
        (ReduceOp::IAdd, Type::U32),
        (ReduceOp::UMin, Type::U32),
        (ReduceOp::UMax, Type::U32),
        (ReduceOp::IMin, Type::U32),
        (ReduceOp::IMax, Type::U32),
        (ReduceOp::And, Type::U32),
        (ReduceOp::Or, Type::U32),
        (ReduceOp::Xor, Type::U32),
        (ReduceOp::FMin, Type::F32),
        (ReduceOp::FMax, Type::F32),
    ];
    for (op, ty) in cases {
        let f = reduce_fn(op, ty);
        let lowered = lower(&f, WaveWidth::Wave32).expect("lowers").function;
        assert_eq!(logical_wave_ops(&lowered), 0);
        for exec in [(u32::MAX, u32::MAX), (0x1234_5678, 0x9ABC_DEF0), (0, 0)] {
            let mut inputs = logical_inputs(&f, &mut rng, exec);
            if ty == Type::F32 {
                inputs[0].1 = (0..64)
                    .map(|_| {
                        u64::from(
                            (f32::from(u16::try_from(rng.next() % 2000).unwrap()) - 1000.0)
                                .to_bits(),
                        )
                    })
                    .collect();
            }
            let a = simulate(&f, &env64(&inputs), 10_000).unwrap();
            let b = simulate(&lowered, &env32(&lowered, &inputs), 10_000).unwrap();
            assert_equivalent(&a, &b);
        }
    }
}

#[test]
fn wave64_target_is_a_no_op_and_divergent_branches_are_rejected() {
    let f = lift64(&wave64_program());
    let same = lower(&f, WaveWidth::Wave64).unwrap();
    assert_eq!(
        prism_ir::print_function(&same.function),
        prism_ir::print_function(&f)
    );

    // A branch on a per-lane value cannot be lane-paired.
    let mut g = Function::new("divergent", WaveWidth::Wave64);
    let v = g.add_param(Type::U32, Uniformity::Divergent, Some("v0"));
    let t = g.add_block();
    let e = g.entry;
    let zero = g.append_inst(
        e,
        Opcode::Const(prism_ir::ConstValue::U32(0)),
        vec![],
        &[Type::U32],
    );
    let zero = g.results(zero)[0];
    let c = g.append_inst(
        e,
        Opcode::ICmp(prism_ir::IntCC::Ne),
        vec![v, zero],
        &[Type::BOOL],
    );
    let c = g.results(c)[0];
    g.set_terminator(
        e,
        Terminator::BrIf {
            cond: c,
            then_dest: BlockCall::new(t),
            else_dest: BlockCall::new(t),
            kind: prism_ir::BranchKind::Uniform,
        },
    );
    g.set_terminator(t, Terminator::Return);
    assert!(matches!(
        lower(&g, WaveWidth::Wave32),
        Err(prism_wave::WaveError::DivergentBranch(_))
    ));
}

/// Keeps `shaders/torture/rdna2/wave64_lane_ops.hex` in sync with [`wave64_program`]
/// (regenerate with `PRISM_BLESS=1`).
#[test]
fn torture_hex_matches_program() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/torture/rdna2/wave64_lane_ops.hex");
    let code = encode_all(&wave64_program()).unwrap();
    let insts = decode_all(&code).unwrap();
    let mut text = String::from(
        "; SPDX-License-Identifier: GPL-3.0-or-later\n\
         ; Authored from scratch for PrismIR (no third-party code). Wave64 program.\n\
         ; Generated from prism-wave/tests/equivalence.rs::wave64_program (PRISM_BLESS=1).\n\
         ;\n\
         ; Intent: every Wave64 cross-lane idiom handled by lane pairing: VCC ballot,\n\
         ; s_and_saveexec, v_mbcnt_lo/hi, ds_swizzle (bit-mask and quad-perm),\n\
         ; v_readlane of an upper-half lane, v_readfirstlane, v_writelane,\n\
         ; v_permlane16 and s_wqm_b64. `prism inspect --target-wave-size 32` must\n\
         ; produce IR whose exports match the Wave64 program on every logical lane.\n;\n",
    );
    for inst in &insts {
        let start = inst.offset as usize;
        let words: Vec<String> = code[start..start + inst.size()]
            .chunks_exact(4)
            .map(|c| format!("{:08X}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect();
        text.push_str(&format!(
            "{:<26}; 0x{:04x}  {}\n",
            words.join(" "),
            inst.offset,
            prism_frontend::rdna2::format_inst(inst, WaveWidth::Wave64)
        ));
    }
    if std::env::var_os("PRISM_BLESS").is_some() {
        std::fs::write(&path, &text).unwrap();
    }
    let on_disk =
        std::fs::read_to_string(&path).expect("run with PRISM_BLESS=1 to create the torture file");
    assert_eq!(on_disk.replace("\r\n", "\n"), text);
}
