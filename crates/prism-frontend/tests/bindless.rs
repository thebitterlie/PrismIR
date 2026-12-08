// SPDX-License-Identifier: GPL-3.0-or-later
//! Bindless descriptor lowering on DXIL descriptor ranges, the SM 6.6 heap and RDNA descriptor tables.

use prism_frontend::dxil::{lift_module, read_container, torture};
use prism_frontend::rdna2::inst::{Mimg, Smem};
use prism_frontend::rdna2::{
    decode_all, encode_all, lift, Inst, InstKind, LiftOptions, MachineCfg, Operand,
};
use prism_ir::bindless::{
    lower_bindless, BindingLayout, DescriptorRange, DescriptorTable, OobPolicy,
};
use prism_ir::{verify, Function, Opcode, ResourceClass, WaveWidth};

fn material_shader() -> Function {
    let bytes = torture::build("bindless_material").unwrap();
    let shader = read_container(&bytes).unwrap();
    lift_module(&shader.stream, &shader.module)
        .unwrap()
        .function
}

fn layout(count: Option<u32>, policy: OobPolicy) -> BindingLayout {
    BindingLayout {
        ranges: vec![
            DescriptorRange {
                class: ResourceClass::Srv,
                range: 0,
                count,
            },
            DescriptorRange {
                class: ResourceClass::Sampler,
                range: 0,
                count: Some(1),
            },
        ],
        resource_heap: count.map(|_| 1024),
        sampler_heap: None,
        tables: Vec::new(),
        policy,
    }
}

fn codes(d: &[prism_ir::Diagnostic]) -> Vec<&str> {
    d.iter().map(|x| x.code).collect()
}

#[test]
fn per_lane_material_index_is_marked_and_bounded() {
    let mut f = material_shader();
    let diags = lower_bindless(&mut f, &layout(Some(64), OobPolicy::Clamp));
    verify(&f).unwrap();
    let c = codes(&diags);
    assert_eq!(
        c.iter().filter(|x| **x == "W-BINDLESS-002").count(),
        2,
        "{diags:?}"
    );
    assert_eq!(
        c.iter().filter(|x| **x == "I-BINDLESS-GUARD").count(),
        2,
        "{diags:?}"
    );
    assert!(!c.contains(&"W-BINDLESS-001"), "{diags:?}");

    let text = prism_ir::print_function(&f);
    assert!(text.contains("create_handle[srv,0,non_uniform]"), "{text}");
    assert!(
        text.contains("create_handle_from_heap[resource,non_uniform]"),
        "{text}"
    );
    assert!(
        text.contains("create_handle[sampler,0]"),
        "the constant sampler index is uniform: {text}"
    );
    assert_eq!(text.matches("umin").count(), 2, "{text}");
    assert!(
        text.contains("const 63") && text.contains("const 1023"),
        "{text}"
    );
}

#[test]
fn null_descriptor_policy_and_unbounded_ranges() {
    let mut f = material_shader();
    let diags = lower_bindless(&mut f, &layout(Some(64), OobPolicy::NullDescriptor));
    verify(&f).unwrap();
    let text = prism_ir::print_function(&f);
    assert!(
        text.contains("icmp.ule") && text.contains("const 64"),
        "{text}"
    );
    assert_eq!(
        codes(&diags)
            .iter()
            .filter(|x| **x == "I-BINDLESS-GUARD")
            .count(),
        2
    );

    let mut g = material_shader();
    let diags = lower_bindless(&mut g, &layout(None, OobPolicy::Clamp));
    assert_eq!(
        codes(&diags)
            .iter()
            .filter(|x| **x == "W-BINDLESS-001")
            .count(),
        2,
        "{diags:?}"
    );
}

fn smem_x8(sdata: u8, offset: u32, soffset: Operand) -> Inst {
    Inst {
        offset: 0,
        kind: InstKind::Smem(Smem {
            op: 3,
            sbase: 0,
            sdata: Operand::Sgpr(sdata),
            glc: false,
            dlc: false,
            offset,
            soffset,
        }),
        literal: None,
    }
}

fn sample_with(srsrc: u8) -> Inst {
    Inst {
        offset: 0,
        kind: InstKind::Mimg(Mimg {
            op: 32,
            nsa: 0,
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
            srsrc,
            ssamp: 10,
            a16: false,
            d16: false,
            nsa_addrs: Vec::new(),
        }),
        literal: None,
    }
}

/// RDNA: `s_load_dwordx8` image descriptors from a table at `s[0:1]` (4 entries × 32 bytes).
#[test]
fn rdna_descriptor_table_fetches_are_validated() {
    let program = vec![
        smem_x8(16, 0x40, Operand::Null),    // descriptor 2: in range
        smem_x8(24, 0x00, Operand::Sgpr(2)), // dynamic soffset: guarded
        smem_x8(32, 0x100, Operand::Null),   // descriptor 8: out of range
        smem_x8(48, 0x30, Operand::Null),    // misaligned
        sample_with(4),                      // image_sample v[0:3], v[4:5], s[16:23]
        sample_with(6),                      // … s[24:31]
        sample_with(8),                      // … s[32:39]
        sample_with(12),                     // … s[48:55]
        Inst {
            offset: 0,
            kind: InstKind::Sopp { op: 1, simm16: 0 },
            literal: None,
        },
    ];
    let code = encode_all(&program).unwrap();
    let insts = decode_all(&code).unwrap();
    let cfg = MachineCfg::build(&insts).unwrap();
    let mut f = lift(
        &insts,
        &cfg,
        &LiftOptions {
            name: "tables".into(),
            wave: WaveWidth::Wave64,
            abi: None,
        },
    )
    .unwrap()
    .function;
    assert_eq!(
        f.placed_insts()
            .filter(|&(_, i)| matches!(f.insts[i].op, Opcode::ScalarLoad { dwords: 8, .. }))
            .count(),
        4
    );

    let layout = BindingLayout {
        tables: vec![DescriptorTable {
            base_sgpr: 0,
            stride: 32,
            count: 4,
        }],
        ..BindingLayout::default()
    };
    let diags = lower_bindless(&mut f, &layout);
    verify(&f).unwrap();
    let c = codes(&diags);
    assert_eq!(
        c.iter().filter(|x| **x == "W-BINDLESS-001").count(),
        1,
        "{diags:?}"
    );
    assert_eq!(
        c.iter().filter(|x| **x == "W-BINDLESS-003").count(),
        1,
        "{diags:?}"
    );
    assert_eq!(
        c.iter().filter(|x| **x == "I-BINDLESS-GUARD").count(),
        1,
        "{diags:?}"
    );
    let text = prism_ir::print_function(&f);
    assert!(
        text.contains("umin") && text.contains("const 96"),
        "soffset clamped to (4-1)*32: {text}"
    );
}
