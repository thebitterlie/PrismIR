// SPDX-License-Identifier: GPL-3.0-or-later
//! Fallback ubershader (`ARCHITECTURE.md` §9.2).
//!
//! One pre-compiled SPIR-V 1.6 fragment shader covering the standard PBR /
//! alpha-test material permutations. While a specialized pipeline compiles in
//! the background, the draw binds this shader instead and selects its
//! features at run time, so the frame never waits:
//!
//! * **Push constants** (`PrismMaterial`, 48 bytes): feature flags, alpha
//!   cutoff, roughness, metallic, base colour, light direction.
//! * **Specialization constant** `SpecId 0` (`PRISM_FEATURE_MASK`, default all
//!   ones) is ANDed with the flags: a pipeline that knows its features can
//!   specialize the mask and let the driver fold the dead paths.
//! * **Descriptors** (set 0): albedo (0), normal (1) and roughness/metallic
//!   (2, glTF convention: G = roughness, B = metallic) 2D textures and a
//!   sampler (3). Unused slots must still be bound (e.g. 1×1 defaults).
//!
//! All feature selection uses `OpSelect` on wave-uniform push-constant data
//! and the textures are sampled unconditionally, so implicit derivatives are
//! always taken in uniform control flow — the ubershader cannot itself cause
//! the flickering it stands in for. Lighting is a NaN-safe Blinn-Phong
//! approximation of the PBR terms (fallback quality; the specialized pipeline
//! replaces it within frames). The alpha clip is the only branch.
// SPEC: VK-1.3, §"Push Constants" and §"Specialization Constants" (unverified section no.).

use super::spirv::emit::{BindingInfo, EmitError};
use super::spirv::module::{Builder, Instruction, TypeKey};
use super::spirv::spec::{cap, deco, glsl, mode, model, op, storage};
use super::spirv::verify;

/// Feature bit: multiply the base colour by the albedo texture.
pub const FEATURE_ALBEDO_MAP: u32 = 1 << 0;
/// Feature bit: perturb the normal with the normal map.
pub const FEATURE_NORMAL_MAP: u32 = 1 << 1;
/// Feature bit: scale roughness/metallic by the roughness-metallic texture.
pub const FEATURE_ROUGHNESS_METALLIC_MAP: u32 = 1 << 2;
/// Feature bit: discard (demote) pixels whose alpha is below the cutoff.
pub const FEATURE_ALPHA_CLIP: u32 = 1 << 3;

/// One push-constant member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PushMember {
    /// Name.
    pub name: &'static str,
    /// Byte offset.
    pub offset: u32,
    /// GLSL-style type.
    pub ty: &'static str,
}

/// Push-constant layout of the ubershader.
pub const PUSH_LAYOUT: [PushMember; 6] = [
    PushMember {
        name: "flags",
        offset: 0,
        ty: "uint",
    },
    PushMember {
        name: "alpha_cutoff",
        offset: 4,
        ty: "float",
    },
    PushMember {
        name: "roughness",
        offset: 8,
        ty: "float",
    },
    PushMember {
        name: "metallic",
        offset: 12,
        ty: "float",
    },
    PushMember {
        name: "base_color",
        offset: 16,
        ty: "vec4",
    },
    PushMember {
        name: "light_dir",
        offset: 32,
        ty: "vec4 (xyz used)",
    },
];

/// A generated ubershader.
#[derive(Clone, Debug)]
pub struct Ubershader {
    /// SPIR-V words (verified).
    pub words: Vec<u32>,
    /// Descriptor bindings.
    pub bindings: Vec<BindingInfo>,
}

struct G {
    b: Builder,
    body: Vec<Instruction>,
    glsl: u32,
    f: u32,
    u: u32,
    bt: u32,
    v3: u32,
    v4: u32,
}

impl G {
    fn op(&mut self, opcode: u16, ty: u32, operands: &[u32]) -> u32 {
        let id = self.b.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(operands);
        self.body.push(Instruction::new(opcode, ops));
        id
    }

    fn ext(&mut self, ty: u32, inst: u32, args: &[u32]) -> u32 {
        let mut ops = vec![self.glsl, inst];
        ops.extend_from_slice(args);
        self.op(op::EXT_INST, ty, &ops)
    }

    fn code(&mut self, opcode: u16, operands: Vec<u32>) {
        self.body.push(Instruction::new(opcode, operands));
    }

    fn cf(&mut self, v: f32) -> u32 {
        self.b.constant(self.f, &[v.to_bits()])
    }

    fn cu(&mut self, v: u32) -> u32 {
        self.b.constant(self.u, &[v])
    }

    fn splat3(&mut self, v: f32) -> u32 {
        let c = self.cf(v);
        let id = self.b.id();
        self.b.global(Instruction::new(
            op::CONSTANT_COMPOSITE,
            vec![self.v3, id, c, c, c],
        ));
        id
    }

    fn var(&mut self, sc: u32, pointee: u32) -> u32 {
        let ptr = self.b.ty(TypeKey::Pointer(sc, pointee));
        let id = self.b.id();
        self.b
            .global(Instruction::new(op::VARIABLE, vec![ptr, id, sc]));
        id
    }

    fn rgb(&mut self, v4: u32) -> u32 {
        self.op(op::VECTOR_SHUFFLE, self.v3, &[v4, v4, 0, 1, 2])
    }
}

/// Generates and verifies the ubershader.
///
/// # Errors
/// [`EmitError::Spirv`] if the generated module fails the internal verifier (a bug).
#[allow(clippy::too_many_lines)] // a straight-line shader body
pub fn generate() -> Result<Ubershader, EmitError> {
    let mut b = Builder::new();
    b.capability(cap::SHADER);
    b.capability(cap::DEMOTE_TO_HELPER_INVOCATION);
    let glsl = b.import("GLSL.std.450");
    b.memory_model(model::ADDRESSING_LOGICAL, model::MEMORY_GLSL450);
    let f = b.ty(TypeKey::Float(32));
    let u = b.ty(TypeKey::Int(32, false));
    let bt = b.ty(TypeKey::Bool);
    let v2 = b.ty(TypeKey::Vector(f, 2));
    let v3 = b.ty(TypeKey::Vector(f, 3));
    let v4 = b.ty(TypeKey::Vector(f, 4));
    let mut g = G {
        b,
        body: Vec::new(),
        glsl,
        f,
        u,
        bt,
        v3,
        v4,
    };

    // Interface.
    let pc_struct = g.b.unique_struct(&[u, f, f, f, v4, v4]);
    g.b.decorate(pc_struct, deco::BLOCK, &[]);
    for (k, m) in PUSH_LAYOUT.iter().enumerate() {
        g.b.member_decorate(
            pc_struct,
            u32::try_from(k).unwrap_or(0),
            deco::OFFSET,
            &[m.offset],
        );
    }
    let pc = g.var(storage::PUSH_CONSTANT, pc_struct);
    g.b.name(pc, "PrismMaterial");
    let in_uv = g.var(storage::INPUT, v2);
    g.b.decorate(in_uv, deco::LOCATION, &[0]);
    g.b.name(in_uv, "in_uv");
    let in_n = g.var(storage::INPUT, v3);
    g.b.decorate(in_n, deco::LOCATION, &[1]);
    g.b.name(in_n, "in_normal");
    let out = g.var(storage::OUTPUT, v4);
    g.b.decorate(out, deco::LOCATION, &[0]);
    g.b.name(out, "out_color");
    let img = g.b.ty(TypeKey::Image(f, 1, 0, 0, 0, 1, 0));
    let smp_ty = g.b.ty(TypeKey::Sampler);
    let si_ty = g.b.ty(TypeKey::SampledImage(img));
    let mut bindings = Vec::new();
    let mut textures = Vec::new();
    for (binding, name) in ["albedo", "normal", "roughness_metallic"]
        .iter()
        .enumerate()
    {
        let v = g.var(storage::UNIFORM_CONSTANT, img);
        let bn = u32::try_from(binding).unwrap_or(0);
        g.b.decorate(v, deco::DESCRIPTOR_SET, &[0]);
        g.b.decorate(v, deco::BINDING, &[bn]);
        g.b.name(v, name);
        bindings.push(BindingInfo {
            set: 0,
            binding: bn,
            description: format!("{name}: Texture2D"),
        });
        textures.push(v);
    }
    let sampler = g.var(storage::UNIFORM_CONSTANT, smp_ty);
    g.b.decorate(sampler, deco::DESCRIPTOR_SET, &[0]);
    g.b.decorate(sampler, deco::BINDING, &[3]);
    g.b.name(sampler, "material_sampler");
    bindings.push(BindingInfo {
        set: 0,
        binding: 3,
        description: "material_sampler: Sampler".into(),
    });

    // Specialization mask.
    let mask = g.b.id();
    g.b.global(Instruction::new(op::SPEC_CONSTANT, vec![u, mask, u32::MAX]));
    g.b.decorate(mask, deco::SPEC_ID, &[0]);
    g.b.name(mask, "PRISM_FEATURE_MASK");

    // Function.
    let void = g.b.ty(TypeKey::Void);
    let fn_ty = g.b.ty(TypeKey::Function(void, Vec::new()));
    let func = g.b.id();
    g.code(op::FUNCTION, vec![void, func, 0, fn_ty]);
    let entry = g.b.id();
    g.code(op::LABEL, vec![entry]);

    let member = |g: &mut G, idx: u32, ty: u32| -> u32 {
        let ptr = g.b.ty(TypeKey::Pointer(storage::PUSH_CONSTANT, ty));
        let k = g.cu(idx);
        let p = g.op(op::ACCESS_CHAIN, ptr, &[pc, k]);
        g.op(op::LOAD, ty, &[p])
    };
    let raw_flags = member(&mut g, 0, u);
    let cutoff = member(&mut g, 1, f);
    let rough_pc = member(&mut g, 2, f);
    let metal_pc = member(&mut g, 3, f);
    let base_pc = member(&mut g, 4, v4);
    let light = member(&mut g, 5, v4);
    let flags = g.op(op::BITWISE_AND, u, &[raw_flags, mask]);
    let has = |g: &mut G, bit: u32| -> u32 {
        let k = g.cu(bit);
        let m = g.op(op::BITWISE_AND, g.u, &[flags, k]);
        let zero = g.cu(0);
        g.op(op::I_NOT_EQUAL, g.bt, &[m, zero])
    };
    let has_albedo = has(&mut g, FEATURE_ALBEDO_MAP);
    let has_normal = has(&mut g, FEATURE_NORMAL_MAP);
    let has_rm = has(&mut g, FEATURE_ROUGHNESS_METALLIC_MAP);
    let has_clip = has(&mut g, FEATURE_ALPHA_CLIP);

    let uv = g.op(op::LOAD, v2, &[in_uv]);
    let n_in = g.op(op::LOAD, v3, &[in_n]);
    let n0 = g.ext(v3, glsl::NORMALIZE, &[n_in]);
    let smp = g.op(op::LOAD, smp_ty, &[sampler]);
    let sample = |g: &mut G, tex: u32| -> u32 {
        let i = g.op(op::LOAD, img, &[tex]);
        let si = g.op(op::SAMPLED_IMAGE, si_ty, &[i, smp]);
        g.op(op::IMAGE_SAMPLE_IMPLICIT_LOD, g.v4, &[si, uv])
    };
    let albedo = sample(&mut g, textures[0]);
    let normal_tex = sample(&mut g, textures[1]);
    let rm = sample(&mut g, textures[2]);

    // Base colour.
    let tinted = g.op(op::F_MUL, v4, &[base_pc, albedo]);
    let base = g.op(op::SELECT, v4, &[has_albedo, tinted, base_pc]);
    // Normal: tangent-free detail blend of the decoded normal map (fallback quality).
    let nm = g.rgb(normal_tex);
    let two = g.cf(2.0);
    let nm2 = g.op(op::VECTOR_TIMES_SCALAR, v3, &[nm, two]);
    let ones = g.splat3(1.0);
    let nm_dec = g.op(op::F_SUB, v3, &[nm2, ones]);
    let blended = g.op(op::F_ADD, v3, &[n0, nm_dec]);
    let n_detail = g.ext(v3, glsl::NORMALIZE, &[blended]);
    let n = g.op(op::SELECT, v3, &[has_normal, n_detail, n0]);
    // Roughness / metallic.
    let rm_g = g.op(op::COMPOSITE_EXTRACT, f, &[rm, 1]);
    let rm_b = g.op(op::COMPOSITE_EXTRACT, f, &[rm, 2]);
    let r_tex = g.op(op::F_MUL, f, &[rough_pc, rm_g]);
    let m_tex = g.op(op::F_MUL, f, &[metal_pc, rm_b]);
    let rough = g.op(op::SELECT, f, &[has_rm, r_tex, rough_pc]);
    let metal_raw = g.op(op::SELECT, f, &[has_rm, m_tex, metal_pc]);
    let (zero, one) = (g.cf(0.0), g.cf(1.0));
    let metal = g.ext(f, glsl::N_CLAMP, &[metal_raw, zero, one]);

    // NaN-safe Blinn-Phong approximation.
    let l_raw = g.rgb(light);
    let l = g.ext(v3, glsl::NORMALIZE, &[l_raw]);
    let view = g.b.id();
    {
        let (z, o) = (g.cf(0.0), g.cf(1.0));
        g.b.global(Instruction::new(
            op::CONSTANT_COMPOSITE,
            vec![v3, view, z, z, o],
        ));
    }
    let lv = g.op(op::F_ADD, v3, &[l, view]);
    let h = g.ext(v3, glsl::NORMALIZE, &[lv]);
    let ndl_raw = g.op(op::DOT, f, &[n, l]);
    let ndl = g.ext(f, glsl::N_MAX, &[ndl_raw, zero]);
    let ndh_raw = g.op(op::DOT, f, &[n, h]);
    let ndh = g.ext(f, glsl::N_MAX, &[ndh_raw, zero]);
    let r2 = g.op(op::F_MUL, f, &[rough, rough]);
    let eps = g.cf(0.002);
    let r2 = g.ext(f, glsl::N_MAX, &[r2, eps]);
    let r4 = g.op(op::F_MUL, f, &[r2, r2]);
    let inv = g.op(op::F_DIV, f, &[two, r4]);
    let shin = g.op(op::F_SUB, f, &[inv, two]);
    let shin = g.ext(f, glsl::N_MAX, &[shin, one]);
    let spec = g.ext(f, glsl::POW, &[ndh, shin]);
    let base_rgb = g.rgb(base);
    let f0_dielectric = g.splat3(0.04);
    let metal3 = g.op(op::COMPOSITE_CONSTRUCT, v3, &[metal, metal, metal]);
    let f0 = g.ext(v3, glsl::F_MIX, &[f0_dielectric, base_rgb, metal3]);
    let one_minus_m = g.op(op::F_SUB, f, &[one, metal]);
    let kd = g.op(op::F_MUL, f, &[one_minus_m, ndl]);
    let diffuse = g.op(op::VECTOR_TIMES_SCALAR, v3, &[base_rgb, kd]);
    let ks = g.op(op::F_MUL, f, &[spec, ndl]);
    let specular = g.op(op::VECTOR_TIMES_SCALAR, v3, &[f0, ks]);
    let amb = g.cf(0.03);
    let ambient = g.op(op::VECTOR_TIMES_SCALAR, v3, &[base_rgb, amb]);
    let c1 = g.op(op::F_ADD, v3, &[diffuse, specular]);
    let color = g.op(op::F_ADD, v3, &[c1, ambient]);
    let alpha = g.op(op::COMPOSITE_EXTRACT, f, &[base, 3]);

    // Alpha clip: the only branch (per-pixel), demote keeps helper lanes alive for neighbours.
    let below = g.op(op::F_ORD_LESS_THAN, bt, &[alpha, cutoff]);
    let clip = g.op(op::LOGICAL_AND, bt, &[has_clip, below]);
    let (kill, merge) = (g.b.id(), g.b.id());
    g.code(op::SELECTION_MERGE, vec![merge, 0]);
    g.code(op::BRANCH_CONDITIONAL, vec![clip, kill, merge]);
    g.code(op::LABEL, vec![kill]);
    g.code(op::DEMOTE_TO_HELPER_INVOCATION, Vec::new());
    g.code(op::BRANCH, vec![merge]);
    g.code(op::LABEL, vec![merge]);
    let cx = g.op(op::COMPOSITE_EXTRACT, f, &[color, 0]);
    let cy = g.op(op::COMPOSITE_EXTRACT, f, &[color, 1]);
    let cz = g.op(op::COMPOSITE_EXTRACT, f, &[color, 2]);
    let rgba = g.op(op::COMPOSITE_CONSTRUCT, v4, &[cx, cy, cz, alpha]);
    g.code(op::STORE, vec![out, rgba]);
    g.code(op::RETURN, Vec::new());
    g.code(op::FUNCTION_END, Vec::new());

    let mut interface = vec![pc, in_uv, in_n, out, sampler];
    interface.extend(&textures);
    interface.sort_unstable();
    g.b.entry_point(model::EXEC_FRAGMENT, func, "main", &interface);
    g.b.execution_mode(func, mode::ORIGIN_UPPER_LEFT, &[]);
    g.b.name(func, "main");
    let G { mut b, body, .. } = g;
    for i in body {
        b.code(i);
    }
    let words = b.finish();
    verify::verify(&words).map_err(EmitError::Spirv)?;
    Ok(Ubershader { words, bindings })
}
