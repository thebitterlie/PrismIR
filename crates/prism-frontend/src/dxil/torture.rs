// SPDX-License-Identifier: GPL-3.0-or-later
//! Hand-authored DXIL torture shaders (`shaders/torture/hlsl/*.hlsl` documents the HLSL each one encodes).
//!
//! Every module is written instruction by instruction with
//! [`super::builder::ModuleBuilder`], exactly as a DXIL compiler would lower
//! the HLSL; no third-party compiler or shader is involved (`CONTRIBUTING.md` §7).

use super::builder::{wrap_container, BinOp, FPred, ModuleBuilder, Val, KIND_PIXEL};

/// Names of the available torture shaders.
pub const NAMES: [&str; 3] = [
    "foliage_alpha_test",
    "pbr_nan_lighting",
    "bindless_material",
];

/// Builds the named torture shader as a DXBC container.
#[must_use]
pub fn build(name: &str) -> Option<Vec<u8>> {
    match name {
        "foliage_alpha_test" => Some(foliage_alpha_test()),
        "pbr_nan_lighting" => Some(pbr_nan_lighting()),
        "bindless_material" => Some(bindless_material()),
        _ => None,
    }
}

struct Common {
    i8t: u32,
    i32t: u32,
    f: u32,
    load_input: Val,
    store_output: Val,
    create_handle: Val,
    cbuffer_load: Val,
}

fn declare_common(m: &mut ModuleBuilder) -> (Common, u32, u32) {
    let void = m.ty_void();
    let i1 = m.ty_int(1);
    let i8t = m.ty_int(8);
    let i32t = m.ty_int(32);
    let f = m.ty_float();
    let handle = m.ty_handle();
    let cbufret = m.ty_cbufret_f32();
    let load_input = m.function(
        "dx.op.loadInput.f32",
        f,
        &[i32t, i32t, i32t, i8t, i32t],
        true,
    );
    let store_output = m.function(
        "dx.op.storeOutput.f32",
        void,
        &[i32t, i32t, i32t, i8t, f],
        true,
    );
    let create_handle = m.function(
        "dx.op.createHandle",
        handle,
        &[i32t, i8t, i32t, i32t, i1],
        true,
    );
    let cbuffer_load = m.function(
        "dx.op.cbufferLoadLegacy.f32",
        cbufret,
        &[i32t, handle, i32t],
        true,
    );
    (
        Common {
            i8t,
            i32t,
            f,
            load_input,
            store_output,
            create_handle,
            cbuffer_load,
        },
        void,
        i1,
    )
}

/// Alpha-tested foliage whose albedo is sampled inside a per-pixel branch.
///
/// ```hlsl
/// Texture2D<float4> Albedo : register(t0);
/// SamplerState      Aniso  : register(s0);
/// cbuffer Material  : register(b0) { float AlphaCutoff; };
/// float4 main(float2 uv : TEXCOORD0, float wind : TEXCOORD1) : SV_Target0 {
///     float4 base = float4(0, 0, 0, 1);
///     [branch] if (wind > AlphaCutoff) {
///         float2 swayed = float2(uv.x + wind * 0.01, uv.y);
///         base = Albedo.Sample(Aniso, swayed);   // implicit LOD in divergent flow
///     }
///     if (base.a < AlphaCutoff) discard;
///     return base;
/// }
/// ```
#[must_use]
pub fn foliage_alpha_test() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let (c, void, i1) = declare_common(&mut m);
    let handle = m.ty_handle();
    let resret = m.ty_resret_f32();
    let main = m.function("main", void, &[], false);
    let sample = m.function(
        "dx.op.sample.f32",
        resret,
        &[
            c.i32t, handle, handle, c.f, c.f, c.f, c.f, c.i32t, c.i32t, c.i32t, c.f,
        ],
        true,
    );
    let discard = m.function("dx.op.discard", void, &[c.i32t, i1], true);
    let _ = main;

    let k = |m: &mut ModuleBuilder, t: u32, v: i64| m.const_int(t, v);
    let (op_load, op_store, op_handle, op_cb, op_sample, op_discard) = (
        k(&mut m, c.i32t, 4),
        k(&mut m, c.i32t, 5),
        k(&mut m, c.i32t, 57),
        k(&mut m, c.i32t, 59),
        k(&mut m, c.i32t, 60),
        k(&mut m, c.i32t, 82),
    );
    let i0 = k(&mut m, c.i32t, 0);
    let i1v = k(&mut m, c.i32t, 1);
    let b0 = k(&mut m, c.i8t, 0);
    let b1 = k(&mut m, c.i8t, 1);
    let b2 = k(&mut m, c.i8t, 2);
    let b3 = k(&mut m, c.i8t, 3);
    let no = m.const_int(i1, 0);
    let undef_i = m.undef(c.i32t);
    let undef_f = m.undef(c.f);
    let zero = m.const_f32(0.0);
    let one = m.const_f32(1.0);
    let sway = m.const_f32(0.01);

    m.begin_body();
    let then_bb = m.new_block();
    let merge_bb = m.new_block();
    let uvx = m
        .call(c.load_input, &[op_load, i0, i0, b0, undef_i])
        .expect("value");
    let uvy = m
        .call(c.load_input, &[op_load, i0, i0, b1, undef_i])
        .expect("value");
    let wind = m
        .call(c.load_input, &[op_load, i1v, i0, b0, undef_i])
        .expect("value");
    let tex = m
        .call(c.create_handle, &[op_handle, b0, i0, i0, no])
        .expect("value");
    let samp = m
        .call(c.create_handle, &[op_handle, b3, i0, i0, no])
        .expect("value");
    let cb = m
        .call(c.create_handle, &[op_handle, b2, i0, i0, no])
        .expect("value");
    let row = m.call(c.cbuffer_load, &[op_cb, cb, i0]).expect("value");
    let cutoff = m.extract(row, 0);
    let cond = m.fcmp(FPred::Ogt, wind, cutoff);
    m.br_cond(cond, then_bb, merge_bb);

    m.switch_to(then_bb);
    let t = m.binop(BinOp::Mul, wind, sway);
    let sx = m.binop(BinOp::Add, uvx, t);
    let s = m
        .call(
            sample,
            &[
                op_sample, tex, samp, sx, uvy, undef_f, undef_f, undef_i, undef_i, undef_i, undef_f,
            ],
        )
        .expect("value");
    let r = m.extract(s, 0);
    let g = m.extract(s, 1);
    let b = m.extract(s, 2);
    let a = m.extract(s, 3);
    m.br(merge_bb);

    m.switch_to(merge_bb);
    let pr = m.phi(c.f, &[(zero, 0), (r, then_bb)]);
    let pg = m.phi(c.f, &[(zero, 0), (g, then_bb)]);
    let pb = m.phi(c.f, &[(zero, 0), (b, then_bb)]);
    let pa = m.phi(c.f, &[(one, 0), (a, then_bb)]);
    let kill = m.fcmp(FPred::Olt, pa, cutoff);
    m.call(discard, &[op_discard, kill]);
    for (col, v) in [(b0, pr), (b1, pg), (b2, pb), (b3, pa)] {
        m.call(c.store_output, &[op_store, i0, i0, col, v]);
    }
    m.ret_void();
    wrap_container(&m.finish(), KIND_PIXEL, 6, 0)
}

/// A PBR light term that produces NaN/Inf for back-facing and zero-length light vectors.
///
/// ```hlsl
/// cbuffer Light : register(b0) { float3 LightColor; float Intensity; float Roughness; };
/// float4 main(float3 N : NORMAL, float3 L : TEXCOORD0) : SV_Target0 {
///     float NdotL  = dot(N, L);                       // < 0 for back-facing light
///     float spec   = pow(NdotL, 1.0 / Roughness);     // log2(NdotL < 0) = NaN
///     float atten  = rsqrt(dot(L, L));                // L == 0  =>  +Inf
///     float energy = sqrt(NdotL);                     // sqrt(< 0) = NaN
///     float k      = spec * atten * Intensity;        // 0 * Inf = NaN
///     return float4(LightColor * k * energy, 1.0);
/// }
/// ```
#[must_use]
pub fn pbr_nan_lighting() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let (c, void, i1) = declare_common(&mut m);
    let main = m.function("main", void, &[], false);
    let unary = m.function("dx.op.unary.f32", c.f, &[c.i32t, c.f], true);
    let dot3 = m.function(
        "dx.op.dot3.f32",
        c.f,
        &[c.i32t, c.f, c.f, c.f, c.f, c.f, c.f],
        true,
    );
    let _ = main;

    let k = |m: &mut ModuleBuilder, t: u32, v: i64| m.const_int(t, v);
    let (op_load, op_store, op_handle, op_cb) = (
        k(&mut m, c.i32t, 4),
        k(&mut m, c.i32t, 5),
        k(&mut m, c.i32t, 57),
        k(&mut m, c.i32t, 59),
    );
    let (op_exp, op_log, op_sqrt, op_rsqrt, op_dot3) = (
        k(&mut m, c.i32t, 21),
        k(&mut m, c.i32t, 23),
        k(&mut m, c.i32t, 24),
        k(&mut m, c.i32t, 25),
        k(&mut m, c.i32t, 55),
    );
    let i0 = k(&mut m, c.i32t, 0);
    let i1v = k(&mut m, c.i32t, 1);
    let cols: Vec<Val> = (0..4).map(|x| m.const_int(c.i8t, x)).collect();
    let b2 = m.const_int(c.i8t, 2);
    let no = m.const_int(i1, 0);
    let undef_i = m.undef(c.i32t);
    let one = m.const_f32(1.0);

    m.begin_body();
    let load = |m: &mut ModuleBuilder, sig: Val, col: Val| {
        m.call(c.load_input, &[op_load, sig, i0, col, undef_i])
            .expect("value")
    };
    let n: Vec<Val> = (0..3).map(|x| load(&mut m, i0, cols[x])).collect();
    let l: Vec<Val> = (0..3).map(|x| load(&mut m, i1v, cols[x])).collect();
    let cb = m
        .call(c.create_handle, &[op_handle, b2, i0, i0, no])
        .expect("value");
    let r0 = m.call(c.cbuffer_load, &[op_cb, cb, i0]).expect("value");
    let r1 = m.call(c.cbuffer_load, &[op_cb, cb, i1v]).expect("value");
    let color: Vec<Val> = (0..3).map(|x| m.extract(r0, x)).collect();
    let intensity = m.extract(r0, 3);
    let roughness = m.extract(r1, 0);

    let ndotl = m
        .call(dot3, &[op_dot3, n[0], n[1], n[2], l[0], l[1], l[2]])
        .expect("value");
    let inv = m.binop(BinOp::SDiv, one, roughness);
    let lg = m.call(unary, &[op_log, ndotl]).expect("value");
    let e = m.binop(BinOp::Mul, lg, inv);
    let spec = m.call(unary, &[op_exp, e]).expect("value");
    let ll = m
        .call(dot3, &[op_dot3, l[0], l[1], l[2], l[0], l[1], l[2]])
        .expect("value");
    let atten = m.call(unary, &[op_rsqrt, ll]).expect("value");
    let energy = m.call(unary, &[op_sqrt, ndotl]).expect("value");
    let k1 = m.binop(BinOp::Mul, spec, atten);
    let k2 = m.binop(BinOp::Mul, k1, intensity);
    for (col, &ch) in cols.iter().zip(&color) {
        let lit = m.binop(BinOp::Mul, ch, k2);
        let out = m.binop(BinOp::Mul, lit, energy);
        m.call(c.store_output, &[op_store, i0, i0, *col, out]);
    }
    m.call(c.store_output, &[op_store, i0, i0, cols[3], one]);
    m.ret_void();
    wrap_container(&m.finish(), KIND_PIXEL, 6, 0)
}

/// Per-pixel material indexing into a descriptor array and the SM 6.6 heap,
/// without `NonUniformResourceIndex`.
///
/// ```hlsl
/// Texture2D Materials[64] : register(t0);
/// SamplerState Linear     : register(s0);
/// float4 main(float2 uv : TEXCOORD0, nointerpolation uint mat : MATERIAL) : SV_Target0 {
///     float4 a = Materials[mat].Sample(Linear, uv);                  // missing NonUniformResourceIndex
///     Texture2D detail = ResourceDescriptorHeap[mat + 128];          // SM 6.6 dynamic resource
///     return a * detail.Sample(Linear, uv);
/// }
/// ```
#[must_use]
pub fn bindless_material() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let (c, void, i1) = declare_common(&mut m);
    let handle = m.ty_handle();
    let resret = m.ty_resret_f32();
    let main = m.function("main", void, &[], false);
    let load_i32 = m.function(
        "dx.op.loadInput.i32",
        c.i32t,
        &[c.i32t, c.i32t, c.i32t, c.i8t, c.i32t],
        true,
    );
    let sample = m.function(
        "dx.op.sample.f32",
        resret,
        &[
            c.i32t, handle, handle, c.f, c.f, c.f, c.f, c.i32t, c.i32t, c.i32t, c.f,
        ],
        true,
    );
    let from_heap = m.function(
        "dx.op.createHandleFromHeap",
        handle,
        &[c.i32t, c.i32t, i1, i1],
        true,
    );
    let _ = (main, c.cbuffer_load);

    let k = |m: &mut ModuleBuilder, t: u32, v: i64| m.const_int(t, v);
    let (op_load, op_store, op_handle, op_sample, op_heap) = (
        k(&mut m, c.i32t, 4),
        k(&mut m, c.i32t, 5),
        k(&mut m, c.i32t, 57),
        k(&mut m, c.i32t, 60),
        k(&mut m, c.i32t, 218),
    );
    let i0 = k(&mut m, c.i32t, 0);
    let i1v = k(&mut m, c.i32t, 1);
    let i128 = k(&mut m, c.i32t, 128);
    let cols: Vec<Val> = (0..4).map(|x| m.const_int(c.i8t, x)).collect();
    let no = m.const_int(i1, 0);
    let undef_i = m.undef(c.i32t);
    let undef_f = m.undef(c.f);

    m.begin_body();
    let u = m
        .call(c.load_input, &[op_load, i0, i0, cols[0], undef_i])
        .expect("value");
    let v = m
        .call(c.load_input, &[op_load, i0, i0, cols[1], undef_i])
        .expect("value");
    let mat = m
        .call(load_i32, &[op_load, i1v, i0, cols[0], undef_i])
        .expect("value");
    let tex = m
        .call(c.create_handle, &[op_handle, cols[0], i0, mat, no])
        .expect("value");
    let samp = m
        .call(c.create_handle, &[op_handle, cols[3], i0, i0, no])
        .expect("value");
    let a = m
        .call(
            sample,
            &[
                op_sample, tex, samp, u, v, undef_f, undef_f, undef_i, undef_i, undef_i, undef_f,
            ],
        )
        .expect("value");
    let heap_idx = m.binop(BinOp::Add, mat, i128);
    let detail = m
        .call(from_heap, &[op_heap, heap_idx, no, no])
        .expect("value");
    let b = m
        .call(
            sample,
            &[
                op_sample, detail, samp, u, v, undef_f, undef_f, undef_i, undef_i, undef_i, undef_f,
            ],
        )
        .expect("value");
    for (k, col) in cols.iter().enumerate() {
        let x = m.extract(a, u32::try_from(k).unwrap_or(0));
        let y = m.extract(b, u32::try_from(k).unwrap_or(0));
        let p = m.binop(BinOp::Mul, x, y);
        m.call(c.store_output, &[op_store, i0, i0, *col, p]);
    }
    m.ret_void();
    wrap_container(&m.finish(), KIND_PIXEL, 6, 6)
}
