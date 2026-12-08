// SPDX-License-Identifier: GPL-3.0-or-later
// Authored from scratch for PrismIR (no third-party code).
//
// Artifact: flickering alpha-tested foliage.
// The albedo is sampled inside a per-pixel branch, so the implicit LOD is
// computed from derivatives in divergent control flow; on desktop drivers the
// mip level becomes undefined at leaf edges and the foliage shimmers.
// DXIL equivalent: prism_frontend::dxil::torture::foliage_alpha_test
// (`prism torture foliage_alpha_test -o foliage.dxbc`).
//
// Expected repair (DerivFix): the swayed coordinate is rematerialised in the
// entry block, ddx/ddy are taken there, and the sample becomes SampleGrad.

Texture2D<float4> Albedo : register(t0);
SamplerState      Aniso  : register(s0);
cbuffer Material  : register(b0) { float AlphaCutoff; };

float4 main(float2 uv : TEXCOORD0, float wind : TEXCOORD1) : SV_Target0
{
    float4 base = float4(0, 0, 0, 1);
    [branch] if (wind > AlphaCutoff) {
        float2 swayed = float2(uv.x + wind * 0.01, uv.y);
        base = Albedo.Sample(Aniso, swayed);
    }
    if (base.a < AlphaCutoff) discard;
    return base;
}
