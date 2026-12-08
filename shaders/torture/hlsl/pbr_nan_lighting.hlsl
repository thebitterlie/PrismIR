// SPDX-License-Identifier: GPL-3.0-or-later
// Authored from scratch for PrismIR (no third-party code).
//
// Artifact: pitch-black rooms / black squares spreading through bloom.
// Back-facing light (N.L < 0) makes pow() and sqrt() produce NaN, and a
// zero-length light vector makes rsqrt() return +Inf, so 0 * Inf = NaN.
// One NaN pixel in the lighting buffer is smeared by every blur/TAA pass.
// DXIL equivalent: prism_frontend::dxil::torture::pbr_nan_lighting
// (`prism torture pbr_nan_lighting -o pbr.dxbc`).
//
// Expected repair (IEEE sanitizer, repair policy): log2/rsqrt guarded with
// max(x, 2^-126), sqrt with max(x, 0), legacy 0 * Inf = 0 multiplies, and
// NaN/Inf scrubbing of SV_Target. Well-behaved inputs are bit-identical.

cbuffer Light : register(b0) { float3 LightColor; float Intensity; float Roughness; };

float4 main(float3 N : NORMAL, float3 L : TEXCOORD0) : SV_Target0
{
    float NdotL  = dot(N, L);
    float spec   = pow(NdotL, 1.0 / Roughness);
    float atten  = rsqrt(dot(L, L));
    float energy = sqrt(NdotL);
    float k      = spec * atten * Intensity;
    return float4(LightColor * k * energy, 1.0);
}
