// SPDX-License-Identifier: GPL-3.0-or-later
// Authored from scratch for PrismIR (no third-party code).
//
// Artifact: flickering / wrong materials with bindless rendering.
// The material index comes from a per-pixel input but is used without
// NonUniformResourceIndex, which is undefined behaviour on Vulkan/D3D12 when
// lanes of one wave touch different materials; an index past the end of the
// array reads a garbage descriptor.
// DXIL equivalent: prism_frontend::dxil::torture::bindless_material
// (`prism torture bindless_material -o bindless.dxbc`).
//
// Expected lowering (`prism inspect --bindless --descriptor-count 64`):
// both handles marked non-uniform (W-BINDLESS-002) and both dynamic indices
// bounded (I-BINDLESS-GUARD).

Texture2D    Materials[64] : register(t0);
SamplerState Linear        : register(s0);

float4 main(float2 uv : TEXCOORD0, nointerpolation uint mat : MATERIAL) : SV_Target0
{
    float4 a = Materials[mat].Sample(Linear, uv);
    Texture2D detail = ResourceDescriptorHeap[mat + 128];
    return a * detail.Sample(Linear, uv);
}
