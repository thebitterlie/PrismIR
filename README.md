<div align="center">

# PrismIR

**A deterministic GPU shader transpiler, Wave64→Wave32 emulation layer, precision-preserving optimizer, and zero-stutter pipeline cache, written from scratch in Rust and C++20.**

`RDNA 2 / GCN ISA · DXIL · SPIR-V` ⟶ `prism-ir` ⟶ `SPIR-V 1.6 (Vulkan 1.3) · DXIL (D3D12)`

![status](https://img.shields.io/badge/status-milestones%200--6%20complete-blue)
![license](https://img.shields.io/badge/license-GPL--3.0--or--later-green)
![lang](https://img.shields.io/badge/lang-Rust%20%7C%20C%2B%2B20-orange)

</div>

---

## The problem

When shaders written and tuned for a fixed console GPU are run on desktop Vulkan or Direct3D 12, the same visual failures keep coming back:

| What players see | What is actually wrong |
|---|---|
| **Flickering, shimmering foliage** | Implicit screen-space derivatives (`ddx/ddy`, implicit-LOD `Sample`) executed inside non-uniform control flow, e.g. after an alpha test. On the desktop driver the result is undefined, so the mip level jumps from frame to frame. |
| **Pitch-black rooms, black squares spreading through bloom/TAA** | NaN/Inf created by *translation*, not by the game: `v_mul_legacy_f32` defines `0 × Inf = 0` but IEEE multiply gives NaN; hardware `min/max` discard NaN operands while a naive `FMin` doesn't. One NaN in a lighting buffer bleeds across the screen through every blur and temporal pass. |
| **Corrupted indirect lighting, wrong light lists** | Packed half-precision and sub-dword operations (`v_pk_*`, `op_sel`, SDWA, round-toward-zero packing) lowered with the wrong rounding or with the preserved half of a register thrown away. G-buffer normals and clustered light indices decode wrongly. |
| **Garbage in half the wave, broken compaction** | Code that assumes a 64-lane wavefront (64-bit `EXEC`, `v_mbcnt_hi`, `v_readlane 63`) running on 32-wide NVIDIA and Intel subgroups. |
| **Hitching the first time an effect appears** | Pipeline state objects compiled synchronously on the render thread. |

PrismIR treats each of these as a **semantics-preservation problem with a proof obligation**, not as a per-game hack.

## How it works

```
 RDNA2 / GCN .text ─┐   ┌───────────────┐   ┌────────────┐   ┌─────────────────────────┐
 DXIL container ────┼──▶│ prism-frontend│──▶│  prism-ir  │──▶│ DerivFix · IEEE · FP16   │
 SPIR-V ────────────┘   │ decode + EXEC │   │ SSA + EXEC │   │ artifact-elimination     │
                        │ CFG rebuild   │   │ uniformity │   └────────────┬────────────┘
                        └───────────────┘   └────────────┘                ▼
                ┌──────────────┐   ┌────────────────┐   ┌──────────────────────────┐
                │prism-backend │◀──│ prism-bindless │◀──│ prism-wave (W64 → W32)   │
                │SPIR-V / DXIL │   │ heap · BDA     │   └──────────────────────────┘
                └──────┬───────┘   └────────────────┘
                       ▼
                ┌──────────────┐  miss → bind ubershader now, compile in background, hot-swap
                │ prism-cache  │◀───────────────────── prism-layer (Vulkan layer / D3D12 proxy)
                │ .psoc store  │
                └──────────────┘
```

Key ideas, each specified in [`ARCHITECTURE.md`](ARCHITECTURE.md):

- **The EXEC mask is a first-class SSA value.** Lifting machine code keeps track of which lanes are live at every point, which is what makes derivative repair, Wave64 lowering and kill/demote semantics provably correct (§4.3).
- **Translation first, then repair.** By default every source opcode is lowered to target code with *identical* IEEE-754 behaviour. Changing what the original shader computes (for example clamping a negative `sqrt` input) is an explicit, per-shader, logged repair policy (§5.2).
- **Wave64 on Wave32 without barrier deadlocks.** Compute shaders use *lane pairing*: each 32-wide invocation carries logical lanes `p` and `p+32`, so cross-half traffic is register moves and barrier participation never changes (§6.2).
- **No frame ever waits on the compiler.** An unseen pipeline binds a pre-compiled ubershader that reads the permutation from push constants, the real pipeline compiles on a lock-free worker pool, and it is swapped in at the next bind (§9.2).
- **A crash-safe, append-only cache.** `.psoc` is keyed by canonical IR + render state + driver UUID, every record is checksummed, and a torn tail is truncated on open (§9.3).
- **Verified, not eyeballed.** Every torture scene is rendered headless on Lavapipe and WARP with the original and the transpiled shader, then compared by PSNR, SSIM and NaN pixel count. An IR interpreter acts as the semantic oracle for differential fuzzing (§11).

## Repository layout

```
apps/prism-cli        prism transpile | prewarm | inspect
crates/prism-frontend RDNA2/GCN decoder, DXIL bitstream reader, SPIR-V reader, CFG reconstruction
crates/prism-ir       SSA IR, analyses, artifact-elimination passes
crates/prism-wave     Wave64 → Wave32 emulation (modes N / P / S / V)
crates/prism-bindless descriptor heap, BDA and ByteAddressBuffer translation
crates/prism-backend  SPIR-V 1.6 and DXIL emission, VGPR-pressure scheduler
crates/prism-cache    async compile queue, .psoc store, cache keys
crates/prism-layer    VK_LAYER_PRISM_intercept (cdylib + loader manifests)
crates/prism-hud      telemetry counters, log reporter, overlay panel
crates/prism-verify   headless golden-image and differential fuzzing
shaders/torture/      hand-authored artifact reproducers
docs/                 design notes and spec excerpts (own words only)
tests/                cross-crate integration tests
```

## Building

```sh
cargo check --workspace --all-targets
cargo test  --workspace
cargo run -p prism-cli -- --version
```

The exact commands, lint gates and toolchain requirements are listed in [`CONTRIBUTING.md`](CONTRIBUTING.md) §2.

### Inspecting a shader

```sh
cargo run -p prism-cli -- inspect shaders/torture/rdna2/if_else_exec.hex --disasm --cfg --dump-ir
```

prints the RDNA 2 disassembly, the reconstructed CFG with its EXEC-mask regions
(`region if/else: cond=B0 then=B1 else=B2 merge=B4 save=s[0:1]`) and the lifted
SSA IR, in which EXEC is ordinary data: writes under a narrowed EXEC appear as
`lane_merge`, compares as `ballot`, and `s_cbranch_execz` as `br_if … [execz]`.

### Repairing a shader

```sh
cargo run -p prism-cli -- torture foliage_alpha_test -o foliage.dxbc
cargo run -p prism-cli -- inspect foliage.dxbc --check-divergence      # warning[W-DERIV-003], exit 10
cargo run -p prism-cli -- inspect foliage.dxbc --dump-ir --repair      # sample.implicit -> sample.grad
cargo run -p prism-cli -- torture pbr_nan_lighting -o pbr.dxbc
cargo run -p prism-cli -- inspect pbr.dxbc --check-nans                # warning[W-NAN-001] per NaN/Inf source
cargo run -p prism-cli -- inspect pbr.dxbc --repair --strict-precision # semantics-preserving repairs only
```

The torture shaders are authored in this repository (HLSL in
[`shaders/torture/hlsl/`](shaders/torture/hlsl), DXIL emitted instruction by
instruction by an in-tree LLVM 3.7 bitcode writer). Their golden before/after
IR lives in `crates/prism-frontend/tests/golden/`, and an in-tree single-lane IR
interpreter checks that repairs turn NaN outputs finite while leaving
well-behaved pixels bit-identical.

### Running Wave64 code on Wave32 GPUs, and bounding bindless access

```sh
cargo run -p prism-cli -- inspect shaders/torture/rdna2/wave64_lane_ops.hex --dump-ir --target-wave-size 32
cargo run -p prism-cli -- torture bindless_material -o bindless.dxbc
cargo run -p prism-cli -- inspect bindless.dxbc --dump-ir --bindless --descriptor-count 64
```

Lane pairing maps logical lanes `p` and `p + 32` onto physical invocation `p`
of a 32-wide subgroup; ballots, `v_mbcnt`, `v_readlane`/`v_writelane`,
`ds_swizzle`, `v_permlane16` and wave reductions become `subgroup.ballot`,
`subgroup.shuffle` and `subgroup.reduce.*`. A lock-step wave simulator checks
that every exported value of the lowered program equals the Wave64 original
on every logical lane, under full and partial EXEC.

### Compiling to SPIR-V

```sh
cargo run -p prism-cli -- compile foliage.dxbc -o foliage.spv --repair --emit-asm
cargo run -p prism-cli -- compile shaders/torture/rdna2/wave64_lane_ops.hex -o lanes.spv --target-wave-size 32
```

`prism compile` runs lift → bindless lowering → repair → Wave64→Wave32 lowering
→ SPIR-V 1.6 emission. Every module is checked by an in-tree structural
verifier (layout, ids, types, SSA dominance, structured-control-flow merge
rules, capabilities, entry-point interface) before it is written, so the test
suite needs no external tools. Lifted machine code runs as a compute shader
under the *PrismIR register ABI v0*: live-in registers come from set 1
binding 0, and exports are traced to set 1 binding 1 in the same layout the
wave simulator records.

```sh
cargo run -p prism-cli -- compile foliage.dxbc -o foliage.out.dxbc --target dxil --repair --schedule --vgpr-budget 32
```

`--target dxil` emits LLVM 3.7 bitcode in a DXBC container and checks it by
lifting it back through PrismIR's own DXIL frontend. `--schedule` reorders each
block so long-latency texture/buffer loads issue early while live VGPRs stay
within the budget, and reports peak VGPR/SGPR pressure and occupancy before
and after.

### Pipeline cache and fallback ubershader

```sh
cargo run -p prism-cli -- cache inspect game.psoc
cargo run -p prism-cli -- ubershader -o fallback.spv --emit-asm
```

`prism-cache` stores compiled modules in an append-only `.psoc` file keyed by
SHA-256 over the source bytecode, the repair/wave/bindless/schedule flags, the
device (vendor, device id, driver UUID, subgroup size) and the PrismIR version.
Every record carries a header CRC32 and a payload SHA-256; a corrupt record is
skipped and recompiled, a torn tail is truncated, and a file from another
version or device is moved aside. `cache inspect` lists the records and exits
10 if it finds corruption (11 for an invalid header).

The `AsyncCompiler` runs compilation on worker threads, serving active-frame
requests before visible and prefetch work, and reports queue depth and compile
latency. Until a pipeline is ready the caller binds the fallback ubershader: a
verified SPIR-V 1.6 fragment shader whose albedo / normal / roughness-metallic /
alpha-clip features are selected by push-constant flags, masked by
specialization constant 0.

### Running the Vulkan layer

```sh
cargo build --release -p prism-layer
# Windows: register crates/prism-layer/manifest/VkLayer_prism_implicit.json next to
# target/release/prism_layer.dll (Linux: manifest/linux/, libprism_layer.so), then:
PRISM_ENABLE=1 PRISM_REPAIR=1 PRISM_CACHE_PATH=game.psoc PRISM_HUD=1 ./game
```

`VK_LAYER_PRISM_intercept` intercepts shader-module and pipeline creation:

- **Shader modules.** SPIR-V modules go to the driver unchanged (PrismIR has
  no SPIR-V frontend yet, so they are not repaired). DXBC containers and
  `PRSM` envelopes around RDNA 2 machine code — a PrismIR extension of
  `pCode` for D3D-to-Vulkan producers — are translated on background workers
  (lift → repair → Wave64→Wave32 → SPIR-V 1.6), backed by the `.psoc` cache.
  The driver only ever sees SPIR-V.
- **Pipelines.** When the pipeline layout follows the ubershader ABI
  (`PrismMaterial` push constants, set 0 bindings 0–3) and the vertex stage
  writes locations 0 and 1, `vkCreateGraphicsPipelines` returns at once with a
  proxy bound to the ubershader; the specialized pipeline is built on a worker
  and swapped in at the next `vkCmdBindPipeline`, which resolves proxies with
  one atomic load. Other pipelines are created synchronously.
- **Telemetry.** `PRISM_HUD=1` logs translations, repairs, cache hit rate,
  queue depth, fallback binds, swaps and hitches avoided (to `PRISM_HUD_LOG`
  or standard error). `prism-hud` also rasterizes the overlay panel for a
  buffer-to-image copy into the swapchain.

The end-to-end tests run the real exported entry points against a fake
driver. The cold-start benchmark creates 5 000 uncached pipelines at 50 per
frame against a driver that needs 300 µs per specialized compile; run it with
`cargo test --release -p prism-layer --test cold_start -- --nocapture`.

## Roadmap

| | Milestone | Deliverable |
|---|---|---|
| ✅ | **0. Specification** | Workspace, engineering contract, architecture spec |
| ✅ | **1. Frontends + IR core** | RDNA2/GCN decoder, DXIL reader, EXEC-mask CFG reconstruction, SSA builder, verifier, fuzz targets |
| ✅ | **2. Artifact elimination** | Derivative divergence repair, IEEE/legacy-float preservation, fp16/SDWA legaliser, `prism inspect`, torture shaders |
| ✅ | **3. Waves + bindless** | Wave64→Wave32 lane pairing / split wave / width virtualisation, descriptor heap and BDA translation |
| ✅ | **4. Backends** | SPIR-V 1.6 emitter + in-tree verifier, DXIL (LLVM 3.7) emitter checked by round trip, register-pressure analysis + latency scheduler |
| ✅ | **5. Zero-stutter cache** | `.psoc` store (SHA-256 keys, CRC32 + SHA-256 integrity, torn-tail recovery, atomic compaction), prioritised async compile queue, SPIR-V fallback ubershader, `prism cache inspect` / `prism ubershader` |
| ✅ | **6. Runtime layer** | Vulkan layer with loader manifests, lock-free proxy swap, `.psoc`-backed translation, telemetry HUD + log reporter, fake-driver end-to-end tests, 5 000-variant cold-start benchmark, GitHub Actions CI |

### Known limitations

All six milestones are delivered; these parts of the original plan are not:

- **No SPIR-V frontend.** SPIR-V modules pass through unrepaired; repair applies
  to DXBC (pixel shaders) and RDNA 2 machine code.
- **Not yet run on a GPU.** The layer is tested against a fake driver through
  its real C ABI; no Vulkan loader or driver has loaded it yet, and Lavapipe/WARP
  golden images (`prism-verify`) and the differential fuzzer do not exist.
- **Overlay.** The HUD panel is rasterized and its copy region computed, but
  the layer does not yet record the swapchain copy at `vkQueuePresentKHR`; the
  HUD is the log reporter.
- **D3D12.** No D3D12 proxy; emitted DXIL lacks the metadata, signatures and
  validator hash the D3D12 runtime requires.
- **Hot-path contract.** `vkCmdBindPipeline` and `vkQueuePresentKHR` are
  lock- and allocation-free (tested), but `vkCreate*Pipelines` allocates for the
  create-info snapshot and takes short uncontended locks. The proxy table has no
  `loom` model test yet.
- **Cache scope.** `.psoc` caches translated modules, not driver pipeline blobs;
  render state is not part of the key. `prism transpile` and `prism prewarm` are
  not implemented.

## Clean-room policy

PrismIR is built only from public specifications: the AMD RDNA 2 / RDNA 3 ISA reference guides, the Khronos SPIR-V 1.6 and Vulkan 1.3 specifications, and Microsoft's DXIL and Direct3D 12 documentation. It contains no proprietary game assets, captured commercial shaders, leaked binaries or DRM circumvention, and it does not wrap or copy existing shader translators. Every test shader is written from scratch in this repository.

## Disclaimer

PrismIR is experimental software provided **"as is", without warranty of any kind**, express or implied (see sections 15–17 of the [GPL-3.0](LICENSE)). Use it at your own risk.

PrismIR ships no game files, code or assets. It only works with games you already own and have installed.

**Do not use PrismIR with online or multiplayer games.** The layer loads into the game process and replaces its shaders and pipelines. Anti-cheat systems (for example Easy Anti-Cheat, BattlEye or Vanguard) may treat this as tampering, which can lead to a permanent account ban. Such consequences are solely the user's responsibility.

PrismIR is an independent project and is not affiliated with or endorsed by AMD, NVIDIA, Microsoft, Sony, Khronos or any game publisher. All trademarks belong to their respective owners.

## License

[GPL-3.0-or-later](LICENSE).
