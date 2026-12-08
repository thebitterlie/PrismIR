# PrismIR Architecture Specification

Status: **Phase 0, draft 1**. Normative words (MUST, SHOULD, MAY) follow RFC 2119. Section references to external documents use the short names defined in `CONTRIBUTING.md` §5; any section number not yet verified against the source PDF is marked *(unverified)*.

---

## 1. Goals and non-goals

**Goals**

1. Translate RDNA 2 / GCN machine code, DXIL and SPIR-V into Vulkan 1.3 SPIR-V 1.6 and D3D12 DXIL, **preserving source-ISA semantics exactly** by default.
2. Eliminate the classes of artifacts that appear when console-targeted shaders run on desktop drivers:
   | Visible artifact | Root cause class | Owning component |
   |---|---|---|
   | Flickering alpha-tested foliage | Implicit derivatives / implicit-LOD sampling in non-uniform control flow | `prism-ir` DerivFix pass |
   | Black rooms, black squares spreading through bloom/TAA | NaN/Inf created by `*_legacy` → IEEE mismatch, min/max NaN semantics, denorm mode mismatch | `prism-ir` IEEE pass |
   | Corrupt indirect lighting / light-grid | fp16 / packed sub-dword (`v_pk_*`, `op_sel`) mis-lowering | `prism-ir` fp16 legalizer |
   | Wrong reductions, garbage in lanes 32–63 | Wave64 assumptions on Wave32 hardware | `prism-wave` |
   | Hitching on first sight of a material | Synchronous PSO compilation | `prism-cache` |
3. Deterministic, bit-identical output (`CONTRIBUTING.md` §6).
4. Zero heap allocation on runtime hot paths (`CONTRIBUTING.md` §4).

**Non-goals**

- Fixing *application* bugs silently. Behaviour that is faithful to the source ISA but undesirable (e.g. a game computing `sqrt(-x)`) is changed only under an explicit, per-shader **repair policy** (§5.3) and is always reported by `prism inspect`.
- DRM, anti-cheat or executable patching of any kind.
- Ray tracing, work graphs and mesh shaders before Milestone 6 (IR is designed not to preclude them).

---

## 2. System data flow

```
                     ┌──────────────────────────── offline / background ─────────────────────────────┐
                     │                                                                               │
  .rdna2 / .bin ──┐  │  ┌──────────────────┐   ┌──────────────┐   ┌──────────────────────────────┐   │
  DXIL container ─┼──┼─▶│  prism-frontend  │──▶│   prism-ir   │──▶│ artifact-elimination passes  │   │
  SPIR-V module ──┘  │  │ decode → CFG →   │   │  SSA + EXEC  │   │ DerivFix · IEEE · FP16Legal  │   │
                     │  │ structurize      │   │  + uniformity│   └──────────────┬───────────────┘   │
                     │  └──────────────────┘   └──────────────┘                  │                   │
                     │                                                          ▼                   │
                     │  ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────────┐  │
                     │  │  prism-backend   │◀──│  prism-bindless  │◀──│        prism-wave        │  │
                     │  │ sched → SPIR-V / │   │ heap / BDA / BAB │   │ Wave64 → Wave32 lowering │  │
                     │  │ DXIL emission    │   │ → desc. indexing │   └──────────────────────────┘  │
                     │  └────────┬─────────┘   └──────────────────┘                                  │
                     │           │ module bytes + reflection                                        │
                     │           ▼                                                                   │
                     │  ┌──────────────────┐  driver compile (vkCreate*Pipelines / Create*PSO)       │
                     │  │   prism-cache    │──────────────────────────────┐                          │
                     │  │ worker pool +    │                              ▼                          │
                     │  │ .psoc store      │◀──────────────── driver blob + metadata                 │
                     │  └────────┬─────────┘                                                         │
                     └───────────┼───────────────────────────────────────────────────────────────────┘
                                 │ lock-free lookup (hot path, zero-alloc)
  ┌──────────── render thread ───┼──────────────────────────────────────────┐
  │ App ──vkCreateGraphicsPipelines──▶ prism-layer ──hit──▶ native PSO     │
  │                                        │ miss                           │
  │                                        └──▶ enqueue job + bind UBERSHADER (frame 1)
  │ App ──vkCmdDraw*────────────────────▶ prism-layer ──▶ driver            │
  └──────────────────────────────────────────────────────────────────────────┘

  prism-verify:  {original, transpiled} × {Lavapipe, WARP} ─▶ PSNR / SSIM / NaN-count / frame-time
  prism-cli:     drives every box above offline (transpile · inspect · prewarm)
```

Crate dependency rule: `prism-ir` depends on nothing in the workspace. Every other library crate depends on `prism-ir` (directly or transitively); no crate depends on `prism-cli`. `prism-layer` MUST NOT depend on `prism-frontend` at link time when built in "cache-only" mode (Milestone 6), to keep the injected DLL small.

### 2.1 CLI surface (`apps/prism-cli`)

| Command | Behaviour | Exit codes |
|---|---|---|
| `prism transpile <in> --target spirv\|dxil --wave-mode wave32\|wave64 [--strict-precision] [-o out]` | Full pipeline, writes module. `--strict-precision` disables every value-changing repair policy and enables float-controls execution modes (§5.2). | 0 ok · 1 translation error · 2 unsupported feature · 64 usage |
| `prism prewarm <cache.psoc> --workers N --gpu-vendor amd\|nvidia\|intel` | Replays recorded PSO descriptions from a `.psoc` capture through the driver on N workers, writing driver blobs back. | 0 · 3 driver mismatch (UUID) |
| `prism cache inspect <file.psoc>` | Lists the `.psoc` header and records, checking every header CRC32 and payload SHA-256 (§9.3). | 0 clean · 10 corrupt records / torn tail · 11 invalid header |
| `prism ubershader -o <out.spv> [--emit-asm]` | Writes the verified fallback ubershader (§9.2) and prints its push-constant layout and bindings. | 0 |
| `prism inspect <shader> [--dump-ir] [--check-nans] [--check-divergence]` | Static analysis only; emits diagnostics (§5.5) as human text or `--format json`. | 0 clean · 10 warnings · 11 errors |

---

## 3. `prism-frontend` — decoding and CFG reconstruction

### 3.1 RDNA 2 / GCN decoder

- Table-driven decoder generated from a hand-authored encoding description (`crates/prism-frontend/isa/rdna2.ron`) written from `RDNA2-ISA` §"Microcode Formats" *(unverified)*. Encodings covered in M1: `SOP2, SOPK, SOP1, SOPC, SOPP, SMEM, VOP2, VOP1, VOPC, VOP3A/B, VOP3P, DPP16/DPP8, SDWA (GFX10 only), DS, MUBUF, MTBUF, MIMG, EXP, FLAT/GLOBAL/SCRATCH`.
- Input: a raw `.text` blob plus a sidecar descriptor (wave size, user-SGPR layout, VGPR/SGPR counts, hardware stage) because raw ISA does not self-describe its ABI.
- Literal constants (`0xFF` src encoding → trailing dword) and inline constants are resolved at decode time into typed operands.
- Output: `Vec<DecodedInst>` with byte offsets; decoding is total (unknown opcode → `Inst::Unknown { raw }` + error, never panic).

### 3.2 DXIL and SPIR-V readers

- **DXIL**: DXBC-style container parse (`DXIL`, `PSV0`, `ISG1`, `OSG1`, `RTS0` parts), then a from-scratch LLVM bitstream reader (abbreviations, blocks, records) sufficient for the DXIL subset of LLVM 3.7 IR (`DXIL` §"LLVM Bitcode version"). `dx.op.*` intrinsics map 1:1 to IR ops.
- **SPIR-V**: word-stream parser per `SPIRV-1.6` §2.3 "Physical Layout of a SPIR-V Module and Instruction". Already-structured; imported mainly for re-optimisation and as the verification "original".

### 3.3 EXEC-mask CFG reconstruction (machine code only)

GPU compilers lower structured control flow into scalar branches plus `EXEC` manipulation. The reconstructor recovers structure in three stages:

1. **Basic blocks** split at every `s_branch`, `s_cbranch_*`, `s_setpc/s_swappc`, `s_endpgm` and branch target.
2. **Mask-region recognition.** Idioms are pattern-matched on the scalar dataflow of `EXEC`:
   ```
   s_and_saveexec_b{32,64} s[sv], vcc     ; enter region: EXEC &= cond, saved = old EXEC
   s_cbranch_execz  L_skip                 ; skip body when no lane active
   ...body...
   s_or_b{32,64}   exec, exec, s[sv]       ; reconverge
   ```
   - `saveexec` + `xor` + second body → **if/else** (`s_xor_b64 s[sv], exec, s[sv]` flips to the else-lanes).
   - Back-edge whose exit test is `s_andn2_b64 exec, exec, s[brk]` + `s_cbranch_execnz` → **divergent loop** with an explicit break mask.
   - Back-edge on `SCC` only → **uniform loop**.
   - `s_cbranch_scc*` / `s_cbranch_vccz` on a value proven uniform → **uniform branch** (no mask change).
3. **Structurisation.** Recognised regions become `if/loop` SSA regions with explicit masks (§4.3). Anything left (irreducible graphs, `s_setpc` jump tables) falls back to a generic structuriser: node splitting for irreducible loops, then *control-flow-to-dataflow* conversion with a predicate variable per region. The fallback is correct but slower and is reported by `prism inspect`.

**Kill / discard.** `s_andn2_b64 exec, exec, <kill-mask>` (and `v_cmpx_*` writing EXEC in pixel stages) is lifted to `demote` semantics (`SPV_EXT_demote_to_helper_invocation`, core in SPIR-V 1.6), **not** `OpKill`/`OpTerminateInvocation`: hardware lanes killed this way remain helper lanes for derivatives, which is exactly what the source program relied on. A trailing `s_cbranch_execz → s_endpgm` early-out becomes a uniform `if (!subgroupAny(alive)) return` only where proven not to alter derivative inputs.

---

## 4. `prism-ir` — SSA intermediate representation

### 4.1 Core model

- **Module** → functions → regions → blocks → instructions. Regions (`If`, `Loop`, `Switch`) are first-class, so the IR is *structured SSA*: every block has a single enclosing region, and merge blocks are explicit (matches `SPIRV-1.6` §2.11 "Structured Control Flow").
- **Values** are SSA, defined once, identified by `ValueId(u32)` dense indices into per-function arenas.
- **Block parameters** instead of φ-nodes (cleaner for mask-predicated merges).

### 4.2 Type system

| Type | Notes |
|---|---|
| `b1` | per-lane boolean |
| `i16, i32, i64`, `u16, u32, u64` | signedness is a type property (DXIL/SPIR-V both need it) |
| `f16, f32, f64` | IEEE binary16/32/64 |
| `vec<T, N>` N∈{2,3,4} | `vec<f16,2>` is the canonical *packed* type for `v_pk_*` |
| `mask` | a wave-width lane mask (32 or 64 bits, fixed per function by `WaveWidth`) |
| `ptr<AS, T>` | address spaces: `Private, Workgroup, Uniform, Storage, PhysicalStorage64, Push, Input, Output` |
| `res<Kind>` | opaque resource handle: `Buffer, RWBuffer, ByteAddress, Texture{dim,ms,array}, Sampler, AccelStruct` |

Every value additionally carries a **uniformity lattice** tag: `Constant ⊑ Uniform ⊑ QuadUniform ⊑ Divergent` (inverted: lower is "more uniform"). For machine-code input, any value produced into an SGPR is seeded as `Uniform` — a structural guarantee of the ISA (`RDNA2-ISA` §"Scalar ALU Operations" *(unverified)*); VGPR values start `Divergent` and are refined by analysis.

### 4.3 Explicit EXEC semantics

Each function has an implicit `%exec: mask` live-in. Region constructs consume and produce masks explicitly:

```
%m_then = and %exec, ballot(%cond)
if.masked %m_then { ... }            ; body executes with EXEC = %m_then
  else    { ... }                    ; EXEC = %exec & ~%m_then
%v = merge.masked %m_then, %a, %b    ; lane-wise select at reconvergence
```

This keeps "which lanes are live here" a first-class SSA value, which is required to (a) prove quad-uniformity for derivatives, (b) lower Wave64 masks onto Wave32, and (c) map `v_cndmask`/`v_cmpx` correctly. After structurisation, regions whose mask is provably `ballot(cond)` of a structured branch are relaxed to plain SPIR-V selection constructs; the backend never emits a materialised EXEC unless the shader *reads* it as data.

### 4.4 Instruction set (normative summary)

Each opcode has a fixed operand/result signature checked by `prism_ir::verify()`.

| Group | Opcodes |
|---|---|
| Arithmetic (int) | `iadd isub imul imul_hi udiv sdiv urem srem ineg iabs and or xor not shl lshr ashr bfe bfi bitcount findmsb findlsb bitreverse iadd_carry isub_borrow` |
| Arithmetic (float) | `fadd fsub fmul fmul_legacy fma fma_legacy fdiv frcp frsq fsqrt fexp2 flog2 fsin fcos fmin fmax fmin_legacy fmax_legacy ffloor fceil ftrunc ffract fround_even fldexp ffrexp fmed3` |
| Comparison | `icmp.{eq,ne,slt,sle,ult,ule,...}`, `fcmp.{oeq,one,olt,...,ueq,une,...,ord,uno}`, `fclass` |
| Conversion | `fcvt bitcast sext zext trunc f2i f2u i2f u2f pack_half2x16 unpack_half2x16 pack_norm unpack_norm` |
| Packed | `pk.fadd pk.fmul pk.fma pk.fmin pk.fmax pk.iadd pk.imul ...` on `vec<f16|i16,2>` with per-half `op_sel` folded away at lift time |
| Wave / subgroup | `ballot mbcnt readlane readfirstlane writelane broadcast shuffle shuffle_xor swizzle.{quad,bitmask} quad_bcast quad_swap.{x,y,diag} reduce.{add,min,max,and,or,xor} scan.{incl,excl}.* any all elect` |
| Derivative | `ddx.{coarse,fine} ddy.{coarse,fine}` |
| Memory | `load store atomic.* fence barrier.{workgroup,subgroup}`; `ds.*` lifted to `Workgroup` pointer ops |
| Resource | `res.heap_index res.load res.store res.sample{,_bias,_lod,_grad,_cmp} res.gather res.query.* bda.load bda.store` |
| Control | `br br_if switch return demote terminate if.masked loop.masked merge.masked` |
| Pixel I/O | `export.{mrt,mrtz,pos,param}` (from `EXP`), `input.interp.{p1,p2,center,centroid,sample}` |

**Float modifier flags.** Each float instruction carries `FloatFlags { abs_src: u4, neg_src: u4, clamp, ftz_in, ftz_out, rounding: {Rte,Rtz,Ru,Rd}, ieee_nan_mode, precise }`. `abs/neg` stay as source flags (RDNA input modifiers) until the backend, so lifting is 1:1 and folding is a lowering decision. `clamp` means clamp-to-[0,1] **with NaN → 0** per the ISA's output-modifier semantics — this differs from SPIR-V `FClamp`, whose result with NaN input is undefined; the backend MUST emit an explicit NaN-safe sequence (§5.2).

### 4.5 Analyses

- Dominator / post-dominator trees, loop nest forest.
- **Uniformity analysis** (forward dataflow over the lattice in §4.2, divergence propagated through control dependence on `Divergent` branch conditions — sync-dependence à la "divergence analysis" literature).
- **Quad-uniformity**: a value is `QuadUniform` iff all four lanes of each 2×2 quad agree; control flow is quad-uniform iff its condition is `QuadUniform`. Derivatives are well-defined only in quad-uniform control flow (`VK-1.3` §"Derivative Operations", `HLSL-SM6.x` "helper lanes").
- **Float-range analysis** (interval + `{may_nan, may_inf, may_neg_zero, may_denorm}` bits) feeding the IEEE pass and `--check-nans`.

---

## 5. Artifact-elimination passes

Passes are ordered: `DerivFix → IEEE → FP16Legal → (wave lowering) → (bindless lowering) → DCE/GVN/scheduling`.

### 5.1 DerivFix — divergent derivative repair (flickering foliage)

**Problem.** Alpha-tested foliage typically computes `if (alpha_mask) { color = tex.Sample(s, uv); }` or samples after a `discard`. On the source console the compiler hoisted or the hardware's helper-lane behaviour made the derivative well-defined; on the target, implicit-LOD sampling inside non-uniform control flow is undefined (`VK-1.3` §"Texel Filtering"/"Derivative Operations"), producing random LOD → mip popping → flicker.

**Algorithm.**
1. Find every implicit-derivative consumer: `ddx/ddy`, `res.sample`, `res.sample_bias`, `res.sample_cmp` with implicit LOD.
2. If its enclosing control flow is quad-uniform → no change.
3. Otherwise trace the **coordinate operand** backwards. If the coordinate's defining chain is computable at the nearest quad-uniform dominator *without side effects*, hoist `ddx/ddy(coord)` (fine variant) to that dominator and rewrite the sample to `res.sample_grad(coord, dx, dy)`. Bias is folded by scaling gradients by `2^bias`; `sample_cmp` uses `SampleCmpGrad` (SM 6.8) / `OpImageSampleDrefExplicitLod` with `Grad`.
4. If the coordinate depends on a value only defined inside the divergent region, compute it speculatively in helper/inactive lanes (legal because it is side-effect-free) by duplicating its slice above the branch.
5. If neither is possible, emit `quad_bcast`-based manual derivatives (`ddx = quad_swap.x(v) - v` with sign by lane parity) guarded by `VK_KHR_shader_quad_control` where available, and report `W-DERIV-001`.

**Invariant.** The pass never changes results in quad-uniform control flow (tested by a differential check on uniform-flow torture shaders).

### 5.2 IEEE — float semantic preservation (black rooms, spreading black squares)

Translation-induced NaNs come from semantic mismatches, not from shader math. The pass lowers each source op to target ops with **identical** semantics:

| Source op | Source semantics | Target lowering |
|---|---|---|
| `v_mul_legacy_f32` / `fmul_legacy` | `±0 × x = +0` for any `x` incl. Inf/NaN (DX9 rules) (`RDNA2-ISA` §"VOP2" *(unverified)*) | `select(a == 0 \|\| b == 0, 0.0, a * b)`; DXIL has no legacy mul, SPIR-V neither |
| `v_mac_legacy_f32`, `v_fma_legacy_f32` (where encoded) | legacy product then add | legacy product → `fadd` with `NoContraction` |
| `v_min_f32` / `v_max_f32` (IEEE mode) | NaN operand → returns the other operand | `GLSL.std.450 NMin/NMax` (**not** `FMin`, which is undefined on NaN); DXIL `dx.op.fmin` matches IEEE-754-2008 minNum |
| `v_med3_f32` | NaN-aware median | expanded NMin/NMax network |
| output `clamp` | `[0,1]`, NaN → 0 | `NMax(NMin(x, 1), 0)` + explicit NaN select under strict mode |
| `v_rcp_f32`, `v_rsq_f32`, `v_sqrt_f32` | ≤1 ULP approximations, `rsq(0)=+Inf` | `1.0/x`, `InverseSqrt`, `Sqrt`; flag as precision-relaxed unless `--strict-precision` (then software-correct sequence) |
| `MODE.FP_DENORM` | per-shader denorm handling | SPIR-V `DenormPreserve`/`DenormFlushToZero` execution modes (`SPV_KHR_float_controls`, core 1.4), gated on `VkPhysicalDeviceFloatControlsProperties` |
| precise / `NoContraction` | no FMA fusion | `NoContraction` decoration; DXIL `precise` metadata |
| signed-zero/NaN/Inf | preserved | `SignedZeroInfNanPreserve` execution mode when supported |

**Repair policies (opt-in, never default).** `repair.sqrt_neg_to_zero`, `repair.log_nonpos_to_min`, `repair.nan_to_zero_on_store(target)` and `repair.saturate_lighting_accum`. These change source semantics; each is enabled per shader hash in a policy file, recorded in the `.psoc` record, and listed by `prism inspect`.

### 5.3 FP16Legal — sub-dword and packed-math legalisation (G-buffer / light-grid corruption)

- `VOP3P` `op_sel`/`op_sel_hi` per-half selection is lifted into explicit `vec<f16,2>` shuffles at decode time; the legaliser then re-packs to the native form only if the target supports `shaderFloat16` + `storageBuffer16BitAccess`, otherwise widens to f32 **with exact conversion** (`f16→f32` is exact; `f32→f16` uses RTE and preserves Inf/NaN/denorm per `IEEE754` §5.4.2 *(unverified)*).
- SDWA (GFX10) `src_sel`/`dst_sel`/`dst_unused` (`UNUSED_PAD`, `UNUSED_SEXT`, `UNUSED_PRESERVE`) are lowered to explicit `bfe`/`bfi`; `UNUSED_PRESERVE` becomes a read-modify-write of the old destination — dropping it is the classic cause of packed-normal corruption.
- `v_cvt_pkrtz_f16_f32` (round-toward-zero pack) is lowered with RTZ semantics, **not** `packHalf2x16` (RTE), because octahedral-normal and light-index encoders depend on the rounding mode.
- Integer `i16` arithmetic wraps at 16 bits: the legaliser inserts explicit masks when widening to `i32`.

### 5.4 Wave and bindless lowering

See §6 and §7.

### 5.5 Static diagnostics (`prism inspect`)

| Code | Meaning |
|---|---|
| `E-UNINIT-VGPR` / `E-UNINIT-SGPR` | register read on some path before any write (lift-time liveness) |
| `W-DERIV-001` | implicit derivative in non-quad-uniform flow, repaired by fallback |
| `W-DERIV-002` | implicit derivative after `demote`, unrepairable |
| `W-NAN-001` | value may be NaN/Inf and reaches an `export`/store (float-range analysis) |
| `W-NAN-002` | legacy-mul semantics required (`v_mul_legacy_f32` present) |
| `W-WAVE64-001` | code assumes 64 lanes (`v_readlane` index ≥ 32, `s_*_b64` on EXEC, `mbcnt_hi` consumers) |
| `W-FP16-001` | SDWA `UNUSED_PRESERVE` / `op_sel` semantics relied upon |

---

## 6. `prism-wave` — Wave64 → Wave32 lane-mapping model

### 6.1 Definitions

- *Logical wave* `W` of width `L = 64` (source assumption), lanes `ℓ ∈ [0,64)`.
- *Physical subgroup* `S` of width `P = 32` (`VkPhysicalDeviceSubgroupProperties::subgroupSize`, or a required size via `VK_EXT_subgroup_size_control`, core in 1.3).
- Logical mask `M ∈ {0,1}^64` is stored as `(M_lo: u32, M_hi: u32)` (mirrors `EXEC_LO/EXEC_HI`).

If the device can run the stage at `requiredSubgroupSize = 64` (AMD RDNA in Wave64 mode), PrismIR uses **Mode N (native)** and this section is a no-op.

### 6.2 Mode P — lane pairing (default for compute)

Each physical invocation `p ∈ [0,32)` carries **two** logical lanes: `ℓ_lo = p` and `ℓ_hi = p + 32`. Every VGPR-class SSA value becomes a pair `(v_lo, v_hi)`; SGPR-class (`Uniform`) values stay scalar. The workgroup's X dimension is halved and `LocalInvocationID`/`LocalInvocationIndex` are remapped so logical lane IDs match the source.

```
logical lane    0 ... 31 | 32 ... 63
                ─────────┼──────────
physical p      0 ... 31 | 0  ... 31
half            lo       | hi
```

Lowering rules (`RDNA2-ISA` semantics on the left):

| Wave64 op | Mode P lowering |
|---|---|
| `EXEC` (64) | `(subgroupBallot(active_lo).x, subgroupBallot(active_hi).x)` — per-half activity is tracked as two `b1` predicates per invocation |
| `ballot(c)` → `u64` | `lo = ballot(c_lo).x`, `hi = ballot(c_hi).x`; `u64 = hi<<32 \| lo` |
| `v_mbcnt_lo_u32_b32(m, x)` / `v_mbcnt_hi_u32_b32` | lo half: `popcnt(m_lo & ((1<<p)-1))`; hi half: `popcnt(m_lo) + popcnt(m_hi & ((1<<p)-1))` |
| `v_readlane_b32(v, s)` | `s < 32 ? subgroupShuffle(v_lo, s) : subgroupShuffle(v_hi, s-32)` — `s` is uniform, so the select is uniform |
| `v_writelane_b32` | uniform select of half + `p == s mod 32` predicate |
| `v_readfirstlane_b32` | `any(active_lo) ? broadcastFirst(v_lo) : broadcastFirst(v_hi)` |
| `ds_swizzle_b32` bitmask mode | operates within 32-lane groups by definition (`RDNA2-ISA` §"DS_SWIZZLE_B32" *(unverified)*) → applied independently to each half, **no cross-half traffic** |
| `ds_swizzle_b32` quad-perm mode | per-half `subgroupQuadBroadcast`/shuffle |
| DPP16 row ops (`row_shl`, `row_ror`, `row_mirror`, …) | rows of 16 never straddle the 32-boundary → per-half shuffle |
| `v_permlane16_b32` / `v_permlanex16_b32` | intra-32 → per-half shuffle |
| reductions / scans | reduce each half natively, then combine `lo ⊕ hi` in-register (scan: add `reduce(lo)` to every hi-half result) |
| `s_*_b64` on EXEC/VCC | 64-bit integer ops on `(lo, hi)` pairs |
| `barrier` | unchanged: one physical invocation per logical lane-pair, so barrier participation is preserved exactly — **no deadlock** possible from emulation |

**Inactive-lane reads.** `v_readlane_b32` and DPP/`ds_swizzle` reads ignore `EXEC` on hardware, while SPIR-V subgroup shuffles from inactive invocations are undefined. Mode P therefore keeps a physical invocation active whenever *either* of its logical lanes is active, and represents per-lane inactivity as predicates rather than real divergence. Where a read can still target a physical invocation that is inactive in both halves (e.g. `readlane` under a divergent branch), the source value is first stored to a per-wave `Workgroup` shadow array at the last point where its producer was fully active, and the read becomes a load from it.

Cost: up to 2× VGPR pressure and 2× ALU per invocation; half as many invocations. The backend scheduler (§8.2) accounts for the doubled live ranges.

**Implementation status (Milestone 3).** Mode P is implemented in `prism-wave` (`lower`), including `ds_swizzle` (bit-mask and quad-perm), `v_permlane16`, `v_readlane`/`v_writelane`/`v_readfirstlane`, `v_mbcnt_lo/hi`, ballots and `wave.reduce.*`. Opaque per-lane machine operations are carried as one `*.pair64` operation with lo/hi operands for the backend to issue per half-wave. Equivalence with the Wave64 program is checked by `prism_ir::wavesim`. Modes S and V are not implemented yet.

### 6.3 Mode S — split wave (compute fallback when Mode P exceeds the register budget)

Logical wave = two consecutive physical subgroups in the same workgroup; cross-half ops go through a per-wave LDS mailbox (`2 × 32 × 4` bytes per in-flight op) synchronised with `controlBarrier(Workgroup)`. Because barriers require workgroup-uniform control flow (`VK-1.3`, `SPIRV-1.6` §"OpControlBarrier"), Mode S is legal **only if every cross-half op is proven workgroup-uniform in control flow** by the uniformity analysis; otherwise the shader is forced to Mode P (or rejected with `E-WAVE-DEADLOCK` if even Mode P cannot allocate).

### 6.4 Mode V — width virtualisation (graphics stages)

Fragment/vertex invocations cannot be paired (one invocation is one pixel/vertex, and quads must stay intact). Graphics shaders rarely depend on 64-lane identity; they depend on *mask width*. Mode V runs at the native width and:
- types masks as `u64` with `hi = 0`;
- lowers `v_mbcnt_hi` to `+ 0`, `v_readlane` with uniform index `≥ 32` to lane `index & 31` and emits `W-WAVE64-001`;
- leaves quad and derivative semantics untouched (quads are within 4 lanes).

### 6.5 Mode selection

```
           requiredSubgroupSize=64 supported for stage?
                    │yes                          │no
                Mode N                    stage == compute/task/mesh?
                                           │yes                    │no
                              VGPR(2×) ≤ budget?               Mode V
                               │yes          │no
                            Mode P    cross-half ops uniform?
                                        │yes        │no
                                     Mode S    Mode P + spill / E-WAVE-DEADLOCK
```

---

## 7. `prism-bindless` — descriptor translation

| Source construct | Vulkan 1.3 target | D3D12 target |
|---|---|---|
| SM 6.6 `ResourceDescriptorHeap[i]` / `SamplerDescriptorHeap[i]` | one large `VK_DESCRIPTOR_TYPE_MUTABLE_EXT` array (`VK_EXT_mutable_descriptor_type`) with `UPDATE_AFTER_BIND` + `PARTIALLY_BOUND` + `runtimeDescriptorArray` (`descriptorIndexing`, core 1.2); per-type aliased bindings when mutable is unavailable | native heap indexing (Root Signature 1.1, `D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`) |
| Console T#/V#/S# descriptors loaded from memory (`s_load_dwordx8` of a resource descriptor, then `image_sample` with that SGPR group) | descriptor *provenance* tracking: if the T# comes from `heap_base + k*stride` → heap index `k`; otherwise → `E-BINDLESS-OPAQUE` | same |
| raw 64-bit VA / `global_load_*` | `PhysicalStorageBuffer64` pointers (`bufferDeviceAddress`, core 1.2) with `Aligned` decorations derived from proven alignment | root UAV / raw buffer from GPU VA where expressible; otherwise heap-indexed `ByteAddressBuffer` |
| `ByteAddressBuffer` / `buffer_load_dword` (MUBUF, untyped) | `StorageBuffer` `uint[]` with `ArrayStride 4` | `RawBufferLoad` |
| Out-of-bounds behaviour | `robustBufferAccess2` + `robustImageAccess2` + `nullDescriptor` (`VK_EXT_robustness2`) so OOB reads return 0, matching MUBUF range-checked semantics | D3D12 defined OOB behaviour for raw/structured buffers |

Translation is resolved statically where provenance is known; dynamic indices are wrapped in `NonUniform` decorations whenever the index is not proven `Uniform` (required by `VK-1.3` §"Descriptor Indexing" for correctness on non-uniform access).

---

## 8. `prism-backend` — emission and scheduling

### 8.1 SPIR-V 1.6

- Capability/extension set is computed from IR usage, never hard-coded.
- IDs assigned deterministically in emission order; one `OpFunction` per IR function, structured selection/loop merges taken directly from IR regions.
- Every emitted module is checked by an in-tree structural validator in debug builds and by `spirv-val --target-env vulkan1.3` in CI.

- **Status (Milestone 4).** Implemented in `prism-backend::spirv`: builder, lowering, `structurize::prepare` (single latch, header split, unique merges), demote-based `discard`, descriptor/heap/BDA lowering, subgroup operations, float-controls execution modes, and an independent structural verifier and disassembler. Not yet: depth-compare sampling, round-toward-zero conversions, compute DXIL, Lavapipe execution.

### 8.2 DXIL

- From-scratch LLVM 3.7-compatible bitcode writer, DXIL container, PSV0 / signature parts, and the DXIL validator hash — emitted modules must pass `dxv`/D3D12 runtime validation on WARP.

- **Status (Milestone 4).** `prism-backend::dxil` lowers pixel shaders to LLVM 3.7 bitcode (deferred value numbering, `dx.op.*` calls, phis) inside a DXBC container, verified by round-tripping through `prism-frontend` and comparing interpreter results. Not yet emitted: `dx.*` metadata, `ISG1`/`OSG1`/`PSV0` parts and the validator hash, so the D3D12 runtime does not accept the output yet. Wave, machine and scalar-memory operations need the compute ABI and are rejected.

### 8.3 VGPR-pressure scheduler

- List scheduler over each basic block's DAG with a cost function `α·latency + β·Δ(live VGPR)`, biased toward pressure when the estimated peak exceeds the target occupancy threshold (`VK-1.3` exposes no register file size; per-vendor tables live in `prism-backend/targets/*.ron`).
- Rematerialisation of cheap values (`bda` base + constant offset, descriptor indices, interpolants) instead of keeping them live across texture fetches.
- **Status (Milestone 4).** `prism-backend::sched`: liveness-based VGPR/SGPR pressure analysis (register class from uniformity, descriptor sizes for handles, unused results excluded) with an illustrative RDNA 2 Wave32 occupancy model, and a per-block list scheduler (latency-weighted critical path while under the VGPR budget, pressure-reducing choice above it; side effects and derivative/memory operations keep their relative order). Rematerialisation is not implemented yet.
- The output order is a *hint*: drivers re-schedule, but SPIR-V instruction order measurably shapes their register allocation, and smaller live ranges at emission reduce spilling in Mode P (§6.2).

---

## 9. `prism-cache` — asynchronous PSO compilation

### 9.1 Pipeline key

```
PsoKey = H128( canonical(IR of every stage)   // post-pass, pre-backend: stable across backend tweaks only if backend version is mixed in
             ‖ backend_version ‖ pass_policy_hash
             ‖ canonical(render state: blend, depth/stencil, raster, vertex input, render-pass/rendering formats, sample count, dynamic-state mask)
             ‖ specialization constants )
DriverKey = PsoKey ‖ VkPhysicalDeviceProperties.pipelineCacheUUID ‖ driverVersion ‖ vendorID ‖ deviceID
```

`H128` is BLAKE3 truncated to 128 bits (collision bound negligible at ≪ 2^40 entries).

- **Status (Milestone 5).** `prism-cache::key::CacheKey` is the module-level key: SHA-256 (in-tree implementation, no dependency) over tagged, length-prefixed fields — key schema, source bytecode, target, compile flags (repair, strict precision, target wave size, bindless + descriptor count, schedule + VGPR budget), device capabilities (vendor id, device id, driver UUID, subgroup size, fp16) and the PrismIR version. Render state and specialization constants join the key with the M6 layer, which sees them.

### 9.2 Ubershader fallback state machine (per `PsoKey`)

```
               first request (render thread, zero-alloc)
   ┌────────┐ ─────────────────────────────────────────▶ ┌────────┐
   │ UNSEEN │                                            │ QUEUED │── bind UBERSHADER for this draw
   └────────┘                                            └───┬────┘
        ▲                                                    │ worker dequeues (priority = recency × draw count)
        │ evict (LRU, cache full)                            ▼
   ┌────┴────┐  hot-swap at next vkCmdBindPipeline   ┌───────────┐
   │  READY  │◀────────────── compile ok ────────────│ COMPILING │── bind UBERSHADER meanwhile
   └─────────┘                                       └─────┬─────┘
                                                           │ compile error / timeout
                                                           ▼
                                                     ┌──────────┐
                                                     │  FAILED  │── keep UBERSHADER permanently, report
                                                     └──────────┘
```

- **Ubershader.** One pre-compiled pipeline per *(stage-interface layout, render-pass format set)* whose fragment shader interprets the permutation key from a push constant via dynamic branching. It is compiled during loading (or `prism prewarm`) so frame 1 never waits.
- **Intermediate tier.** When `VK_EXT_graphics_pipeline_library` is available, a fast-linked pipeline (pre-compiled libraries, no link-time optimisation) is produced first and replaced by the fully optimised one: `QUEUED → (FAST_LINKED) → READY`.
- **Hot-swap** happens only at a bind boundary; a pipeline handle is never replaced under a recorded command buffer. Retired handles are destroyed after the frame fence that last referenced them signals.
- **Concurrency.** The state word is a single `AtomicU64` per entry (`state:3 | generation:29 | handle_index:32`) updated with CAS; the render thread only reads and performs `UNSEEN → QUEUED`. The job queue is a bounded lock-free MPMC ring; workers own per-thread bump arenas.
- **Target metric:** frame-time variance attributable to PSO creation < 0.5 ms on a 5 000-shader cold start (Milestone 5 benchmark).
- **Status (Milestone 5).** `prism-cache::async_compiler::AsyncCompiler` implements `QUEUED → COMPILING → READY | FAILED` per key with a priority queue (`ActiveFrame > Visible > Prefetch`, FIFO within a class, promotion of queued work), request de-duplication, a store lookup before compiling, panic containment around the compile function, and metrics (queue depth, in-flight, hits, corrupt entries, failures, mean/max compile latency). `Ticket::current(&fallback)` returns the ubershader until the module is ready. The queue uses a mutex + condvar; the render-thread-side lock-free state word above arrives with the M6 layer. `prism-backend::ubershader` generates the fallback fragment shader: push-constant block `PrismMaterial { flags, alpha_cutoff, roughness, metallic, base_color, light_dir }`, `SpecId 0` feature mask ANDed with `flags`, albedo / normal / roughness-metallic textures and a sampler in set 0, feature selection by `OpSelect` (textures sampled unconditionally, so derivatives stay in uniform control flow), and alpha clip via `OpDemoteToHelperInvocation`. It passes the in-tree verifier.

### 9.3 `.psoc` on-disk format (version 1, little-endian)

```
offset  size  field
──────  ────  ─────────────────────────────────────────────
0       4     magic            = "PSOC"
4       2     format_version   = 1
6       2     header_size      (bytes, ≥ 64)
8       16    pipeline_cache_uuid   (VkPhysicalDeviceProperties)
24      4     vendor_id
28      4     device_id
32      4     driver_version
36      4     flags            bit0: contains driver blobs, bit1: contains IR
40      8     prism_version    (semver packed 16:16:16:16)
48      12    reserved = 0
60      4     header_crc32c
64      …     record log (append-only)

record:
0       4     record_magic     = "RCD1"
4       4     kind             1=IR module, 2=PSO description, 3=driver blob, 4=policy, 0xFFFF=tombstone
8       16    key              (PsoKey or module hash)
24      8     payload_len
32      4     payload_crc32c
36      4     record_crc32c    (over bytes 0..36)
40      n     payload          (optionally zstd-compressed; flag in kind high bit)
40+n    pad   to 8-byte alignment
```

**As implemented (format version 1, Milestone 5).** The layout above is the target; the shipped v1 differs: the 64-byte header holds magic, `format_version` = 1, `header_size` = 64, `prism_version` (16-byte string), driver UUID, vendor id, subgroup size, device id, reserved, and CRC32 (IEEE) of bytes 0..60. A record is an 84-byte header — `"RCD1"`, kind (1 SPIR-V, 2 DXIL, 3 driver blob, 0xFFFF tombstone), 32-byte `CacheKey`, `payload_len` u64, payload SHA-256, CRC32 of bytes 0..80 — followed by the payload padded to 8 bytes. Payloads are capped at 64 MiB and files at 1 GiB. A header that fails validation, or one written by another PrismIR version or device, causes the file to be renamed to `.corrupt` / `.stale` and a fresh store to be created; a payload whose SHA-256 mismatches is skipped on open and reported as `Corrupt` on read so the caller recompiles. Writes are appended and flushed with `sync_data`; new files and compaction go through a temporary file and an atomic rename.

**Crash safety.** Writers append records to the end of the file and `fsync` (`FlushFileBuffers`) in batches; a record is valid only if both CRCs match. On open, the reader scans the log, builds the in-memory index (open-addressed table keyed by `key`, last-writer-wins, tombstones honoured) and **truncates any torn tail** after the last valid record. No record is ever modified in place. Compaction writes a new file, `fsync`s it, then atomically renames it over the old one (`MoveFileExW(MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)` / `rename(2)`). A driver-UUID mismatch invalidates driver blobs (kind 3) but keeps IR and PSO descriptions, so `prism prewarm` can rebuild for the new driver.

---

## 10. `prism-layer` — runtime interception

- **Vulkan**: implicit layer `VK_LAYER_PRISM_intercept`, JSON manifest + `vkNegotiateLoaderLayerInterface` (`VK-1.3` loader interface). Intercepts `vkCreateShaderModule`, `vkCreateGraphicsPipelines`, `vkCreateComputePipelines`, `vkCmdBindPipeline`, `vkQueuePresentKHR` (frame boundary + HUD). Enabled per-application via environment variable `PRISM_ENABLE=1`; disable switch `PRISM_DISABLE=1` always wins.
- **D3D12**: C++20 proxy `d3d12.dll` forwarding all exports, wrapping `ID3D12Device::CreateGraphicsPipelineState`/`CreateComputePipelineState`/`CreatePipelineState` and command-list `SetPipelineState`. COM wrappers are thin and allocation-free after creation.
- Hot-path rules of `CONTRIBUTING.md` §4 apply to every intercepted call.
- **HUD** (M6): ImGui overlay rendered in the layer's own command buffer at present: PSO states histogram, ubershader-bound draw count, compile queue depth, frame-time graph.
- **Status (Milestone 6).** `prism-layer` is a `cdylib` + `rlib` with loader manifests (`manifest/`, implicit with `PRISM_ENABLE` / `PRISM_DISABLE`, and explicit; Windows and Linux paths) and loader interface version 2. Hand-written `#[repr(C)]` Vulkan types (`vk.rs`, cited `VK-1.3` / `VK-LOADER`). Intercepted: `vkCreateInstance`, `vkDestroyInstance`, `vkCreateDevice`, `vkDestroyDevice`, `vkGet*ProcAddr`, `vkCreateShaderModule`, `vkDestroyShaderModule`, `vkCreateGraphicsPipelines`, `vkCreateComputePipelines`, `vkDestroyPipeline`, `vkCmdBindPipeline`, `vkCreate/DestroyDescriptorSetLayout`, `vkCreate/DestroyPipelineLayout`, `vkQueuePresentKHR`. Configuration: `PRISM_ENABLE`, `PRISM_DISABLE`, `PRISM_REPAIR`, `PRISM_STRICT_PRECISION`, `PRISM_TARGET_WAVE`, `PRISM_CACHE_PATH`, `PRISM_ASYNC`, `PRISM_WORKERS`, `PRISM_MAX_PIPELINES`, `PRISM_HUD`, `PRISM_HUD_LOG`, `PRISM_HUD_INTERVAL_MS`.
  - *Modules*: SPIR-V passes through (no SPIR-V frontend yet); DXBC and `PRSM` envelopes (RDNA 2 Wave64 machine code) are queued on the `AsyncCompiler` with a `CacheKey` from bytes + flags + device caps, and the application gets a layer-owned handle. Driver modules are created from translated SPIR-V on first use and destroyed when the last pending pipeline releases them.
  - *Pipelines*: the ubershader fallback is used when the pipeline layout matches the `PrismMaterial` ABI (set 0: sampled images 0–2 + sampler 3, fragment push range ≥ 48 bytes at offset 0) and the vertex stage's reflected outputs include locations 0 and 1. The create info is deep-copied (`snapshot.rs`: core state + `VkPipelineRenderingCreateInfo`; pointers the specification declares ignored are never read; unknown `pNext` → synchronous path), a fallback pipeline with the ubershader fragment stage is created on the calling thread, and a proxy handle (the address of a slot in a per-device table) is returned. A scheduler thread holds jobs until their modules are translated, promotes the translation of proxies bound while on the fallback, and hands ready jobs to workers, drawn-with-fallback first. Workers publish the specialized handle with a `Release` store; `vkCmdBindPipeline` resolves with an `Acquire` load. Both pipelines live until the application destroys the proxy (no retirement fences needed). Compute pipelines and incompatible layouts are created synchronously, waiting for translation if needed (counted as stalls).
  - *Safety*: every export validates pointers and runs inside `catch_unwind`; a contained panic switches the layer to pass-through. Devices are found by dispatch key in a fixed lock-free registry.
  - *HUD*: `prism-hud` holds atomic counters (translations, repairs by kind, `.psoc` hits/misses/corrupt, queue depth, direct/fallback/stalled pipelines, swaps, fallback/specialized binds, hitches avoided = frames that bound a fallback, frame-time ring, dispatch latency), a background log reporter, and a CPU rasterizer for the overlay panel (in-repo 5×7 font, RGBA/BGRA, `VkBufferImageCopy` region). The ImGui design above is replaced by that copy-based panel; the layer does not yet record the copy at present.
  - *Verification*: `tests/layer.rs` drives the exported entry points against a fake driver that rejects non-SPIR-V modules and unknown module handles (fallback → swap-in, repaired DXBC, stall path, `.psoc` hit across runs, RDNA 2 envelope with Wave32 lowering, translation failure, allocation-free bind/present, HUD log, disabled pass-through). `tests/cold_start.rs` is the 5 000-variant benchmark; in release builds it enforces a PSO-creation frame-time standard deviation below 0.5 ms (§9.2 target). Not yet verified against a real loader or GPU.

---

## 11. `prism-verify` — differential verification

1. Render each torture scene with the *original* shader (reference SPIR-V/DXIL authored in-repo) and the *transpiled* shader on Lavapipe (Vulkan) and WARP (D3D12), headless, fixed seed, fixed resolution.
2. Metrics per frame: PSNR, SSIM (luma), NaN/Inf pixel count (read back as float targets), max abs error; frame-time variance for the cache benchmark.
3. A test fails if `PSNR < threshold(scene)` or `NaN count > 0` where the reference has none.
4. A shader **fuzzer** generates random structured IR (with divergent flow, packed math and wave ops), runs it through the backend, and compares Lavapipe execution with an in-tree IR interpreter (the IR interpreter is the semantic oracle; it implements §4 exactly, including legacy-float and mask semantics).

---

## 12. Torture shader corpus (`shaders/torture/`)

Authored from scratch; each file states the artifact it reproduces and the expected output.

| Name | Exercises |
|---|---|
| `foliage_alpha_divergent` | implicit-LOD sample under per-pixel `if(alpha > t)` + `discard` |
| `pbr_legacy_mul_inf` | `v_mul_legacy_f32` with Inf light intensity × 0 shadow term |
| `pbr_minmax_nan` | NaN propagation through `min/max/clamp` in a GGX specular term |
| `gbuffer_octa_fp16_rtz` | octahedral normal packing with `v_cvt_pkrtz_f16_f32` and SDWA preserve |
| `lightgrid_pk_u16` | clustered light indices in packed u16 + `v_pk_add_u16` wrap |
| `wave64_prefix_sum` | `v_mbcnt` + `ds_swizzle` + `v_readlane(63)` compaction kernel |
| `bindless_heap_oob` | heap index beyond bounds + raw BDA loads |

---

## 13. Milestone gating

| Phase | Exit criteria |
|---|---|
| 0 | Workspace compiles, docs approved |
| 1 | RDNA2 decoder covers all encodings in §3.1 with table tests; DXIL bitstream reader parses in-repo DXC output; CFG reconstructor recognises §3.3 idioms; IR builder + `verify()` + fuzz targets |
| 2 | §5.1–5.3 passes, `prism inspect` diagnostics, torture shaders in IR interpreter |
| 3 | §6 Modes N/P/V (S behind flag), §7 translation |
| 4 | §8 emission, `spirv-val` clean, Lavapipe/WARP golden images |
| 5 | §9 cache + ubershader, cold-start benchmark |
| 6 | §10 layer + HUD, §11 fuzzer, CI |

Status: Milestones 0–6 are complete within the scope recorded in their *Status* paragraphs; `README.md` lists what they leave open (SPIR-V frontend, GPU and golden-image verification, differential fuzzer, in-layer overlay copy, D3D12 proxy and DXIL runtime metadata).
