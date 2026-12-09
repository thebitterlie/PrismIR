# Contributing to PrismIR — Engineering Contract

This file is binding for every contributor. When a rule here conflicts with convenience, the rule wins. When a rule here conflicts with a hardware or API specification, the specification wins and this file gets a PR.

## 1. Project in one paragraph

PrismIR is a clean-room, deterministic shader transpiler and pipeline runtime. It ingests AMD RDNA 2 / GCN shader ISA, DXIL and SPIR-V; lifts them into an SSA IR (`prism-ir`) that models the wavefront `EXEC` mask explicitly; runs artifact-elimination passes (divergent derivatives, legacy-vs-IEEE float semantics, fp16 packing); emulates Wave64 on Wave32 hardware; and emits SPIR-V 1.6 / DXIL. A lock-free asynchronous PSO cache with an ubershader fallback removes compilation stutter. See `ARCHITECTURE.md` for the formal specification.

## 2. Build, test, lint (exact commands)

All commands are run from the repository root.

| Purpose | Command |
|---|---|
| Type-check everything | `cargo check --workspace --all-targets` |
| Unit + integration tests | `cargo test --workspace` |
| Single crate | `cargo test -p prism-ir` |
| Lints (CI gate) | `cargo clippy --workspace --all-targets -- -D warnings` |
| Formatting (CI gate) | `cargo fmt --all -- --check` |
| Docs (CI gate) | `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` |
| CLI | `cargo run -p prism-cli -- <subcommand> ...` |
| Re-bless golden IR | `PRISM_BLESS=1 cargo test -p prism-frontend --test dxil_repair` (review the diff!) |
| Fuzzing (nightly) | `cargo +nightly fuzz run rdna2_decode` (targets in `fuzz/fuzz_targets/`) |
| SPIR-V validation (M4+) | in-tree: `prism_backend::spirv::verify` (every emitted module); optional extra check: `spirv-val --target-env vulkan1.3 <file.spv>` |
| C++20 components (M6+) | `cmake -S crates/prism-layer/cpp -B build -G Ninja && cmake --build build` |

Toolchain: stable Rust ≥ the workspace `rust-version`. C++ components: C++20, MSVC 19.3x / Clang 16+ / GCC 13+, `-Wall -Wextra -Werror` (or `/W4 /WX`).

A change is not done until `check`, `test`, `clippy -D warnings` and `fmt --check` pass.

## 3. `unsafe` discipline

`unsafe` is permitted only in `prism-layer` (FFI with the Vulkan loader / D3D12 runtime), `prism-cache` (lock-free structures, memory-mapped `.psoc` files) and `prism-verify` (Vulkan/D3D12 FFI). Every other crate must carry `#![forbid(unsafe_code)]` once it contains real code.

1. **Every `unsafe` block carries a `// SAFETY:` comment** immediately above it that proves, not asserts, each precondition of each unsafe operation inside it (enforced by `clippy::undocumented_unsafe_blocks`).
2. **One unsafe operation per block** where practical (`clippy::multiple_unsafe_ops_per_block`). A block with several ops must justify each one.
3. **Every `unsafe fn` documents a `# Safety` section** listing caller obligations. `unsafe_op_in_unsafe_fn` is `deny`: the body still needs explicit `unsafe {}` blocks.
4. **FFI boundaries** (`extern "system"` layer entry points) must: never unwind across the boundary (every entry point runs inside `catch_unwind`, in debug and release builds alike; the workspace uses `panic = "unwind"` so that this containment works), validate every pointer for null before dereference, and treat handles from the application as opaque.
5. **Lock-free code** names its memory orderings explicitly; every `Ordering::Relaxed` needs a comment explaining why no happens-before edge is required. New lock-free structures require a `loom` model test.
6. **No `transmute`** between non-`#[repr(C)]` types. Prefer `bytemuck`-style checked casts for binary formats.
7. Raw pointers into a memory-mapped `.psoc` file are never held past the mapping's lifetime; tie them to the mapping guard's lifetime in the type system.

## 4. Zero-allocation hot paths

Hot paths are: every intercepted Vulkan/D3D12 entry point in `prism-layer` (`vkCreate*Pipelines`, `vkCmdBind*`, `vkCmdDraw*`, `vkQueueSubmit*`, `ID3D12Device::Create*PipelineState`, `ID3D12GraphicsCommandList::*`), the PSO lookup/fallback path in `prism-cache`, and the HUD per-frame update.

On a hot path:

- **No heap allocation**: no `Box::new`, `Vec::push` past capacity, `String`/`format!`, `HashMap` insertion that may grow, `Arc::new`. Use pre-allocated arenas, fixed-capacity ring buffers, and slab allocators sized at layer initialisation.
- **No blocking locks**: no `Mutex`/`RwLock` acquisition that can sleep. Use atomics, SPSC/MPSC lock-free queues, or epoch/RCU-style read paths.
- **No I/O, no logging formatting**: telemetry events are fixed-size POD records pushed into a ring buffer and formatted off-thread.
- **Bounded work**: O(1) or O(log n) in the number of cached pipelines; no full-cache scans.
- **Enforcement**: hot-path functions are covered by an allocation-counting global allocator in tests that fails on any allocation inside the measured scope (`crates/prism-layer/tests/layer.rs`, `bind_and_present_do_not_allocate`). A `#[prism_hot]` attribute macro is planned.
- **Known deviation**: `vkCreate*Pipelines` in `prism-layer` allocates (the create-info snapshot for background specialization) and takes short, uncontended locks; it never waits for compilation unless no fallback is possible. Removing this needs a pre-sized snapshot arena.

Compilation (frontend → IR → backend) is *not* a hot path; it runs on background workers and may allocate, but should use per-job bump arenas to keep allocator contention off the render thread.

## 5. Specification citation standard

Every rule that encodes hardware or API behaviour — an opcode semantic, an encoding field, a validation rule, a rounding/denorm behaviour, a lane-mapping rule — must cite its source in a doc comment or adjacent comment.

Format:

```
// SPEC: <Document> <version>, §<section number> "<section title>"[, Table/Figure N][, p. <page>]
```

Accepted sources and canonical short names:

| Short name | Document |
|---|---|
| `RDNA2-ISA` | AMD "RDNA 2" Instruction Set Architecture Reference Guide |
| `RDNA3-ISA` | AMD "RDNA 3" Instruction Set Architecture Reference Guide |
| `GCN5-ISA` | AMD "Vega" Instruction Set Architecture Reference Guide (GCN5) |
| `SPIRV-1.6` | Khronos SPIR-V Specification, Version 1.6 (cite the revision) |
| `GLSL.std.450` | Khronos SPIR-V Extended Instructions for GLSL |
| `VK-1.3` | Vulkan 1.3 Specification (cite the chapter title and VUID where applicable) |
| `DXIL` | DirectX Shader Compiler DXIL specification (`docs/DXIL.rst`) |
| `HLSL-SM6.x` | DirectX HLSL Shader Model 6.x specifications |
| `D3D12` | Direct3D 12 functional specification |
| `IEEE754` | IEEE Std 754-2019 |
| `VK-LOADER` | Khronos "Architecture of the Vulkan Loader Interfaces" (`LoaderInterfaceArchitecture.md`, layer interface) |

Examples:

```rust
// SPEC: RDNA2-ISA, §"VOP2 Instructions" — V_MUL_LEGACY_F32: 0 * anything = 0 (DX9 rules).
// SPEC: VK-1.3, §"Derivative Operations"; implicit-LOD sampling requires quad-uniform control flow.
// SPEC: SPIRV-1.6, §2.16 "Validation Rules".
```

Rules:

- Cite what you **read**, never what you remember. If a section number has not been verified against the PDF/HTML, write `§"<title>" (unverified section no.)` and file a follow-up.
- Never cite, paraphrase or embed text from proprietary, leaked or NDA material. Clean-room rules (§7) apply.
- Tests that pin a hardware behaviour cite the same source in the test's doc comment.

## 6. Determinism

PrismIR output must be bit-identical for identical inputs and options, across runs, thread counts and host platforms.

- No iteration over `HashMap`/`HashSet` where order affects output; use `IndexMap`/`BTreeMap` or sort first.
- SSA value numbering, block order and SPIR-V ID assignment are derived from a deterministic traversal (reverse post-order with stable tie-breaking by source offset).
- Floating-point constant folding uses explicit IEEE-754 semantics with the target's denorm/rounding mode; never the host FPU's defaults implicitly.
- Cache keys (`.psoc`) are hashes of canonicalised content, never of pointers, timestamps or thread IDs.

## 7. Clean-room and legal rules

- License: GPL-3.0-or-later. Every source file starts with `// SPDX-License-Identifier: GPL-3.0-or-later` (or the language's comment equivalent).
- Sources of truth are **only** public specifications listed in §5.
- No proprietary game assets, captured commercial shaders, leaked SDKs/binaries, or DRM circumvention, in code, tests, fixtures, issues or docs. All torture shaders under `shaders/torture/` are authored in-repo from scratch and carry a header stating authorship and intent.
- Do not read or copy the source of existing shader translators (DXVK, VKD3D-Proton, Mesa ACO/NIR, SPIRV-Cross, DXC internals) while implementing the equivalent component. Architectural ideas from their public documentation/papers are fine; code is not.

## 8. Code conventions

- Language: English everywhere (code, comments, commits, docs).
- Errors: `thiserror`-style typed errors in libraries; `anyhow`-style only in `prism-cli`. No `unwrap()`/`expect()` on fallible input data; parsers return precise errors with byte offsets.
- Parsers are total: arbitrary bytes must never panic (each frontend gets a `cargo fuzz` target in Milestone 1).
- IR invariants are checked by `prism_ir::verify()` after every pass in debug builds and in all tests.
- Commits: Conventional Commits (`feat(prism-ir): ...`, `fix(prism-wave): ...`), imperative mood, body explains *why*.
- Phase gating: implement only the milestone that has been approved. Phase 0 and Milestones 1–6 are complete; the parts of the original plan they do not cover are listed under "Known limitations" in `README.md`. New work needs a new approved milestone.

## 9. Security and memory-safety rules

PrismIR parses untrusted binaries (shader ISA blobs, DXIL containers, SPIR-V modules, `.psoc` files) and runs injected inside third-party processes. Treat both as hostile environments.

### 9.1 Zero-trust binary parsing

- **Every byte is attacker-controlled.** This includes headers, counts, offsets, lengths, abbreviation definitions, string tables and `.psoc` records written by an earlier PrismIR run (the file may be corrupted or tampered with).
- **Bounds before access.** All reads go through a bounds-checked cursor (`ByteReader` / `BitReader`) that returns `Err` on overrun. Direct slice indexing (`buf[i]`) of input data is forbidden; use `get()` or the cursor.
- **Checked arithmetic on all derived sizes.** Offsets, lengths and element counts are combined with `checked_add` / `checked_mul` (or `usize::try_from`), never with `+`/`*` that could wrap in release builds.
- **No allocation proportional to an unvalidated count.** A count read from input may only size an allocation after it has been validated against the remaining input length (e.g. `count <= remaining_bytes / min_element_size`) and against a fixed hard cap. `Vec::with_capacity(untrusted)` is forbidden.
- **Bounded recursion and iteration.** Nested structures (LLVM bitstream blocks, CFG walks, structurisation) carry an explicit depth limit and a work budget; exceeding either is a typed error, not a stack overflow or hang.
- **Validate once, then trust types.** Parsers convert raw input into typed, validated structures; downstream stages accept only those types and never re-read raw bytes.
- **Errors carry the byte (or bit) offset** at which validation failed, never data copied from the input beyond a bounded excerpt.

### 9.2 Panic containment across FFI

- No panic may cross an `extern "C"` / `extern "system"` boundary. Every exported entry point in `prism-layer` wraps its body in a containment shim (`std::panic::catch_unwind` + `AssertUnwindSafe` justified in a `// SAFETY:`-style comment) that converts a panic into the API's error code (`VK_ERROR_UNKNOWN`, `E_FAIL`) and **falls through to the driver's original entry point** so the host application keeps running.
- After a contained panic the layer enters a *degraded* pass-through mode for the remainder of the process; it never retries the failing path on the render thread.
- Release builds use `panic = "unwind"` (workspace profile): with `panic = "abort"` the `catch_unwind` shims would never run and any panic would terminate the host application instead of switching the layer to pass-through.
- C++20 components compile with exceptions disabled across the ABI boundary (`noexcept` on every exported function) and never throw through COM or Vulkan dispatch.

### 9.3 Sanitizers and Miri

- `cargo +nightly miri test -p prism-ir -p prism-frontend -p prism-cache` must pass for every PR touching those crates (Miri covers undefined behaviour in safe abstractions over `unsafe`).
- AddressSanitizer: `RUSTFLAGS="-Zsanitizer=address" cargo +nightly test --target <host-triple>` for crates containing `unsafe`; C++ components build with `-fsanitize=address,undefined` (or `/fsanitize=address`) in the `asan` CMake preset.
- ThreadSanitizer runs on `prism-cache` lock-free structures alongside `loom` model tests.
- Sanitizer and Miri jobs are CI gates from Milestone 6; until then they are run locally before merging changes to `unsafe` code.

### 9.4 Fuzzing

- Each parser has a `cargo fuzz` target under `fuzz/fuzz_targets/`: `rdna2_decode`, `rdna2_cfg`, `dxil_container`, `llvm_bitstream`, `dxil_lift`, `spirv_reader`, `psoc_open`, and (Milestone 2) `ir_passes` over structurally valid generated IR.
- Fuzz invariants: no panic, no hang beyond the work budget, no allocation above the configured cap, and for decoders a **round-trip property** (`decode → print → assemble → decode` is stable) where an assembler exists.
- Every crash found by fuzzing becomes a regression test in the crate's `tests/` directory with the minimised input checked in (inputs are synthetic, never third-party binaries).

## 10. Git commit authorship

- Commits are authored by the repository owner, using the identity in the local git configuration.
- Commit messages, PR descriptions, tags and release notes carry no tool-generated trailers or attribution lines.
