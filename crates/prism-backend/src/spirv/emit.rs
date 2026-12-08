// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-ir` → SPIR-V 1.6 lowering.
//!
//! * **Control flow.** The CFG is first normalised by
//!   [`prism_ir::structurize::prepare`]; selection and loop headers then get
//!   `OpSelectionMerge` / `OpLoopMerge` from [`prism_ir::structure`]. Block
//!   parameters become `OpPhi`. `discard` (demote semantics) splits its block
//!   into a guarded `OpDemoteToHelperInvocation`.
//! * **Resources.** Handles are compile-time: every `(class, range)` and the
//!   SM 6.6 heap becomes one descriptor (or runtime descriptor array) in set 0.
//!   `NonUniform` decorates indices and everything derived from them.
//! * **Stage I/O.** Fragment `load_input`/`store_output` become `Input`/`Output`
//!   `vec4` variables at `Location = signature id + row`.
//! * **Compute ABI** (lifted machine code). Function parameters (live-in
//!   registers) are read from set 1 binding 0 (`uint words[]`: wave-uniform
//!   parameters first, then per-lane parameters indexed by
//!   `LocalInvocationIndex`); opaque side effects (exports) write their
//!   operands to set 1 binding 1, the same `(event, operand, lane)` layout
//!   `prism_ir::wavesim` records.
//! * **Wave operations** assume `requiredSubgroupSize` equal to the function's
//!   wave width (lower Wave64 code with `prism-wave` for 32-wide devices).
// SPEC: SPIRV-1.6, §2.16 "Validation Rules" and §2.11 "Structured Control Flow"; VK-1.3, §"Shader Interfaces" (unverified section no.).

use core::fmt;
use std::collections::BTreeMap;

use prism_ir::structurize::{self, StructurizeError};
use prism_ir::{
    passes::dead_code_elimination, structure, verify, BlockId, ConstValue, DenormMode, Diagnostic,
    EntityId, FloatCC, FloatFlags, Function, InstId, IntCC, Omod, Opcode, ReduceOp, ResourceClass,
    SampleKind, ScalarType, Severity, Terminator, Type, Uniformity, ValueDef, ValueId, VerifyError,
};

use super::module::{Builder, Instruction, TypeKey};
use super::spec::{self, builtin, cap, deco, glsl, image_operand, mode, model, op, storage};

/// Pipeline stage of the entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Fragment shader (`OriginUpperLeft`).
    Fragment,
    /// Compute shader with a local workgroup size.
    Compute {
        /// `LocalSize`.
        local_size: [u32; 3],
    },
}

/// Emission options.
#[derive(Clone, Debug)]
pub struct SpirvOptions {
    /// Entry-point stage.
    pub stage: Stage,
    /// Entry-point name.
    pub entry_point: String,
}

/// A descriptor binding the module declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindingInfo {
    /// Descriptor set.
    pub set: u32,
    /// Binding number.
    pub binding: u32,
    /// What lives there.
    pub description: String,
}

/// An emitted module.
#[derive(Clone, Debug)]
pub struct SpirvModule {
    /// SPIR-V words.
    pub words: Vec<u32>,
    /// Descriptor bindings.
    pub bindings: Vec<BindingInfo>,
    /// Findings.
    pub diagnostics: Vec<Diagnostic>,
}

/// An emission failure.
#[derive(Clone, Debug)]
pub enum EmitError {
    /// The IR uses something the backend cannot express for this stage.
    Unsupported(String),
    /// The CFG cannot be structured.
    Structure(StructurizeError),
    /// The normalised IR failed verification (a bug).
    Ir(Vec<VerifyError>),
    /// The emitted module failed the internal SPIR-V verifier (a bug).
    Spirv(Vec<super::verify::SpvError>),
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(m) => write!(f, "SPIR-V backend: unsupported: {m}"),
            Self::Structure(e) => write!(f, "SPIR-V backend: {e}"),
            Self::Ir(errs) => write!(
                f,
                "SPIR-V backend: invalid IR after normalisation: {errs:?}"
            ),
            Self::Spirv(errs) => {
                f.write_str("SPIR-V backend produced an invalid module:")?;
                for e in errs {
                    write!(f, "\n  {e}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for EmitError {}

type R<T> = Result<T, EmitError>;

/// Emission callback of a float operation: `(emitter, result type, result id, operands)`.
type FloatEmit<'e> = dyn Fn(&mut Emitter<'e>, u32, u32, &[u32]) + 'e;

fn unsupported<T>(m: impl Into<String>) -> R<T> {
    Err(EmitError::Unsupported(m.into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ResKey {
    Range(u8, u32),
    Heap(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Usage {
    Unused,
    Texture { dims: u8, depth: bool },
    Sampler,
    CBuffer(ScalarType),
    Buffer(ScalarType),
}

#[derive(Clone, Debug)]
struct Resource {
    usage: Usage,
    arrayed: bool,
    non_uniform: bool,
    var: u32,
    storage: u32,
    elem_ty: u32,
    /// For buffers: the scalar element type; for CBVs: the vec4 type.
    inner_ty: u32,
}

#[derive(Clone, Copy, Debug)]
struct HandleRef {
    key: ResKey,
    index: ValueId,
    non_uniform: bool,
}

fn class_code(c: ResourceClass) -> u8 {
    match c {
        ResourceClass::Srv => 0,
        ResourceClass::Uav => 1,
        ResourceClass::Cbv => 2,
        ResourceClass::Sampler => 3,
    }
}

struct Emitter<'a> {
    f: &'a Function,
    b: Builder,
    body: Vec<Instruction>,
    ids: BTreeMap<ValueId, u32>,
    labels: Vec<u32>,
    exit_labels: Vec<u32>,
    glsl: u32,
    stage: Stage,
    resources: BTreeMap<ResKey, Resource>,
    handles: BTreeMap<ValueId, HandleRef>,
    inputs: BTreeMap<(u32, u32), (u32, Type)>,
    outputs: BTreeMap<(u32, u32), (u32, Type)>,
    interface: Vec<u32>,
    bindings: Vec<BindingInfo>,
    diags: Vec<Diagnostic>,
    subgroup_id_var: Option<u32>,
    local_index_var: Option<u32>,
    abi: Option<(u32, u32)>,
    trace_base: BTreeMap<InstId, u32>,
    pending_phis: Vec<(usize, BlockId, Vec<ValueId>)>,
}

impl<'a> Emitter<'a> {
    // --- types and constants --------------------------------------------------------

    fn scalar_ty(&mut self, s: ScalarType) -> u32 {
        match s {
            ScalarType::Bool => self.b.ty(TypeKey::Bool),
            ScalarType::I16 | ScalarType::U16 => {
                self.b.capability(cap::INT16);
                self.b.ty(TypeKey::Int(16, false))
            }
            ScalarType::I32 | ScalarType::U32 => self.b.ty(TypeKey::Int(32, false)),
            ScalarType::I64 | ScalarType::U64 => {
                self.b.capability(cap::INT64);
                self.b.ty(TypeKey::Int(64, false))
            }
            ScalarType::F16 => {
                self.b.capability(cap::FLOAT16);
                self.b.ty(TypeKey::Float(16))
            }
            ScalarType::F32 => self.b.ty(TypeKey::Float(32)),
            ScalarType::F64 => {
                self.b.capability(cap::FLOAT64);
                self.b.ty(TypeKey::Float(64))
            }
        }
    }

    fn ty(&mut self, t: Type) -> R<u32> {
        match t {
            Type::Scalar(s) => Ok(self.scalar_ty(s)),
            Type::Vector { elem, len } => {
                let e = self.scalar_ty(elem);
                Ok(self.b.ty(TypeKey::Vector(e, u32::from(len))))
            }
            Type::Handle => {
                unsupported("a resource handle as a first-class SSA value (phi/select of handles)")
            }
        }
    }

    fn u32_ty(&mut self) -> u32 {
        self.b.ty(TypeKey::Int(32, false))
    }

    fn f32_ty(&mut self) -> u32 {
        self.b.ty(TypeKey::Float(32))
    }

    fn bool_ty(&mut self) -> u32 {
        self.b.ty(TypeKey::Bool)
    }

    fn cu32(&mut self, v: u32) -> u32 {
        let t = self.u32_ty();
        self.b.constant(t, &[v])
    }

    fn cf32(&mut self, v: f32) -> u32 {
        let t = self.f32_ty();
        self.b.constant(t, &[v.to_bits()])
    }

    fn constant(&mut self, c: ConstValue) -> u32 {
        match c {
            ConstValue::Bool(b) => self.b.constant_bool(b),
            ConstValue::U32(v) => self.cu32(v),
            ConstValue::F32(bits) => {
                let t = self.f32_ty();
                self.b.constant(t, &[bits])
            }
            ConstValue::F16(bits) => {
                let t = self.scalar_ty(ScalarType::F16);
                self.b.constant(t, &[u32::from(bits)])
            }
            ConstValue::U64(v) => {
                let t = self.scalar_ty(ScalarType::U64);
                let [l0, l1, l2, l3, h0, h1, h2, h3] = v.to_le_bytes();
                self.b.constant(
                    t,
                    &[
                        u32::from_le_bytes([l0, l1, l2, l3]),
                        u32::from_le_bytes([h0, h1, h2, h3]),
                    ],
                )
            }
        }
    }

    // --- code emission -----------------------------------------------------------------

    fn val(&mut self, v: ValueId) -> u32 {
        if let Some(&id) = self.ids.get(&v) {
            return id;
        }
        let id = self.b.id();
        self.ids.insert(v, id);
        id
    }

    fn code(&mut self, opcode: u16, operands: Vec<u32>) {
        self.body.push(Instruction::new(opcode, operands));
    }

    /// Emits `opcode ty fresh operands…` and returns the fresh id.
    fn op(&mut self, opcode: u16, ty: u32, operands: &[u32]) -> u32 {
        let id = self.b.id();
        self.op_into(opcode, ty, id, operands);
        id
    }

    fn op_into(&mut self, opcode: u16, ty: u32, result: u32, operands: &[u32]) {
        let mut ops = vec![ty, result];
        ops.extend_from_slice(operands);
        self.code(opcode, ops);
    }

    fn ext(&mut self, ty: u32, inst: u32, args: &[u32]) -> u32 {
        let id = self.b.id();
        self.ext_into(ty, id, inst, args);
        id
    }

    fn ext_into(&mut self, ty: u32, result: u32, inst: u32, args: &[u32]) {
        let mut ops = vec![self.glsl, inst];
        ops.extend_from_slice(args);
        self.op_into(op::EXT_INST, ty, result, &ops);
    }

    fn copy_into(&mut self, ty: u32, result: u32, src: u32) {
        self.op_into(op::COPY_OBJECT, ty, result, &[src]);
    }

    // --- built-ins and ABI ---------------------------------------------------------------

    fn builtin_input(&mut self, which: u32, slot: fn(&mut Self) -> &mut Option<u32>) -> u32 {
        if let Some(v) = *slot(self) {
            return v;
        }
        let u = self.u32_ty();
        let ptr = self.b.ty(TypeKey::Pointer(storage::INPUT, u));
        let var = self.b.id();
        self.b.global(Instruction::new(
            op::VARIABLE,
            vec![ptr, var, storage::INPUT],
        ));
        self.b.decorate(var, deco::BUILT_IN, &[which]);
        if self.stage == Stage::Fragment {
            self.b.decorate(var, deco::FLAT, &[]);
        }
        self.interface.push(var);
        *slot(self) = Some(var);
        var
    }

    fn lane_id(&mut self) -> u32 {
        self.b.capability(cap::GROUP_NON_UNIFORM);
        let var = self.builtin_input(builtin::SUBGROUP_LOCAL_INVOCATION_ID, |s| {
            &mut s.subgroup_id_var
        });
        let u = self.u32_ty();
        self.op(op::LOAD, u, &[var])
    }

    fn local_index(&mut self) -> R<u32> {
        let Stage::Compute { .. } = self.stage else {
            return unsupported("the compute register ABI in a fragment shader");
        };
        let var = self.builtin_input(builtin::LOCAL_INVOCATION_INDEX, |s| &mut s.local_index_var);
        let u = self.u32_ty();
        Ok(self.op(op::LOAD, u, &[var]))
    }

    fn invocations(&self) -> u32 {
        match self.stage {
            Stage::Compute {
                local_size: [x, y, z],
            } => x * y * z,
            Stage::Fragment => 1,
        }
    }

    /// `uint words[]` storage buffer at `set 1, binding`.
    fn abi_buffer(&mut self, binding: u32, what: &str, read_only: bool) -> u32 {
        let u = self.u32_ty();
        let arr = self.b.unique_runtime_array(u);
        self.b.decorate(arr, deco::ARRAY_STRIDE, &[4]);
        let st = self.b.unique_struct(&[arr]);
        self.b.decorate(st, deco::BLOCK, &[]);
        self.b.member_decorate(st, 0, deco::OFFSET, &[0]);
        let ptr = self.b.ty(TypeKey::Pointer(storage::STORAGE_BUFFER, st));
        let var = self.b.id();
        self.b.global(Instruction::new(
            op::VARIABLE,
            vec![ptr, var, storage::STORAGE_BUFFER],
        ));
        self.b.decorate(var, deco::DESCRIPTOR_SET, &[1]);
        self.b.decorate(var, deco::BINDING, &[binding]);
        if read_only {
            self.b.decorate(var, deco::NON_WRITABLE, &[]);
        }
        self.b.name(var, what);
        self.interface.push(var);
        self.bindings.push(BindingInfo {
            set: 1,
            binding,
            description: what.to_owned(),
        });
        var
    }

    fn abi(&mut self) -> (u32, u32) {
        if let Some(a) = self.abi {
            return a;
        }
        let live = self.abi_buffer(0, "PrismLiveIns", true);
        let trace = self.abi_buffer(1, "PrismTrace", false);
        self.abi = Some((live, trace));
        (live, trace)
    }

    fn abi_word_ptr(&mut self, buffer: u32, index: u32) -> u32 {
        let u = self.u32_ty();
        let ptr = self.b.ty(TypeKey::Pointer(storage::STORAGE_BUFFER, u));
        let zero = self.cu32(0);
        self.op(op::ACCESS_CHAIN, ptr, &[buffer, zero, index])
    }

    /// Reinterprets a 32-bit value as `uint` for the ABI buffers.
    fn as_word(&mut self, id: u32, ty: Type) -> R<u32> {
        let u = self.u32_ty();
        Ok(match ty {
            Type::Scalar(ScalarType::U32 | ScalarType::I32) => id,
            Type::Scalar(ScalarType::F32) => self.op(op::BITCAST, u, &[id]),
            Type::Scalar(ScalarType::Bool) => {
                let (one, zero) = (self.cu32(1), self.cu32(0));
                self.op(op::SELECT, u, &[id, one, zero])
            }
            other => return unsupported(format!("{other} in the compute register ABI")),
        })
    }

    fn word_into(&mut self, word: u32, ty: Type, result: u32) -> R<()> {
        let t = self.ty(ty)?;
        match ty {
            Type::Scalar(ScalarType::U32 | ScalarType::I32) => self.copy_into(t, result, word),
            Type::Scalar(ScalarType::F32) => self.op_into(op::BITCAST, t, result, &[word]),
            Type::Scalar(ScalarType::Bool) => {
                let zero = self.cu32(0);
                self.op_into(op::I_NOT_EQUAL, t, result, &[word, zero]);
            }
            other => return unsupported(format!("{other} in the compute register ABI")),
        }
        Ok(())
    }

    fn load_params(&mut self) -> R<()> {
        if self.f.params.is_empty() {
            return Ok(());
        }
        let (live, _) = self.abi();
        let params: Vec<ValueId> = self.f.params.clone();
        let uniform: Vec<ValueId> = params
            .iter()
            .copied()
            .filter(|p| self.f.values[*p].uniformity <= Uniformity::Uniform)
            .collect();
        let per_lane: Vec<ValueId> = params
            .iter()
            .copied()
            .filter(|p| self.f.values[*p].uniformity > Uniformity::Uniform)
            .collect();
        let base = u32::try_from(uniform.len()).unwrap_or(0);
        let lanes = self.invocations();
        let u = self.u32_ty();
        for (k, p) in uniform.iter().enumerate() {
            let idx = self.cu32(u32::try_from(k).unwrap_or(0));
            let ptr = self.abi_word_ptr(live, idx);
            let w = self.op(op::LOAD, u, &[ptr]);
            let r = self.val(*p);
            self.word_into(w, self.f.values[*p].ty, r)?;
        }
        if !per_lane.is_empty() {
            let lid = self.local_index()?;
            for (j, p) in per_lane.iter().enumerate() {
                let off = self.cu32(base + u32::try_from(j).unwrap_or(0) * lanes);
                let idx = self.op(op::I_ADD, u, &[off, lid]);
                let ptr = self.abi_word_ptr(live, idx);
                let w = self.op(op::LOAD, u, &[ptr]);
                let r = self.val(*p);
                self.word_into(w, self.f.values[*p].ty, r)?;
            }
        }
        Ok(())
    }

    // --- resources ---------------------------------------------------------------------

    fn plan_resources(&mut self) -> R<()> {
        let f = self.f;
        for (_, i) in f.placed_insts() {
            let inst = &f.insts[i];
            let (key, nu) = match inst.op {
                Opcode::CreateHandle {
                    class,
                    range,
                    non_uniform,
                } => (ResKey::Range(class_code(class), range), non_uniform),
                Opcode::CreateHandleFromHeap {
                    sampler,
                    non_uniform,
                } => (ResKey::Heap(sampler), non_uniform),
                _ => continue,
            };
            let index = inst.args[0];
            let dynamic = !matches!(f.values[index].def, ValueDef::Result(d, 0) if f.insts[d].op == Opcode::Const(ConstValue::U32(0)));
            let r = self.resources.entry(key).or_insert(Resource {
                usage: Usage::Unused,
                arrayed: false,
                non_uniform: false,
                var: 0,
                storage: 0,
                elem_ty: 0,
                inner_ty: 0,
            });
            r.arrayed |= dynamic || matches!(key, ResKey::Heap(_));
            r.non_uniform |= nu;
            self.handles.insert(
                inst.results[0],
                HandleRef {
                    key,
                    index,
                    non_uniform: nu,
                },
            );
        }
        // Usage from consumers.
        for (_, i) in f.placed_insts() {
            let inst = &f.insts[i];
            let mut set = |h: ValueId, u: Usage| -> R<()> {
                let Some(href) = self.handles.get(&h).copied() else {
                    return unsupported("a handle not produced by create_handle");
                };
                let r = self
                    .resources
                    .get_mut(&href.key)
                    .ok_or_else(|| EmitError::Unsupported("unplanned resource".into()))?;
                match (r.usage, u) {
                    (Usage::Unused, _) => r.usage = u,
                    (
                        Usage::Texture { dims, depth },
                        Usage::Texture {
                            dims: d2,
                            depth: e2,
                        },
                    ) if dims == d2 => {
                        r.usage = Usage::Texture {
                            dims,
                            depth: depth || e2,
                        }
                    }
                    (a, b) if a == b => {}
                    (a, b) => {
                        return unsupported(format!("descriptor used both as {a:?} and {b:?}"))
                    }
                }
                Ok(())
            };
            match inst.op {
                Opcode::Sample { kind, dims } => {
                    let depth = matches!(
                        kind,
                        SampleKind::Cmp | SampleKind::CmpLevelZero | SampleKind::CmpGrad
                    );
                    set(inst.args[0], Usage::Texture { dims, depth })?;
                    set(inst.args[1], Usage::Sampler)?;
                }
                Opcode::CBufferLoad { elem } => set(inst.args[0], Usage::CBuffer(elem))?,
                Opcode::BufferLoad { elem } | Opcode::BufferStore { elem, .. } => {
                    set(inst.args[0], Usage::Buffer(elem))?
                }
                _ => {}
            }
        }
        let keys: Vec<ResKey> = self.resources.keys().copied().collect();
        for (binding, key) in keys.into_iter().enumerate() {
            self.declare_resource(key, u32::try_from(binding).unwrap_or(0))?;
        }
        Ok(())
    }

    fn declare_resource(&mut self, key: ResKey, binding: u32) -> R<()> {
        let r = self.resources[&key].clone();
        let (storage_class, elem, inner, what) = match r.usage {
            Usage::Unused => return Ok(()),
            Usage::Texture { dims, depth } => {
                let dim = match dims {
                    1 => 0,
                    2 => 1,
                    3 => 2,
                    _ => return unsupported(format!("{dims}-coordinate texture")),
                };
                let f = self.f32_ty();
                let img = self
                    .b
                    .ty(TypeKey::Image(f, dim, u32::from(depth), 0, 0, 1, 0));
                (
                    storage::UNIFORM_CONSTANT,
                    img,
                    img,
                    format!("Texture{}D", dims),
                )
            }
            Usage::Sampler => {
                let s = self.b.ty(TypeKey::Sampler);
                (storage::UNIFORM_CONSTANT, s, s, "Sampler".to_owned())
            }
            Usage::CBuffer(elem) => {
                if r.arrayed {
                    return unsupported("dynamically indexed constant buffers");
                }
                let e = self.scalar_ty(elem);
                let v4 = self.b.ty(TypeKey::Vector(e, 4));
                let len = self.cu32(4096);
                let arr = self.b.unique_array(v4, len);
                self.b.decorate(arr, deco::ARRAY_STRIDE, &[16]);
                let st = self.b.unique_struct(&[arr]);
                self.b.decorate(st, deco::BLOCK, &[]);
                self.b.member_decorate(st, 0, deco::OFFSET, &[0]);
                (
                    storage::UNIFORM,
                    st,
                    v4,
                    "ConstantBuffer (legacy 16-byte rows)".to_owned(),
                )
            }
            Usage::Buffer(elem) => {
                let e = self.scalar_ty(elem);
                let arr = self.b.unique_runtime_array(e);
                self.b.decorate(arr, deco::ARRAY_STRIDE, &[4]);
                let st = self.b.unique_struct(&[arr]);
                self.b.decorate(st, deco::BLOCK, &[]);
                self.b.member_decorate(st, 0, deco::OFFSET, &[0]);
                (
                    storage::STORAGE_BUFFER,
                    st,
                    e,
                    "StorageBuffer (4-component elements)".to_owned(),
                )
            }
        };
        let var_ty = if r.arrayed {
            self.b.capability(cap::RUNTIME_DESCRIPTOR_ARRAY);
            self.b.ty(TypeKey::RuntimeArray(elem))
        } else {
            elem
        };
        let ptr = self.b.ty(TypeKey::Pointer(storage_class, var_ty));
        let var = self.b.id();
        self.b.global(Instruction::new(
            op::VARIABLE,
            vec![ptr, var, storage_class],
        ));
        self.b.decorate(var, deco::DESCRIPTOR_SET, &[0]);
        self.b.decorate(var, deco::BINDING, &[binding]);
        let label = match key {
            ResKey::Range(c, range) => {
                format!("{}{range}", ["t", "u", "b", "s"][usize::from(c & 3)])
            }
            ResKey::Heap(false) => "ResourceDescriptorHeap".to_owned(),
            ResKey::Heap(true) => "SamplerDescriptorHeap".to_owned(),
        };
        self.b.name(var, &label);
        self.interface.push(var);
        let arr = if r.arrayed { "[]" } else { "" };
        self.bindings.push(BindingInfo {
            set: 0,
            binding,
            description: format!("{label}: {what}{arr}"),
        });
        let res = self
            .resources
            .get_mut(&key)
            .ok_or_else(|| EmitError::Unsupported("resource".into()))?;
        res.var = var;
        res.storage = storage_class;
        res.elem_ty = elem;
        res.inner_ty = inner;
        Ok(())
    }

    /// Pointer to the descriptor (or buffer block) of handle `h`.
    fn descriptor_ptr(&mut self, h: ValueId) -> R<(u32, Resource, bool)> {
        let href = *self
            .handles
            .get(&h)
            .ok_or_else(|| EmitError::Unsupported("handle".into()))?;
        let r = self.resources[&href.key].clone();
        if !r.arrayed {
            return Ok((r.var, r, false));
        }
        let idx = self.val(href.index);
        let ptr_ty = self.b.ty(TypeKey::Pointer(r.storage, r.elem_ty));
        let chain = self.op(op::ACCESS_CHAIN, ptr_ty, &[r.var, idx]);
        let nu = href.non_uniform
            || r.non_uniform && self.f.values[href.index].uniformity > Uniformity::Uniform;
        if nu {
            self.b.capability(cap::SHADER_NON_UNIFORM);
            if matches!(r.usage, Usage::Texture { .. }) {
                self.b
                    .capability(cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING);
            }
            self.b.decorate(idx, deco::NON_UNIFORM, &[]);
            self.b.decorate(chain, deco::NON_UNIFORM, &[]);
        }
        Ok((chain, r, nu))
    }

    // --- stage I/O -----------------------------------------------------------------------

    fn io_var(&mut self, output: bool, sig: u32, row: u32, elem: Type) -> R<(u32, Type)> {
        let map = if output { &self.outputs } else { &self.inputs };
        if let Some(&v) = map.get(&(sig, row)) {
            return Ok(v);
        }
        if self.stage != Stage::Fragment {
            return unsupported("stage inputs/outputs outside a fragment shader");
        }
        let comp = match elem {
            Type::Scalar(ScalarType::F32) => Type::F32,
            Type::Scalar(ScalarType::U32 | ScalarType::I32) => Type::U32,
            other => return unsupported(format!("stage I/O of type {other}")),
        };
        let c = self.ty(comp)?;
        let v4 = self.b.ty(TypeKey::Vector(c, 4));
        let sc = if output {
            storage::OUTPUT
        } else {
            storage::INPUT
        };
        let ptr = self.b.ty(TypeKey::Pointer(sc, v4));
        let var = self.b.id();
        self.b
            .global(Instruction::new(op::VARIABLE, vec![ptr, var, sc]));
        self.b.decorate(var, deco::LOCATION, &[sig + row]);
        if !output && comp == Type::U32 {
            self.b.decorate(var, deco::FLAT, &[]);
        }
        self.b.name(
            var,
            &format!("{}{}_{row}", if output { "out" } else { "in" }, sig),
        );
        self.interface.push(var);
        let m = if output {
            &mut self.outputs
        } else {
            &mut self.inputs
        };
        m.insert((sig, row), (var, comp));
        Ok((var, comp))
    }

    // --- wave helpers ------------------------------------------------------------------------

    fn wave_lanes(&self) -> u32 {
        self.f.wave.lanes()
    }

    /// Bit of the current lane in a wave-width mask given as words.
    fn exec_bit(&mut self, words: &[u32]) -> u32 {
        let id = self.lane_id();
        let u = self.u32_ty();
        let bt = self.bool_ty();
        let (word, shift) = if words.len() == 2 {
            let k32 = self.cu32(32);
            let lo = self.op(op::U_LESS_THAN, bt, &[id, k32]);
            let w = self.op(op::SELECT, u, &[lo, words[0], words[1]]);
            let m31 = self.cu32(31);
            let s = self.op(op::BITWISE_AND, u, &[id, m31]);
            (w, s)
        } else {
            (words[0], id)
        };
        let sh = self.op(op::SHIFT_RIGHT_LOGICAL, u, &[word, shift]);
        let one = self.cu32(1);
        let b = self.op(op::BITWISE_AND, u, &[sh, one]);
        let zero = self.cu32(0);
        self.op(op::I_NOT_EQUAL, bt, &[b, zero])
    }

    fn scope(&mut self) -> u32 {
        self.cu32(spec::SCOPE_SUBGROUP)
    }

    fn shuffle_into(&mut self, ty: u32, result: u32, value: u32, lane: u32) {
        self.b.capability(cap::GROUP_NON_UNIFORM);
        self.b.capability(cap::GROUP_NON_UNIFORM_SHUFFLE);
        let s = self.scope();
        self.op_into(op::GROUP_NON_UNIFORM_SHUFFLE, ty, result, &[s, value, lane]);
    }

    fn ballot_words(&mut self, pred: u32) -> Vec<u32> {
        self.b.capability(cap::GROUP_NON_UNIFORM);
        self.b.capability(cap::GROUP_NON_UNIFORM_BALLOT);
        let u = self.u32_ty();
        let v4 = self.b.ty(TypeKey::Vector(u, 4));
        let s = self.scope();
        let b = self.op(op::GROUP_NON_UNIFORM_BALLOT, v4, &[s, pred]);
        (0..self.wave_lanes() / 32)
            .map(|k| self.op(op::COMPOSITE_EXTRACT, u, &[b, k]))
            .collect()
    }

    fn reduce_into(&mut self, ty: u32, result: u32, r: ReduceOp, value: u32) {
        self.b.capability(cap::GROUP_NON_UNIFORM);
        self.b.capability(cap::GROUP_NON_UNIFORM_ARITHMETIC);
        let opcode = match r {
            ReduceOp::IAdd => op::GROUP_NON_UNIFORM_I_ADD,
            ReduceOp::UMin => op::GROUP_NON_UNIFORM_U_MIN,
            ReduceOp::UMax => op::GROUP_NON_UNIFORM_U_MAX,
            ReduceOp::IMin => op::GROUP_NON_UNIFORM_S_MIN,
            ReduceOp::IMax => op::GROUP_NON_UNIFORM_S_MAX,
            ReduceOp::And => op::GROUP_NON_UNIFORM_BITWISE_AND,
            ReduceOp::Or => op::GROUP_NON_UNIFORM_BITWISE_OR,
            ReduceOp::Xor => op::GROUP_NON_UNIFORM_BITWISE_XOR,
            ReduceOp::FAdd => op::GROUP_NON_UNIFORM_F_ADD,
            ReduceOp::FMin => op::GROUP_NON_UNIFORM_F_MIN,
            ReduceOp::FMax => op::GROUP_NON_UNIFORM_F_MAX,
        };
        let s = self.scope();
        self.op_into(opcode, ty, result, &[s, spec::GROUP_OP_REDUCE, value]);
    }

    fn identity(&mut self, r: ReduceOp) -> u32 {
        match r {
            ReduceOp::IAdd | ReduceOp::UMax | ReduceOp::Or | ReduceOp::Xor => self.cu32(0),
            ReduceOp::UMin | ReduceOp::And => self.cu32(u32::MAX),
            ReduceOp::IMin => self.cu32(0x7FFF_FFFF),
            ReduceOp::IMax => self.cu32(0x8000_0000),
            ReduceOp::FAdd => self.cf32(-0.0),
            ReduceOp::FMin => self.cf32(f32::INFINITY),
            ReduceOp::FMax => self.cf32(f32::NEG_INFINITY),
        }
    }

    /// `(1 << (x & 31)) - 1`, or all ones when `x >= 32`.
    fn below_mask(&mut self, x: u32) -> u32 {
        let u = self.u32_ty();
        let bt = self.bool_ty();
        let m31 = self.cu32(31);
        let s = self.op(op::BITWISE_AND, u, &[x, m31]);
        let one = self.cu32(1);
        let sh = self.op(op::SHIFT_LEFT_LOGICAL, u, &[one, s]);
        let m = self.op(op::I_SUB, u, &[sh, one]);
        let k32 = self.cu32(32);
        let big = self.op(op::U_GREATER_THAN_EQUAL, bt, &[x, k32]);
        let all = self.cu32(u32::MAX);
        self.op(op::SELECT, u, &[big, all, m])
    }

    // --- instructions ---------------------------------------------------------------------

    fn arg(&mut self, i: InstId, k: usize, flags: &FloatFlags) -> R<u32> {
        let v = self.f.insts[i].args[k];
        let mut id = self.val(v);
        let ty = self.ty(self.f.values[v].ty)?;
        if k < 8 && flags.abs & (1 << k) != 0 {
            id = self.ext(ty, glsl::F_ABS, &[id]);
        }
        if k < 8 && flags.neg & (1 << k) != 0 {
            id = self.op(op::F_NEGATE, ty, &[id]);
        }
        Ok(id)
    }

    /// Emits a float operation, applying input and output modifiers.
    fn float_op(&mut self, i: InstId, emit: &FloatEmit<'a>) -> R<()> {
        let inst = self.f.insts[i].clone();
        let flags = inst.flags;
        let args: Vec<u32> = (0..inst.args.len())
            .map(|k| self.arg(i, k, &flags))
            .collect::<R<_>>()?;
        let r = inst.results[0];
        let ty = self.ty(self.f.values[r].ty)?;
        let out = self.val(r);
        let post = flags.clamp || flags.omod != Omod::None;
        let raw = if post { self.b.id() } else { out };
        emit(self, ty, raw, &args);
        if post {
            let mut x = raw;
            let scale = match flags.omod {
                Omod::None => None,
                Omod::Mul2 => Some(2.0),
                Omod::Mul4 => Some(4.0),
                Omod::Div2 => Some(0.5),
            };
            if let Some(sc) = scale {
                let c = self.cf32(sc);
                x = self.op(op::F_MUL, ty, &[x, c]);
            }
            if flags.clamp {
                let (zero, one) = (self.cf32(0.0), self.cf32(1.0));
                self.ext_into(ty, out, glsl::N_CLAMP, &[x, zero, one]);
            } else {
                self.copy_into(ty, out, x);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)] // one arm per opcode family
    fn inst(&mut self, b: BlockId, i: InstId) -> R<()> {
        let inst = self.f.insts[i].clone();
        let a = |s: &mut Self, k: usize| -> u32 { s.val(inst.args[k]) };
        let r0 = inst.results.first().copied();
        let rt = |s: &mut Self| -> R<u32> {
            let r = r0.ok_or_else(|| EmitError::Unsupported("result".into()))?;
            s.ty(s.f.values[r].ty)
        };
        let out = |s: &mut Self| -> u32 { s.val(r0.unwrap_or_else(|| ValueId::from_index(0))) };
        let arg_ty = |s: &Self, k: usize| s.f.values[inst.args[k]].ty;

        let simple_float = |opcode: u16| {
            move |s: &mut Self, ty: u32, r: u32, args: &[u32]| s.op_into(opcode, ty, r, args)
        };
        let glsl_float =
            |n: u32| move |s: &mut Self, ty: u32, r: u32, args: &[u32]| s.ext_into(ty, r, n, args);

        match &inst.op {
            Opcode::Const(_)
            | Opcode::Undef
            | Opcode::CreateHandle { .. }
            | Opcode::CreateHandleFromHeap { .. } => {}
            Opcode::FAdd => self.float_op(i, &simple_float(op::F_ADD))?,
            Opcode::FSub => self.float_op(i, &simple_float(op::F_SUB))?,
            Opcode::FMul => self.float_op(i, &simple_float(op::F_MUL))?,
            Opcode::FDiv => self.float_op(i, &simple_float(op::F_DIV))?,
            Opcode::FMin => self.float_op(i, &glsl_float(glsl::N_MIN))?,
            Opcode::FMax => self.float_op(i, &glsl_float(glsl::N_MAX))?,
            Opcode::Fma => self.float_op(i, &glsl_float(glsl::FMA))?,
            Opcode::FRsq => self.float_op(i, &glsl_float(glsl::INVERSE_SQRT))?,
            Opcode::FSqrt => self.float_op(i, &glsl_float(glsl::SQRT))?,
            Opcode::FExp2 => self.float_op(i, &glsl_float(glsl::EXP2))?,
            Opcode::FLog2 => self.float_op(i, &glsl_float(glsl::LOG2))?,
            Opcode::FFloor => self.float_op(i, &glsl_float(glsl::FLOOR))?,
            Opcode::FCeil => self.float_op(i, &glsl_float(glsl::CEIL))?,
            Opcode::FTrunc => self.float_op(i, &glsl_float(glsl::TRUNC))?,
            Opcode::FFract => self.float_op(i, &glsl_float(glsl::FRACT))?,
            Opcode::FRoundEven => self.float_op(i, &glsl_float(glsl::ROUND_EVEN))?,
            Opcode::FAbs => self.float_op(i, &glsl_float(glsl::F_ABS))?,
            Opcode::FSin => self.float_op(i, &glsl_float(glsl::SIN))?,
            Opcode::FCos => self.float_op(i, &glsl_float(glsl::COS))?,
            Opcode::FSaturate => self.float_op(i, &|s: &mut Self, ty, r, args: &[u32]| {
                let (zero, one) = (s.cf32(0.0), s.cf32(1.0));
                s.ext_into(ty, r, glsl::N_CLAMP, &[args[0], zero, one]);
            })?,
            Opcode::FRcp => self.float_op(i, &|s: &mut Self, ty, r, args: &[u32]| {
                let one = s.cf32(1.0);
                s.op_into(op::F_DIV, ty, r, &[one, args[0]]);
            })?,
            Opcode::FMad => self.float_op(i, &|s: &mut Self, ty, r, args: &[u32]| {
                // Unfused: both roundings are kept by NoContraction.
                let p = s.op(op::F_MUL, ty, &[args[0], args[1]]);
                s.b.decorate(p, deco::NO_CONTRACTION, &[]);
                s.op_into(op::F_ADD, ty, r, &[p, args[2]]);
                s.b.decorate(r, deco::NO_CONTRACTION, &[]);
            })?,
            Opcode::FMed3 => self.float_op(i, &|s: &mut Self, ty, r, args: &[u32]| {
                let lo = s.ext(ty, glsl::N_MIN, &[args[0], args[1]]);
                let hi = s.ext(ty, glsl::N_MAX, &[args[0], args[1]]);
                let m = s.ext(ty, glsl::N_MIN, &[hi, args[2]]);
                s.ext_into(ty, r, glsl::N_MAX, &[lo, m]);
            })?,
            Opcode::FMulLegacy => self.float_op(i, &|s: &mut Self, ty, r, args: &[u32]| {
                let bt = s.bool_ty();
                let zero = s.cf32(0.0);
                let p = s.op(op::F_MUL, ty, &[args[0], args[1]]);
                let za = s.op(op::F_ORD_EQUAL, bt, &[args[0], zero]);
                let zb = s.op(op::F_ORD_EQUAL, bt, &[args[1], zero]);
                let z = s.op(op::LOGICAL_OR, bt, &[za, zb]);
                s.op_into(op::SELECT, ty, r, &[z, zero, p]);
            })?,
            Opcode::FFlushDenorm => {
                let ty = rt(self)?;
                let x = a(self, 0);
                let bt = self.bool_ty();
                let ax = self.ext(ty, glsl::F_ABS, &[x]);
                let min = self.cf32(f32::MIN_POSITIVE);
                let small = self.op(op::F_ORD_LESS_THAN, bt, &[ax, min]);
                let zero = self.cf32(0.0);
                let signed_zero = self.op(op::F_MUL, ty, &[x, zero]);
                let o = out(self);
                self.op_into(op::SELECT, ty, o, &[small, signed_zero, x]);
            }
            Opcode::FCvt(rounding) => {
                if *rounding != prism_ir::Rounding::Rte {
                    return unsupported("round-toward-zero float conversion");
                }
                let ty = rt(self)?;
                let (o, x) = (out(self), a(self, 0));
                if arg_ty(self, 0) == self.f.values[r0.unwrap_or(inst.args[0])].ty {
                    self.copy_into(ty, o, x);
                } else {
                    self.op_into(op::F_CONVERT, ty, o, &[x]);
                }
            }
            Opcode::IAdd | Opcode::ISub | Opcode::IMul => {
                let opcode = match inst.op {
                    Opcode::IAdd => op::I_ADD,
                    Opcode::ISub => op::I_SUB,
                    _ => op::I_MUL,
                };
                let ty = rt(self)?;
                let (o, x, y) = (out(self), a(self, 0), a(self, 1));
                self.op_into(opcode, ty, o, &[x, y]);
            }
            Opcode::IMulHiU | Opcode::IMulHiS => {
                let ty = rt(self)?;
                let st = self.b.ty(TypeKey::Struct(vec![ty, ty]));
                let (x, y) = (a(self, 0), a(self, 1));
                let m = self.op(
                    if inst.op == Opcode::IMulHiU {
                        op::U_MUL_EXTENDED
                    } else {
                        op::S_MUL_EXTENDED
                    },
                    st,
                    &[x, y],
                );
                let o = out(self);
                self.op_into(op::COMPOSITE_EXTRACT, ty, o, &[m, 1]);
            }
            Opcode::IMin | Opcode::IMax | Opcode::UMin | Opcode::UMax => {
                let n = match inst.op {
                    Opcode::IMin => glsl::S_MIN,
                    Opcode::IMax => glsl::S_MAX,
                    Opcode::UMin => glsl::U_MIN,
                    _ => glsl::U_MAX,
                };
                let ty = rt(self)?;
                let (o, x, y) = (out(self), a(self, 0), a(self, 1));
                self.ext_into(ty, o, n, &[x, y]);
            }
            Opcode::And | Opcode::Or | Opcode::Xor => {
                let ty = rt(self)?;
                let is_bool = arg_ty(self, 0) == Type::BOOL;
                let opcode = match (&inst.op, is_bool) {
                    (Opcode::And, true) => op::LOGICAL_AND,
                    (Opcode::Or, true) => op::LOGICAL_OR,
                    (Opcode::Xor, true) => op::LOGICAL_NOT_EQUAL,
                    (Opcode::And, false) => op::BITWISE_AND,
                    (Opcode::Or, false) => op::BITWISE_OR,
                    _ => op::BITWISE_XOR,
                };
                let (o, x, y) = (out(self), a(self, 0), a(self, 1));
                self.op_into(opcode, ty, o, &[x, y]);
            }
            Opcode::Not => {
                let ty = rt(self)?;
                let opcode = if arg_ty(self, 0) == Type::BOOL {
                    op::LOGICAL_NOT
                } else {
                    op::NOT
                };
                let (o, x) = (out(self), a(self, 0));
                self.op_into(opcode, ty, o, &[x]);
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                // IR shifts take the amount modulo the bit width; SPIR-V leaves larger shifts undefined.
                let ty = rt(self)?;
                let width = self.f.values[inst.args[0]].ty.bits();
                let (x, y) = (a(self, 0), a(self, 1));
                let mask = self.constant(if width == 64 {
                    ConstValue::U64(63)
                } else {
                    ConstValue::U32(width - 1)
                });
                let amt = self.op(op::BITWISE_AND, ty, &[y, mask]);
                let opcode = match inst.op {
                    Opcode::Shl => op::SHIFT_LEFT_LOGICAL,
                    Opcode::LShr => op::SHIFT_RIGHT_LOGICAL,
                    _ => op::SHIFT_RIGHT_ARITHMETIC,
                };
                let o = out(self);
                self.op_into(opcode, ty, o, &[x, amt]);
            }
            Opcode::IAddCarry | Opcode::ISubBorrow => {
                let ty = rt(self)?;
                let st = self.b.ty(TypeKey::Struct(vec![ty, ty]));
                let bt = self.bool_ty();
                let opcode = if inst.op == Opcode::IAddCarry {
                    op::I_ADD_CARRY
                } else {
                    op::I_SUB_BORROW
                };
                let (x, y) = (a(self, 0), a(self, 1));
                let m = self.op(opcode, st, &[x, y]);
                let mut sum = self.op(op::COMPOSITE_EXTRACT, ty, &[m, 0]);
                let mut carry = self.op(op::COMPOSITE_EXTRACT, ty, &[m, 1]);
                if inst.args.len() == 3 {
                    let cin = a(self, 2);
                    let (one, zero) = (self.cu32(1), self.cu32(0));
                    let cw = self.op(op::SELECT, ty, &[cin, one, zero]);
                    let m2 = self.op(opcode, st, &[sum, cw]);
                    sum = self.op(op::COMPOSITE_EXTRACT, ty, &[m2, 0]);
                    let c2 = self.op(op::COMPOSITE_EXTRACT, ty, &[m2, 1]);
                    carry = self.op(op::BITWISE_OR, ty, &[carry, c2]);
                }
                let (r_sum, r_carry) = (self.val(inst.results[0]), self.val(inst.results[1]));
                self.copy_into(ty, r_sum, sum);
                let zero = self.cu32(0);
                self.op_into(op::I_NOT_EQUAL, bt, r_carry, &[carry, zero]);
            }
            Opcode::UBfe | Opcode::SBfe => {
                let ty = rt(self)?;
                let (x, off, w) = (a(self, 0), a(self, 1), a(self, 2));
                let m31 = self.cu32(31);
                let off = self.op(op::BITWISE_AND, ty, &[off, m31]);
                let w = self.op(op::BITWISE_AND, ty, &[w, m31]);
                let o = out(self);
                self.op_into(
                    if inst.op == Opcode::UBfe {
                        op::BIT_FIELD_U_EXTRACT
                    } else {
                        op::BIT_FIELD_S_EXTRACT
                    },
                    ty,
                    o,
                    &[x, off, w],
                );
            }
            Opcode::Bfi => {
                let ty = rt(self)?;
                let (m, x, y) = (a(self, 0), a(self, 1), a(self, 2));
                let xm = self.op(op::BITWISE_AND, ty, &[x, m]);
                let nm = self.op(op::NOT, ty, &[m]);
                let ym = self.op(op::BITWISE_AND, ty, &[y, nm]);
                let o = out(self);
                self.op_into(op::BITWISE_OR, ty, o, &[xm, ym]);
            }
            Opcode::BitCount | Opcode::BitReverse => {
                let ty = rt(self)?;
                let (o, x) = (out(self), a(self, 0));
                self.op_into(
                    if inst.op == Opcode::BitCount {
                        op::BIT_COUNT
                    } else {
                        op::BIT_REVERSE
                    },
                    ty,
                    o,
                    &[x],
                );
            }
            Opcode::FindLsb => {
                let ty = rt(self)?;
                let (o, x) = (out(self), a(self, 0));
                self.ext_into(ty, o, glsl::FIND_I_LSB, &[x]);
            }
            Opcode::Wqm => {
                // OR together all bits of each nibble, then spread back.
                let ty = rt(self)?;
                let x = a(self, 0);
                let mut acc = x;
                for s in [1u32, 2] {
                    let k = self.cu32(s);
                    let sh = self.op(op::SHIFT_RIGHT_LOGICAL, ty, &[acc, k]);
                    acc = self.op(op::BITWISE_OR, ty, &[acc, sh]);
                }
                let m = self.cu32(0x1111_1111);
                let any = self.op(op::BITWISE_AND, ty, &[acc, m]);
                let f = self.cu32(0xF);
                let o = out(self);
                self.op_into(op::I_MUL, ty, o, &[any, f]);
            }
            Opcode::ICmp(cc) => {
                let bt = self.bool_ty();
                let opcode = match cc {
                    IntCC::Eq => op::I_EQUAL,
                    IntCC::Ne => op::I_NOT_EQUAL,
                    IntCC::Slt => op::S_LESS_THAN,
                    IntCC::Sle => op::S_LESS_THAN_EQUAL,
                    IntCC::Sgt => op::S_GREATER_THAN,
                    IntCC::Sge => op::S_GREATER_THAN_EQUAL,
                    IntCC::Ult => op::U_LESS_THAN,
                    IntCC::Ule => op::U_LESS_THAN_EQUAL,
                    IntCC::Ugt => op::U_GREATER_THAN,
                    IntCC::Uge => op::U_GREATER_THAN_EQUAL,
                };
                let (o, x, y) = (out(self), a(self, 0), a(self, 1));
                self.op_into(opcode, bt, o, &[x, y]);
            }
            Opcode::FCmp(cc) => {
                let bt = self.bool_ty();
                let flags = inst.flags;
                let (x, y) = (self.arg(i, 0, &flags)?, self.arg(i, 1, &flags)?);
                let o = out(self);
                let opcode = match cc {
                    FloatCC::False | FloatCC::True => {
                        let c = self.b.constant_bool(*cc == FloatCC::True);
                        self.op_into(op::LOGICAL_AND, bt, o, &[c, c]);
                        return Ok(());
                    }
                    FloatCC::Uno if x == y => {
                        self.op_into(op::IS_NAN, bt, o, &[x]);
                        return Ok(());
                    }
                    FloatCC::Ord | FloatCC::Uno => {
                        let nx = self.op(op::IS_NAN, bt, &[x]);
                        let ny = self.op(op::IS_NAN, bt, &[y]);
                        if *cc == FloatCC::Uno {
                            self.op_into(op::LOGICAL_OR, bt, o, &[nx, ny]);
                        } else {
                            let any = self.op(op::LOGICAL_OR, bt, &[nx, ny]);
                            self.op_into(op::LOGICAL_NOT, bt, o, &[any]);
                        }
                        return Ok(());
                    }
                    FloatCC::Oeq => op::F_ORD_EQUAL,
                    FloatCC::One => op::F_ORD_NOT_EQUAL,
                    FloatCC::Olt => op::F_ORD_LESS_THAN,
                    FloatCC::Ole => op::F_ORD_LESS_THAN_EQUAL,
                    FloatCC::Ogt => op::F_ORD_GREATER_THAN,
                    FloatCC::Oge => op::F_ORD_GREATER_THAN_EQUAL,
                    FloatCC::Ueq => op::F_UNORD_EQUAL,
                    FloatCC::Une => op::F_UNORD_NOT_EQUAL,
                    FloatCC::Ult => op::F_UNORD_LESS_THAN,
                    FloatCC::Ule => op::F_UNORD_LESS_THAN_EQUAL,
                    FloatCC::Ugt => op::F_UNORD_GREATER_THAN,
                    FloatCC::Uge => op::F_UNORD_GREATER_THAN_EQUAL,
                };
                self.op_into(opcode, bt, o, &[x, y]);
            }
            Opcode::Select => {
                let ty = rt(self)?;
                let (o, c, x, y) = (out(self), a(self, 0), a(self, 1), a(self, 2));
                self.op_into(op::SELECT, ty, o, &[c, x, y]);
            }
            Opcode::Bitcast | Opcode::F2I | Opcode::F2U | Opcode::I2F | Opcode::U2F => {
                let ty = rt(self)?;
                let opcode = match inst.op {
                    Opcode::Bitcast => op::BITCAST,
                    Opcode::F2I => op::CONVERT_F_TO_S,
                    Opcode::F2U => op::CONVERT_F_TO_U,
                    Opcode::I2F => op::CONVERT_S_TO_F,
                    _ => op::CONVERT_U_TO_F,
                };
                let (o, x) = (out(self), a(self, 0));
                if inst.op == Opcode::Bitcast
                    && arg_ty(self, 0) == self.f.values[inst.results[0]].ty
                {
                    self.copy_into(ty, o, x);
                } else {
                    self.op_into(opcode, ty, o, &[x]);
                }
            }
            Opcode::DdxCoarse | Opcode::DdyCoarse | Opcode::DdxFine | Opcode::DdyFine => {
                if self.stage != Stage::Fragment {
                    return unsupported("screen-space derivatives outside a fragment shader");
                }
                self.b.capability(cap::DERIVATIVE_CONTROL);
                let opcode = match inst.op {
                    Opcode::DdxCoarse => op::DPDX_COARSE,
                    Opcode::DdyCoarse => op::DPDY_COARSE,
                    Opcode::DdxFine => op::DPDX_FINE,
                    _ => op::DPDY_FINE,
                };
                let ty = rt(self)?;
                let (o, x) = (out(self), a(self, 0));
                self.op_into(opcode, ty, o, &[x]);
            }
            Opcode::Discard => {
                let c = a(self, 0);
                self.discard(b, c)?;
            }
            Opcode::LoadInput { sig, row, col } => {
                let rty = self.f.values[inst.results[0]].ty;
                let (var, comp) = self.io_var(false, *sig, *row, rty)?;
                let ct = self.ty(comp)?;
                let ptr = self.b.ty(TypeKey::Pointer(storage::INPUT, ct));
                let c = self.cu32(u32::from(*col));
                let p = self.op(op::ACCESS_CHAIN, ptr, &[var, c]);
                let o = out(self);
                if comp == rty {
                    self.op_into(op::LOAD, ct, o, &[p]);
                } else {
                    let l = self.op(op::LOAD, ct, &[p]);
                    let t = self.ty(rty)?;
                    self.op_into(op::BITCAST, t, o, &[l]);
                }
            }
            Opcode::StoreOutput { sig, row, col } => {
                let vty = arg_ty(self, 0);
                let (var, comp) = self.io_var(true, *sig, *row, vty)?;
                let ct = self.ty(comp)?;
                let ptr = self.b.ty(TypeKey::Pointer(storage::OUTPUT, ct));
                let c = self.cu32(u32::from(*col));
                let p = self.op(op::ACCESS_CHAIN, ptr, &[var, c]);
                let mut v = a(self, 0);
                if comp != vty {
                    v = self.op(op::BITCAST, ct, &[v]);
                }
                self.code(op::STORE, vec![p, v]);
            }
            Opcode::CBufferLoad { .. } => {
                let (base, r, _) = self.descriptor_ptr(inst.args[0])?;
                let ptr = self.b.ty(TypeKey::Pointer(storage::UNIFORM, r.inner_ty));
                let zero = self.cu32(0);
                let row = a(self, 1);
                let p = self.op(op::ACCESS_CHAIN, ptr, &[base, zero, row]);
                let v4 = self.op(op::LOAD, r.inner_ty, &[p]);
                for (k, res) in inst.results.iter().enumerate() {
                    let t = self.ty(self.f.values[*res].ty)?;
                    let o = self.val(*res);
                    self.op_into(
                        op::COMPOSITE_EXTRACT,
                        t,
                        o,
                        &[v4, u32::try_from(k).unwrap_or(0)],
                    );
                }
            }
            Opcode::BufferLoad { .. } | Opcode::BufferStore { .. } => {
                let (base, r, _) = self.descriptor_ptr(inst.args[0])?;
                let u = self.u32_ty();
                let ptr = self
                    .b
                    .ty(TypeKey::Pointer(storage::STORAGE_BUFFER, r.inner_ty));
                let (idx, off) = (a(self, 1), a(self, 2));
                let four = self.cu32(4);
                let two = self.cu32(2);
                let e = self.op(op::I_MUL, u, &[idx, four]);
                let w = self.op(op::SHIFT_RIGHT_LOGICAL, u, &[off, two]);
                let first = self.op(op::I_ADD, u, &[e, w]);
                let zero = self.cu32(0);
                for k in 0..4u32 {
                    let kk = self.cu32(k);
                    let at = self.op(op::I_ADD, u, &[first, kk]);
                    let p = self.op(op::ACCESS_CHAIN, ptr, &[base, zero, at]);
                    match inst.op {
                        Opcode::BufferLoad { .. } => {
                            let o = self.val(inst.results[k as usize]);
                            self.op_into(op::LOAD, r.inner_ty, o, &[p]);
                        }
                        Opcode::BufferStore { mask, .. } if mask & (1 << k) != 0 => {
                            let v = a(self, 3 + k as usize);
                            self.code(op::STORE, vec![p, v]);
                        }
                        _ => {}
                    }
                }
                if let Opcode::BufferLoad { .. } = inst.op {
                    let o = self.val(inst.results[4]);
                    self.copy_into(u, o, zero);
                }
            }
            Opcode::Sample { kind, dims } => self.sample(&inst, *kind, *dims)?,
            Opcode::ScalarLoad { dwords, offset } => {
                self.b.capability(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
                let u = self.u32_ty();
                let u64t = self.scalar_ty(ScalarType::U64);
                let (a0, a1) = (a(self, 0), a(self, 1));
                let lo = self.op(op::U_CONVERT, u64t, &[a0]);
                let hi = self.op(op::U_CONVERT, u64t, &[a1]);
                let k32 = self.constant(ConstValue::U64(32));
                let hi = self.op(op::SHIFT_LEFT_LOGICAL, u64t, &[hi, k32]);
                let mut addr = self.op(op::BITWISE_OR, u64t, &[lo, hi]);
                let imm = self.constant(ConstValue::U64(u64::from(*offset)));
                addr = self.op(op::I_ADD, u64t, &[addr, imm]);
                if inst.args.len() == 3 {
                    let a2 = a(self, 2);
                    let s = self.op(op::U_CONVERT, u64t, &[a2]);
                    addr = self.op(op::I_ADD, u64t, &[addr, s]);
                }
                let arr = self.b.unique_runtime_array(u);
                self.b.decorate(arr, deco::ARRAY_STRIDE, &[4]);
                let st = self.b.unique_struct(&[arr]);
                self.b.decorate(st, deco::BLOCK, &[]);
                self.b.member_decorate(st, 0, deco::OFFSET, &[0]);
                let pst = self
                    .b
                    .ty(TypeKey::Pointer(storage::PHYSICAL_STORAGE_BUFFER, st));
                let base = self.op(op::CONVERT_U_TO_PTR, pst, &[addr]);
                let pu = self
                    .b
                    .ty(TypeKey::Pointer(storage::PHYSICAL_STORAGE_BUFFER, u));
                let zero = self.cu32(0);
                for k in 0..u32::from(*dwords) {
                    let kk = self.cu32(k);
                    let p = self.op(op::ACCESS_CHAIN, pu, &[base, zero, kk]);
                    let o = self.val(inst.results[k as usize]);
                    self.op_into(op::LOAD, u, o, &[p, spec::MEMORY_ACCESS_ALIGNED, 4]);
                }
            }
            Opcode::Machine(m) => {
                if !inst.results.is_empty() {
                    return unsupported(format!(
                        "opaque machine operation `{}` with results",
                        m.mnemonic
                    ));
                }
                let (_, trace) = self.abi();
                let lid = self.local_index()?;
                let base = self.trace_base.get(&i).copied().unwrap_or(0);
                let lanes = self.invocations();
                let u = self.u32_ty();
                for k in 0..inst.args.len() {
                    let slot = self.cu32((base + u32::try_from(k).unwrap_or(0)) * lanes);
                    let idx = self.op(op::I_ADD, u, &[slot, lid]);
                    let p = self.abi_word_ptr(trace, idx);
                    let v = a(self, k);
                    let w = self.as_word(v, arg_ty(self, k))?;
                    self.code(op::STORE, vec![p, w]);
                }
            }
            // --- logical wave operations (subgroup size = wave width) -----------------------
            Opcode::Ballot => {
                let exec: Vec<u32> = (1..inst.args.len()).map(|k| a(self, k)).collect();
                let active = self.exec_bit(&exec);
                let bt = self.bool_ty();
                let c = a(self, 0);
                let pred = self.op(op::LOGICAL_AND, bt, &[c, active]);
                let words = self.ballot_words(pred);
                let u = self.u32_ty();
                for (r, w) in inst.results.iter().zip(words) {
                    let o = self.val(*r);
                    self.copy_into(u, o, w);
                }
            }
            Opcode::LaneBit => {
                let words: Vec<u32> = (0..inst.args.len()).map(|k| a(self, k)).collect();
                let bit = self.exec_bit(&words);
                let bt = self.bool_ty();
                let o = out(self);
                self.copy_into(bt, o, bit);
            }
            Opcode::LaneMerge => {
                let n = inst.args.len() - 2;
                let words: Vec<u32> = (0..n).map(|k| a(self, k)).collect();
                let bit = self.exec_bit(&words);
                let ty = rt(self)?;
                let (o, x, y) = (out(self), a(self, n), a(self, n + 1));
                self.op_into(op::SELECT, ty, o, &[bit, x, y]);
            }
            Opcode::ReadLane => {
                let ty = rt(self)?;
                let u = self.u32_ty();
                let m = self.cu32(self.wave_lanes() - 1);
                let a1 = a(self, 1);
                let lane = self.op(op::BITWISE_AND, u, &[a1, m]);
                let (o, v) = (out(self), a(self, 0));
                self.shuffle_into(ty, o, v, lane);
            }
            Opcode::ReadFirstLane => {
                let ty = rt(self)?;
                let u = self.u32_ty();
                let bt = self.bool_ty();
                let zero = self.cu32(0);
                let exec: Vec<u32> = (1..inst.args.len()).map(|k| a(self, k)).collect();
                let mut lane = zero;
                for (k, w) in exec.iter().enumerate().rev() {
                    let any = self.op(op::I_NOT_EQUAL, bt, &[*w, zero]);
                    let first = self.ext(u, glsl::FIND_I_LSB, &[*w]);
                    let base = self.cu32(32 * u32::try_from(k).unwrap_or(0));
                    let at = self.op(op::I_ADD, u, &[first, base]);
                    lane = self.op(op::SELECT, u, &[any, at, lane]);
                }
                let (o, v) = (out(self), a(self, 0));
                self.shuffle_into(ty, o, v, lane);
            }
            Opcode::WriteLane => {
                let ty = rt(self)?;
                let u = self.u32_ty();
                let bt = self.bool_ty();
                let id = self.lane_id();
                let m = self.cu32(self.wave_lanes() - 1);
                let a2 = a(self, 2);
                let lane = self.op(op::BITWISE_AND, u, &[a2, m]);
                let here = self.op(op::I_EQUAL, bt, &[id, lane]);
                let (o, val, old) = (out(self), a(self, 1), a(self, 0));
                self.op_into(op::SELECT, ty, o, &[here, val, old]);
            }
            Opcode::MbcntLo | Opcode::MbcntHi => {
                let u = self.u32_ty();
                let id = self.lane_id();
                let n = if inst.op == Opcode::MbcntLo {
                    id
                } else {
                    // max(id - 32, 0)
                    let bt = self.bool_ty();
                    let k32 = self.cu32(32);
                    let big = self.op(op::U_GREATER_THAN_EQUAL, bt, &[id, k32]);
                    let d = self.op(op::I_SUB, u, &[id, k32]);
                    let zero = self.cu32(0);
                    self.op(op::SELECT, u, &[big, d, zero])
                };
                let below = self.below_mask(n);
                let a0 = a(self, 0);
                let masked = self.op(op::BITWISE_AND, u, &[a0, below]);
                let cnt = self.op(op::BIT_COUNT, u, &[masked]);
                let o = out(self);
                let acc = a(self, 1);
                self.op_into(op::I_ADD, u, o, &[cnt, acc]);
            }
            Opcode::WaveSwizzle { pattern } => {
                let ty = rt(self)?;
                let u = self.u32_ty();
                let id = self.lane_id();
                let p = u32::from(*pattern);
                let m31 = self.cu32(31);
                let j = self.op(op::BITWISE_AND, u, &[id, m31]);
                let src = if p & 0x8000 != 0 {
                    let m3 = self.cu32(3);
                    let q = self.op(op::BITWISE_AND, u, &[j, m3]);
                    let one = self.cu32(1);
                    let sh = self.op(op::SHIFT_LEFT_LOGICAL, u, &[q, one]);
                    let pat = self.cu32(p & 0xFF);
                    let s = self.op(op::SHIFT_RIGHT_LOGICAL, u, &[pat, sh]);
                    let s = self.op(op::BITWISE_AND, u, &[s, m3]);
                    let not3 = self.cu32(!3);
                    let base = self.op(op::BITWISE_AND, u, &[j, not3]);
                    self.op(op::BITWISE_OR, u, &[base, s])
                } else {
                    let (and, or, xor) = (
                        self.cu32(p & 0x1F),
                        self.cu32((p >> 5) & 0x1F),
                        self.cu32((p >> 10) & 0x1F),
                    );
                    let x = self.op(op::BITWISE_AND, u, &[j, and]);
                    let x = self.op(op::BITWISE_OR, u, &[x, or]);
                    self.op(op::BITWISE_XOR, u, &[x, xor])
                };
                let not31 = self.cu32(!31);
                let group = self.op(op::BITWISE_AND, u, &[id, not31]);
                let lane = self.op(op::BITWISE_OR, u, &[group, src]);
                let (o, v) = (out(self), a(self, 0));
                self.shuffle_into(ty, o, v, lane);
            }
            Opcode::WavePermlane16 => {
                let ty = rt(self)?;
                let u = self.u32_ty();
                let bt = self.bool_ty();
                let id = self.lane_id();
                let m15 = self.cu32(15);
                let iv = self.op(op::BITWISE_AND, u, &[id, m15]);
                let k8 = self.cu32(8);
                let low = self.op(op::U_LESS_THAN, bt, &[iv, k8]);
                let (a1, a2) = (a(self, 1), a(self, 2));
                let word = self.op(op::SELECT, u, &[low, a1, a2]);
                let m7 = self.cu32(7);
                let nib = self.op(op::BITWISE_AND, u, &[iv, m7]);
                let two = self.cu32(2);
                let sh = self.op(op::SHIFT_LEFT_LOGICAL, u, &[nib, two]);
                let s = self.op(op::SHIFT_RIGHT_LOGICAL, u, &[word, sh]);
                let s = self.op(op::BITWISE_AND, u, &[s, m15]);
                let not15 = self.cu32(!15);
                let row = self.op(op::BITWISE_AND, u, &[id, not15]);
                let lane = self.op(op::BITWISE_OR, u, &[row, s]);
                let (o, v) = (out(self), a(self, 0));
                self.shuffle_into(ty, o, v, lane);
            }
            Opcode::WaveReduce(r) => {
                let ty = rt(self)?;
                let exec: Vec<u32> = (1..inst.args.len()).map(|k| a(self, k)).collect();
                let active = self.exec_bit(&exec);
                let ident = self.identity(*r);
                let a0 = a(self, 0);
                let v = self.op(op::SELECT, ty, &[active, a0, ident]);
                let o = out(self);
                self.reduce_into(ty, o, *r, v);
            }
            // --- physical subgroup operations -------------------------------------------------------
            Opcode::SgInvocationId => {
                let u = self.u32_ty();
                let id = self.lane_id();
                let o = out(self);
                self.copy_into(u, o, id);
            }
            Opcode::SgBallot => {
                let pred = a(self, 0);
                let words = self.ballot_words(pred);
                let u = self.u32_ty();
                for (r, w) in inst.results.iter().zip(words) {
                    let o = self.val(*r);
                    self.copy_into(u, o, w);
                }
            }
            Opcode::SgShuffle => {
                let ty = rt(self)?;
                let (o, v, l) = (out(self), a(self, 0), a(self, 1));
                self.shuffle_into(ty, o, v, l);
            }
            Opcode::SgReduce(r) => {
                let ty = rt(self)?;
                let (o, v) = (out(self), a(self, 0));
                self.reduce_into(ty, o, *r, v);
            }
        }
        Ok(())
    }

    fn sample(&mut self, inst: &prism_ir::InstData, kind: SampleKind, dims: u8) -> R<()> {
        let d = usize::from(dims);
        if kind.uses_implicit_derivatives() && self.stage != Stage::Fragment {
            return unsupported("implicit-LOD sampling outside a fragment shader");
        }
        let (tex_ptr, tex, nu) = self.descriptor_ptr(inst.args[0])?;
        let (smp_ptr, smp, _) = self.descriptor_ptr(inst.args[1])?;
        let img = self.op(op::LOAD, tex.elem_ty, &[tex_ptr]);
        let sampler = self.op(op::LOAD, smp.elem_ty, &[smp_ptr]);
        let si_ty = self.b.ty(TypeKey::SampledImage(tex.elem_ty));
        let si = self.op(op::SAMPLED_IMAGE, si_ty, &[img, sampler]);
        if nu {
            self.b.decorate(img, deco::NON_UNIFORM, &[]);
            self.b.decorate(si, deco::NON_UNIFORM, &[]);
        }
        let f = self.f32_ty();
        let vec = |s: &mut Self, ids: &[u32]| -> u32 {
            if ids.len() == 1 {
                ids[0]
            } else {
                let t =
                    s.b.ty(TypeKey::Vector(f, u32::try_from(ids.len()).unwrap_or(2)));
                s.op(op::COMPOSITE_CONSTRUCT, t, ids)
            }
        };
        let args: Vec<u32> = inst.args.iter().map(|v| self.val(*v)).collect();
        let coord = vec(self, &args[2..2 + d]);
        let extra = &args[2 + d..];
        let v4 = self.b.ty(TypeKey::Vector(f, 4));
        let sampled = match kind {
            SampleKind::Implicit => self.op(op::IMAGE_SAMPLE_IMPLICIT_LOD, v4, &[si, coord]),
            SampleKind::Bias => self.op(
                op::IMAGE_SAMPLE_IMPLICIT_LOD,
                v4,
                &[si, coord, image_operand::BIAS, extra[0]],
            ),
            SampleKind::Level => self.op(
                op::IMAGE_SAMPLE_EXPLICIT_LOD,
                v4,
                &[si, coord, image_operand::LOD, extra[0]],
            ),
            SampleKind::Grad => {
                let dx = vec(self, &extra[..d]);
                let dy = vec(self, &extra[d..2 * d]);
                self.op(
                    op::IMAGE_SAMPLE_EXPLICIT_LOD,
                    v4,
                    &[si, coord, image_operand::GRAD, dx, dy],
                )
            }
            SampleKind::Cmp | SampleKind::CmpLevelZero | SampleKind::CmpGrad => {
                return unsupported("depth-compare sampling")
            }
        };
        if nu {
            self.b.decorate(sampled, deco::NON_UNIFORM, &[]);
        }
        for (k, r) in inst.results.iter().take(4).enumerate() {
            let o = self.val(*r);
            self.op_into(
                op::COMPOSITE_EXTRACT,
                f,
                o,
                &[sampled, u32::try_from(k).unwrap_or(0)],
            );
        }
        let u = self.u32_ty();
        let zero = self.cu32(0);
        let o = self.val(inst.results[4]);
        self.copy_into(u, o, zero);
        Ok(())
    }

    /// `if (cond) demote;` — splits the current SPIR-V block.
    fn discard(&mut self, b: BlockId, cond: u32) -> R<()> {
        if self.stage != Stage::Fragment {
            return unsupported("discard outside a fragment shader");
        }
        self.b.capability(cap::DEMOTE_TO_HELPER_INVOCATION);
        let (then_l, merge_l) = (self.b.id(), self.b.id());
        self.code(op::SELECTION_MERGE, vec![merge_l, 0]);
        self.code(op::BRANCH_CONDITIONAL, vec![cond, then_l, merge_l]);
        self.code(op::LABEL, vec![then_l]);
        self.code(op::DEMOTE_TO_HELPER_INVOCATION, Vec::new());
        self.code(op::BRANCH, vec![merge_l]);
        self.code(op::LABEL, vec![merge_l]);
        self.exit_labels[b.index()] = merge_l;
        Ok(())
    }
}

/// Lowers `f` to a SPIR-V 1.6 module.
///
/// # Errors
/// See [`EmitError`].
#[allow(clippy::too_many_lines)] // module-level orchestration
pub fn emit(f: &Function, opts: &SpirvOptions) -> Result<SpirvModule, EmitError> {
    let mut g = f.clone();
    structurize::prepare(&mut g).map_err(EmitError::Structure)?;
    dead_code_elimination(&mut g);
    verify(&g).map_err(EmitError::Ir)?;
    let s = structure::analyze(&g);

    let mut e = Emitter {
        f: &g,
        b: Builder::new(),
        body: Vec::new(),
        ids: BTreeMap::new(),
        labels: Vec::new(),
        exit_labels: Vec::new(),
        glsl: 0,
        stage: opts.stage,
        resources: BTreeMap::new(),
        handles: BTreeMap::new(),
        inputs: BTreeMap::new(),
        outputs: BTreeMap::new(),
        interface: Vec::new(),
        bindings: Vec::new(),
        diags: Vec::new(),
        subgroup_id_var: None,
        local_index_var: None,
        abi: None,
        trace_base: BTreeMap::new(),
        pending_phis: Vec::new(),
    };
    e.b.capability(cap::SHADER);
    e.glsl = e.b.import("GLSL.std.450");
    let uses_bda = g
        .placed_insts()
        .any(|(_, i)| matches!(g.insts[i].op, Opcode::ScalarLoad { .. }));
    e.b.memory_model(
        if uses_bda {
            model::ADDRESSING_PHYSICAL_STORAGE_BUFFER_64
        } else {
            model::ADDRESSING_LOGICAL
        },
        model::MEMORY_GLSL450,
    );

    // Constants, undefs and the trace layout.
    let mut next_trace = 0u32;
    for (_, i) in g.placed_insts() {
        let inst = &g.insts[i];
        match inst.op {
            Opcode::Const(c) => {
                let id = e.constant(c);
                e.ids.insert(inst.results[0], id);
            }
            Opcode::Undef => {
                let t = e.ty(g.values[inst.results[0]].ty)?;
                let id = e.b.id();
                e.b.global(Instruction::new(op::UNDEF, vec![t, id]));
                e.ids.insert(inst.results[0], id);
            }
            Opcode::Machine(_) => {
                e.trace_base.insert(i, next_trace);
                next_trace += u32::try_from(inst.args.len()).unwrap_or(0);
            }
            _ => {}
        }
    }
    e.plan_resources()?;

    let order: Vec<BlockId> = s
        .dom
        .rpo()
        .iter()
        .map(|&i| BlockId::from_index(i))
        .collect();
    for _ in 0..g.blocks.len() {
        let l = e.b.id();
        e.labels.push(l);
    }
    e.exit_labels.clone_from(&e.labels);

    let void = e.b.ty(TypeKey::Void);
    let fn_ty = e.b.ty(TypeKey::Function(void, Vec::new()));
    let func = e.b.id();
    e.code(op::FUNCTION, vec![void, func, 0, fn_ty]);

    let mut synth_merges = Vec::new();
    for &b in &order {
        let label = e.labels[b.index()];
        e.code(op::LABEL, vec![label]);
        // Phis (operands patched once every predecessor's exit label is known).
        let params = g.blocks[b].params.clone();
        for p in params {
            let t = e.ty(g.values[p].ty)?;
            let id = e.val(p);
            e.pending_phis.push((e.body.len(), b, vec![p]));
            e.code(op::PHI, vec![t, id]);
        }
        if b == g.entry {
            e.load_params()?;
        }
        let insts = g.blocks[b].insts.clone();
        let is_loop_header = s.loops.iter().any(|l| l.header == b);
        for i in insts {
            if g.insts[i].op == Opcode::Discard && is_loop_header {
                return unsupported("discard inside a loop header block");
            }
            e.inst(b, i)?;
        }
        // Merge instruction and terminator.
        let term = g.blocks[b]
            .terminator
            .clone()
            .ok_or_else(|| EmitError::Unsupported(format!("{b} has no terminator")))?;
        if let Some(l) = s.loops.iter().find(|l| l.header == b) {
            let merge = l
                .merge
                .ok_or_else(|| EmitError::Unsupported("loop without a single exit".into()))?;
            let latch = *l
                .latches
                .first()
                .ok_or_else(|| EmitError::Unsupported("loop without a latch".into()))?;
            let (ml, cl) = (e.labels[merge.index()], e.labels[latch.index()]);
            e.code(op::LOOP_MERGE, vec![ml, cl, 0]);
        } else if let Some(sel) = s.selections.iter().find(|x| x.header == b) {
            let ml = match sel.merge {
                Some(m) => e.labels[m.index()],
                None => {
                    let l = e.b.id();
                    synth_merges.push(l);
                    l
                }
            };
            e.code(op::SELECTION_MERGE, vec![ml, 0]);
        }
        match term {
            Terminator::Return => e.code(op::RETURN, Vec::new()),
            Terminator::Unreachable => e.code(op::UNREACHABLE, Vec::new()),
            Terminator::Br(c) => {
                let l = e.labels[c.block.index()];
                e.code(op::BRANCH, vec![l]);
            }
            Terminator::BrIf {
                cond,
                then_dest,
                else_dest,
                ..
            } => {
                if then_dest.block == else_dest.block {
                    if then_dest.args != else_dest.args {
                        return unsupported(
                            "both branch edges target one block with different arguments",
                        );
                    }
                    let l = e.labels[then_dest.block.index()];
                    e.code(op::BRANCH, vec![l]);
                } else {
                    let c = e.val(cond);
                    let (t, f2) = (
                        e.labels[then_dest.block.index()],
                        e.labels[else_dest.block.index()],
                    );
                    e.code(op::BRANCH_CONDITIONAL, vec![c, t, f2]);
                }
            }
        }
    }
    for l in synth_merges {
        e.code(op::LABEL, vec![l]);
        e.code(op::UNREACHABLE, Vec::new());
    }
    e.code(op::FUNCTION_END, Vec::new());

    // Patch phi operands: one (value, parent exit label) pair per distinct predecessor.
    let reachable: Vec<bool> = (0..g.blocks.len()).map(|b| s.dom.is_reachable(b)).collect();
    let phis = core::mem::take(&mut e.pending_phis);
    for (at, b, params) in phis {
        let p = params[0];
        let k = match g.values[p].def {
            ValueDef::BlockParam(_, k) => k as usize,
            _ => continue,
        };
        let mut seen = Vec::new();
        let mut ops = Vec::new();
        for (pred, data) in g.blocks.iter() {
            if !reachable[pred.index()] || seen.contains(&pred) {
                continue;
            }
            let Some(t) = &data.terminator else { continue };
            let Some(d) = t.dests().into_iter().find(|d| d.block == b) else {
                continue;
            };
            seen.push(pred);
            let v = e.val(d.args[k]);
            ops.push(v);
            ops.push(e.exit_labels[pred.index()]);
        }
        e.body[at].operands.extend(ops);
    }

    // Entry point, execution modes, float controls.
    let (exec_model, _) = match opts.stage {
        Stage::Fragment => (model::EXEC_FRAGMENT, ()),
        Stage::Compute { .. } => (model::EXEC_GL_COMPUTE, ()),
    };
    let mut interface = e.interface.clone();
    interface.sort_unstable();
    interface.dedup();
    e.b.entry_point(exec_model, func, &opts.entry_point, &interface);
    match opts.stage {
        Stage::Fragment => e.b.execution_mode(func, mode::ORIGIN_UPPER_LEFT, &[]),
        Stage::Compute { local_size } => e.b.execution_mode(func, mode::LOCAL_SIZE, &local_size),
    }
    for (m, width) in [(g.float_mode.f32, 32), (g.float_mode.f16, 16)] {
        match m {
            DenormMode::Any => {}
            DenormMode::FlushToZero => {
                e.b.capability(cap::DENORM_FLUSH_TO_ZERO);
                e.b.execution_mode(func, mode::DENORM_FLUSH_TO_ZERO, &[width]);
            }
            DenormMode::Preserve => {
                e.b.capability(cap::DENORM_PRESERVE);
                e.b.execution_mode(func, mode::DENORM_PRESERVE, &[width]);
            }
        }
    }
    e.b.name(func, &opts.entry_point);
    if e.subgroup_id_var.is_some() {
        e.diags.push(Diagnostic::new(
            "I-SPV-SUBGROUP-SIZE",
            Severity::Info,
            None,
            format!(
                "wave operations assume requiredSubgroupSize = {} (VK_EXT_subgroup_size_control)",
                g.wave.lanes()
            ),
        ));
    }
    if e.abi.is_some() {
        e.diags.push(Diagnostic::new(
            "I-SPV-ABI",
            Severity::Info,
            None,
            "live-in registers are read from set 1 binding 0 and opaque side effects traced to set 1 binding 1 (PrismIR register ABI v0)",
        ));
    }

    let body = core::mem::take(&mut e.body);
    for inst in body {
        e.b.code(inst);
    }
    let Emitter {
        b, bindings, diags, ..
    } = e;
    let words = b.finish();
    super::verify::verify(&words).map_err(EmitError::Spirv)?;
    Ok(SpirvModule {
        words,
        bindings,
        diagnostics: diags,
    })
}
