// SPDX-License-Identifier: GPL-3.0-or-later
//! SPIR-V module builder: id allocation, type/constant interning and the
//! logical-layout section order of `SPIRV-1.6` §2.4.
// SPEC: SPIRV-1.6, §2.3 "Physical Layout of a SPIR-V Module and Instruction"; §2.4 "Logical Layout of a Module" (unverified section no.).

use std::collections::{BTreeMap, BTreeSet};

use super::spec::{op, MAGIC, VERSION_1_6};

/// One instruction: opcode plus operand words (the word-count/opcode word is added on emission).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instruction {
    /// Opcode.
    pub opcode: u16,
    /// Operand words.
    pub operands: Vec<u32>,
}

impl Instruction {
    /// Creates an instruction.
    #[must_use]
    pub fn new(opcode: u16, operands: Vec<u32>) -> Self {
        Self { opcode, operands }
    }

    fn encode(&self, out: &mut Vec<u32>) {
        let count = u32::try_from(self.operands.len() + 1).unwrap_or(u32::MAX);
        out.push((count << 16) | u32::from(self.opcode));
        out.extend_from_slice(&self.operands);
    }
}

/// Encodes a string as nul-terminated, zero-padded little-endian words.
#[must_use]
pub fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Interned type keys.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TypeKey {
    /// `void`.
    Void,
    /// `bool`.
    Bool,
    /// Integer `(width, signed)`.
    Int(u32, bool),
    /// Float of a width.
    Float(u32),
    /// Vector `(element, count)`.
    Vector(u32, u32),
    /// Pointer `(storage class, pointee)`.
    Pointer(u32, u32),
    /// Function `(return, params)`.
    Function(u32, Vec<u32>),
    /// Runtime array of an element type.
    RuntimeArray(u32),
    /// Sized array `(element, length constant id)`.
    Array(u32, u32),
    /// Image `(sampled type, dim, depth, arrayed, ms, sampled, format)`.
    Image(u32, u32, u32, u32, u32, u32, u32),
    /// Sampler.
    Sampler,
    /// Sampled image of an image type.
    SampledImage(u32),
    /// Plain (non-block) struct of members.
    Struct(Vec<u32>),
}

/// Accumulates one module.
#[derive(Debug, Default)]
pub struct Builder {
    next_id: u32,
    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<String>,
    ext_imports: Vec<Instruction>,
    memory_model: Option<(u32, u32)>,
    entry_points: Vec<Instruction>,
    execution_modes: Vec<Instruction>,
    debug: Vec<Instruction>,
    annotations: Vec<Instruction>,
    globals: Vec<Instruction>,
    functions: Vec<Instruction>,
    types: BTreeMap<TypeKey, u32>,
    constants: BTreeMap<(u32, Vec<u32>), u32>,
    bools: BTreeMap<bool, u32>,
    decorations: BTreeSet<Vec<u32>>,
}

impl Builder {
    /// Creates an empty module.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: 1,
            ..Self::default()
        }
    }

    /// Allocates a fresh id.
    pub fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Declares a capability.
    pub fn capability(&mut self, cap: u32) {
        self.capabilities.insert(cap);
    }

    /// Declares an extension.
    pub fn extension(&mut self, name: &str) {
        self.extensions.insert(name.to_owned());
    }

    /// Imports an extended instruction set and returns its id.
    pub fn import(&mut self, name: &str) -> u32 {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend(string_words(name));
        self.ext_imports
            .push(Instruction::new(op::EXT_INST_IMPORT, ops));
        id
    }

    /// Sets the addressing and memory model.
    pub fn memory_model(&mut self, addressing: u32, memory: u32) {
        self.memory_model = Some((addressing, memory));
    }

    /// Adds an entry point.
    pub fn entry_point(&mut self, model: u32, function: u32, name: &str, interface: &[u32]) {
        let mut ops = vec![model, function];
        ops.extend(string_words(name));
        ops.extend_from_slice(interface);
        self.entry_points
            .push(Instruction::new(op::ENTRY_POINT, ops));
    }

    /// Adds an execution mode.
    pub fn execution_mode(&mut self, function: u32, mode: u32, literals: &[u32]) {
        let mut ops = vec![function, mode];
        ops.extend_from_slice(literals);
        self.execution_modes
            .push(Instruction::new(op::EXECUTION_MODE, ops));
    }

    /// Adds an `OpName`.
    pub fn name(&mut self, target: u32, name: &str) {
        let mut ops = vec![target];
        ops.extend(string_words(name));
        self.debug.push(Instruction::new(op::NAME, ops));
    }

    /// Adds an `OpDecorate` (deduplicated).
    pub fn decorate(&mut self, target: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![target, decoration];
        ops.extend_from_slice(literals);
        if self.decorations.insert(ops.clone()) {
            self.annotations.push(Instruction::new(op::DECORATE, ops));
        }
    }

    /// Adds an `OpMemberDecorate`.
    pub fn member_decorate(&mut self, target: u32, member: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![target, member, decoration];
        ops.extend_from_slice(literals);
        self.annotations
            .push(Instruction::new(op::MEMBER_DECORATE, ops));
    }

    /// Interns a type.
    pub fn ty(&mut self, key: TypeKey) -> u32 {
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = self.id();
        let (opcode, ops) = match &key {
            TypeKey::Void => (op::TYPE_VOID, vec![id]),
            TypeKey::Bool => (op::TYPE_BOOL, vec![id]),
            TypeKey::Int(w, s) => (op::TYPE_INT, vec![id, *w, u32::from(*s)]),
            TypeKey::Float(w) => (op::TYPE_FLOAT, vec![id, *w]),
            TypeKey::Vector(e, n) => (op::TYPE_VECTOR, vec![id, *e, *n]),
            TypeKey::Pointer(sc, p) => (op::TYPE_POINTER, vec![id, *sc, *p]),
            TypeKey::Function(r, ps) => {
                let mut v = vec![id, *r];
                v.extend_from_slice(ps);
                (op::TYPE_FUNCTION, v)
            }
            TypeKey::RuntimeArray(e) => (op::TYPE_RUNTIME_ARRAY, vec![id, *e]),
            TypeKey::Array(e, len) => (op::TYPE_ARRAY, vec![id, *e, *len]),
            TypeKey::Image(t, dim, depth, arr, ms, sampled, fmt) => (
                op::TYPE_IMAGE,
                vec![id, *t, *dim, *depth, *arr, *ms, *sampled, *fmt],
            ),
            TypeKey::Sampler => (op::TYPE_SAMPLER, vec![id]),
            TypeKey::SampledImage(i) => (op::TYPE_SAMPLED_IMAGE, vec![id, *i]),
            TypeKey::Struct(ms) => {
                let mut v = vec![id];
                v.extend_from_slice(ms);
                (op::TYPE_STRUCT, v)
            }
        };
        self.globals.push(Instruction::new(opcode, ops));
        self.types.insert(key, id);
        id
    }

    /// A struct that is never shared (it carries its own decorations, e.g. `Block`).
    pub fn unique_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.id();
        let mut v = vec![id];
        v.extend_from_slice(members);
        self.globals.push(Instruction::new(op::TYPE_STRUCT, v));
        id
    }

    /// A runtime array that is never shared (it carries its own `ArrayStride`).
    pub fn unique_runtime_array(&mut self, elem: u32) -> u32 {
        let id = self.id();
        self.globals
            .push(Instruction::new(op::TYPE_RUNTIME_ARRAY, vec![id, elem]));
        id
    }

    /// A sized array that is never shared.
    pub fn unique_array(&mut self, elem: u32, len_const: u32) -> u32 {
        let id = self.id();
        self.globals
            .push(Instruction::new(op::TYPE_ARRAY, vec![id, elem, len_const]));
        id
    }

    /// Interns `OpConstant ty words…`.
    pub fn constant(&mut self, ty: u32, words: &[u32]) -> u32 {
        if let Some(&id) = self.constants.get(&(ty, words.to_vec())) {
            return id;
        }
        let id = self.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(words);
        self.globals.push(Instruction::new(op::CONSTANT, ops));
        self.constants.insert((ty, words.to_vec()), id);
        id
    }

    /// Interns a boolean constant.
    pub fn constant_bool(&mut self, value: bool) -> u32 {
        if let Some(&id) = self.bools.get(&value) {
            return id;
        }
        let ty = self.ty(TypeKey::Bool);
        let id = self.id();
        self.globals.push(Instruction::new(
            if value {
                op::CONSTANT_TRUE
            } else {
                op::CONSTANT_FALSE
            },
            vec![ty, id],
        ));
        self.bools.insert(value, id);
        id
    }

    /// Appends to the types/constants/global-variables section.
    pub fn global(&mut self, inst: Instruction) {
        self.globals.push(inst);
    }

    /// Appends to the function section.
    pub fn code(&mut self, inst: Instruction) {
        self.functions.push(inst);
    }

    /// Serialises the module.
    #[must_use]
    pub fn finish(self) -> Vec<u32> {
        let mut out = vec![MAGIC, VERSION_1_6, 0, self.next_id, 0];
        for c in &self.capabilities {
            Instruction::new(op::CAPABILITY, vec![*c]).encode(&mut out);
        }
        for e in &self.extensions {
            Instruction::new(op::EXTENSION, string_words(e)).encode(&mut out);
        }
        for i in &self.ext_imports {
            i.encode(&mut out);
        }
        if let Some((a, m)) = self.memory_model {
            Instruction::new(op::MEMORY_MODEL, vec![a, m]).encode(&mut out);
        }
        for section in [
            &self.entry_points,
            &self.execution_modes,
            &self.debug,
            &self.annotations,
            &self.globals,
            &self.functions,
        ] {
            for i in section {
                i.encode(&mut out);
            }
        }
        out
    }
}

/// Words → little-endian bytes (`.spv` file contents).
#[must_use]
pub fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
