// SPDX-License-Identifier: GPL-3.0-or-later
//! Structural summary of an LLVM 3.7-era module as used by DXIL.
//!
//! Milestone 1 reads identification, triple, data layout, the type table,
//! global values and their names, and counts function bodies and
//! instruction records. Lifting `dx.op.*` calls into `prism-ir` is Milestone 2.
// SPEC: DXIL, §"LLVM Bitcode version" — DXIL uses LLVM 3.7 bitcode (unverified section no.).

use core::fmt::{self, Write as _};
use std::collections::BTreeMap;

use super::bitstream::{Bitstream, Block, Record};

/// LLVM block ids.
pub mod block_id {
    /// `MODULE_BLOCK`.
    pub const MODULE: u32 = 8;
    /// `PARAMATTR_BLOCK`.
    pub const PARAMATTR: u32 = 9;
    /// `CONSTANTS_BLOCK`.
    pub const CONSTANTS: u32 = 11;
    /// `FUNCTION_BLOCK`.
    pub const FUNCTION: u32 = 12;
    /// `IDENTIFICATION_BLOCK`.
    pub const IDENTIFICATION: u32 = 13;
    /// `VALUE_SYMTAB_BLOCK`.
    pub const VALUE_SYMTAB: u32 = 14;
    /// `METADATA_BLOCK`.
    pub const METADATA: u32 = 15;
    /// `TYPE_BLOCK_NEW`.
    pub const TYPE_NEW: u32 = 17;
}

/// A type table entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeDesc {
    /// `void`.
    Void,
    /// `half`.
    Half,
    /// `float`.
    Float,
    /// `double`.
    Double,
    /// `label`.
    Label,
    /// `metadata`.
    Metadata,
    /// `iN`.
    Int(u64),
    /// Pointer to a type id in an address space.
    Pointer {
        /// Pointee type id.
        pointee: u64,
        /// Address space.
        addr_space: u64,
    },
    /// `[n x T]`.
    Array(u64, u64),
    /// `<n x T>`.
    Vector(u64, u64),
    /// Struct (named or literal).
    Struct {
        /// Name, if named.
        name: Option<String>,
        /// Element type ids.
        elems: Vec<u64>,
    },
    /// Opaque struct.
    Opaque(Option<String>),
    /// Function type.
    Function {
        /// Return type id.
        ret: u64,
        /// Parameter type ids.
        params: Vec<u64>,
    },
    /// Unrecognised record code.
    Unknown(u32),
}

/// A function declaration or definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionDecl {
    /// Name from the value symbol table, if present.
    pub name: Option<String>,
    /// Function type id.
    pub type_id: u64,
    /// `true` for declarations (no body).
    pub is_proto: bool,
    /// Module-level value id.
    pub value_id: u64,
}

/// Summary of one function body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionBody {
    /// Declared basic block count.
    pub blocks: u64,
    /// Instruction records.
    pub instructions: usize,
}

/// Module summary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModuleSummary {
    /// Producer string from the identification block.
    pub producer: Option<String>,
    /// Target triple.
    pub triple: Option<String>,
    /// Data layout.
    pub datalayout: Option<String>,
    /// Module version record.
    pub version: Option<u64>,
    /// Type table.
    pub types: Vec<TypeDesc>,
    /// Global variable count.
    pub globals: usize,
    /// Functions in value-id order.
    pub functions: Vec<FunctionDecl>,
    /// Function bodies in order.
    pub bodies: Vec<FunctionBody>,
    /// Metadata block count.
    pub metadata_blocks: usize,
}

/// Module structure error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleError(pub String);

impl fmt::Display for ModuleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LLVM module: {}", self.0)
    }
}

impl std::error::Error for ModuleError {}

fn parse_types(block: &Block) -> Vec<TypeDesc> {
    let mut out = Vec::new();
    let mut pending_name: Option<String> = None;
    for r in &block.records {
        let op = |i: usize| r.ops.get(i).copied().unwrap_or(0);
        let t = match r.code {
            1 => continue, // NUMENTRY
            2 => TypeDesc::Void,
            3 => TypeDesc::Float,
            4 => TypeDesc::Double,
            5 => TypeDesc::Label,
            6 => TypeDesc::Opaque(pending_name.take()),
            7 => TypeDesc::Int(op(0)),
            8 => TypeDesc::Pointer {
                pointee: op(0),
                addr_space: op(1),
            },
            10 => TypeDesc::Half,
            11 => TypeDesc::Array(op(0), op(1)),
            12 => TypeDesc::Vector(op(0), op(1)),
            16 => TypeDesc::Metadata,
            18 => TypeDesc::Struct {
                name: None,
                elems: r.ops.iter().skip(1).copied().collect(),
            },
            19 => {
                pending_name = Some(r.string_from(0));
                continue;
            }
            20 => TypeDesc::Struct {
                name: pending_name.take(),
                elems: r.ops.iter().skip(1).copied().collect(),
            },
            21 => TypeDesc::Function {
                ret: op(1),
                params: r.ops.iter().skip(2).copied().collect(),
            },
            other => TypeDesc::Unknown(other),
        };
        out.push(t);
    }
    out
}

fn vst_names(block: &Block) -> BTreeMap<u64, String> {
    let mut names = BTreeMap::new();
    for r in &block.records {
        match r.code {
            1 => {
                if let Some(&id) = r.ops.first() {
                    names.insert(id, r.string_from(1));
                }
            }
            3 => {
                if let Some(&id) = r.ops.first() {
                    names.insert(id, r.string_from(2));
                }
            }
            _ => {}
        }
    }
    names
}

fn text(r: &Record) -> String {
    r.string_from(0)
}

/// Summarises a parsed bitcode stream.
///
/// # Errors
/// Fails if there is no `MODULE_BLOCK`.
pub fn summarize(stream: &Bitstream) -> Result<ModuleSummary, ModuleError> {
    let mut s = ModuleSummary::default();
    if let Some(id) = stream.top(block_id::IDENTIFICATION).next() {
        s.producer = id.records_with(1).next().map(text);
    }
    let module = stream
        .top(block_id::MODULE)
        .next()
        .ok_or_else(|| ModuleError("no MODULE_BLOCK".into()))?;
    s.version = module
        .records_with(1)
        .next()
        .and_then(|r| r.ops.first().copied());
    s.triple = module.records_with(2).next().map(text);
    s.datalayout = module.records_with(3).next().map(text);
    if let Some(types) = module.children(block_id::TYPE_NEW).next() {
        s.types = parse_types(types);
    }
    // Module-level value ids are assigned in record order to GLOBALVAR (7), FUNCTION (8) and ALIAS (9/14).
    let mut value_id = 0u64;
    for r in &module.records {
        match r.code {
            7 => {
                s.globals += 1;
                value_id += 1;
            }
            8 => {
                s.functions.push(FunctionDecl {
                    name: None,
                    type_id: r.ops.first().copied().unwrap_or(0),
                    is_proto: r.ops.get(2).copied().unwrap_or(0) != 0,
                    value_id,
                });
                value_id += 1;
            }
            9 | 14 => value_id += 1,
            _ => {}
        }
    }
    let names: BTreeMap<u64, String> = module
        .children(block_id::VALUE_SYMTAB)
        .flat_map(|b| vst_names(b).into_iter())
        .collect();
    for f in &mut s.functions {
        f.name = names.get(&f.value_id).cloned();
    }
    for body in module.children(block_id::FUNCTION) {
        let blocks = body
            .records_with(1)
            .next()
            .and_then(|r| r.ops.first().copied())
            .unwrap_or(0);
        let instructions = body.records.iter().filter(|r| r.code != 1).count();
        s.bodies.push(FunctionBody {
            blocks,
            instructions,
        });
    }
    s.metadata_blocks = module.children(block_id::METADATA).count();
    Ok(s)
}

impl ModuleSummary {
    /// Renders a type id as LLVM-like text (bounded depth; recursive structs print by name).
    #[must_use]
    pub fn type_name(&self, id: u64) -> String {
        self.type_name_depth(id, 0)
    }

    fn type_name_depth(&self, id: u64, depth: usize) -> String {
        if depth > 8 {
            return "…".into();
        }
        let Some(t) = usize::try_from(id).ok().and_then(|i| self.types.get(i)) else {
            return format!("<type {id}>");
        };
        let sub = |x: u64| self.type_name_depth(x, depth + 1);
        match t {
            TypeDesc::Void => "void".into(),
            TypeDesc::Half => "half".into(),
            TypeDesc::Float => "float".into(),
            TypeDesc::Double => "double".into(),
            TypeDesc::Label => "label".into(),
            TypeDesc::Metadata => "metadata".into(),
            TypeDesc::Int(w) => format!("i{w}"),
            TypeDesc::Pointer {
                pointee,
                addr_space: 0,
            } => format!("{}*", sub(*pointee)),
            TypeDesc::Pointer {
                pointee,
                addr_space,
            } => format!("{} addrspace({addr_space})*", sub(*pointee)),
            TypeDesc::Array(n, e) => format!("[{n} x {}]", sub(*e)),
            TypeDesc::Vector(n, e) => format!("<{n} x {}>", sub(*e)),
            TypeDesc::Struct { name: Some(n), .. } | TypeDesc::Opaque(Some(n)) => format!("%{n}"),
            TypeDesc::Opaque(None) => "opaque".into(),
            TypeDesc::Struct { name: None, elems } => format!(
                "{{ {} }}",
                elems.iter().map(|&e| sub(e)).collect::<Vec<_>>().join(", ")
            ),
            TypeDesc::Function { ret, params } => format!(
                "{} ({})",
                sub(*ret),
                params
                    .iter()
                    .map(|&p| sub(p))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            TypeDesc::Unknown(c) => format!("<type code {c}>"),
        }
    }

    /// Declarations whose name starts with `dx.op.` (DXIL intrinsics), sorted.
    #[must_use]
    pub fn dx_ops(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self
            .functions
            .iter()
            .filter_map(|f| f.name.as_deref())
            .filter(|n| n.starts_with("dx.op."))
            .collect();
        v.sort_unstable();
        v
    }

    /// Human-readable report.
    #[must_use]
    pub fn report(&self) -> String {
        let mut out = String::new();
        let opt = |o: &Option<String>| o.clone().unwrap_or_else(|| "<none>".into());
        let _ = writeln!(out, "producer:    {}", opt(&self.producer));
        let _ = writeln!(out, "triple:      {}", opt(&self.triple));
        let _ = writeln!(out, "datalayout:  {}", opt(&self.datalayout));
        let _ = writeln!(out, "types:       {}", self.types.len());
        let _ = writeln!(out, "globals:     {}", self.globals);
        let _ = writeln!(
            out,
            "functions:   {} ({} with bodies)",
            self.functions.len(),
            self.bodies.len()
        );
        for f in &self.functions {
            let _ = writeln!(
                out,
                "  {} @{} : {}",
                if f.is_proto { "declare" } else { "define " },
                f.name.as_deref().unwrap_or("<unnamed>"),
                self.type_name(f.type_id)
            );
        }
        for (i, b) in self.bodies.iter().enumerate() {
            let _ = writeln!(
                out,
                "body #{i}:     {} blocks, {} instruction records",
                b.blocks, b.instructions
            );
        }
        out
    }
}
