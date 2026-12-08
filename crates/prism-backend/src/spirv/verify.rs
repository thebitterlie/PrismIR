// SPDX-License-Identifier: GPL-3.0-or-later
//! Internal structural SPIR-V verifier (offline stand-in for `spirv-val`).
//!
//! Re-parses a binary module from scratch (it shares only the opcode schema
//! with the emitter) and checks:
//!
//! * header, word counts, operand counts against the schema;
//! * logical-layout section order, exactly one memory model, entry points;
//! * id bounds, unique definitions, every used id defined, no forward
//!   references in the global section;
//! * type rules for every emitted instruction family;
//! * function/block structure: labels, phis first, one terminator, merge
//!   instructions immediately before the terminator;
//! * SSA dominance (including phi operands against their parent blocks) and
//!   phi parents equal to the predecessor set;
//! * structured control flow: headers strictly dominate their merges, a block
//!   is the merge of at most one construct, back edges target loop headers
//!   from inside the continue construct;
//! * required capabilities and the 1.4+ entry-point interface rule.
// SPEC: SPIRV-1.6, §2.4 "Logical Layout", §2.11 "Structured Control Flow", §2.16 "Validation Rules" (unverified section no.).

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use prism_ir::DomTree;

use super::spec::{
    self, cap, glsl, is_terminator, op, required_capability, schema, Kind, MAGIC, VERSION_1_6,
};

/// A verifier finding with the word offset of the offending instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpvError {
    /// Word offset (0 for module-level findings).
    pub word: usize,
    /// Description.
    pub message: String,
}

impl fmt::Display for SpvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "word {}: {}", self.word, self.message)
    }
}

impl std::error::Error for SpvError {}

/// One parsed instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parsed {
    /// Opcode.
    pub opcode: u16,
    /// Operand words.
    pub operands: Vec<u32>,
    /// Word offset of the instruction.
    pub word: usize,
}

/// Splits a module into instructions after checking the header.
///
/// # Errors
/// Fails on a bad header or a malformed word count.
pub fn parse(words: &[u32]) -> Result<(u32, Vec<Parsed>), SpvError> {
    let err = |word, m: &str| SpvError {
        word,
        message: m.to_owned(),
    };
    if words.len() < 5 {
        return Err(err(0, "module shorter than the 5-word header"));
    }
    if words[0] != MAGIC {
        return Err(err(0, "bad magic number"));
    }
    if words[1] != VERSION_1_6 {
        return Err(err(1, "version is not 1.6"));
    }
    if words[4] != 0 {
        return Err(err(4, "schema word must be 0"));
    }
    let bound = words[3];
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = usize::try_from(words[at] >> 16).unwrap_or(0);
        let opcode = u16::try_from(words[at] & 0xFFFF).unwrap_or(0);
        if count == 0 || at + count > words.len() {
            return Err(err(at, "invalid instruction word count"));
        }
        out.push(Parsed {
            opcode,
            operands: words[at + 1..at + count].to_vec(),
            word: at,
        });
        at += count;
    }
    Ok((bound, out))
}

/// Operands of an instruction classified by the schema.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decoded {
    /// Result-type id.
    pub result_type: Option<u32>,
    /// Result id.
    pub result: Option<u32>,
    /// Every id operand (excluding the result type and result).
    pub uses: Vec<u32>,
    /// `(value, parent label)` pairs of an `OpPhi`.
    pub phi: Vec<(u32, u32)>,
    /// Literal operands in order.
    pub literals: Vec<u32>,
    /// Decoded string operand.
    pub string: Option<String>,
}

fn decode_string(words: &[u32]) -> Option<(String, usize)> {
    let mut bytes = Vec::new();
    for (i, w) in words.iter().enumerate() {
        for b in w.to_le_bytes() {
            if b == 0 {
                return Some((String::from_utf8_lossy(&bytes).into_owned(), i + 1));
            }
            bytes.push(b);
        }
    }
    None
}

/// Decodes an instruction with its schema.
///
/// # Errors
/// Fails for unknown opcodes and operand-count mismatches.
pub fn decode(p: &Parsed) -> Result<Decoded, String> {
    let (name, kinds) = schema(p.opcode)
        .ok_or_else(|| format!("opcode {} is not part of the emitted subset", p.opcode))?;
    let mut d = Decoded::default();
    let ops = &p.operands;
    let mut i = 0;
    let take = |i: &mut usize, what: &str| -> Result<u32, String> {
        let v = *ops
            .get(*i)
            .ok_or_else(|| format!("{name}: missing {what} operand"))?;
        *i += 1;
        Ok(v)
    };
    for k in kinds {
        match k {
            Kind::ResultType => d.result_type = Some(take(&mut i, "result type")?),
            Kind::Result => d.result = Some(take(&mut i, "result")?),
            Kind::Id => d.uses.push(take(&mut i, "id")?),
            Kind::OptId => {
                if i < ops.len() {
                    d.uses.push(take(&mut i, "id")?);
                }
            }
            Kind::Lit => d.literals.push(take(&mut i, "literal")?),
            Kind::Str => {
                let (s, n) = decode_string(&ops[i.min(ops.len())..])
                    .ok_or_else(|| format!("{name}: unterminated string"))?;
                d.string = Some(s);
                i += n;
            }
            Kind::Ids => {
                d.uses.extend_from_slice(&ops[i.min(ops.len())..]);
                i = ops.len();
            }
            Kind::Lits | Kind::MemoryAccess => {
                d.literals.extend_from_slice(&ops[i.min(ops.len())..]);
                i = ops.len();
            }
            Kind::PhiPairs => {
                let rest = &ops[i.min(ops.len())..];
                if rest.len() % 2 != 0 {
                    return Err(format!("{name}: odd number of (value, parent) words"));
                }
                d.phi = rest.chunks_exact(2).map(|c| (c[0], c[1])).collect();
                d.uses.extend(rest.iter().step_by(2).copied());
                i = ops.len();
            }
            Kind::ImageOperands => {
                if i < ops.len() {
                    d.literals.push(take(&mut i, "image operands")?);
                    d.uses.extend_from_slice(&ops[i..]);
                    i = ops.len();
                }
            }
            Kind::Decoration => {
                d.literals.push(take(&mut i, "decoration")?);
                d.literals.extend_from_slice(&ops[i..]);
                i = ops.len();
            }
            Kind::ExtInstOperands => {
                d.literals.push(take(&mut i, "extended instruction")?);
                d.uses.extend_from_slice(&ops[i..]);
                i = ops.len();
            }
        }
    }
    if i != ops.len() {
        return Err(format!(
            "{name}: {} unexpected trailing operand word(s)",
            ops.len() - i
        ));
    }
    Ok(d)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Ty {
    Void,
    Bool,
    Int(u32),
    Float(u32),
    Vector(u32, u32),
    Pointer(u32, u32),
    Struct(Vec<u32>),
    Array(u32),
    Image,
    Sampler,
    SampledImage(u32),
    Function(u32),
}

fn section(opcode: u16, in_function: bool) -> u8 {
    match opcode {
        op::CAPABILITY => 1,
        op::EXTENSION => 2,
        op::EXT_INST_IMPORT => 3,
        op::MEMORY_MODEL => 4,
        op::ENTRY_POINT => 5,
        op::EXECUTION_MODE => 6,
        op::NAME | op::MEMBER_NAME => 7,
        op::DECORATE | op::MEMBER_DECORATE => 8,
        _ if in_function => 10,
        _ => 9,
    }
}

struct Ctx {
    errors: Vec<SpvError>,
    types: BTreeMap<u32, Ty>,
    value_ty: BTreeMap<u32, u32>,
    constants: BTreeMap<u32, Vec<u32>>,
}

impl Ctx {
    fn err(&mut self, word: usize, m: impl Into<String>) {
        self.errors.push(SpvError {
            word,
            message: m.into(),
        });
    }

    fn ty_of(&self, id: u32) -> Option<&Ty> {
        self.value_ty.get(&id).and_then(|t| self.types.get(t))
    }

    fn scalar_width(&self, t: u32) -> Option<(char, u32, u32)> {
        match self.types.get(&t)? {
            Ty::Bool => Some(('b', 1, 1)),
            Ty::Int(w) => Some(('i', *w, 1)),
            Ty::Float(w) => Some(('f', *w, 1)),
            Ty::Vector(e, n) => self.scalar_width(*e).map(|(k, w, _)| (k, w, *n)),
            _ => None,
        }
    }

    fn kind(&self, t: u32) -> Option<char> {
        self.scalar_width(t).map(|x| x.0)
    }
}

/// Verifies a module; returns every finding.
///
/// # Errors
/// The list of findings when the module is invalid.
#[allow(clippy::too_many_lines)] // a linear list of independent rule groups
pub fn verify(words: &[u32]) -> Result<(), Vec<SpvError>> {
    let (bound, insts) = parse(words).map_err(|e| vec![e])?;
    let mut cx = Ctx {
        errors: Vec::new(),
        types: BTreeMap::new(),
        value_ty: BTreeMap::new(),
        constants: BTreeMap::new(),
    };
    let mut decoded = Vec::with_capacity(insts.len());
    for p in &insts {
        match decode(p) {
            Ok(d) => decoded.push(d),
            Err(m) => {
                cx.err(p.word, m);
                decoded.push(Decoded::default());
            }
        }
    }
    if !cx.errors.is_empty() {
        return Err(cx.errors);
    }

    // --- layout, definitions, capabilities ------------------------------------------------
    let mut rank = 0u8;
    let mut in_function = false;
    let mut defined: BTreeMap<u32, usize> = BTreeMap::new();
    let mut caps = BTreeSet::new();
    let mut memory_models = 0;
    let mut ext_imports = BTreeSet::new();
    let mut entry_points = Vec::new();
    let mut global_vars: BTreeMap<u32, u32> = BTreeMap::new();
    for (k, (p, d)) in insts.iter().zip(&decoded).enumerate() {
        if p.opcode == op::FUNCTION {
            in_function = true;
        }
        let r = section(p.opcode, in_function);
        if r < rank {
            cx.err(
                p.word,
                format!(
                    "{} is out of logical-layout order",
                    schema(p.opcode).map_or("?", |s| s.0)
                ),
            );
        }
        rank = rank.max(r);
        if p.opcode == op::FUNCTION_END {
            in_function = false;
        }
        if let Some(id) = d.result {
            if id == 0 || id >= bound {
                cx.err(p.word, format!("id %{id} is outside the bound {bound}"));
            }
            if defined.insert(id, k).is_some() {
                cx.err(p.word, format!("id %{id} is defined twice"));
            }
            if let Some(t) = d.result_type {
                cx.value_ty.insert(id, t);
            }
        }
        match p.opcode {
            op::CAPABILITY => {
                caps.insert(d.literals[0]);
            }
            op::MEMORY_MODEL => memory_models += 1,
            op::EXT_INST_IMPORT => {
                ext_imports.insert(d.result.unwrap_or(0));
            }
            op::ENTRY_POINT => entry_points.push((p.word, d.uses.clone())),
            op::CONSTANT => {
                cx.constants
                    .insert(d.result.unwrap_or(0), d.literals.clone());
            }
            op::VARIABLE if d.literals[0] != spec::storage::FUNCTION => {
                global_vars.insert(d.result.unwrap_or(0), d.literals[0]);
            }
            _ => {}
        }
        // Type table.
        let ty = match p.opcode {
            op::TYPE_VOID => Some(Ty::Void),
            op::TYPE_BOOL => Some(Ty::Bool),
            op::TYPE_INT => Some(Ty::Int(d.literals[0])),
            op::TYPE_FLOAT => Some(Ty::Float(d.literals[0])),
            op::TYPE_VECTOR => Some(Ty::Vector(d.uses[0], d.literals[0])),
            op::TYPE_POINTER => Some(Ty::Pointer(d.literals[0], d.uses[0])),
            op::TYPE_STRUCT => Some(Ty::Struct(d.uses.clone())),
            op::TYPE_ARRAY | op::TYPE_RUNTIME_ARRAY => Some(Ty::Array(d.uses[0])),
            op::TYPE_IMAGE => Some(Ty::Image),
            op::TYPE_SAMPLER => Some(Ty::Sampler),
            op::TYPE_SAMPLED_IMAGE => Some(Ty::SampledImage(d.uses[0])),
            op::TYPE_FUNCTION => Some(Ty::Function(d.uses[0])),
            _ => None,
        };
        if let (Some(t), Some(id)) = (ty, d.result) {
            match &t {
                Ty::Int(16) => require(&mut cx, &caps, cap::INT16, p.word),
                Ty::Int(64) => require(&mut cx, &caps, cap::INT64, p.word),
                Ty::Float(16) => require(&mut cx, &caps, cap::FLOAT16, p.word),
                Ty::Float(64) => require(&mut cx, &caps, cap::FLOAT64, p.word),
                _ => {}
            }
            cx.types.insert(id, t);
        }
        if let Some(c) = required_capability(p.opcode) {
            require(&mut cx, &caps, c, p.word);
        }
        if (op::GROUP_NON_UNIFORM_BALLOT..=op::GROUP_NON_UNIFORM_BITWISE_XOR).contains(&p.opcode) {
            require(&mut cx, &caps, cap::GROUP_NON_UNIFORM, p.word);
        }
    }
    if !caps.contains(&cap::SHADER) {
        cx.err(0, "missing the Shader capability");
    }
    if memory_models != 1 {
        cx.err(
            0,
            format!("expected exactly one OpMemoryModel, found {memory_models}"),
        );
    }
    if entry_points.is_empty() {
        cx.err(0, "no OpEntryPoint");
    }

    // Every used id is defined; global-section uses are not forward references.
    for (k, (p, d)) in insts.iter().zip(&decoded).enumerate() {
        let forward_ok = matches!(
            p.opcode,
            op::ENTRY_POINT
                | op::EXECUTION_MODE
                | op::NAME
                | op::MEMBER_NAME
                | op::DECORATE
                | op::MEMBER_DECORATE
        ) || section(p.opcode, true) == 10
            && insts.iter().take(k).any(|q| q.opcode == op::FUNCTION);
        for &u in d
            .uses
            .iter()
            .chain(d.result_type.iter())
            .chain(d.phi.iter().map(|x| &x.1))
        {
            match defined.get(&u) {
                None => cx.err(p.word, format!("use of undefined id %{u}")),
                Some(&at) if at > k && !forward_ok => cx.err(
                    p.word,
                    format!("forward reference to %{u} in the global section"),
                ),
                _ => {}
            }
        }
        if p.opcode == op::EXT_INST && !ext_imports.contains(&d.uses[0]) {
            cx.err(p.word, "OpExtInst set is not an OpExtInstImport");
        }
    }
    if !cx.errors.is_empty() {
        return Err(cx.errors);
    }

    // --- type rules --------------------------------------------------------------------------
    for (p, d) in insts.iter().zip(&decoded) {
        type_check(&mut cx, p, d);
    }

    // --- functions -----------------------------------------------------------------------------
    let mut k = 0;
    while k < insts.len() {
        if insts[k].opcode != op::FUNCTION {
            k += 1;
            continue;
        }
        let start = k;
        while k < insts.len() && insts[k].opcode != op::FUNCTION_END {
            k += 1;
        }
        if k == insts.len() {
            cx.err(insts[start].word, "OpFunction without OpFunctionEnd");
            break;
        }
        check_function(&mut cx, &insts[start..=k], &decoded[start..=k]);
        // Entry-point interface (SPIR-V 1.4+): every global variable the function uses.
        let fid = decoded[start].result.unwrap_or(0);
        for (word, uses) in &entry_points {
            if uses.first() != Some(&fid) {
                continue;
            }
            let iface: BTreeSet<u32> = uses[1..].iter().copied().collect();
            for d in &decoded[start..=k] {
                for u in &d.uses {
                    if global_vars.contains_key(u) && !iface.contains(u) {
                        cx.err(*word, format!("global variable %{u} is used but missing from the entry-point interface"));
                    }
                }
            }
        }
        k += 1;
    }
    for (word, uses) in &entry_points {
        if !matches!(
            uses.first()
                .and_then(|f| defined.get(f))
                .map(|&i| insts[i].opcode),
            Some(op::FUNCTION)
        ) {
            cx.err(*word, "entry point does not name a function");
        }
        for v in &uses[1..] {
            if !global_vars.contains_key(v) {
                cx.err(*word, format!("interface id %{v} is not a global variable"));
            }
        }
    }

    if cx.errors.is_empty() {
        Ok(())
    } else {
        Err(cx.errors)
    }
}

fn require(cx: &mut Ctx, caps: &BTreeSet<u32>, c: u32, word: usize) {
    if !caps.contains(&c) {
        cx.err(word, format!("requires capability {c}"));
    }
}

#[allow(clippy::too_many_lines)] // one arm per instruction family
fn type_check(cx: &mut Ctx, p: &Parsed, d: &Decoded) {
    let w = p.word;
    let name = schema(p.opcode).map_or("?", |s| s.0);
    let rt = d.result_type.unwrap_or(0);
    let vt = |cx: &Ctx, id: u32| cx.value_ty.get(&id).copied().unwrap_or(0);
    match p.opcode {
        op::F_ADD | op::F_SUB | op::F_MUL | op::F_DIV => {
            if cx.kind(rt) != Some('f') || d.uses.iter().any(|u| vt(cx, *u) != rt) {
                cx.err(
                    w,
                    format!("{name}: operands must have the float result type"),
                );
            }
        }
        op::F_NEGATE => {
            if cx.kind(rt) != Some('f') || vt(cx, d.uses[0]) != rt {
                cx.err(
                    w,
                    format!("{name}: operand must have the float result type"),
                );
            }
        }
        op::I_ADD
        | op::I_SUB
        | op::I_MUL
        | op::BITWISE_AND
        | op::BITWISE_OR
        | op::BITWISE_XOR
        | op::SHIFT_LEFT_LOGICAL
        | op::SHIFT_RIGHT_LOGICAL
        | op::SHIFT_RIGHT_ARITHMETIC
        | op::NOT
        | op::BIT_REVERSE
        | op::BIT_COUNT => {
            let rw = cx.scalar_width(rt);
            if rw.map(|x| x.0) != Some('i')
                || d.uses.iter().any(|u| cx.scalar_width(vt(cx, *u)) != rw)
            {
                cx.err(
                    w,
                    format!("{name}: operands must be integers of the result width"),
                );
            }
        }
        op::LOGICAL_AND | op::LOGICAL_OR | op::LOGICAL_NOT | op::LOGICAL_NOT_EQUAL => {
            if cx.kind(rt) != Some('b') || d.uses.iter().any(|u| cx.kind(vt(cx, *u)) != Some('b')) {
                cx.err(w, format!("{name}: operands and result must be bool"));
            }
        }
        op::I_EQUAL..=op::S_LESS_THAN_EQUAL | op::F_ORD_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL => {
            let want = if p.opcode >= op::F_ORD_EQUAL {
                'f'
            } else {
                'i'
            };
            if cx.kind(rt) != Some('b')
                || vt(cx, d.uses[0]) != vt(cx, d.uses[1])
                || cx.kind(vt(cx, d.uses[0])) != Some(want)
            {
                cx.err(
                    w,
                    format!("{name}: compares two {want} operands of one type into bool"),
                );
            }
        }
        op::IS_NAN => {
            if cx.kind(rt) != Some('b') || cx.kind(vt(cx, d.uses[0])) != Some('f') {
                cx.err(w, "OpIsNan: float operand, bool result");
            }
        }
        op::SELECT => {
            if cx.kind(vt(cx, d.uses[0])) != Some('b')
                || vt(cx, d.uses[1]) != rt
                || vt(cx, d.uses[2]) != rt
            {
                cx.err(w, "OpSelect: bool condition and objects of the result type");
            }
        }
        op::PHI => {
            if d.phi.iter().any(|(v, _)| vt(cx, *v) != rt) {
                cx.err(w, "OpPhi: every incoming value must have the result type");
            }
        }
        op::COPY_OBJECT => {
            if vt(cx, d.uses[0]) != rt {
                cx.err(w, "OpCopyObject: operand must have the result type");
            }
        }
        op::LOAD => match cx.ty_of(d.uses[0]) {
            Some(Ty::Pointer(_, pointee)) if *pointee == rt => {}
            _ => cx.err(w, "OpLoad: result type must be the pointee type"),
        },
        op::STORE => match cx.ty_of(d.uses[0]) {
            Some(Ty::Pointer(_, pointee)) if *pointee == vt(cx, d.uses[1]) => {}
            _ => cx.err(w, "OpStore: object type must be the pointee type"),
        },
        op::VARIABLE => match cx.types.get(&rt) {
            Some(Ty::Pointer(sc, _)) if *sc == d.literals[0] => {}
            _ => cx.err(
                w,
                "OpVariable: result type must be a pointer of the same storage class",
            ),
        },
        op::ACCESS_CHAIN => {
            let (Some(Ty::Pointer(sc, mut cur)), Some(Ty::Pointer(rsc, rpointee))) =
                (cx.ty_of(d.uses[0]).cloned(), cx.types.get(&rt).cloned())
            else {
                cx.err(w, "OpAccessChain: base and result must be pointers");
                return;
            };
            for idx in &d.uses[1..] {
                cur = match cx.types.get(&cur) {
                    Some(Ty::Struct(ms)) => match cx
                        .constants
                        .get(idx)
                        .and_then(|c| c.first())
                        .and_then(|i| ms.get(usize::try_from(*i).unwrap_or(usize::MAX)))
                    {
                        Some(m) => *m,
                        None => {
                            cx.err(
                                w,
                                "OpAccessChain: struct index must be an in-range constant",
                            );
                            return;
                        }
                    },
                    Some(Ty::Array(e) | Ty::Vector(e, _)) => *e,
                    _ => {
                        cx.err(w, "OpAccessChain: indexing a non-composite");
                        return;
                    }
                };
            }
            if sc != rsc || cur != rpointee {
                cx.err(
                    w,
                    "OpAccessChain: result pointer does not match the indexed element",
                );
            }
        }
        op::COMPOSITE_EXTRACT => {
            let mut cur = vt(cx, d.uses[0]);
            for &lit in &d.literals {
                cur = match cx.types.get(&cur) {
                    Some(Ty::Struct(ms)) => ms
                        .get(usize::try_from(lit).unwrap_or(usize::MAX))
                        .copied()
                        .unwrap_or(0),
                    Some(Ty::Vector(e, n)) if lit < *n => *e,
                    Some(Ty::Array(e)) => *e,
                    _ => 0,
                };
            }
            if cur != rt {
                cx.err(
                    w,
                    "OpCompositeExtract: result type does not match the extracted member",
                );
            }
        }
        op::COMPOSITE_CONSTRUCT => match cx.types.get(&rt) {
            Some(Ty::Vector(e, n))
                if usize::try_from(*n).ok() == Some(d.uses.len())
                    && d.uses.iter().all(|u| vt(cx, *u) == *e) => {}
            _ => cx.err(
                w,
                "OpCompositeConstruct: expects one component per vector element",
            ),
        },
        op::BRANCH_CONDITIONAL => {
            if cx.kind(vt(cx, d.uses[0])) != Some('b') {
                cx.err(w, "OpBranchConditional: condition must be bool");
            }
        }
        op::CONVERT_F_TO_U | op::CONVERT_F_TO_S => {
            if cx.kind(rt) != Some('i') || cx.kind(vt(cx, d.uses[0])) != Some('f') {
                cx.err(w, format!("{name}: float operand, integer result"));
            }
        }
        op::CONVERT_S_TO_F | op::CONVERT_U_TO_F => {
            if cx.kind(rt) != Some('f') || cx.kind(vt(cx, d.uses[0])) != Some('i') {
                cx.err(w, format!("{name}: integer operand, float result"));
            }
        }
        op::F_CONVERT => {
            if cx.kind(rt) != Some('f') || cx.kind(vt(cx, d.uses[0])) != Some('f') {
                cx.err(w, "OpFConvert: float operand and result");
            }
        }
        op::U_CONVERT => {
            if cx.kind(rt) != Some('i') || cx.kind(vt(cx, d.uses[0])) != Some('i') {
                cx.err(w, "OpUConvert: integer operand and result");
            }
        }
        op::BITCAST => {
            let total = |x: Option<(char, u32, u32)>| x.map(|(_, w, n)| w * n);
            if total(cx.scalar_width(rt)) != total(cx.scalar_width(vt(cx, d.uses[0])))
                || cx.kind(rt) == Some('b')
            {
                cx.err(
                    w,
                    "OpBitcast: operand and result must have the same total width",
                );
            }
        }
        op::EXT_INST => {
            let inst = d.literals[0];
            let args = &d.uses[1..];
            let ok = match inst {
                glsl::FIND_I_LSB => {
                    cx.kind(rt) == Some('i')
                        && args.iter().all(|a| cx.kind(vt(cx, *a)) == Some('i'))
                }
                glsl::U_MIN | glsl::S_MIN | glsl::U_MAX | glsl::S_MAX => {
                    cx.kind(rt) == Some('i') && args.iter().all(|a| vt(cx, *a) == rt)
                }
                _ => cx.kind(rt) == Some('f') && args.iter().all(|a| vt(cx, *a) == rt),
            };
            if !ok {
                cx.err(
                    w,
                    format!(
                        "GLSL.std.450 instruction {inst}: operand types must match the result type"
                    ),
                );
            }
        }
        op::DPDX_FINE | op::DPDY_FINE | op::DPDX_COARSE | op::DPDY_COARSE => {
            if cx.kind(rt) != Some('f') || vt(cx, d.uses[0]) != rt {
                cx.err(w, format!("{name}: float operand of the result type"));
            }
        }
        op::GROUP_NON_UNIFORM_BALLOT => {
            let ok = matches!(cx.types.get(&rt), Some(Ty::Vector(e, 4)) if cx.types.get(e) == Some(&Ty::Int(32)))
                && cx.kind(vt(cx, d.uses[1])) == Some('b');
            if !ok {
                cx.err(w, "OpGroupNonUniformBallot: bool predicate, uvec4 result");
            }
        }
        op::GROUP_NON_UNIFORM_SHUFFLE => {
            if vt(cx, d.uses[1]) != rt || cx.kind(vt(cx, d.uses[2])) != Some('i') {
                cx.err(
                    w,
                    "OpGroupNonUniformShuffle: value of the result type, integer id",
                );
            }
        }
        op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_BITWISE_XOR => {
            if vt(cx, d.uses[1]) != rt {
                cx.err(w, format!("{name}: value must have the result type"));
            }
        }
        op::SAMPLED_IMAGE => {
            if !matches!(cx.types.get(&rt), Some(Ty::SampledImage(_)))
                || cx.ty_of(d.uses[0]) != Some(&Ty::Image)
                || cx.ty_of(d.uses[1]) != Some(&Ty::Sampler)
            {
                cx.err(
                    w,
                    "OpSampledImage: image and sampler operands, sampled-image result",
                );
            }
        }
        op::IMAGE_SAMPLE_IMPLICIT_LOD | op::IMAGE_SAMPLE_EXPLICIT_LOD => {
            let v4f = matches!(cx.types.get(&rt), Some(Ty::Vector(e, 4)) if cx.types.get(e) == Some(&Ty::Float(32)));
            if !v4f || !matches!(cx.ty_of(d.uses[0]), Some(Ty::SampledImage(_))) {
                cx.err(w, format!("{name}: sampled-image operand, vec4 result"));
            }
            if p.opcode == op::IMAGE_SAMPLE_EXPLICIT_LOD
                && d.literals
                    .first()
                    .is_none_or(|m| m & (spec::image_operand::LOD | spec::image_operand::GRAD) == 0)
            {
                cx.err(w, "OpImageSampleExplicitLod requires Lod or Grad");
            }
        }
        op::FUNCTION => match cx.types.get(&d.uses[0]) {
            Some(Ty::Function(ret)) if *ret == rt => {}
            _ => cx.err(
                w,
                "OpFunction: result type must be the function type's return type",
            ),
        },
        _ => {}
    }
}

#[allow(clippy::too_many_lines)] // block structure, dominance and merge rules
fn check_function(cx: &mut Ctx, insts: &[Parsed], decoded: &[Decoded]) {
    // Split into blocks.
    struct Block {
        label: u32,
        word: usize,
        range: (usize, usize),
        succs: Vec<u32>,
        merge: Option<(u16, u32, Option<u32>)>,
    }
    let mut blocks: Vec<Block> = Vec::new();
    let mut k = 1;
    while k + 1 < insts.len() {
        if insts[k].opcode != op::LABEL {
            cx.err(insts[k].word, "expected OpLabel at the start of a block");
            return;
        }
        let start = k;
        let label = decoded[k].result.unwrap_or(0);
        k += 1;
        let mut seen_non_phi = false;
        while k + 1 < insts.len() && !is_terminator(insts[k].opcode) {
            match insts[k].opcode {
                op::LABEL | op::FUNCTION_END => {
                    cx.err(insts[k].word, "block has no terminator");
                    return;
                }
                op::PHI if seen_non_phi => {
                    cx.err(insts[k].word, "OpPhi after a non-phi instruction")
                }
                op::PHI => {}
                _ => seen_non_phi = true,
            }
            k += 1;
        }
        if k + 1 >= insts.len() {
            cx.err(insts[start].word, "block has no terminator");
            return;
        }
        let term = &insts[k];
        let succs: Vec<u32> = match term.opcode {
            op::BRANCH => vec![decoded[k].uses[0]],
            op::BRANCH_CONDITIONAL => vec![decoded[k].uses[1], decoded[k].uses[2]],
            _ => Vec::new(),
        };
        let merge = match insts[k - 1].opcode {
            op::SELECTION_MERGE => {
                if term.opcode != op::BRANCH_CONDITIONAL {
                    cx.err(
                        insts[k - 1].word,
                        "OpSelectionMerge must precede OpBranchConditional",
                    );
                }
                Some((op::SELECTION_MERGE, decoded[k - 1].uses[0], None))
            }
            op::LOOP_MERGE => {
                if !matches!(term.opcode, op::BRANCH | op::BRANCH_CONDITIONAL) {
                    cx.err(insts[k - 1].word, "OpLoopMerge must precede a branch");
                }
                Some((
                    op::LOOP_MERGE,
                    decoded[k - 1].uses[0],
                    Some(decoded[k - 1].uses[1]),
                ))
            }
            _ => None,
        };
        for inst in insts.get(start + 1..k.saturating_sub(1)).unwrap_or(&[]) {
            if matches!(inst.opcode, op::SELECTION_MERGE | op::LOOP_MERGE) {
                cx.err(
                    inst.word,
                    "merge instruction must immediately precede the terminator",
                );
            }
        }
        blocks.push(Block {
            label,
            word: insts[start].word,
            range: (start, k),
            succs,
            merge,
        });
        k += 1;
    }
    let index: BTreeMap<u32, usize> = blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.label, i))
        .collect();
    let mut succ_idx = Vec::new();
    for b in &blocks {
        let mut v = Vec::new();
        for s in &b.succs {
            match index.get(s) {
                Some(&i) => v.push(i),
                None => cx.err(
                    b.word,
                    format!("branch to %{s}, which is not a block of this function"),
                ),
            }
        }
        succ_idx.push(v);
    }
    if blocks.is_empty() {
        cx.err(insts[0].word, "function without blocks");
        return;
    }
    let dom = DomTree::compute(blocks.len(), 0, &succ_idx);
    let mut preds = vec![Vec::new(); blocks.len()];
    for (i, s) in succ_idx.iter().enumerate() {
        for &t in s {
            if !preds[t].contains(&i) {
                preds[t].push(i);
            }
        }
    }

    // Where every function-local id is defined.
    let mut def_at: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        for (j, d) in decoded
            .iter()
            .enumerate()
            .take(b.range.1 + 1)
            .skip(b.range.0)
        {
            if let Some(r) = d.result {
                def_at.insert(r, (bi, j));
            }
        }
    }
    let dominated = |def: Option<&(usize, usize)>, ub: usize, uj: usize| -> bool {
        match def {
            None => true, // global
            Some(&(db, dj)) => {
                if !dom.is_reachable(ub) {
                    true
                } else if db == ub {
                    dj < uj
                } else {
                    dom.dominates(db, ub)
                }
            }
        }
    };
    for (bi, b) in blocks.iter().enumerate() {
        for j in b.range.0..=b.range.1 {
            let d = &decoded[j];
            if insts[j].opcode == op::PHI {
                let parents: BTreeSet<u32> = d.phi.iter().map(|x| x.1).collect();
                let expected: BTreeSet<u32> = preds[bi].iter().map(|&p| blocks[p].label).collect();
                if dom.is_reachable(bi) && parents != expected {
                    cx.err(
                        insts[j].word,
                        "OpPhi parents must be exactly the block's predecessors",
                    );
                }
                for (v, parent) in &d.phi {
                    if let Some(&pb) = index.get(parent) {
                        let end = blocks[pb].range.1 + 1;
                        if !dominated(def_at.get(v), pb, end) && dom.is_reachable(pb) {
                            cx.err(
                                insts[j].word,
                                format!("phi operand %{v} does not dominate its parent block"),
                            );
                        }
                    }
                }
                continue;
            }
            if matches!(
                insts[j].opcode,
                op::LOOP_MERGE | op::SELECTION_MERGE | op::BRANCH | op::BRANCH_CONDITIONAL
            ) {
                // Label operands are not SSA uses.
                if insts[j].opcode == op::BRANCH_CONDITIONAL
                    && !dominated(def_at.get(&d.uses[0]), bi, j)
                {
                    cx.err(
                        insts[j].word,
                        "branch condition is not dominated by its definition",
                    );
                }
                continue;
            }
            for u in &d.uses {
                if def_at
                    .get(u)
                    .is_some_and(|(db, dj)| blocks[*db].range.0 == *dj)
                {
                    cx.err(insts[j].word, format!("label %{u} used as a value"));
                } else if !dominated(def_at.get(u), bi, j) {
                    cx.err(
                        insts[j].word,
                        format!("use of %{u} is not dominated by its definition"),
                    );
                }
            }
        }
    }

    // Structured control flow.
    let mut merge_owner: BTreeMap<u32, usize> = BTreeMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        let Some((kind, merge, cont)) = b.merge else {
            continue;
        };
        if let Some(prev) = merge_owner.insert(merge, bi) {
            cx.err(
                b.word,
                format!(
                    "%{merge} is the merge block of both %{} and %{}",
                    blocks[prev].label, b.label
                ),
            );
        }
        match index.get(&merge) {
            None => cx.err(b.word, "merge target is not a block of this function"),
            Some(&mi) => {
                if dom.is_reachable(mi) && !(dom.dominates(bi, mi) && bi != mi) {
                    cx.err(
                        b.word,
                        format!(
                            "header %{} does not strictly dominate its merge %{merge}",
                            b.label
                        ),
                    );
                }
            }
        }
        if kind == op::LOOP_MERGE {
            if let Some(c) = cont {
                match index.get(&c) {
                    Some(&ci) if dom.dominates(bi, ci) => {}
                    _ => cx.err(
                        b.word,
                        "continue target must be dominated by the loop header",
                    ),
                }
            }
        }
    }
    // A two-way branch needs its own merge unless it is a loop's break/continue edge.
    let loop_targets: BTreeSet<u32> = blocks
        .iter()
        .filter_map(|b| match b.merge {
            Some((op::LOOP_MERGE, m, Some(c))) => Some([m, c, b.label]),
            _ => None,
        })
        .flatten()
        .collect();
    for b in &blocks {
        if b.succs.len() == 2
            && b.succs[0] != b.succs[1]
            && b.merge.is_none()
            && !b.succs.iter().any(|s| loop_targets.contains(s))
        {
            cx.err(
                b.word,
                format!(
                    "conditional branch in %{} without OpSelectionMerge",
                    b.label
                ),
            );
        }
    }
    for (u, s) in succ_idx.iter().enumerate() {
        for &h in s {
            if dom.is_reachable(u) && dom.dominates(h, u) {
                match blocks[h].merge {
                    Some((op::LOOP_MERGE, _, Some(c))) => {
                        if index.get(&c).is_some_and(|&ci| !dom.dominates(ci, u)) {
                            cx.err(
                                blocks[u].word,
                                "back edge from outside the loop's continue construct",
                            );
                        }
                    }
                    _ => cx.err(
                        blocks[u].word,
                        format!(
                            "back edge to %{}, which has no OpLoopMerge",
                            blocks[h].label
                        ),
                    ),
                }
            }
        }
    }
}
