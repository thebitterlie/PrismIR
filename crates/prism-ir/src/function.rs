// SPDX-License-Identifier: GPL-3.0-or-later
//! Functions, blocks and SSA values (`ARCHITECTURE.md` §4.1).
//!
//! Control flow uses **block parameters** instead of φ-nodes: a branch passes
//! one argument per parameter of its target. Instructions live in an arena and
//! are *placed* by listing them in a block; an instruction that is in no block
//! is dead and ignored by every consumer.

use crate::arena::{Arena, EntityId};
use crate::dom::DomTree;
use crate::inst::{FloatFlags, InstData, Opcode, Origin, Terminator};
use crate::types::{FloatMode, Type, Uniformity, WaveWidth};

crate::entity_id! {
    /// An SSA value.
    pub struct ValueId = "%";
}
crate::entity_id! {
    /// An instruction.
    pub struct InstId = "inst";
}
crate::entity_id! {
    /// A basic block.
    pub struct BlockId = "bb";
}

/// How a value is defined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueDef {
    /// The *n*-th function parameter (live-in register or shader input).
    Param(u32),
    /// The *n*-th parameter of a block.
    BlockParam(BlockId, u32),
    /// The *n*-th result of an instruction.
    Result(InstId, u32),
}

/// Per-value data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueData {
    /// Type.
    pub ty: Type,
    /// Definition site.
    pub def: ValueDef,
    /// Uniformity (seeded by the frontend, refined by analysis).
    pub uniformity: Uniformity,
    /// Optional debug name (e.g. the source register).
    pub name: Option<Box<str>>,
}

/// A basic block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockData {
    /// Block parameters.
    pub params: Vec<ValueId>,
    /// Placed instructions in execution order.
    pub insts: Vec<InstId>,
    /// Terminator; `None` only while the block is under construction.
    pub terminator: Option<Terminator>,
    /// Free-form annotations printed above the block (e.g. reconstructed mask regions).
    pub annotations: Vec<String>,
}

/// A function in structured-SSA form.
#[derive(Clone, Debug)]
pub struct Function {
    /// Symbol name.
    pub name: String,
    /// Wave width the code assumes.
    pub wave: WaveWidth,
    /// Function parameters.
    pub params: Vec<ValueId>,
    /// All values.
    pub values: Arena<ValueId, ValueData>,
    /// All instructions (placed or dead).
    pub insts: Arena<InstId, InstData>,
    /// All blocks.
    pub blocks: Arena<BlockId, BlockData>,
    /// Entry block (has no parameters and no predecessors).
    pub entry: BlockId,
    /// Floating-point environment the source assumes.
    pub float_mode: FloatMode,
}

fn to_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

impl Function {
    /// Creates a function with an empty entry block.
    #[must_use]
    pub fn new(name: impl Into<String>, wave: WaveWidth) -> Self {
        let mut blocks = Arena::new();
        let entry = blocks.push(BlockData::default());
        Self {
            name: name.into(),
            wave,
            params: Vec::new(),
            values: Arena::new(),
            insts: Arena::new(),
            blocks,
            entry,
            float_mode: FloatMode::default(),
        }
    }

    /// Appends a new empty block.
    pub fn add_block(&mut self) -> BlockId {
        self.blocks.push(BlockData::default())
    }

    /// Appends a function parameter.
    pub fn add_param(&mut self, ty: Type, uniformity: Uniformity, name: Option<&str>) -> ValueId {
        let def = ValueDef::Param(to_u32(self.params.len()));
        let v = self.values.push(ValueData {
            ty,
            def,
            uniformity,
            name: name.map(Into::into),
        });
        self.params.push(v);
        v
    }

    /// Appends a parameter to `block`.
    pub fn add_block_param(&mut self, block: BlockId, ty: Type, uniformity: Uniformity) -> ValueId {
        let idx = to_u32(self.blocks[block].params.len());
        let v = self.values.push(ValueData {
            ty,
            def: ValueDef::BlockParam(block, idx),
            uniformity,
            name: None,
        });
        self.blocks[block].params.push(v);
        v
    }

    /// Creates an (unplaced) instruction and its result values.
    pub fn create_inst(
        &mut self,
        op: Opcode,
        args: Vec<ValueId>,
        result_types: &[Type],
        flags: FloatFlags,
        origin: Option<Origin>,
    ) -> InstId {
        let uniformity = self.default_uniformity(&op, &args);
        let inst = self.insts.push(InstData {
            op,
            args,
            results: Vec::new(),
            flags,
            origin,
        });
        let results: Vec<ValueId> = result_types
            .iter()
            .enumerate()
            .map(|(i, &ty)| {
                self.values.push(ValueData {
                    ty,
                    def: ValueDef::Result(inst, to_u32(i)),
                    uniformity,
                    name: None,
                })
            })
            .collect();
        self.insts[inst].results = results;
        inst
    }

    /// Creates an instruction and appends it to `block`.
    pub fn append_inst(
        &mut self,
        block: BlockId,
        op: Opcode,
        args: Vec<ValueId>,
        result_types: &[Type],
    ) -> InstId {
        let inst = self.create_inst(op, args, result_types, FloatFlags::NONE, None);
        self.blocks[block].insts.push(inst);
        inst
    }

    /// Inserts an already created instruction into `block` at `index` (clamped to the end).
    pub fn insert_inst(&mut self, block: BlockId, index: usize, inst: InstId) {
        let insts = &mut self.blocks[block].insts;
        let at = index.min(insts.len());
        insts.insert(at, inst);
    }

    /// Results of `inst`.
    #[must_use]
    pub fn results(&self, inst: InstId) -> &[ValueId] {
        &self.insts[inst].results
    }

    /// Type of `value`.
    #[must_use]
    pub fn value_type(&self, value: ValueId) -> Type {
        self.values[value].ty
    }

    /// Sets the terminator of `block`.
    pub fn set_terminator(&mut self, block: BlockId, term: Terminator) {
        self.blocks[block].terminator = Some(term);
    }

    /// Successors of `block` in slot order, without duplicates.
    #[must_use]
    pub fn successors(&self, block: BlockId) -> Vec<BlockId> {
        let mut out = Vec::new();
        if let Some(t) = &self.blocks[block].terminator {
            for d in t.dests() {
                if !out.contains(&d.block) {
                    out.push(d.block);
                }
            }
        }
        out
    }

    /// Predecessor lists indexed by block index, in block order, without duplicates.
    #[must_use]
    pub fn predecessors(&self) -> Vec<Vec<BlockId>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for b in self.blocks.keys() {
            for s in self.successors(b) {
                if let Some(list) = preds.get_mut(s.index()) {
                    if !list.contains(&b) {
                        list.push(b);
                    }
                }
            }
        }
        preds
    }

    /// Dominator tree of the block graph.
    #[must_use]
    pub fn dominators(&self) -> DomTree {
        let succs: Vec<Vec<usize>> = self
            .blocks
            .keys()
            .map(|b| {
                self.successors(b)
                    .into_iter()
                    .map(EntityId::index)
                    .collect()
            })
            .collect();
        DomTree::compute(self.blocks.len(), self.entry.index(), &succs)
    }

    /// Replaces every use of `from` (in placed instructions and terminators) with `to`.
    pub fn replace_all_uses(&mut self, from: ValueId, to: ValueId) {
        let block_ids: Vec<BlockId> = self.blocks.keys().collect();
        for b in block_ids {
            let insts = self.blocks[b].insts.clone();
            for i in insts {
                for a in &mut self.insts[i].args {
                    if *a == from {
                        *a = to;
                    }
                }
            }
            if let Some(t) = &mut self.blocks[b].terminator {
                t.map_uses(|v| if v == from { to } else { v });
            }
        }
    }

    /// Iterates placed instructions as `(block, inst)` in block order.
    pub fn placed_insts(&self) -> impl Iterator<Item = (BlockId, InstId)> + '_ {
        self.blocks
            .iter()
            .flat_map(|(b, data)| data.insts.iter().map(move |&i| (b, i)))
    }

    fn default_uniformity(&self, op: &Opcode, args: &[ValueId]) -> Uniformity {
        match op {
            Opcode::Const(_) => Uniformity::Constant,
            Opcode::Undef | Opcode::Ballot | Opcode::ReadLane | Opcode::ReadFirstLane => {
                Uniformity::Uniform
            }
            Opcode::LaneBit
            | Opcode::LaneMerge
            | Opcode::MbcntLo
            | Opcode::MbcntHi
            | Opcode::WriteLane => Uniformity::Divergent,
            Opcode::LoadInput { .. } | Opcode::DdxFine | Opcode::DdyFine => Uniformity::Divergent,
            Opcode::SgInvocationId | Opcode::WaveSwizzle { .. } | Opcode::WavePermlane16 => {
                Uniformity::Divergent
            }
            Opcode::SgBallot
            | Opcode::SgReduce(_)
            | Opcode::WaveReduce(_)
            | Opcode::ScalarLoad { .. } => Uniformity::Uniform,
            _ => args
                .iter()
                .filter_map(|a| self.values.get(*a))
                .fold(Uniformity::Constant, |acc, v| acc.join(v.uniformity)),
        }
    }
}
