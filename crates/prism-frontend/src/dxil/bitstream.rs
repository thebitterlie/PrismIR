// SPDX-License-Identifier: GPL-3.0-or-later
//! LLVM bitstream reader (the container format of LLVM bitcode, used by DXIL).
//!
//! Implements fixed/VBR fields, blocks, `DEFINE_ABBREV`, `BLOCKINFO`,
//! abbreviated and unabbreviated records, arrays, char6 and blobs, written
//! from the public LLVM "Bitcode File Format" documentation.
//!
//! Hostile-input rules (`CONTRIBUTING.md` §9.1): block nesting, record count and
//! array lengths are validated against hard caps *and* the remaining bits
//! before anything is allocated.

use core::fmt;
use std::collections::BTreeMap;

/// Maximum block nesting depth.
pub const MAX_DEPTH: usize = 64;
/// Maximum number of records in one stream.
pub const MAX_RECORDS: usize = 1 << 22;
/// Maximum number of operands in one record.
pub const MAX_OPS: usize = 1 << 20;
/// Maximum number of abbreviations per block (local + BLOCKINFO).
pub const MAX_ABBREVS: usize = 1 << 12;

/// `BLOCKINFO` block id.
pub const BLOCKINFO_BLOCK_ID: u32 = 0;

/// A bitstream error with its bit offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitError {
    /// Bit offset in the stream.
    pub bit: u64,
    /// Description.
    pub message: String,
}

impl fmt::Display for BitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "bitstream @bit {} (byte 0x{:x}): {}",
            self.bit,
            self.bit / 8,
            self.message
        )
    }
}

impl std::error::Error for BitError {}

/// Bounds-checked little-endian bit reader.
#[derive(Clone, Debug)]
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: u64,
    len: u64,
}

impl<'a> BitReader<'a> {
    /// Creates a reader over `data`.
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            len: u64::try_from(data.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(8),
        }
    }

    /// Current bit position.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.pos
    }

    /// Bits left.
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.len - self.pos
    }

    /// `true` at the end of the data.
    #[must_use]
    pub const fn at_end(&self) -> bool {
        self.pos >= self.len
    }

    fn err(&self, message: impl Into<String>) -> BitError {
        BitError {
            bit: self.pos,
            message: message.into(),
        }
    }

    /// Reads a `width`-bit fixed field (`width <= 64`).
    ///
    /// # Errors
    /// Fails past the end of the data or for `width > 64`.
    pub fn read(&mut self, width: u32) -> Result<u64, BitError> {
        if width > 64 {
            return Err(self.err(format!("fixed width {width} exceeds 64")));
        }
        if u64::from(width) > self.remaining() {
            return Err(self.err("unexpected end of bitstream"));
        }
        let mut value = 0u64;
        let mut got = 0u32;
        while got < width {
            let byte_index =
                usize::try_from(self.pos / 8).map_err(|_| self.err("position overflow"))?;
            let byte = u64::from(
                *self
                    .data
                    .get(byte_index)
                    .ok_or_else(|| self.err("unexpected end of bitstream"))?,
            );
            let bit_off = u32::try_from(self.pos % 8).unwrap_or(0);
            let take = (8 - bit_off).min(width - got);
            let bits = (byte >> bit_off) & ((1u64 << take) - 1);
            value |= bits << got;
            got += take;
            self.pos += u64::from(take);
        }
        Ok(value)
    }

    /// Reads a variable-width (VBR) field with chunk width `width` (2..=32).
    ///
    /// # Errors
    /// Fails on an invalid width, truncation, or a value wider than 64 bits.
    pub fn read_vbr(&mut self, width: u32) -> Result<u64, BitError> {
        if !(2..=32).contains(&width) {
            return Err(self.err(format!("invalid VBR width {width}")));
        }
        let data_bits = width - 1;
        let hi = 1u64 << data_bits;
        let mut value = 0u64;
        let mut shift = 0u32;
        loop {
            let chunk = self.read(width)?;
            let payload = chunk & (hi - 1);
            if shift < 64 {
                let shifted = payload << shift;
                if shifted >> shift != payload {
                    return Err(self.err("VBR value exceeds 64 bits"));
                }
                value |= shifted;
            } else if payload != 0 {
                return Err(self.err("VBR value exceeds 64 bits"));
            }
            if chunk & hi == 0 {
                return Ok(value);
            }
            shift += data_bits;
            if shift > 128 {
                return Err(self.err("VBR continuation chain too long"));
            }
        }
    }

    /// Skips to the next 32-bit boundary.
    ///
    /// # Errors
    /// Fails if the boundary lies past the end of the data.
    pub fn align32(&mut self) -> Result<(), BitError> {
        let aligned = self.pos.div_ceil(32) * 32;
        if aligned > self.len {
            return Err(self.err("alignment past the end of bitstream"));
        }
        self.pos = aligned;
        Ok(())
    }

    fn read_bytes(&mut self, n: u64) -> Result<Vec<u8>, BitError> {
        if self.pos % 8 != 0 {
            return Err(self.err("blob is not byte aligned"));
        }
        let bits = n
            .checked_mul(8)
            .ok_or_else(|| self.err("blob length overflow"))?;
        if bits > self.remaining() {
            return Err(self.err(format!("blob of {n} bytes exceeds the remaining data")));
        }
        let start = usize::try_from(self.pos / 8).map_err(|_| self.err("position overflow"))?;
        let end = start + usize::try_from(n).map_err(|_| self.err("blob length overflow"))?;
        let out = self
            .data
            .get(start..end)
            .ok_or_else(|| self.err("blob out of range"))?
            .to_vec();
        self.pos += bits;
        Ok(out)
    }
}

/// Operand encoding of an abbreviation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbbrevOp {
    /// Constant value.
    Literal(u64),
    /// Fixed-width field.
    Fixed(u32),
    /// VBR field.
    Vbr(u32),
    /// Array; the element encoding is the next operand.
    Array,
    /// 6-bit character.
    Char6,
    /// Byte blob (must be last).
    Blob,
}

/// An abbreviation definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Abbrev {
    /// Operand encodings.
    pub ops: Vec<AbbrevOp>,
}

/// A record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    /// Record code.
    pub code: u32,
    /// Operands (char6 values are decoded to ASCII).
    pub ops: Vec<u64>,
    /// Blob payload, if the abbreviation has one.
    pub blob: Option<Vec<u8>>,
    /// Abbreviation id used (`None` = unabbreviated).
    pub abbrev: Option<u32>,
}

impl Record {
    /// Interprets the operands from `start` on as a string of byte values.
    #[must_use]
    pub fn string_from(&self, start: usize) -> String {
        self.ops
            .iter()
            .skip(start)
            .map(|&c| char::from(u8::try_from(c).unwrap_or(b'?')))
            .collect()
    }
}

/// A block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// Block id.
    pub id: u32,
    /// Bit offset of the block's `ENTER_SUBBLOCK`.
    pub bit_offset: u64,
    /// Records in order.
    pub records: Vec<Record>,
    /// Nested blocks in order.
    pub blocks: Vec<Block>,
}

impl Block {
    /// Nested blocks with the given id.
    pub fn children(&self, id: u32) -> impl Iterator<Item = &Block> {
        self.blocks.iter().filter(move |b| b.id == id)
    }

    /// Records with the given code.
    pub fn records_with(&self, code: u32) -> impl Iterator<Item = &Record> {
        self.records.iter().filter(move |r| r.code == code)
    }
}

/// A parsed bitstream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bitstream {
    /// Top-level blocks.
    pub blocks: Vec<Block>,
}

impl Bitstream {
    /// Top-level blocks with the given id.
    pub fn top(&self, id: u32) -> impl Iterator<Item = &Block> {
        self.blocks.iter().filter(move |b| b.id == id)
    }
}

const END_BLOCK: u64 = 0;
const ENTER_SUBBLOCK: u64 = 1;
const DEFINE_ABBREV: u64 = 2;
const UNABBREV_RECORD: u64 = 3;

struct Parser<'a> {
    r: BitReader<'a>,
    blockinfo: BTreeMap<u32, Vec<Abbrev>>,
    records: usize,
}

fn decode_char6(v: u64) -> u64 {
    let c = match v {
        0..=25 => b'a' + u8::try_from(v).unwrap_or(0),
        26..=51 => b'A' + u8::try_from(v - 26).unwrap_or(0),
        52..=61 => b'0' + u8::try_from(v - 52).unwrap_or(0),
        62 => b'.',
        _ => b'_',
    };
    u64::from(c)
}

impl Parser<'_> {
    fn read_abbrev_def(&mut self) -> Result<Abbrev, BitError> {
        let n = self.r.read_vbr(5)?;
        if n == 0 || n > 1024 || n > self.r.remaining() {
            return Err(self.r.err(format!("abbreviation with {n} operands")));
        }
        let mut ops = Vec::new();
        for _ in 0..n {
            let is_literal = self.r.read(1)? == 1;
            if is_literal {
                ops.push(AbbrevOp::Literal(self.r.read_vbr(8)?));
                continue;
            }
            let enc = self.r.read(3)?;
            ops.push(match enc {
                1 => {
                    let w = u32::try_from(self.r.read_vbr(5)?).unwrap_or(u32::MAX);
                    if w > 64 {
                        return Err(self.r.err(format!("fixed width {w}")));
                    }
                    AbbrevOp::Fixed(w)
                }
                2 => {
                    let w = u32::try_from(self.r.read_vbr(5)?).unwrap_or(u32::MAX);
                    if !(2..=32).contains(&w) {
                        return Err(self.r.err(format!("VBR width {w}")));
                    }
                    AbbrevOp::Vbr(w)
                }
                3 => AbbrevOp::Array,
                4 => AbbrevOp::Char6,
                5 => AbbrevOp::Blob,
                other => return Err(self.r.err(format!("unknown abbreviation encoding {other}"))),
            });
        }
        // Structural validation: Array must be second-to-last with a scalar element; Blob must be last; first op cannot be Array/Blob.
        for (i, op) in ops.iter().enumerate() {
            match op {
                AbbrevOp::Array => {
                    if i + 2 != ops.len() || matches!(ops[i + 1], AbbrevOp::Array | AbbrevOp::Blob)
                    {
                        return Err(self
                            .r
                            .err("array must be followed by exactly one scalar element encoding"));
                    }
                    if matches!(ops[i + 1], AbbrevOp::Fixed(0)) {
                        return Err(self.r.err("array of zero-width elements"));
                    }
                }
                AbbrevOp::Blob if i + 1 != ops.len() => {
                    return Err(self.r.err("blob must be the last operand"))
                }
                _ => {}
            }
        }
        if matches!(ops.first(), Some(AbbrevOp::Array | AbbrevOp::Blob)) {
            return Err(self.r.err("record code cannot be an array or blob"));
        }
        Ok(Abbrev { ops })
    }

    fn read_scalar(&mut self, op: AbbrevOp) -> Result<u64, BitError> {
        match op {
            AbbrevOp::Literal(v) => Ok(v),
            AbbrevOp::Fixed(w) => self.r.read(w),
            AbbrevOp::Vbr(w) => self.r.read_vbr(w),
            AbbrevOp::Char6 => Ok(decode_char6(self.r.read(6)?)),
            AbbrevOp::Array | AbbrevOp::Blob => Err(self.r.err("nested array/blob")),
        }
    }

    fn min_bits(op: AbbrevOp) -> u64 {
        match op {
            AbbrevOp::Fixed(w) => u64::from(w),
            AbbrevOp::Vbr(w) => u64::from(w),
            AbbrevOp::Char6 => 6,
            _ => 1,
        }
    }

    fn read_abbreviated(&mut self, abbrev: &Abbrev, id: u32) -> Result<Record, BitError> {
        let mut values = Vec::new();
        let mut blob = None;
        let mut i = 0;
        while i < abbrev.ops.len() {
            match abbrev.ops[i] {
                AbbrevOp::Array => {
                    let elem = abbrev.ops[i + 1];
                    let n = self.r.read_vbr(6)?;
                    let min = Self::min_bits(elem);
                    if n > MAX_OPS as u64 || n.saturating_mul(min) > self.r.remaining() {
                        return Err(self
                            .r
                            .err(format!("array of {n} elements exceeds the remaining data")));
                    }
                    for _ in 0..n {
                        values.push(self.read_scalar(elem)?);
                    }
                    i += 2;
                }
                AbbrevOp::Blob => {
                    let n = self.r.read_vbr(6)?;
                    self.r.align32()?;
                    blob = Some(self.r.read_bytes(n)?);
                    self.r.align32()?;
                    i += 1;
                }
                op => {
                    values.push(self.read_scalar(op)?);
                    i += 1;
                }
            }
        }
        if values.is_empty() {
            return Err(self.r.err("abbreviated record without a code"));
        }
        let code = u32::try_from(values.remove(0))
            .map_err(|_| self.r.err("record code exceeds 32 bits"))?;
        Ok(Record {
            code,
            ops: values,
            blob,
            abbrev: Some(id),
        })
    }

    fn read_unabbreviated(&mut self) -> Result<Record, BitError> {
        let code = u32::try_from(self.r.read_vbr(6)?)
            .map_err(|_| self.r.err("record code exceeds 32 bits"))?;
        let n = self.r.read_vbr(6)?;
        if n > MAX_OPS as u64 || n.saturating_mul(6) > self.r.remaining() {
            return Err(self.r.err(format!(
                "record with {n} operands exceeds the remaining data"
            )));
        }
        let mut ops = Vec::new();
        for _ in 0..n {
            ops.push(self.r.read_vbr(6)?);
        }
        Ok(Record {
            code,
            ops,
            blob: None,
            abbrev: None,
        })
    }

    fn count_record(&mut self) -> Result<(), BitError> {
        self.records += 1;
        if self.records > MAX_RECORDS {
            return Err(self.r.err(format!("more than {MAX_RECORDS} records")));
        }
        Ok(())
    }

    /// Parses the body of a block whose `ENTER_SUBBLOCK` header has been read.
    fn read_block(
        &mut self,
        id: u32,
        bit_offset: u64,
        abbrev_width: u32,
        end_bit: u64,
        depth: usize,
    ) -> Result<Block, BitError> {
        if depth > MAX_DEPTH {
            return Err(self.r.err(format!("block nesting exceeds {MAX_DEPTH}")));
        }
        let mut block = Block {
            id,
            bit_offset,
            records: Vec::new(),
            blocks: Vec::new(),
        };
        let mut abbrevs: Vec<Abbrev> = self.blockinfo.get(&id).cloned().unwrap_or_default();
        let mut cur_bid: Option<u32> = None;
        loop {
            if self.r.position() >= end_bit {
                return Err(self.r.err(format!(
                    "block {id} has no END_BLOCK within its declared length"
                )));
            }
            let abbrev_id = self.r.read(abbrev_width)?;
            match abbrev_id {
                END_BLOCK => {
                    self.r.align32()?;
                    if self.r.position() != end_bit {
                        return Err(self.r.err(format!(
                            "block {id} length mismatch (ends at bit {}, declared {end_bit})",
                            self.r.position()
                        )));
                    }
                    return Ok(block);
                }
                ENTER_SUBBLOCK => {
                    let child = self.enter_block(depth + 1)?;
                    if child.id != BLOCKINFO_BLOCK_ID {
                        block.blocks.push(child);
                    }
                }
                DEFINE_ABBREV => {
                    let a = self.read_abbrev_def()?;
                    if id == BLOCKINFO_BLOCK_ID {
                        let bid = cur_bid.ok_or_else(|| {
                            self.r.err("DEFINE_ABBREV in BLOCKINFO before SETBID")
                        })?;
                        let list = self.blockinfo.entry(bid).or_default();
                        if list.len() >= MAX_ABBREVS {
                            return Err(self.r.err("too many BLOCKINFO abbreviations"));
                        }
                        list.push(a);
                    } else {
                        if abbrevs.len() >= MAX_ABBREVS {
                            return Err(self.r.err("too many abbreviations"));
                        }
                        abbrevs.push(a);
                    }
                }
                UNABBREV_RECORD => {
                    self.count_record()?;
                    let rec = self.read_unabbreviated()?;
                    if id == BLOCKINFO_BLOCK_ID && rec.code == 1 {
                        let bid = rec
                            .ops
                            .first()
                            .copied()
                            .ok_or_else(|| self.r.err("SETBID without operand"))?;
                        cur_bid = Some(
                            u32::try_from(bid)
                                .map_err(|_| self.r.err("SETBID block id exceeds 32 bits"))?,
                        );
                    }
                    block.records.push(rec);
                }
                other => {
                    let idx = usize::try_from(other - 4)
                        .map_err(|_| self.r.err("abbreviation id overflow"))?;
                    let a = abbrevs
                        .get(idx)
                        .cloned()
                        .ok_or_else(|| self.r.err(format!("undefined abbreviation id {other}")))?;
                    self.count_record()?;
                    let rec =
                        self.read_abbreviated(&a, u32::try_from(other).unwrap_or(u32::MAX))?;
                    block.records.push(rec);
                }
            }
        }
    }

    /// Reads an `ENTER_SUBBLOCK` header (after the abbreviation id) and the block.
    fn enter_block(&mut self, depth: usize) -> Result<Block, BitError> {
        let start = self.r.position();
        let id = u32::try_from(self.r.read_vbr(8)?)
            .map_err(|_| self.r.err("block id exceeds 32 bits"))?;
        let width = u32::try_from(self.r.read_vbr(4)?).unwrap_or(u32::MAX);
        if !(1..=32).contains(&width) {
            return Err(self.r.err(format!("abbreviation width {width}")));
        }
        self.r.align32()?;
        let words = self.r.read(32)?;
        let body_start = self.r.position();
        let end_bit = body_start
            .checked_add(words.saturating_mul(32))
            .ok_or_else(|| self.r.err("block length overflow"))?;
        if end_bit > self.r.len {
            return Err(self.r.err(format!(
                "block {id} length of {words} words exceeds the data"
            )));
        }
        self.read_block(id, start, width, end_bit, depth)
    }
}

/// Parses a raw bitstream (no magic) with top-level abbreviation width 2.
///
/// # Errors
/// See [`BitError`].
pub fn parse_stream(data: &[u8]) -> Result<Bitstream, BitError> {
    let mut p = Parser {
        r: BitReader::new(data),
        blockinfo: BTreeMap::new(),
        records: 0,
    };
    let mut blocks = Vec::new();
    while p.r.remaining() >= 32 {
        let save = p.r.position();
        let abbrev_id = p.r.read(2)?;
        if abbrev_id != ENTER_SUBBLOCK {
            // Trailing zero padding after the last block is permitted.
            let from = usize::try_from(save / 8).unwrap_or(usize::MAX);
            if data
                .get(from..)
                .is_some_and(|rest| rest.iter().all(|&b| b == 0))
            {
                break;
            }
            return Err(BitError {
                bit: save,
                message: format!(
                    "expected ENTER_SUBBLOCK at top level, found abbreviation id {abbrev_id}"
                ),
            });
        }
        let b = p.enter_block(1)?;
        if b.id != BLOCKINFO_BLOCK_ID {
            blocks.push(b);
        }
    }
    Ok(Bitstream { blocks })
}

/// LLVM bitcode magic `'B' 'C' 0xC0DE`.
pub const BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];
/// Bitcode wrapper header magic (little-endian `0x0B17C0DE`).
pub const WRAPPER_MAGIC: [u8; 4] = [0xDE, 0xC0, 0x17, 0x0B];

/// `true` if `bytes` start with LLVM bitcode (raw or wrapped).
#[must_use]
pub fn is_bitcode(bytes: &[u8]) -> bool {
    bytes.starts_with(&BITCODE_MAGIC) || bytes.starts_with(&WRAPPER_MAGIC)
}

/// Parses LLVM bitcode (checks the magic, unwraps the optional wrapper header).
///
/// # Errors
/// See [`BitError`].
pub fn parse_bitcode(bytes: &[u8]) -> Result<Bitstream, BitError> {
    let body = if bytes.starts_with(&WRAPPER_MAGIC) {
        let field = |at: usize| -> Result<usize, BitError> {
            let s = bytes.get(at..at + 4).ok_or(BitError {
                bit: 0,
                message: "truncated wrapper header".into(),
            })?;
            Ok(usize::try_from(u32::from_le_bytes([s[0], s[1], s[2], s[3]])).unwrap_or(usize::MAX))
        };
        let (off, size) = (field(8)?, field(12)?);
        let end = off.checked_add(size).ok_or(BitError {
            bit: 0,
            message: "wrapper range overflow".into(),
        })?;
        bytes.get(off..end).ok_or(BitError {
            bit: 0,
            message: "wrapper range outside the data".into(),
        })?
    } else {
        bytes
    };
    if !body.starts_with(&BITCODE_MAGIC) {
        return Err(BitError {
            bit: 0,
            message: "missing 'BC' 0xC0DE magic".into(),
        });
    }
    parse_stream(&body[4..])
}
