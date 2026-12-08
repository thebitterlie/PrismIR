// SPDX-License-Identifier: GPL-3.0-or-later
//! LLVM bitstream writer: the inverse of [`super::bitstream`].
//!
//! Used to build synthetic test modules today and by the DXIL backend in
//! Milestone 4. Only abbreviation-id width bookkeeping is done here; callers
//! decide which abbreviations to define.

use super::bitstream::{AbbrevOp, BITCODE_MAGIC};

/// Bit-level writer.
#[derive(Clone, Debug, Default)]
pub struct BitWriter {
    out: Vec<u8>,
    cur: u64,
    cur_bits: u32,
    /// Stack of (abbreviation width, byte index of the length word).
    blocks: Vec<(u32, usize)>,
    width: u32,
}

impl BitWriter {
    /// Creates a writer for a raw stream (top-level abbreviation width 2).
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 2,
            ..Self::default()
        }
    }

    /// Creates a writer that starts with the LLVM bitcode magic.
    #[must_use]
    pub fn with_bitcode_magic() -> Self {
        let mut w = Self::new();
        for b in BITCODE_MAGIC {
            w.emit(u64::from(b), 8);
        }
        w
    }

    /// Writes a fixed-width field (`width <= 64`).
    pub fn emit(&mut self, value: u64, width: u32) {
        let mut remaining = width;
        let mut v = value;
        while remaining > 0 {
            let space = 32 - self.cur_bits;
            let take = space.min(remaining);
            let mask = if take == 64 {
                u64::MAX
            } else {
                (1u64 << take) - 1
            };
            self.cur |= (v & mask) << self.cur_bits;
            self.cur_bits += take;
            remaining -= take;
            v = if take >= 64 { 0 } else { v >> take };
            if self.cur_bits == 32 {
                self.flush_word();
            }
        }
    }

    fn flush_word(&mut self) {
        let word = u32::try_from(self.cur & 0xFFFF_FFFF).unwrap_or(0);
        self.out.extend_from_slice(&word.to_le_bytes());
        self.cur = 0;
        self.cur_bits = 0;
    }

    /// Writes a VBR field.
    pub fn emit_vbr(&mut self, mut value: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        loop {
            let chunk = value & (hi - 1);
            value >>= width - 1;
            if value == 0 {
                self.emit(chunk, width);
                return;
            }
            self.emit(chunk | hi, width);
        }
    }

    /// Pads with zeros to the next 32-bit boundary.
    pub fn align32(&mut self) {
        if self.cur_bits > 0 {
            self.flush_word();
        }
    }

    /// Opens a block.
    pub fn enter_block(&mut self, id: u32, abbrev_width: u32) {
        self.emit(1, self.width);
        self.emit_vbr(u64::from(id), 8);
        self.emit_vbr(u64::from(abbrev_width), 4);
        self.align32();
        let len_at = self.out.len();
        self.emit(0, 32);
        self.blocks.push((self.width, len_at));
        self.width = abbrev_width;
    }

    /// Closes the innermost block and patches its length.
    pub fn end_block(&mut self) {
        self.emit(0, self.width);
        self.align32();
        if let Some((outer, len_at)) = self.blocks.pop() {
            let words = (self.out.len() - len_at - 4) / 4;
            let w = u32::try_from(words).unwrap_or(u32::MAX).to_le_bytes();
            self.out[len_at..len_at + 4].copy_from_slice(&w);
            self.width = outer;
        }
    }

    /// Writes an unabbreviated record.
    pub fn record(&mut self, code: u32, ops: &[u64]) {
        self.emit(3, self.width);
        self.emit_vbr(u64::from(code), 6);
        self.emit_vbr(u64::try_from(ops.len()).unwrap_or(0), 6);
        for &o in ops {
            self.emit_vbr(o, 6);
        }
    }

    /// Writes a `DEFINE_ABBREV`.
    pub fn define_abbrev(&mut self, ops: &[AbbrevOp]) {
        self.emit(2, self.width);
        self.emit_vbr(u64::try_from(ops.len()).unwrap_or(0), 5);
        for op in ops {
            match *op {
                AbbrevOp::Literal(v) => {
                    self.emit(1, 1);
                    self.emit_vbr(v, 8);
                }
                AbbrevOp::Fixed(w) => {
                    self.emit(0, 1);
                    self.emit(1, 3);
                    self.emit_vbr(u64::from(w), 5);
                }
                AbbrevOp::Vbr(w) => {
                    self.emit(0, 1);
                    self.emit(2, 3);
                    self.emit_vbr(u64::from(w), 5);
                }
                AbbrevOp::Array => {
                    self.emit(0, 1);
                    self.emit(3, 3);
                }
                AbbrevOp::Char6 => {
                    self.emit(0, 1);
                    self.emit(4, 3);
                }
                AbbrevOp::Blob => {
                    self.emit(0, 1);
                    self.emit(5, 3);
                }
            }
        }
    }

    /// Writes a record using abbreviation `id` whose definition is `abbrev`.
    /// `values` lists the code followed by the operands; `blob` fills a blob operand.
    pub fn abbrev_record(
        &mut self,
        id: u32,
        abbrev: &[AbbrevOp],
        values: &[u64],
        blob: Option<&[u8]>,
    ) {
        self.emit(u64::from(id), self.width);
        let mut vi = 0;
        let mut i = 0;
        let scalar = |w: &mut Self, op: AbbrevOp, v: u64| match op {
            AbbrevOp::Fixed(n) => w.emit(v, n),
            AbbrevOp::Vbr(n) => w.emit_vbr(v, n),
            AbbrevOp::Char6 => w.emit(encode_char6(v), 6),
            AbbrevOp::Literal(_) | AbbrevOp::Array | AbbrevOp::Blob => {}
        };
        while i < abbrev.len() {
            match abbrev[i] {
                AbbrevOp::Literal(_) => {
                    vi += 1;
                    i += 1;
                }
                AbbrevOp::Array => {
                    let elem = abbrev[i + 1];
                    let rest = &values[vi.min(values.len())..];
                    self.emit_vbr(u64::try_from(rest.len()).unwrap_or(0), 6);
                    for &v in rest {
                        scalar(self, elem, v);
                    }
                    vi = values.len();
                    i += 2;
                }
                AbbrevOp::Blob => {
                    let b = blob.unwrap_or(&[]);
                    self.emit_vbr(u64::try_from(b.len()).unwrap_or(0), 6);
                    self.align32();
                    for &x in b {
                        self.emit(u64::from(x), 8);
                    }
                    self.align32();
                    i += 1;
                }
                op => {
                    scalar(self, op, values.get(vi).copied().unwrap_or(0));
                    vi += 1;
                    i += 1;
                }
            }
        }
    }

    /// Finishes the stream (pads to 32 bits) and returns the bytes.
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        self.align32();
        self.out
    }
}

fn encode_char6(c: u64) -> u64 {
    match u8::try_from(c).unwrap_or(b'_') {
        b @ b'a'..=b'z' => u64::from(b - b'a'),
        b @ b'A'..=b'Z' => u64::from(b - b'A') + 26,
        b @ b'0'..=b'9' => u64::from(b - b'0') + 52,
        b'.' => 62,
        _ => 63,
    }
}
