// SPDX-License-Identifier: GPL-3.0-or-later
//! Text form of a SPIR-V module (`%id = OpName %type operands…`), driven by the shared schema.
//!
//! Operands are printed in their binary order: ids as `%n`, literals as
//! decimal numbers, strings quoted.

use core::fmt::Write as _;

use super::spec::{schema, Kind};
use super::verify::parse;

fn string_at(ops: &[u32], i: usize) -> Option<(String, usize)> {
    let mut bytes = Vec::new();
    for (k, w) in ops.iter().enumerate().skip(i) {
        for b in w.to_le_bytes() {
            if b == 0 {
                return Some((String::from_utf8_lossy(&bytes).into_owned(), k + 1));
            }
            bytes.push(b);
        }
    }
    None
}

/// Disassembles `words`; unknown instructions are printed raw.
#[must_use]
pub fn disassemble(words: &[u32]) -> String {
    let mut out = String::new();
    let (bound, insts) = match parse(words) {
        Ok(x) => x,
        Err(e) => return format!("; invalid module: {e}\n"),
    };
    let _ = writeln!(out, "; SPIR-V 1.6, generator 0, bound {bound}");
    for p in &insts {
        let Some((name, kinds)) = schema(p.opcode) else {
            let _ = writeln!(out, "         Op{} {:?}", p.opcode, p.operands);
            continue;
        };
        let ops = &p.operands;
        let mut result = None;
        let mut parts: Vec<String> = Vec::new();
        let mut i = 0;
        for k in kinds {
            if i >= ops.len()
                && !matches!(
                    k,
                    Kind::Ids
                        | Kind::Lits
                        | Kind::PhiPairs
                        | Kind::ImageOperands
                        | Kind::MemoryAccess
                        | Kind::OptId
                )
            {
                parts.push("<missing>".into());
                break;
            }
            match k {
                Kind::Result => {
                    result = Some(ops[i]);
                    i += 1;
                }
                Kind::ResultType | Kind::Id => {
                    parts.push(format!("%{}", ops[i]));
                    i += 1;
                }
                Kind::OptId => {
                    if i < ops.len() {
                        parts.push(format!("%{}", ops[i]));
                        i += 1;
                    }
                }
                Kind::Lit => {
                    parts.push(ops[i].to_string());
                    i += 1;
                }
                Kind::Str => match string_at(ops, i) {
                    Some((s, next)) => {
                        parts.push(format!("\"{s}\""));
                        i = next;
                    }
                    None => {
                        parts.push("<bad string>".into());
                        i = ops.len();
                    }
                },
                Kind::Ids | Kind::PhiPairs => {
                    parts.extend(ops[i..].iter().map(|v| format!("%{v}")));
                    i = ops.len();
                }
                Kind::Lits | Kind::MemoryAccess | Kind::Decoration => {
                    parts.extend(ops[i..].iter().map(ToString::to_string));
                    i = ops.len();
                }
                Kind::ImageOperands => {
                    if i < ops.len() {
                        parts.push(format!("0x{:x}", ops[i]));
                        parts.extend(ops[i + 1..].iter().map(|v| format!("%{v}")));
                    }
                    i = ops.len();
                }
                Kind::ExtInstOperands => {
                    parts.push(ops[i].to_string());
                    parts.extend(ops[i + 1..].iter().map(|v| format!("%{v}")));
                    i = ops.len();
                }
            }
        }
        match result {
            Some(r) => {
                let _ = write!(out, "{:>8} = {name}", format!("%{r}"));
            }
            None => {
                let _ = write!(out, "           {name}");
            }
        }
        for part in parts {
            out.push(' ');
            out.push_str(&part);
        }
        out.push('\n');
    }
    out
}
