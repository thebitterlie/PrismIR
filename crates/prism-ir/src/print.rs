// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic textual form of the IR.
//!
//! ```text
//! func @main wave64 {
//!   param %0: u32 uniform "exec_lo"
//! bb0:
//!   br bb1
//! bb1(%3: u32):
//!   ; if.masked cond=bb1 then=bb2 else=bb3 merge=bb4 save=s[0:1]
//!   %4: f32 = fadd %1, %2                    ; 0x0010  v_add_f32 v2, v0, v1
//!   br_if %5 [execz], bb3(), bb2()
//! }
//! ```

use core::fmt::{self, Write as _};

use crate::function::{Function, ValueId};
use crate::inst::{BlockCall, BranchKind, FloatFlags, Omod, Opcode, Terminator};
use crate::types::Uniformity;

const COMMENT_COLUMN: usize = 48;

/// Renders `f` as text.
#[must_use]
pub fn print_function(f: &Function) -> String {
    let mut out = String::new();
    // Writing to a `String` cannot fail.
    let _ = write_function(&mut out, f);
    out
}

fn uniformity_tag(u: Uniformity) -> &'static str {
    match u {
        Uniformity::Uniform => " uniform",
        Uniformity::QuadUniform => " quad_uniform",
        Uniformity::Constant | Uniformity::Divergent => "",
    }
}

fn write_value_decl(out: &mut String, f: &Function, v: ValueId) -> fmt::Result {
    match f.values.get(v) {
        Some(d) => write!(out, "{v}: {}{}", d.ty, uniformity_tag(d.uniformity)),
        None => write!(out, "{v}: <invalid>"),
    }
}

fn write_call(out: &mut String, c: &BlockCall) -> fmt::Result {
    write!(out, "{}(", c.block)?;
    for (i, a) in c.args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write!(out, "{a}")?;
    }
    out.push(')');
    Ok(())
}

fn write_flags(out: &mut String, flags: &FloatFlags) -> fmt::Result {
    if flags.is_none() {
        return Ok(());
    }
    out.push_str(" [");
    let mut parts: Vec<String> = Vec::new();
    for i in 0..3u8 {
        if flags.abs & (1 << i) != 0 {
            parts.push(format!("abs({i})"));
        }
        if flags.neg & (1 << i) != 0 {
            parts.push(format!("neg({i})"));
        }
    }
    if flags.clamp {
        parts.push("clamp".into());
    }
    match flags.omod {
        Omod::None => {}
        Omod::Mul2 => parts.push("mul:2".into()),
        Omod::Mul4 => parts.push("mul:4".into()),
        Omod::Div2 => parts.push("div:2".into()),
    }
    out.push_str(&parts.join(" "));
    out.push(']');
    Ok(())
}

fn pad_to(out: &mut String, line_start: usize) {
    let len = out.len() - line_start;
    if len < COMMENT_COLUMN {
        out.extend(core::iter::repeat_n(' ', COMMENT_COLUMN - len));
    } else {
        out.push(' ');
    }
}

fn write_function(out: &mut String, f: &Function) -> fmt::Result {
    write!(out, "func @{} {}", f.name, f.wave)?;
    if f.float_mode != crate::types::FloatMode::default() {
        write!(
            out,
            " [denorm f32={} f16={}]",
            f.float_mode.f32.name(),
            f.float_mode.f16.name()
        )?;
    }
    out.push_str(" {\n");
    for &p in &f.params {
        out.push_str("  param ");
        write_value_decl(out, f, p)?;
        if let Some(name) = f.values.get(p).and_then(|d| d.name.as_deref()) {
            write!(out, " \"{name}\"")?;
        }
        out.push('\n');
    }
    for (b, data) in f.blocks.iter() {
        write!(out, "{b}")?;
        if !data.params.is_empty() {
            out.push('(');
            for (i, &p) in data.params.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value_decl(out, f, p)?;
            }
            out.push(')');
        }
        out.push_str(":\n");
        for a in &data.annotations {
            writeln!(out, "  ; {a}")?;
        }
        for &i in &data.insts {
            let line_start = out.len();
            let inst = &f.insts[i];
            out.push_str("  ");
            for (k, &r) in inst.results.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                write_value_decl(out, f, r)?;
            }
            if !inst.results.is_empty() {
                out.push_str(" = ");
            }
            out.push_str(&inst.op.name());
            if let Opcode::Const(c) = &inst.op {
                write!(out, " {c}")?;
            }
            for (k, a) in inst.args.iter().enumerate() {
                out.push_str(if k == 0 { " " } else { ", " });
                write!(out, "{a}")?;
            }
            write_flags(out, &inst.flags)?;
            if let Some(o) = &inst.origin {
                pad_to(out, line_start);
                write!(out, "; 0x{:04x}  {}", o.offset, o.text)?;
            }
            out.push('\n');
        }
        out.push_str("  ");
        match &data.terminator {
            None => out.push_str("<no terminator>"),
            Some(Terminator::Return) => out.push_str("ret"),
            Some(Terminator::Unreachable) => out.push_str("unreachable"),
            Some(Terminator::Br(c)) => {
                out.push_str("br ");
                write_call(out, c)?;
            }
            Some(Terminator::BrIf {
                cond,
                then_dest,
                else_dest,
                kind,
            }) => {
                write!(out, "br_if {cond}")?;
                match kind {
                    BranchKind::Uniform => {}
                    BranchKind::ExecZero => out.push_str(" [execz]"),
                    BranchKind::ExecNonZero => out.push_str(" [execnz]"),
                }
                out.push_str(", ");
                write_call(out, then_dest)?;
                out.push_str(", ");
                write_call(out, else_dest)?;
            }
        }
        out.push('\n');
    }
    out.push_str("}\n");
    Ok(())
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&print_function(self))
    }
}
