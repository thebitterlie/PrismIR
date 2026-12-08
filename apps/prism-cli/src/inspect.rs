// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism inspect`: static view of a shader (disassembly, CFG, IR, diagnostics).

use core::fmt::Write as _;
use std::process::ExitCode;

use prism_frontend::dxil::{self, bitstream};
use prism_frontend::hexfile::{looks_like_hex_text, parse_hex_words};
use prism_frontend::rdna2::cfg::{BlockEnd, LoopKind, MachineCfg, MaskRegion};
use prism_frontend::rdna2::{decode_all, lift, listing, LiftOptions, LiveInAbi};
use prism_ir::bindless::{
    lower_bindless, BindingLayout, DescriptorRange, DescriptorTable, OobPolicy,
};
use prism_ir::repair::{fix_divergent_derivatives, repair, sanitize, NanPolicy, RepairOptions};
use prism_ir::{
    print_function, structure, uniformity, Diagnostic, Function, Opcode, Severity, WaveWidth,
};

use crate::EX_USAGE;

/// Maximum input size read from disk (64 MiB).
const MAX_INPUT: u64 = 64 << 20;

#[derive(Debug)]
struct Options {
    path: String,
    disasm: bool,
    cfg: bool,
    dump_ir: bool,
    check_nans: bool,
    check_divergence: bool,
    repair: bool,
    strict: bool,
    wave: WaveWidth,
    target_wave: Option<WaveWidth>,
    bindless: bool,
    descriptor_count: Option<u32>,
    tables: Vec<DescriptorTable>,
    sgprs: Option<u8>,
    vgprs: Option<u16>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        path: String::new(),
        disasm: false,
        cfg: false,
        dump_ir: false,
        check_nans: false,
        check_divergence: false,
        repair: false,
        strict: false,
        wave: WaveWidth::Wave64,
        target_wave: None,
        bindless: false,
        descriptor_count: None,
        tables: Vec::new(),
        sgprs: None,
        vgprs: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match a.as_str() {
            "--disasm" => o.disasm = true,
            "--cfg" => o.cfg = true,
            "--dump-ir" => o.dump_ir = true,
            "--check-nans" => o.check_nans = true,
            "--check-divergence" => o.check_divergence = true,
            "--repair" => o.repair = true,
            "--strict-precision" => o.strict = true,
            "--bindless" => o.bindless = true,
            "--target-wave-size" => {
                o.target_wave = Some(match value("--target-wave-size")?.as_str() {
                    "32" => WaveWidth::Wave32,
                    "64" => WaveWidth::Wave64,
                    other => {
                        return Err(format!(
                            "--target-wave-size must be 32 or 64, not `{other}`"
                        ))
                    }
                });
            }
            "--descriptor-count" => {
                o.descriptor_count = Some(
                    value("--descriptor-count")?
                        .parse()
                        .map_err(|e| format!("--descriptor-count: {e}"))?,
                );
            }
            "--descriptor-table" => o.tables.push(parse_table(&value("--descriptor-table")?)?),
            "--wave-mode" => {
                o.wave = match value("--wave-mode")?.as_str() {
                    "wave32" => WaveWidth::Wave32,
                    "wave64" => WaveWidth::Wave64,
                    other => return Err(format!("unknown wave mode `{other}`")),
                }
            }
            "--live-in-sgprs" => {
                o.sgprs = Some(
                    value("--live-in-sgprs")?
                        .parse()
                        .map_err(|e| format!("--live-in-sgprs: {e}"))?,
                )
            }
            "--live-in-vgprs" => {
                o.vgprs = Some(
                    value("--live-in-vgprs")?
                        .parse()
                        .map_err(|e| format!("--live-in-vgprs: {e}"))?,
                )
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option `{flag}`")),
            path if o.path.is_empty() => o.path = path.to_owned(),
            extra => return Err(format!("unexpected argument `{extra}`")),
        }
    }
    if o.path.is_empty() {
        return Err("missing <shader> argument".into());
    }
    if !(o.disasm || o.cfg || o.needs_ir()) {
        o.disasm = true;
        o.cfg = true;
    }
    Ok(o)
}

pub(crate) fn read_input(path: &str) -> Result<Vec<u8>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{path}: {e}"))?;
    if meta.len() > MAX_INPUT {
        return Err(format!(
            "{path}: {} bytes exceeds the {MAX_INPUT}-byte input limit",
            meta.len()
        ));
    }
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

/// Runs `prism inspect`.
pub fn run(args: &[String]) -> ExitCode {
    let opts = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("prism inspect: {e}");
            return ExitCode::from(EX_USAGE);
        }
    };
    let bytes = match read_input(&opts.path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("prism inspect: {e}");
            return ExitCode::from(1);
        }
    };
    let mut out = String::new();
    let mut diags: Vec<Diagnostic> = Vec::new();

    let result = if dxil::container::is_container(&bytes) {
        inspect_dxil(&bytes, &opts, &mut out, &mut diags)
    } else if bitstream::is_bitcode(&bytes) {
        inspect_bitcode(&bytes, &mut out)
    } else if bytes.starts_with(&[0x03, 0x02, 0x23, 0x07]) {
        eprintln!("prism inspect: SPIR-V input is recognised but the SPIR-V reader is not implemented yet");
        return ExitCode::from(2);
    } else {
        inspect_rdna2(&bytes, &opts, &mut out, &mut diags)
    };
    if let Err(e) = result {
        print!("{out}");
        eprintln!("prism inspect: {e}");
        return ExitCode::from(1);
    }

    if !diags.is_empty() {
        out.push_str("\n== diagnostics ==\n");
        for d in &diags {
            let _ = writeln!(out, "{d}");
        }
    }
    print!("{out}");
    match diags.iter().map(|d| d.severity).max() {
        Some(Severity::Error) => ExitCode::from(11),
        Some(Severity::Warning) => ExitCode::from(10),
        _ => ExitCode::SUCCESS,
    }
}

fn inspect_rdna2(
    bytes: &[u8],
    o: &Options,
    out: &mut String,
    diags: &mut Vec<Diagnostic>,
) -> Result<(), String> {
    let code = if looks_like_hex_text(bytes) {
        let text = core::str::from_utf8(bytes).map_err(|e| e.to_string())?;
        parse_hex_words(text).map_err(|e| format!("{}: {e}", o.path))?
    } else {
        bytes.to_vec()
    };
    let insts = decode_all(&code).map_err(|e| e.to_string())?;
    let _ = writeln!(
        out,
        "; prism inspect {} — rdna2, {}, {} instructions, {} bytes",
        o.path,
        o.wave,
        insts.len(),
        code.len()
    );
    if o.disasm {
        out.push_str("\n== disassembly ==\n");
        out.push_str(&listing(&insts, &code, o.wave));
    }
    let cfg = MachineCfg::build(&insts).map_err(|e| e.to_string())?;
    diags.extend(cfg.diagnostics.iter().cloned());
    if o.cfg {
        out.push_str("\n== cfg ==\n");
        write_cfg(out, &cfg, &insts);
    }
    if o.needs_ir() {
        let abi = match (o.sgprs, o.vgprs) {
            (None, None) => None,
            (s, v) => Some(LiveInAbi {
                sgprs: s.unwrap_or(106),
                vgprs: v.unwrap_or(256),
            }),
        };
        let stem = std::path::Path::new(&o.path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("main");
        let name: String = stem
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let lifted = lift(
            &insts,
            &cfg,
            &LiftOptions {
                name,
                wave: o.wave,
                abi,
            },
        )
        .map_err(|e| e.to_string())?;
        diags.extend(lifted.diagnostics);
        analyze_function(lifted.function, o, out, diags)?;
    }
    Ok(())
}

impl Options {
    fn needs_ir(&self) -> bool {
        self.dump_ir
            || self.repair
            || self.check_nans
            || self.check_divergence
            || self.target_wave.is_some()
            || self.bindless
    }
}

/// `sBASE:STRIDE:COUNT`, e.g. `s0:32:64`.
pub(crate) fn parse_table(spec: &str) -> Result<DescriptorTable, String> {
    let bad = || format!("--descriptor-table expects sBASE:STRIDE:COUNT, got `{spec}`");
    let mut parts = spec.split(':');
    let base = parts
        .next()
        .and_then(|b| b.strip_prefix('s'))
        .and_then(|b| b.parse().ok())
        .ok_or_else(bad)?;
    let stride = parts
        .next()
        .and_then(|x| x.parse().ok())
        .filter(|s: &u32| *s > 0)
        .ok_or_else(bad)?;
    let count = parts.next().and_then(|x| x.parse().ok()).ok_or_else(bad)?;
    if parts.next().is_some() {
        return Err(bad());
    }
    Ok(DescriptorTable {
        base_sgpr: base,
        stride,
        count,
    })
}

/// Layout covering every descriptor range used by `f`, sized by `--descriptor-count`.
fn layout_for(f: &Function, o: &Options) -> BindingLayout {
    let mut ranges: Vec<DescriptorRange> = Vec::new();
    for (_, i) in f.placed_insts() {
        if let Opcode::CreateHandle { class, range, .. } = f.insts[i].op {
            if !ranges.iter().any(|r| r.class == class && r.range == range) {
                ranges.push(DescriptorRange {
                    class,
                    range,
                    count: o.descriptor_count,
                });
            }
        }
    }
    BindingLayout {
        ranges,
        resource_heap: o.descriptor_count,
        sampler_heap: o.descriptor_count,
        tables: o.tables.clone(),
        policy: OobPolicy::Clamp,
    }
}

/// Region-annotated copy of `f` for display.
fn annotated(f: &Function) -> Function {
    let mut g = f.clone();
    let s = structure::analyze(&g);
    uniformity::analyze(&mut g, &s);
    structure::annotate(&mut g, &s);
    g
}

/// Static checks and repairs on a lifted function (`ARCHITECTURE.md` §5.5).
fn analyze_function(
    f: Function,
    o: &Options,
    out: &mut String,
    diags: &mut Vec<Diagnostic>,
) -> Result<(), String> {
    let mut f = f;
    let mut applied = Vec::new();
    if o.bindless {
        let layout = layout_for(&f, o);
        diags.extend(lower_bindless(&mut f, &layout));
        applied.push("bindless lowering".to_owned());
    }
    if let Some(target) = o.target_wave {
        let source = f.wave;
        let lowered = prism_wave::lower(&f, target).map_err(|e| e.to_string())?;
        diags.extend(lowered.diagnostics);
        f = lowered.function;
        applied.push(format!("{source} -> {target} lowering"));
    }
    if o.dump_ir && !applied.is_empty() {
        let _ = writeln!(out, "\n; transformations: {}", applied.join(", "));
    }
    if o.dump_ir {
        out.push_str("\n== ir ==\n");
        out.push_str(&print_function(&annotated(&f)));
    }
    if o.check_divergence {
        let mut g = f.clone();
        for d in fix_divergent_derivatives(&mut g) {
            diags.push(if d.code == "I-DERIV-FIXED" {
                Diagnostic::new(
                    "W-DERIV-003",
                    Severity::Warning,
                    d.offset,
                    format!("implicit derivative in divergent control flow (repairable with --repair): {}", d.message),
                )
            } else {
                d
            });
        }
    }
    if o.check_nans {
        let mut g = f.clone();
        for d in sanitize(&mut g, NanPolicy::REPAIR) {
            if d.code.starts_with("I-NAN") {
                diags.push(Diagnostic::new(
                    "W-NAN-001",
                    Severity::Warning,
                    d.offset,
                    format!("possible NaN/Inf source: {}", d.message),
                ));
            }
        }
    }
    if o.repair {
        let mut g = f;
        let opts = if o.strict {
            RepairOptions::STRICT
        } else {
            RepairOptions::REPAIR
        };
        let found = repair(&mut g, &opts)
            .map_err(|errs| format!("repair produced invalid IR: {errs:?}"))?;
        let _ = writeln!(
            out,
            "\n== ir (repaired{}) ==",
            if o.strict { ", strict precision" } else { "" }
        );
        out.push_str(&print_function(&g));
        diags.extend(found);
    }
    Ok(())
}

fn write_cfg(out: &mut String, cfg: &MachineCfg, insts: &[prism_frontend::rdna2::Inst]) {
    for (i, b) in cfg.blocks.iter().enumerate() {
        let first = insts[b.start].offset;
        let last = insts[b.end - 1].offset;
        let term = match b.term {
            BlockEnd::Fallthrough(t) => format!("fallthrough -> B{t}"),
            BlockEnd::Jump(t) => format!("jump -> B{t}"),
            BlockEnd::Branch {
                cond,
                taken,
                fallthrough,
            } => format!("branch {cond:?} -> B{taken} else B{fallthrough}"),
            BlockEnd::EndProgram => "end".into(),
            BlockEnd::Indirect => "indirect (unsupported)".into(),
            BlockEnd::FallOffEnd => "falls off the end".into(),
        };
        let _ = writeln!(out, "  B{i}: 0x{first:04x}..=0x{last:04x}  {term}");
    }
    for r in &cfg.regions {
        match r {
            MaskRegion::IfThen {
                cond,
                then_entry,
                merge,
                save,
            } => {
                let _ = writeln!(
                    out,
                    "  region if:      cond=B{cond} then=B{then_entry} merge=B{merge} save={}",
                    save.display(2, None)
                );
            }
            MaskRegion::IfElse {
                cond,
                then_entry,
                else_entry,
                merge,
                save,
            } => {
                let _ = writeln!(out, "  region if/else: cond=B{cond} then=B{then_entry} else=B{else_entry} merge=B{merge} save={}", save.display(2, None));
            }
        }
    }
    for l in &cfg.loops {
        let kind = match l.kind {
            LoopKind::Uniform => "uniform",
            LoopKind::Divergent => "divergent",
        };
        let body: Vec<String> = l.body.iter().map(|b| format!("B{b}")).collect();
        let _ = write!(
            out,
            "  loop {kind}: header=B{} body=[{}]",
            l.header,
            body.join(", ")
        );
        if let Some(m) = l.break_mask {
            let _ = write!(out, " break_mask={}", m.display(2, None));
        }
        out.push('\n');
    }
    if cfg.irreducible {
        out.push_str("  irreducible control flow present\n");
    }
}

fn inspect_dxil(
    bytes: &[u8],
    o: &Options,
    out: &mut String,
    diags: &mut Vec<Diagnostic>,
) -> Result<(), String> {
    let shader = dxil::read_container(bytes).map_err(|e| e.to_string())?;
    let _ = writeln!(
        out,
        "; prism inspect {} — DXBC container, {}_{}_{}",
        o.path,
        shader.kind.prefix(),
        shader.shader_model.0,
        shader.shader_model.1
    );
    let _ = writeln!(out, "parts:       {}", shader.parts.join(", "));
    let _ = writeln!(out, "dxil:        version 0x{:x}", shader.dxil_version);
    out.push_str(&shader.module.report());
    let ops = shader.module.dx_ops();
    if !ops.is_empty() {
        let _ = writeln!(out, "dx.op intrinsics: {}", ops.join(", "));
    }
    if o.needs_ir() {
        let lifted =
            dxil::lift_module(&shader.stream, &shader.module).map_err(|e| e.to_string())?;
        diags.extend(lifted.diagnostics);
        analyze_function(lifted.function, o, out, diags)?;
    }
    Ok(())
}

fn inspect_bitcode(bytes: &[u8], out: &mut String) -> Result<(), String> {
    let stream = bitstream::parse_bitcode(bytes).map_err(|e| e.to_string())?;
    let module = dxil::summarize(&stream).map_err(|e| e.to_string())?;
    out.push_str("; prism inspect — raw LLVM bitcode\n");
    out.push_str(&module.report());
    Ok(())
}
