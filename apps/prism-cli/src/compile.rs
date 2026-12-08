// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism compile`: lift → bindless → repair → wave lowering → SPIR-V 1.6.

use std::process::ExitCode;

use prism_backend::dxil::{emit_dxil, DxilOptions};
use prism_backend::sched::{
    analyze_pressure, schedule, OccupancyModel, PressureReport, ScheduleOptions,
};
use prism_backend::spirv::{disassemble, emit, to_bytes, SpirvOptions, Stage};
use prism_frontend::dxil::{self, ShaderKind};
use prism_frontend::hexfile::{looks_like_hex_text, parse_hex_words};
use prism_frontend::rdna2::{decode_all, lift, LiftOptions, MachineCfg};
use prism_ir::bindless::{
    lower_bindless, BindingLayout, DescriptorRange, DescriptorTable, OobPolicy,
};
use prism_ir::repair::{repair, RepairOptions};
use prism_ir::{Diagnostic, Function, Opcode, Severity, WaveWidth};

use crate::inspect::{parse_table, read_input};
use crate::EX_USAGE;

#[derive(Debug)]
struct Options {
    input: String,
    output: String,
    repair: bool,
    strict: bool,
    target_wave: Option<WaveWidth>,
    wave: WaveWidth,
    bindless: bool,
    descriptor_count: Option<u32>,
    tables: Vec<DescriptorTable>,
    local_size: Option<u32>,
    emit_asm: bool,
    dxil: bool,
    schedule: bool,
    vgpr_budget: Option<u32>,
    report_pressure: bool,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        input: String::new(),
        output: String::new(),
        repair: false,
        strict: false,
        target_wave: None,
        wave: WaveWidth::Wave64,
        bindless: false,
        descriptor_count: None,
        tables: Vec::new(),
        local_size: None,
        emit_asm: false,
        dxil: false,
        schedule: false,
        vgpr_budget: None,
        report_pressure: false,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |n: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{n} needs a value"))
        };
        match a.as_str() {
            "-o" => o.output = value("-o")?,
            "--repair" => o.repair = true,
            "--strict-precision" => o.strict = true,
            "--bindless" => o.bindless = true,
            "--emit-asm" => o.emit_asm = true,
            "--schedule" => o.schedule = true,
            "--report-pressure" => o.report_pressure = true,
            "--vgpr-budget" => {
                o.vgpr_budget = Some(
                    value("--vgpr-budget")?
                        .parse()
                        .map_err(|e| format!("--vgpr-budget: {e}"))?,
                )
            }
            "--target" => {
                o.dxil = match value("--target")?.as_str() {
                    "spirv" => false,
                    "dxil" => true,
                    other => return Err(format!("--target must be spirv or dxil, not `{other}`")),
                };
            }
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
            "--wave-mode" => {
                o.wave = match value("--wave-mode")?.as_str() {
                    "wave32" => WaveWidth::Wave32,
                    "wave64" => WaveWidth::Wave64,
                    other => return Err(format!("unknown wave mode `{other}`")),
                };
            }
            "--descriptor-count" => {
                o.descriptor_count = Some(
                    value("--descriptor-count")?
                        .parse()
                        .map_err(|e| format!("--descriptor-count: {e}"))?,
                )
            }
            "--descriptor-table" => o.tables.push(parse_table(&value("--descriptor-table")?)?),
            "--local-size" => {
                o.local_size = Some(
                    value("--local-size")?
                        .parse()
                        .map_err(|e| format!("--local-size: {e}"))?,
                )
            }
            flag if flag.starts_with('-') => return Err(format!("unknown option `{flag}`")),
            path if o.input.is_empty() => o.input = path.to_owned(),
            extra => return Err(format!("unexpected argument `{extra}`")),
        }
    }
    if o.input.is_empty() {
        return Err("missing <input> argument".into());
    }
    if o.output.is_empty() {
        return Err("missing -o <output.spv>".into());
    }
    Ok(o)
}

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

/// Lifts the input; returns the function and whether it is a fragment shader.
fn load(
    bytes: &[u8],
    o: &Options,
    diags: &mut Vec<Diagnostic>,
) -> Result<(Function, bool), String> {
    if dxil::container::is_container(bytes) {
        let shader = dxil::read_container(bytes).map_err(|e| e.to_string())?;
        if shader.kind != ShaderKind::Pixel {
            return Err(format!(
                "{} DXIL shaders are not supported by the SPIR-V backend yet",
                shader.kind.prefix()
            ));
        }
        let lifted =
            dxil::lift_module(&shader.stream, &shader.module).map_err(|e| e.to_string())?;
        diags.extend(lifted.diagnostics);
        return Ok((lifted.function, true));
    }
    if dxil::bitstream::is_bitcode(bytes) || bytes.starts_with(&[0x03, 0x02, 0x23, 0x07]) {
        return Err(
            "raw LLVM bitcode and SPIR-V inputs are not supported by `prism compile`".into(),
        );
    }
    let code = if looks_like_hex_text(bytes) {
        parse_hex_words(core::str::from_utf8(bytes).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
    } else {
        bytes.to_vec()
    };
    let insts = decode_all(&code).map_err(|e| e.to_string())?;
    let cfg = MachineCfg::build(&insts).map_err(|e| e.to_string())?;
    diags.extend(cfg.diagnostics.iter().cloned());
    let stem = std::path::Path::new(&o.input)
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
            abi: None,
        },
    )
    .map_err(|e| e.to_string())?;
    diags.extend(lifted.diagnostics);
    Ok((lifted.function, false))
}

/// Compiled output: file bytes, report lines, optional disassembly.
struct Output {
    bytes: Vec<u8>,
    lines: Vec<String>,
    asm: Option<String>,
}

fn pressure_line(label: &str, r: &PressureReport) -> String {
    format!(
        "{label}: peak {} VGPRs / {} SGPRs at {}[{}], {} waves/SIMD (RDNA 2 Wave32 model)",
        r.peak_vgprs, r.peak_sgprs, r.peak_at.0, r.peak_at.1, r.waves_per_simd
    )
}

fn pipeline(o: &Options, diags: &mut Vec<Diagnostic>) -> Result<Output, String> {
    let bytes = read_input(&o.input)?;
    let (mut f, fragment) = load(&bytes, o, diags)?;
    if o.bindless {
        let layout = layout_for(&f, o);
        diags.extend(lower_bindless(&mut f, &layout));
    }
    if o.repair {
        let opts = if o.strict {
            RepairOptions::STRICT
        } else {
            RepairOptions::REPAIR
        };
        diags.extend(
            repair(&mut f, &opts).map_err(|e| format!("repair produced invalid IR: {e:?}"))?,
        );
    }
    if let Some(t) = o.target_wave {
        let lowered = prism_wave::lower(&f, t).map_err(|e| e.to_string())?;
        diags.extend(lowered.diagnostics);
        f = lowered.function;
    }
    let model = OccupancyModel::RDNA2_WAVE32;
    let mut lines = Vec::new();
    if o.schedule {
        let budget = o
            .vgpr_budget
            .unwrap_or_else(|| model.vgprs_for_waves(model.max_waves_per_simd));
        let r = schedule(
            &mut f,
            &ScheduleOptions {
                vgpr_budget: budget,
            },
            &model,
        );
        lines.push(format!("scheduled with a {budget}-VGPR budget: {} instruction(s) moved, {} long-latency load(s) issued earlier", r.moved, r.hoisted_loads));
        lines.push(pressure_line("  before", &r.before));
        lines.push(pressure_line("  after ", &r.after));
    } else if o.report_pressure {
        lines.push(pressure_line(
            "register pressure",
            &analyze_pressure(&f, &model),
        ));
    }
    if o.dxil {
        if !fragment {
            return Err("--target dxil supports pixel shaders; lifted machine code needs the compute register ABI (use --target spirv)".into());
        }
        let m = emit_dxil(&f, &DxilOptions::default()).map_err(|e| e.to_string())?;
        diags.extend(m.diagnostics);
        // Self-check: the container must lift back through PrismIR's DXIL frontend.
        let back = dxil::read_container(&m.container)
            .map_err(|e| format!("emitted DXIL does not parse: {e}"))?;
        dxil::lift_module(&back.stream, &back.module)
            .map_err(|e| format!("emitted DXIL does not lift: {e}"))?;
        let report = back.module.report();
        lines.insert(
            0,
            format!(
                "DXIL ps_{}_{}, round-trip verified",
                m.shader_model.0, m.shader_model.1
            ),
        );
        return Ok(Output {
            bytes: m.container,
            lines,
            asm: o.emit_asm.then_some(report),
        });
    }
    let stage = if fragment {
        Stage::Fragment
    } else {
        Stage::Compute {
            local_size: [o.local_size.unwrap_or_else(|| f.wave.lanes()), 1, 1],
        }
    };
    let module = emit(
        &f,
        &SpirvOptions {
            stage,
            entry_point: "main".into(),
        },
    )
    .map_err(|e| e.to_string())?;
    diags.extend(module.diagnostics);
    lines.insert(0, "SPIR-V 1.6, verified".to_owned());
    lines.extend(
        module
            .bindings
            .iter()
            .map(|b| format!("  set {} binding {}: {}", b.set, b.binding, b.description)),
    );
    let asm = o.emit_asm.then(|| disassemble(&module.words));
    Ok(Output {
        bytes: to_bytes(&module.words),
        lines,
        asm,
    })
}

/// Runs `prism compile`.
pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("prism compile: {e}");
            return ExitCode::from(EX_USAGE);
        }
    };
    let mut diags = Vec::new();
    let out = match pipeline(&o, &mut diags) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("prism compile: {e}");
            return ExitCode::from(1);
        }
    };
    if let Err(e) = std::fs::write(&o.output, &out.bytes) {
        eprintln!("prism compile: {}: {e}", o.output);
        return ExitCode::from(1);
    }
    if let Some(asm) = &out.asm {
        print!("{asm}");
    }
    println!("wrote {} ({} bytes)", o.output, out.bytes.len());
    for l in &out.lines {
        println!("{l}");
    }
    for d in &diags {
        println!("{d}");
    }
    match diags.iter().map(|d| d.severity).max() {
        Some(Severity::Error) => ExitCode::from(11),
        Some(Severity::Warning) => ExitCode::from(10),
        _ => ExitCode::SUCCESS,
    }
}
