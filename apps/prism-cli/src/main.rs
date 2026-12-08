// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism` — PrismIR command-line driver.
//!
//! Argument parsing is deliberately dependency-free. Subcommands are specified
//! in `ARCHITECTURE.md` §2.1; exit codes: 0 clean, 10 warnings, 11 errors,
//! 1 failure, 2 unsupported input, 64 usage.

#![forbid(unsafe_code)]

mod cache;
mod compile;
mod inspect;

use std::process::ExitCode;

const USAGE: &str = "\
prism — deterministic GPU shader transpiler

USAGE:
    prism inspect   <shader> [--disasm] [--cfg] [--dump-ir] [--wave-mode wave32|wave64]
                             [--live-in-sgprs N] [--live-in-vgprs N] [--check-nans] [--check-divergence]
                             [--repair [--strict-precision]]
                             [--target-wave-size 32|64] [--bindless [--descriptor-count N]
                             [--descriptor-table sBASE:STRIDE:COUNT]]
    prism torture   <name> -o <out.dxbc>   (foliage_alpha_test, pbr_nan_lighting, bindless_material)
    prism compile   <input> -o <out.spv> [--repair [--strict-precision]] [--target-wave-size 32|64]
                             [--bindless [--descriptor-count N] [--descriptor-table sBASE:STRIDE:COUNT]]
                             [--wave-mode wave32|wave64] [--local-size N] [--emit-asm]
                             [--target spirv|dxil] [--schedule [--vgpr-budget N]] [--report-pressure]
    prism cache inspect <file.psoc>   (exit 10: corrupt records / torn tail, 11: invalid header)
    prism ubershader -o <out.spv> [--emit-asm]
    prism transpile <input.rdna2|dxil|spv> --target <spirv|dxil> --wave-mode <wave32|wave64> [--strict-precision]
    prism prewarm   <cache.psoc> --workers <N> --gpu-vendor <amd|nvidia|intel>
    prism --version

INPUTS (detected by content):
    DXBC container (DXIL), raw LLVM bitcode, RDNA 2 machine code as raw binary
    or as hex words (one or more 32-bit words per line, ';' comments).
";

/// Usage error.
pub(crate) const EX_USAGE: u8 = 64;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version" | "-V") => {
            println!(
                "prism {} (prism-ir {}, prism-frontend {})",
                env!("CARGO_PKG_VERSION"),
                prism_ir::VERSION,
                prism_frontend::VERSION
            );
            ExitCode::SUCCESS
        }
        Some("--help" | "-h" | "help") => {
            print!("{USAGE}");
            ExitCode::SUCCESS
        }
        Some("inspect") => inspect::run(&args[1..]),
        Some("torture") => torture(&args[1..]),
        Some("compile") => compile::run(&args[1..]),
        Some("cache") => cache::run(&args[1..]),
        Some("ubershader") => cache::ubershader(&args[1..]),
        Some(cmd @ ("transpile" | "prewarm")) => {
            eprintln!("prism: `{cmd}` is not implemented yet (use `compile`; `prewarm` needs the Milestone 6 layer)");
            ExitCode::from(2)
        }
        _ => {
            eprint!("{USAGE}");
            ExitCode::from(EX_USAGE)
        }
    }
}

/// `prism torture <name> -o <file>`: writes an authored DXIL torture shader.
fn torture(args: &[String]) -> ExitCode {
    let names = prism_frontend::dxil::torture::NAMES.join(", ");
    let (name, out) = match args {
        [name, flag, out] if flag == "-o" => (name.as_str(), out.as_str()),
        _ => {
            eprintln!("usage: prism torture <name> -o <out.dxbc>; names: {names}");
            return ExitCode::from(EX_USAGE);
        }
    };
    let Some(bytes) = prism_frontend::dxil::torture::build(name) else {
        eprintln!("prism torture: unknown shader `{name}`; names: {names}");
        return ExitCode::from(EX_USAGE);
    };
    match std::fs::write(out, &bytes) {
        Ok(()) => {
            println!("wrote {out} ({} bytes)", bytes.len());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("prism torture: {out}: {e}");
            ExitCode::from(1)
        }
    }
}
