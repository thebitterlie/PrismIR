// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism cache inspect <file.psoc>` and `prism ubershader -o <out.spv>`.

use std::path::Path;
use std::process::ExitCode;

use prism_backend::spirv::{disassemble, to_bytes};
use prism_cache::store::{self, RecordKind};

use crate::EX_USAGE;

/// Exit code: the store has corrupt records or a torn tail (it stays usable).
const EX_WARN: u8 = 10;
/// Exit code: the header is invalid; the runtime would discard the whole store.
const EX_ERROR: u8 = 11;

/// `prism cache <subcommand>`.
pub fn run(args: &[String]) -> ExitCode {
    match args {
        [sub, path] if sub == "inspect" => inspect(Path::new(path)),
        _ => {
            eprintln!("usage: prism cache inspect <file.psoc>");
            ExitCode::from(EX_USAGE)
        }
    }
}

fn kind_name(kind: Option<RecordKind>) -> &'static str {
    match kind {
        Some(RecordKind::Spirv) => "spirv",
        Some(RecordKind::Dxil) => "dxil",
        Some(RecordKind::DriverBlob) => "driver-blob",
        Some(RecordKind::Tombstone) => "tombstone",
        None => "unknown",
    }
}

fn inspect(path: &Path) -> ExitCode {
    let scan = match store::inspect(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("prism cache inspect: {}: {e}", path.display());
            return ExitCode::from(1);
        }
    };
    println!("file: {} ({} bytes)", path.display(), scan.file_len);
    let header = match &scan.header {
        Ok(h) => h,
        Err(reason) => {
            println!(
                "header: INVALID ({reason:?}); the runtime moves this file aside and recompiles"
            );
            return ExitCode::from(EX_ERROR);
        }
    };
    println!(
        "header: psoc v{}, prism {}, vendor 0x{:04X}, device 0x{:04X}, subgroup {}, driver {}",
        header.version,
        header.prism_version,
        header.vendor_id,
        header.device_id,
        header.subgroup_size,
        prism_cache::hash::hex(&header.driver_uuid)
    );
    let mut corrupt = 0usize;
    println!("records: {}", scan.records.len());
    for r in &scan.records {
        let status = if r.payload_ok {
            "ok"
        } else {
            corrupt += 1;
            "CORRUPT (payload SHA-256 mismatch)"
        };
        println!(
            "  @{:<10} {:<11} {:>10} bytes  key {}  {status}",
            r.at,
            kind_name(r.kind),
            r.len,
            r.key.to_hex()
        );
    }
    let torn = scan.file_len.saturating_sub(scan.valid_end);
    if torn > 0 {
        println!(
            "tail: {torn} unreadable bytes after offset {} (torn write; truncated on open)",
            scan.valid_end
        );
    }
    if corrupt > 0 || torn > 0 {
        println!("summary: {corrupt} corrupt record(s), {torn} torn byte(s); affected shaders are recompiled");
        ExitCode::from(EX_WARN)
    } else {
        println!("summary: clean");
        ExitCode::SUCCESS
    }
}

/// `prism ubershader -o <out.spv> [--emit-asm]`.
pub fn ubershader(args: &[String]) -> ExitCode {
    let mut out = None;
    let mut asm = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" => out = it.next(),
            "--emit-asm" => asm = true,
            _ => {
                out = None;
                break;
            }
        }
    }
    let Some(out) = out else {
        eprintln!("usage: prism ubershader -o <out.spv> [--emit-asm]");
        return ExitCode::from(EX_USAGE);
    };
    let shader = match prism_backend::ubershader::generate() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("prism ubershader: internal error: {e}");
            return ExitCode::from(1);
        }
    };
    if let Err(e) = std::fs::write(out, to_bytes(&shader.words)) {
        eprintln!("prism ubershader: {out}: {e}");
        return ExitCode::from(1);
    }
    println!("wrote {out} ({} words, verified)", shader.words.len());
    println!("push constants (PrismMaterial):");
    for m in &prism_backend::ubershader::PUSH_LAYOUT {
        println!("  +{:<3} {:<13} {}", m.offset, m.name, m.ty);
    }
    println!("feature flags: 1 albedo, 2 normal, 4 roughness/metallic, 8 alpha clip; SpecId 0 = feature mask");
    for b in &shader.bindings {
        println!("  set {} binding {}: {}", b.set, b.binding, b.description);
    }
    if asm {
        print!("{}", disassemble(&shader.words));
    }
    ExitCode::SUCCESS
}
