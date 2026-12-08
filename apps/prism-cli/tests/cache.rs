// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end tests of `prism cache inspect` and `prism ubershader`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use prism_cache::{
    CacheKey, CompileFlags, DeviceCaps, PsocStore, RecordKind, StoreIdentity, Target,
};

fn prism(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_prism"))
        .args(args)
        .output()
        .expect("runs prism")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn tmp(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("prism-cli-cache-{}-{name}", std::process::id()));
    let _ = std::fs::remove_file(&p);
    p
}

fn identity() -> StoreIdentity {
    StoreIdentity {
        prism_version: prism_cache::VERSION.into(),
        device: DeviceCaps::for_vendor("amd").unwrap(),
    }
}

fn key(src: &[u8]) -> CacheKey {
    let id = identity();
    CacheKey::compute(
        src,
        Target::Spirv,
        &CompileFlags::default(),
        &id.device,
        &id.prism_version,
    )
}

fn store_with_two_records(path: &Path) {
    let (mut store, _) = PsocStore::open(path, &identity()).unwrap();
    store
        .put(&key(b"a"), RecordKind::Spirv, &[1u8; 40])
        .unwrap();
    store.put(&key(b"b"), RecordKind::Dxil, &[2u8; 24]).unwrap();
}

#[test]
fn inspect_clean_store() {
    let path = tmp("clean.psoc");
    store_with_two_records(&path);
    let o = prism(&["cache", "inspect", path.to_str().unwrap()]);
    let text = stdout(&o);
    assert_eq!(o.status.code(), Some(0), "{text}");
    assert!(text.contains("vendor 0x1002"), "{text}");
    assert!(text.contains("records: 2"), "{text}");
    assert!(text.contains(&key(b"a").to_hex()), "{text}");
    assert!(text.contains(" dxil "), "{text}");
    assert!(text.contains("summary: clean"), "{text}");
}

#[test]
fn inspect_reports_corruption_and_torn_tail() {
    let path = tmp("corrupt.psoc");
    store_with_two_records(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    // Flip a byte in the first payload (header 64 + record header 84).
    bytes[64 + 84 + 3] ^= 0xFF;
    bytes.extend_from_slice(b"RCD1 torn");
    std::fs::write(&path, &bytes).unwrap();
    let o = prism(&["cache", "inspect", path.to_str().unwrap()]);
    let text = stdout(&o);
    assert_eq!(o.status.code(), Some(10), "{text}");
    assert!(text.contains("CORRUPT"), "{text}");
    assert!(text.contains("tail: 9 unreadable bytes"), "{text}");
}

#[test]
fn inspect_invalid_header_is_an_error() {
    let path = tmp("bad.psoc");
    std::fs::write(
        &path,
        b"definitely not a psoc file, but long enough to have a header....",
    )
    .unwrap();
    let o = prism(&["cache", "inspect", path.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(11), "{}", stdout(&o));
    assert!(stdout(&o).contains("header: INVALID"));
    let missing = prism(&["cache", "inspect", tmp("missing.psoc").to_str().unwrap()]);
    assert_eq!(missing.status.code(), Some(1));
    assert_eq!(prism(&["cache", "frobnicate"]).status.code(), Some(64));
}

#[test]
fn ubershader_writes_a_verified_module() {
    let path = tmp("uber.spv");
    let o = prism(&["ubershader", "-o", path.to_str().unwrap(), "--emit-asm"]);
    let text = stdout(&o);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{text}{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(text.contains("alpha_cutoff"), "{text}");
    assert!(text.contains("OpDemoteToHelperInvocation"), "{text}");
    let words: Vec<u32> = std::fs::read(&path)
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    prism_backend::spirv::verify(&words).unwrap();
    assert_eq!(words, prism_backend::ubershader::generate().unwrap().words);
    assert_eq!(prism(&["ubershader"]).status.code(), Some(64));
}
