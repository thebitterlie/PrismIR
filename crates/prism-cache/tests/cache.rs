// SPDX-License-Identifier: GPL-3.0-or-later
//! `.psoc` store and async compiler tests: hits, persistence, every kind of
//! corruption, priorities and fallback swap-in.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use prism_cache::store::{inspect, ResetReason, FORMAT_VERSION, HEADER_SIZE};
use prism_cache::{
    AsyncCompiler, CacheKey, CompileFlags, DeviceCaps, Job, Lookup, Priority, PsocStore,
    RecordKind, StoreIdentity, Target, TicketState,
};

fn tmp(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed); // unique names only
    let dir = std::env::temp_dir().join(format!("prism-cache-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn id() -> StoreIdentity {
    StoreIdentity {
        prism_version: "0.0.1".into(),
        device: DeviceCaps::for_vendor("nvidia").unwrap(),
    }
}

fn key(s: &str) -> CacheKey {
    CacheKey::compute(
        s.as_bytes(),
        Target::Spirv,
        &CompileFlags::default(),
        &id().device,
        "0.0.1",
    )
}

#[test]
fn put_get_persist_and_last_writer_wins() {
    let path = tmp("a.psoc");
    let (mut st, r) = PsocStore::open(&path, &id()).unwrap();
    assert!(r.created && st.is_empty());
    st.put(&key("a"), RecordKind::Spirv, b"module-a").unwrap();
    st.put(&key("b"), RecordKind::Dxil, b"module-b").unwrap();
    st.put(&key("a"), RecordKind::Spirv, b"module-a2").unwrap();
    assert_eq!(
        st.get(&key("a")).unwrap(),
        Lookup::Hit(RecordKind::Spirv, b"module-a2".to_vec())
    );
    assert_eq!(st.get(&key("zzz")).unwrap(), Lookup::Miss);
    st.remove(&key("b")).unwrap();
    drop(st);
    let (mut st, r) = PsocStore::open(&path, &id()).unwrap();
    assert!(!r.created);
    assert_eq!(
        (r.entries, r.records, r.skipped_corrupt, r.truncated_tail),
        (1, 4, 0, 0)
    );
    assert_eq!(
        st.get(&key("a")).unwrap(),
        Lookup::Hit(RecordKind::Spirv, b"module-a2".to_vec())
    );
    assert_eq!(st.get(&key("b")).unwrap(), Lookup::Miss);
    // Compaction keeps live data and drops history.
    let before = std::fs::metadata(&path).unwrap().len();
    let mut st = st.compact(&id()).unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() < before);
    assert_eq!(
        st.get(&key("a")).unwrap(),
        Lookup::Hit(RecordKind::Spirv, b"module-a2".to_vec())
    );
    assert_eq!(inspect(&path).unwrap().records.len(), 1);
}

#[test]
fn corrupt_payload_is_detected_on_read_and_skipped_on_open() {
    let path = tmp("c.psoc");
    let (mut st, _) = PsocStore::open(&path, &id()).unwrap();
    st.put(&key("x"), RecordKind::Spirv, &[7u8; 100]).unwrap();
    st.put(&key("y"), RecordKind::Spirv, &[9u8; 50]).unwrap();
    // Flip one payload byte of the first record behind the store's back.
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[HEADER_SIZE + 84 + 10] ^= 0xFF;
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(st.get(&key("x")).unwrap(), Lookup::Corrupt);
    assert_eq!(
        st.get(&key("x")).unwrap(),
        Lookup::Miss,
        "a corrupt entry is dropped"
    );
    drop(st);
    let (mut st, r) = PsocStore::open(&path, &id()).unwrap();
    assert_eq!((r.entries, r.skipped_corrupt), (1, 1));
    assert_eq!(
        st.get(&key("y")).unwrap(),
        Lookup::Hit(RecordKind::Spirv, vec![9u8; 50])
    );
}

#[test]
fn torn_tail_is_truncated_and_the_store_stays_usable() {
    let path = tmp("t.psoc");
    let (mut st, _) = PsocStore::open(&path, &id()).unwrap();
    st.put(&key("1"), RecordKind::Spirv, b"first").unwrap();
    st.put(&key("2"), RecordKind::Spirv, &[1u8; 300]).unwrap();
    drop(st);
    // Simulate a crash in the middle of the second record.
    let len = std::fs::metadata(&path).unwrap().len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(len - 120)
        .unwrap();
    let (mut st, r) = PsocStore::open(&path, &id()).unwrap();
    assert_eq!(r.entries, 1);
    assert!(r.truncated_tail > 0);
    assert_eq!(st.get(&key("2")).unwrap(), Lookup::Miss);
    st.put(&key("3"), RecordKind::Spirv, b"after crash")
        .unwrap();
    drop(st);
    let (mut st, r) = PsocStore::open(&path, &id()).unwrap();
    assert_eq!((r.entries, r.truncated_tail), (2, 0));
    assert_eq!(
        st.get(&key("3")).unwrap(),
        Lookup::Hit(RecordKind::Spirv, b"after crash".to_vec())
    );
}

#[test]
fn bad_header_and_stale_stores_are_moved_aside() {
    let path = tmp("h.psoc");
    let (mut st, _) = PsocStore::open(&path, &id()).unwrap();
    st.put(&key("a"), RecordKind::Spirv, b"a").unwrap();
    drop(st);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[0] = b'X';
    std::fs::write(&path, &bytes).unwrap();
    let (st, r) = PsocStore::open(&path, &id()).unwrap();
    assert!(matches!(r.reset, Some(ResetReason::BadHeader(_))), "{r:?}");
    assert!(r
        .moved_aside
        .as_ref()
        .is_some_and(|p| p.exists() && p.to_string_lossy().ends_with(".corrupt")));
    assert!(st.is_empty());
    drop(st);

    // Another PrismIR version or device: entries are stale.
    let other_version = StoreIdentity {
        prism_version: "0.0.2".into(),
        ..id()
    };
    let (_, r) = PsocStore::open(&path, &other_version).unwrap();
    assert!(
        matches!(r.reset, Some(ResetReason::PrismVersion(ref v)) if v == "0.0.1"),
        "{r:?}"
    );
    let amd = StoreIdentity {
        device: DeviceCaps::for_vendor("amd").unwrap(),
        ..other_version
    };
    let (_, r) = PsocStore::open(&path, &amd).unwrap();
    assert_eq!(r.reset, Some(ResetReason::Device));
    // Unknown format version.
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[4..6].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    let crc = prism_cache::hash::crc32(&bytes[..60]);
    bytes[60..64].copy_from_slice(&crc.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let (_, r) = PsocStore::open(&path, &amd).unwrap();
    assert_eq!(
        r.reset,
        Some(ResetReason::FormatVersion(FORMAT_VERSION + 1))
    );
}

#[test]
fn random_corruption_never_panics() {
    let path = tmp("r.psoc");
    let (mut st, _) = PsocStore::open(&path, &id()).unwrap();
    for k in 0..6 {
        st.put(
            &key(&k.to_string()),
            RecordKind::Spirv,
            &vec![u8::try_from(k).unwrap(); 40 + k * 13],
        )
        .unwrap();
    }
    drop(st);
    let base = std::fs::read(&path).unwrap();
    let mut state = 0xC0FF_EE00_1234_5678u64;
    let mut next = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    for round in 0..300 {
        let mut b = base.clone();
        for _ in 0..1 + next() % 4 {
            let i = usize::try_from(next() % u64::try_from(b.len()).unwrap()).unwrap();
            b[i] = u8::try_from(next() & 0xFF).unwrap();
        }
        if round % 7 == 0 {
            b.truncate(usize::try_from(next() % u64::try_from(b.len()).unwrap()).unwrap());
        }
        let p = tmp("m.psoc");
        std::fs::write(&p, &b).unwrap();
        let _ = inspect(&p).unwrap();
        let (mut st, _) = PsocStore::open(&p, &id()).unwrap();
        for k in 0..6 {
            let _ = st.get(&key(&k.to_string())).unwrap();
        }
    }
}

// --- async compiler ---------------------------------------------------------------------------

fn job(name: &str) -> Job {
    Job {
        key: key(name),
        kind: RecordKind::Spirv,
        source: name.as_bytes().to_vec(),
        label: name.into(),
    }
}

#[test]
fn fallback_until_ready_then_swap_in() {
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let gate = Mutex::new(release_rx);
    let compile = Arc::new(move |j: &Job| -> Result<Vec<u8>, String> {
        gate.lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(10))
            .map_err(|e| e.to_string())?;
        Ok([b"specialized:", j.source.as_slice()].concat())
    });
    let c = AsyncCompiler::new(1, None, compile);
    let fallback = Arc::new(b"ubershader".to_vec());
    let t = c.request(job("mat"), Priority::ActiveFrame);
    // Frames keep drawing with the ubershader while the compile is blocked.
    for _ in 0..3 {
        assert_eq!(t.current(&fallback).as_slice(), b"ubershader");
        assert_ne!(t.state(), TicketState::Ready);
    }
    release_tx.send(()).unwrap();
    assert_eq!(t.wait(Duration::from_secs(10)), TicketState::Ready);
    assert_eq!(t.current(&fallback).as_slice(), b"specialized:mat");
    let m = c.metrics();
    assert_eq!(
        (m.completed, m.compiles, m.failures, m.queue_depth),
        (1, 1, 0, 0)
    );
}

#[test]
fn active_frame_work_runs_before_prefetch() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let gate = Mutex::new(release_rx);
    let o = Arc::clone(&order);
    let compile = Arc::new(move |j: &Job| -> Result<Vec<u8>, String> {
        if j.label == "blocker" {
            gate.lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10))
                .map_err(|e| e.to_string())?;
        }
        o.lock().unwrap().push(j.label.clone());
        Ok(Vec::new())
    });
    let c = AsyncCompiler::new(1, None, compile);
    let blocker = c.request(job("blocker"), Priority::ActiveFrame);
    // Let the single worker pick up the blocker.
    while blocker.state() == TicketState::Queued {
        std::thread::sleep(Duration::from_millis(1));
    }
    let prefetch = c.request(job("prefetch"), Priority::Prefetch);
    let visible = c.request(job("visible"), Priority::Visible);
    let active = c.request(job("active"), Priority::ActiveFrame);
    let promoted = c.request(job("promoted"), Priority::Prefetch);
    c.bump(&promoted, Priority::ActiveFrame);
    assert_eq!(c.metrics().queue_depth, 4);
    release_tx.send(()).unwrap();
    for t in [&prefetch, &visible, &active, &promoted] {
        assert_eq!(t.wait(Duration::from_secs(10)), TicketState::Ready);
    }
    assert_eq!(
        *order.lock().unwrap(),
        ["blocker", "active", "promoted", "visible", "prefetch"]
    );
}

#[test]
fn cache_hits_across_runs_and_corrupt_entries_recompile() {
    let path = tmp("async.psoc");
    let calls = Arc::new(AtomicUsize::new(0));
    let make = |calls: Arc<AtomicUsize>| -> Arc<prism_cache::CompileFn> {
        Arc::new(move |j: &Job| {
            calls.fetch_add(1, Ordering::Relaxed); // test counter only
            Ok(j.source.repeat(3))
        })
    };
    {
        let (store, _) = PsocStore::open(&path, &id()).unwrap();
        let c = AsyncCompiler::new(2, Some(store), make(Arc::clone(&calls)));
        let tickets: Vec<_> = ["a", "b", "c"]
            .iter()
            .map(|n| c.request(job(n), Priority::Visible))
            .collect();
        assert!(c.drain(Duration::from_secs(10)));
        assert!(tickets
            .iter()
            .all(|t| t.state() == TicketState::Ready && !t.from_cache()));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }
    {
        // Second run: everything comes from disk.
        let (store, r) = PsocStore::open(&path, &id()).unwrap();
        assert_eq!(r.entries, 3);
        let c = AsyncCompiler::new(2, Some(store), make(Arc::clone(&calls)));
        let t = c.request(job("b"), Priority::ActiveFrame);
        assert_eq!(t.wait(Duration::from_secs(10)), TicketState::Ready);
        assert!(t.from_cache());
        assert_eq!(t.module().unwrap().as_slice(), b"bbb");
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(c.metrics().cache_hits, 1);
    }
    // Damage every payload byte region on disk: the next run detects it and recompiles.
    let mut bytes = std::fs::read(&path).unwrap();
    for b in bytes.iter_mut().skip(HEADER_SIZE + 84).step_by(97) {
        *b ^= 0x5A;
    }
    std::fs::write(&path, &bytes).unwrap();
    let (store, _) = PsocStore::open(&path, &id()).unwrap();
    let c = AsyncCompiler::new(1, Some(store), make(Arc::clone(&calls)));
    let t = c.request(job("a"), Priority::ActiveFrame);
    assert_eq!(t.wait(Duration::from_secs(10)), TicketState::Ready);
    assert_eq!(t.module().unwrap().as_slice(), b"aaa");
    assert!(!t.from_cache());
    assert_eq!(
        calls.load(Ordering::Relaxed),
        4,
        "the damaged entry was recompiled"
    );
}

#[test]
fn failures_and_panics_keep_the_fallback() {
    let compile = Arc::new(|j: &Job| -> Result<Vec<u8>, String> {
        assert!(j.label != "panics", "compile function panicked on purpose");
        Err(format!("cannot compile {}", j.label))
    });
    let c = AsyncCompiler::new(1, None, compile);
    let fallback = Arc::new(b"ubershader".to_vec());
    for name in ["bad", "panics"] {
        let t = c.request(job(name), Priority::ActiveFrame);
        assert_eq!(t.wait(Duration::from_secs(10)), TicketState::Failed);
        assert_eq!(t.current(&fallback).as_slice(), b"ubershader");
        assert!(t.error().is_some());
    }
    assert_eq!(c.metrics().failures, 2);
    // Requests for the same key share one ticket.
    let a = c.request(job("bad"), Priority::Prefetch);
    assert_eq!(a.state(), TicketState::Failed);
}

#[test]
fn tampered_or_mistyped_cache_entries_are_rejected_and_recompiled() {
    // Whoever can write the `.psoc` file can append a record with a correct
    // hash: only the record kind and the validator stand between it and the driver.
    let path = tmp("tampered.psoc");
    {
        let (mut store, _) = PsocStore::open(&path, &id()).unwrap();
        let a = job("a");
        let b = job("b");
        store.put(&a.key, a.kind, b"evil").unwrap();
        store.put(&b.key, RecordKind::DriverBlob, b"bbb").unwrap();
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let compile: Arc<prism_cache::CompileFn> = Arc::new(move |j: &Job| {
        counter.fetch_add(1, Ordering::Relaxed); // test counter only
        Ok(j.source.repeat(3))
    });
    let validate: Arc<prism_cache::ValidateFn> =
        Arc::new(|j: &Job, data: &[u8]| data == j.source.repeat(3).as_slice());
    let (store, _) = PsocStore::open(&path, &id()).unwrap();
    let c = AsyncCompiler::with_validator(1, Some(store), compile, validate);
    for (name, expected) in [("a", b"aaa"), ("b", b"bbb")] {
        let t = c.request(job(name), Priority::ActiveFrame);
        assert_eq!(t.wait(Duration::from_secs(10)), TicketState::Ready);
        assert!(!t.from_cache(), "{name}: untrusted entry was served");
        assert_eq!(t.module().unwrap().as_slice(), expected);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    let m = c.metrics();
    assert_eq!((m.cache_hits, m.cache_corrupt), (0, 2));
}
