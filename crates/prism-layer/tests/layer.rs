// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end tests of `VK_LAYER_PRISM_intercept` through its exported C
//! entry points, against the fake driver in `common`.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use common::*;
use prism_backend::spirv::verify;
use prism_layer::entry;
use prism_layer::translate::{self, envelope_rdna2, SourceKind};
use prism_layer::vk::*;
use prism_layer::LayerConfig;

/// Counts allocations made by threads that opted in (the hot-path check).
struct Counting;
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
}

fn note() {
    if TRACK.try_with(Cell::get).unwrap_or(false) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: forwards every request unchanged to the system allocator; the
// counter is an atomic and the thread-local flag is const-initialised, so
// neither allocates nor re-enters the allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new: usize) -> *mut u8 {
        note();
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn foliage() -> Vec<u8> {
    prism_frontend::dxil::torture::build("foliage_alpha_test").unwrap()
}

fn vs() -> Vec<u8> {
    spirv_with_outputs(&[0, 1], 0)
}

#[test]
fn loader_negotiation_proc_addrs_and_manifests() {
    let _g = serial();
    reset_fake();
    let mut n = VkNegotiateLayerInterface {
        sType: LAYER_NEGOTIATE_INTERFACE_STRUCT,
        pNext: core::ptr::null_mut(),
        loaderLayerInterfaceVersion: 5,
        pfnGetInstanceProcAddr: None,
        pfnGetDeviceProcAddr: None,
        pfnGetPhysicalDeviceProcAddr: None,
    };
    // SAFETY: a valid negotiation structure.
    let r = unsafe { entry::vkNegotiateLoaderLayerInterfaceVersion(&mut n) };
    assert_eq!(r, VK_SUCCESS);
    assert_eq!(n.loaderLayerInterfaceVersion, 2);
    assert!(n.pfnGetInstanceProcAddr.is_some() && n.pfnGetDeviceProcAddr.is_some());
    // SAFETY: null is rejected without dereference.
    let r = unsafe { entry::vkNegotiateLoaderLayerInterfaceVersion(core::ptr::null_mut()) };
    assert_ne!(r, VK_SUCCESS);

    let h = Harness::new(base_config());
    let addr = |name: &core::ffi::CStr| {
        // SAFETY: live device and a null-terminated name.
        unsafe { entry::vkGetDeviceProcAddr(h.device, name.as_ptr()) }.map(|f| f as usize)
    };
    assert_eq!(
        addr(c"vkCmdBindPipeline"),
        Some(entry::vkCmdBindPipeline as *const () as usize)
    );
    assert_eq!(
        addr(c"vkCreateGraphicsPipelines"),
        Some(entry::vkCreateGraphicsPipelines as *const () as usize)
    );
    assert_eq!(
        addr(c"vkQueuePresentKHR"),
        Some(entry::vkQueuePresentKHR as *const () as usize)
    );
    // Not intercepted: the next layer's function.
    assert!(addr(c"vkCmdDraw").is_some());
    assert_ne!(
        addr(c"vkCmdDraw"),
        Some(entry::vkCmdBindPipeline as *const () as usize)
    );
    assert_eq!(addr(c"vkNotAFunction"), None);
    // SAFETY: global command lookup with a null instance.
    let ci = unsafe {
        entry::vkGetInstanceProcAddr(core::ptr::null_mut(), c"vkCreateInstance".as_ptr())
    };
    assert_eq!(
        ci.map(|f| f as usize),
        Some(entry::vkCreateInstance as *const () as usize)
    );
    let caps = h.state().caps();
    assert_eq!(
        (caps.vendor_id, caps.device_id, caps.subgroup_size),
        (0x1002, 0x73BF, 64)
    );
    assert_eq!(caps.driver_uuid[0], 0xA0);
    h.destroy();

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("manifest");
    for (file, implicit) in [
        ("linux/VkLayer_prism_implicit.json", true),
        ("linux/VkLayer_prism_explicit.json", false),
    ] {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        assert!(text.contains("\"./libprism_layer.so\""), "{file}");
        assert_eq!(text.contains("\"PRISM_ENABLE\": \"1\""), implicit, "{file}");
    }
    for (file, implicit) in [
        ("VkLayer_prism_implicit.json", true),
        ("VkLayer_prism_explicit.json", false),
    ] {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        assert!(
            text.contains("\"name\": \"VK_LAYER_PRISM_intercept\""),
            "{file}"
        );
        assert!(
            text.contains("\"vkNegotiateLoaderLayerInterfaceVersion\""),
            "{file}"
        );
        assert_eq!(text.contains("\"PRISM_ENABLE\": \"1\""), implicit, "{file}");
        assert_eq!(
            text.contains("\"PRISM_DISABLE\": \"1\""),
            implicit,
            "{file}"
        );
    }
}

#[test]
fn config_reads_the_documented_environment() {
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        LayerConfig::from_lookup(move |k| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| (*v).to_owned())
        })
    };
    let c = env(&[
        ("PRISM_ENABLE", "1"),
        ("PRISM_REPAIR", "1"),
        ("PRISM_CACHE_PATH", "game.psoc"),
        ("PRISM_HUD", "1"),
        ("PRISM_TARGET_WAVE", "32"),
        ("PRISM_WORKERS", "3"),
    ]);
    assert!(c.enabled && c.repair && c.hud && c.async_pipelines);
    assert_eq!(
        c.cache_path.as_deref(),
        Some(std::path::Path::new("game.psoc"))
    );
    assert_eq!(c.target_wave, Some(prism_ir::WaveWidth::Wave32));
    assert_eq!(c.workers, 3);
    assert!(
        !env(&[("PRISM_ENABLE", "1"), ("PRISM_DISABLE", "1")]).enabled,
        "disable wins"
    );
    assert!(!env(&[("PRISM_ENABLE", "0")]).enabled);
    let d = env(&[]);
    assert!(d.enabled && !d.repair && !d.hud && d.cache_path.is_none());
    assert!(!env(&[("PRISM_ASYNC", "0")]).async_pipelines);
}

#[test]
fn source_classification() {
    assert_eq!(translate::classify(&vs()), SourceKind::Spirv);
    assert_eq!(translate::classify(&foliage()), SourceKind::Dxbc);
    assert_eq!(
        translate::classify(&envelope_rdna2(&[0; 8])),
        SourceKind::Rdna2
    );
    assert_eq!(translate::classify(b"garbage!"), SourceKind::Unknown);
    assert_eq!(
        translate::output_locations(&words(&spirv_with_outputs(&[1, 0, 4], 9))),
        vec![0, 1, 4]
    );
    assert!(translate::output_locations(&[0x0723_0203, 0, 0, 0, 0, 0xFFFF_0047]).is_empty());
}

/// Cache miss → ubershader fallback bound immediately → repaired DXBC
/// translation and the specialized pipeline built on a worker → swapped in at
/// the next bind; the fallback stays alive for already-recorded commands.
#[test]
fn ubershader_fallback_then_repaired_specialized_swap_in() {
    let _g = serial();
    reset_fake();
    let h = Harness::new(LayerConfig {
        repair: true,
        ..base_config()
    });
    let layout = h.layout(true);
    let vs_mod = h.module(&vs());
    let fs_mod = h.module(&foliage());
    assert!(
        !fake().modules.contains_key(&fs_mod),
        "DXBC module is layer-owned, not the driver's"
    );
    COMPILE_COST_US.store(20_000, Ordering::Relaxed);
    let (r, proxy) = h.graphics(vs_mod, fs_mod, layout);
    assert_eq!(r, VK_SUCCESS);
    assert!(h.state().proxies().get(proxy).is_some(), "a proxy handle");

    let bound = h.bind(proxy);
    let fallback = fake()
        .pipelines
        .get(&bound)
        .cloned()
        .expect("driver pipeline bound");
    assert_eq!(
        fallback.stages[1].1.as_slice(),
        ubershader_words(),
        "fragment stage is the ubershader"
    );
    assert_eq!(fallback.thread, std::thread::current().id());
    h.present();
    h.present();

    assert!(
        h.state().drain(Duration::from_secs(60)),
        "specialized pipeline built"
    );
    let swapped = h.bind(proxy);
    assert_ne!(swapped, bound);
    let spec = fake()
        .pipelines
        .get(&swapped)
        .cloned()
        .expect("specialized pipeline");
    assert_ne!(
        spec.thread,
        std::thread::current().id(),
        "built off the render thread"
    );
    let fs_words = &spec.stages[1].1;
    assert_ne!(fs_words.as_slice(), ubershader_words());
    verify(fs_words).expect("translated module is valid SPIR-V");
    assert_eq!(spec.stages[0].1, words(&vs()), "vertex stage unchanged");
    // The deep copy reproduced the application's state for the worker.
    for p in [&fallback, &spec] {
        assert_eq!(p.layout, layout);
        assert_eq!(p.viewport_count, 1);
        assert!(p.viewports.is_empty());
        assert_eq!(p.blend_write_masks, vec![0xF, 0x7]);
        assert_eq!(
            p.dynamic,
            vec![VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR]
        );
        assert_eq!(p.rendering_formats, vec![44, 37]);
        assert_eq!(p.entry_points, vec!["main", "main"]);
    }
    assert_eq!(fake().rejected_modules, 0, "the driver never saw DXBC");

    h.present();
    let s = h.state().snapshot();
    assert_eq!((s.modules_seen, s.translated, s.passthrough), (2, 1, 1));
    assert!(s.repair_derivative >= 1, "{s:?}");
    assert_eq!(
        (s.pipelines_fallback, s.swaps, s.pipelines_stalled),
        (1, 1, 0)
    );
    assert_eq!((s.binds_fallback, s.binds_specialized), (1, 1));
    assert_eq!(s.hitches_avoided, 1);
    assert!(
        s.log_line().contains("swapped=1 pending=0"),
        "{}",
        s.log_line()
    );

    h.destroy_pipeline(proxy);
    let destroyed = fake().destroyed_pipelines.clone();
    assert!(destroyed.contains(&bound) && destroyed.contains(&swapped));
    h.destroy_module(fs_mod);
    h.destroy_module(vs_mod);
    h.destroy();
    assert!(
        fake().modules.is_empty(),
        "every driver module released: {:?}",
        fake().modules.keys()
    );
}

/// A layout that does not follow the ubershader ABI gets no fallback: the
/// pipeline is created synchronously, waiting for translation (a stall).
#[test]
fn incompatible_layout_waits_and_nan_shader_is_repaired() {
    let _g = serial();
    reset_fake();
    let h = Harness::new(LayerConfig {
        repair: true,
        ..base_config()
    });
    let layout = h.layout(false);
    let vs_mod = h.module(&vs());
    let nan = prism_frontend::dxil::torture::build("pbr_nan_lighting").unwrap();
    let fs_mod = h.module(&nan);
    let (r, p) = h.graphics(vs_mod, fs_mod, layout);
    assert_eq!(r, VK_SUCCESS);
    assert!(
        h.state().proxies().get(p).is_none(),
        "a real driver pipeline"
    );
    let created = fake().pipelines.get(&p).cloned().unwrap();
    verify(&created.stages[1].1).unwrap();
    assert_eq!(h.bind(p), p);
    let s = h.state().snapshot();
    assert_eq!((s.pipelines_stalled, s.pipelines_fallback), (1, 0));
    assert!(s.repair_nan >= 1, "{s:?}");
    // A second pipeline with the now-translated module does not stall.
    let (_, p2) = h.graphics(vs_mod, fs_mod, layout);
    assert_eq!(h.state().snapshot().pipelines_direct, 1);
    h.destroy_pipeline(p);
    h.destroy_pipeline(p2);
    h.destroy_module(vs_mod);
    h.destroy_module(fs_mod);
    h.destroy();
    assert!(fake().modules.is_empty());
}

/// `.psoc` persistence: the second "run" finds the translation in the cache.
#[test]
fn psoc_cache_hit_on_the_next_run() {
    let _g = serial();
    reset_fake();
    let path = std::env::temp_dir().join(format!("prism-layer-{}-hit.psoc", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let cfg = LayerConfig {
        repair: true,
        cache_path: Some(path.clone()),
        ..base_config()
    };
    let mut translated = Vec::new();
    for run in 0..2 {
        let h = Harness::new(cfg.clone());
        let layout = h.layout(false);
        let vs_mod = h.module(&vs());
        let fs_mod = h.module(&foliage());
        let (_, p) = h.graphics(vs_mod, fs_mod, layout);
        translated.push(fake().pipelines.get(&p).unwrap().stages[1].1.clone());
        let s = h.state().snapshot();
        if run == 0 {
            assert_eq!((s.cache_hits, s.cache_misses), (0, 1), "{s:?}");
            assert!(s.repair_derivative >= 1);
        } else {
            assert_eq!((s.cache_hits, s.cache_misses), (1, 0), "{s:?}");
            assert!((s.cache_hit_rate() - 100.0).abs() < 1e-9);
            assert_eq!(s.repair_derivative, 0, "nothing re-translated");
        }
        h.destroy_pipeline(p);
        h.destroy_module(vs_mod);
        h.destroy_module(fs_mod);
        h.destroy();
    }
    assert_eq!(
        translated[0], translated[1],
        "identical module from the cache"
    );
    let _ = std::fs::remove_file(&path);
}

/// RDNA 2 Wave64 machine code in a PrismIR envelope, lowered to Wave32.
#[test]
fn rdna2_envelope_compute_pipeline_with_wave_lowering() {
    let _g = serial();
    reset_fake();
    let h = Harness::new(LayerConfig {
        target_wave: Some(prism_ir::WaveWidth::Wave32),
        ..base_config()
    });
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/torture/rdna2/wave64_lane_ops.hex");
    let code =
        prism_frontend::hexfile::parse_hex_words(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cs = h.module(&envelope_rdna2(&code));
    let (r, p) = h.compute(cs);
    assert_eq!(r, VK_SUCCESS);
    let created = fake().pipelines.get(&p).cloned().unwrap();
    assert!(created.compute);
    verify(&created.stages[0].1).unwrap();
    let s = h.state().snapshot();
    assert_eq!(s.wave_lowerings, 1, "{s:?}");
    assert_eq!(s.pipelines_stalled, 1);
    h.destroy_pipeline(p);
    h.destroy_module(cs);
    h.destroy();
}

/// A module that cannot be translated keeps the fallback for good and is reported.
#[test]
fn untranslatable_module_keeps_the_fallback() {
    let _g = serial();
    reset_fake();
    let h = Harness::new(base_config());
    let layout = h.layout(true);
    let vs_mod = h.module(&vs());
    let bad = envelope_rdna2(&[0xFF; 16]);
    let fs_mod = h.module(&bad);
    let (r, p) = h.graphics(vs_mod, fs_mod, layout);
    assert_eq!(r, VK_SUCCESS);
    let first = h.bind(p);
    std::thread::sleep(Duration::from_millis(100));
    assert!(h.state().drain(Duration::from_secs(30)));
    assert_eq!(h.bind(p), first, "still the fallback");
    let s = h.state().snapshot();
    assert_eq!(
        (s.translate_failures, s.specialize_failures, s.swaps),
        (1, 1, 0)
    );
    h.destroy_pipeline(p);
    h.destroy_module(vs_mod);
    h.destroy_module(fs_mod);
    h.destroy();
}

/// `vkCmdBindPipeline` and `vkQueuePresentKHR` allocate nothing (CONTRIBUTING.md §4).
#[test]
fn bind_and_present_do_not_allocate() {
    let _g = serial();
    reset_fake();
    let h = Harness::new(base_config());
    let layout = h.layout(true);
    let vs_mod = h.module(&vs());
    let fs_mod = h.module(&spirv_with_outputs(&[], 1));
    COMPILE_COST_US.store(50_000, Ordering::Relaxed);
    let (_, proxy) = h.graphics(vs_mod, fs_mod, layout);
    let (_, plain) = h.graphics(vs_mod, fs_mod, h.layout(false));
    h.bind(proxy);
    h.present();
    ALLOCATIONS.store(0, Ordering::Relaxed);
    TRACK.with(|t| t.set(true));
    for _ in 0..1000 {
        h.bind(proxy);
        h.bind(plain);
        h.present();
    }
    TRACK.with(|t| t.set(false));
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), 0, "hot path allocated");
    assert!(h.state().drain(Duration::from_secs(30)));
    h.destroy_pipeline(proxy);
    h.destroy_pipeline(plain);
    h.destroy_module(vs_mod);
    h.destroy_module(fs_mod);
    h.destroy();
}

/// `PRISM_HUD=1`: the reporter writes telemetry lines off the render thread.
#[test]
fn hud_reporter_writes_telemetry() {
    let _g = serial();
    reset_fake();
    let log = std::env::temp_dir().join(format!("prism-layer-{}-hud.log", std::process::id()));
    let _ = std::fs::remove_file(&log);
    let h = Harness::new(LayerConfig {
        hud: true,
        hud_log: Some(log.clone()),
        hud_interval_ms: 10,
        repair: true,
        ..base_config()
    });
    let layout = h.layout(true);
    let vs_mod = h.module(&vs());
    let fs_mod = h.module(&foliage());
    let (_, p) = h.graphics(vs_mod, fs_mod, layout);
    h.bind(p);
    h.present();
    assert!(h.state().drain(Duration::from_secs(60)));
    std::thread::sleep(Duration::from_millis(30));
    h.destroy_pipeline(p);
    h.destroy_module(vs_mod);
    h.destroy_module(fs_mod);
    h.destroy();
    let text = std::fs::read_to_string(&log).unwrap();
    let last = text.lines().last().unwrap();
    assert!(
        last.starts_with("prism-hud frame=1 shaders=2 translated=1"),
        "{text}"
    );
    assert!(last.contains("swapped=1"), "{last}");
    assert!(last.contains("hitches_avoided=1"), "{last}");
    let _ = std::fs::remove_file(&log);
}

/// `PRISM_DISABLE=1` (or `PRISM_ENABLE=0`): nothing is intercepted.
#[test]
fn disabled_layer_is_a_pass_through() {
    let _g = serial();
    reset_fake();
    let h = Harness::new(LayerConfig {
        enabled: false,
        ..base_config()
    });
    // SAFETY: live device and a null-terminated name.
    let f = unsafe { entry::vkGetDeviceProcAddr(h.device, c"vkCmdBindPipeline".as_ptr()) };
    assert_ne!(
        f.map(|f| f as usize),
        Some(entry::vkCmdBindPipeline as *const () as usize)
    );
    h.destroy();
}
