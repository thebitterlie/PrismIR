// SPDX-License-Identifier: GPL-3.0-or-later
//! Cold-start benchmark: 5 000 pipeline variants, none in any cache, created
//! during "gameplay" at 50 per frame against a driver that needs 300 Âµs to
//! compile each specialized pipeline.
//!
//! Without the layer every frame would carry ~15 ms of compilation (a hitch
//! at 60 Hz). With it, every creation returns a proxy bound to the ubershader
//! fallback, the specialized pipelines compile on workers, and the render
//! thread's per-frame layer time must stay far below one frame.
//!
//! Run with `--nocapture` to see the measured numbers.

mod common;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use common::*;
use prism_layer::LayerConfig;

const VARIANTS: usize = 5_000;
const PER_FRAME: usize = 50;
const COMPILE_US: u64 = 300;
const FRAME_BUDGET_MS: f64 = 1000.0 / 60.0;

#[allow(clippy::cast_precision_loss)] // statistics over a few thousand samples
#[test]
fn cold_start_5000_variants_never_block_the_render_thread() {
    let _g = serial();
    reset_fake();
    let h = Harness::new(LayerConfig {
        workers: 2,
        repair: true,
        ..base_config()
    });
    let layout = h.layout(true);

    // Loading screen: modules only (cheap: no pipeline is compiled yet).
    let vs = h.module(&spirv_with_outputs(&[0, 1], 0));
    let dxbc = h.module(&prism_frontend::dxil::torture::build("foliage_alpha_test").unwrap());
    let fs: Vec<_> = (0..VARIANTS)
        .map(|i| {
            if i % 10 == 0 {
                dxbc // every tenth material is a translated D3D shader
            } else {
                h.module(&spirv_with_outputs(&[], u32::try_from(i).unwrap() + 1))
            }
        })
        .collect();
    COMPILE_COST_US.store(COMPILE_US, Ordering::Relaxed);

    // Gameplay.
    let render_thread = std::thread::current().id();
    let mut proxies = Vec::with_capacity(VARIANTS);
    let mut frame_ms = Vec::new();
    let mut pso_ms = Vec::new();
    let mut layer_frame_ms = Vec::new();
    let mut create_us: Vec<f64> = Vec::with_capacity(VARIANTS);
    let mut layer_us: Vec<f64> = Vec::with_capacity(VARIANTS);
    for chunk in fs.chunks(PER_FRAME) {
        let frame = Instant::now();
        let frame_driver = driver_ns();
        let mut pso = 0.0;
        for &m in chunk {
            let t = Instant::now();
            let d0 = driver_ns();
            let (r, p) = h.graphics(vs, m, layout);
            let us = t.elapsed().as_secs_f64() * 1e6;
            #[allow(clippy::cast_precision_loss)]
            layer_us.push(us - (driver_ns() - d0) as f64 / 1000.0);
            pso += us / 1000.0;
            create_us.push(us);
            assert_eq!(r, prism_layer::vk::VK_SUCCESS);
            proxies.push(p);
        }
        pso_ms.push(pso);
        for &p in &proxies {
            h.bind(p); // one draw per material seen so far
        }
        h.present();
        let total = frame.elapsed().as_secs_f64() * 1e3;
        frame_ms.push(total);
        #[allow(clippy::cast_precision_loss)]
        layer_frame_ms.push(total - (driver_ns() - frame_driver) as f64 / 1e6);
    }

    let s = h.state().snapshot();
    assert_eq!(s.pipelines_fallback, VARIANTS as u64, "{s:?}");
    assert_eq!(
        s.pipelines_stalled, 0,
        "the render thread never waited for a compile"
    );
    {
        let f = fake();
        let uber = ubershader_words();
        for p in f.pipelines.values() {
            let is_fallback = p.stages.iter().any(|(_, w)| w.as_slice() == uber);
            assert!(
                is_fallback || p.thread != render_thread,
                "a specialized pipeline was compiled on the render thread"
            );
        }
    }

    let stats = |v: &[f64]| {
        let n = v.len() as f64;
        let mean = v.iter().sum::<f64>() / n;
        let max = v.iter().copied().fold(0.0, f64::max);
        let sd = (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n).sqrt();
        (mean, max, sd)
    };
    let (mean, max, sd) = stats(&frame_ms);
    let (pso_mean, pso_max, pso_sd) = stats(&pso_ms);
    create_us.sort_by(f64::total_cmp);
    let p99 = create_us[create_us.len() * 99 / 100];
    let worst = create_us[create_us.len() - 1];
    layer_us.sort_by(f64::total_cmp);
    let (layer_p50, layer_p99, layer_max) = (
        layer_us[layer_us.len() / 2],
        layer_us[layer_us.len() * 99 / 100],
        layer_us[layer_us.len() - 1],
    );
    let sync_ms = (PER_FRAME as u64 * COMPILE_US) as f64 / 1000.0;
    let drained = Instant::now();
    assert!(
        h.state().drain(Duration::from_secs(120)),
        "all specialized pipelines built"
    );
    let drain_ms = drained.elapsed().as_secs_f64() * 1e3;
    let s = h.state().snapshot();
    let mut layer_sorted = layer_frame_ms.clone();
    layer_sorted.sort_by(f64::total_cmp);
    let layer_frame_p99 = layer_sorted[layer_sorted.len() * 99 / 100 - 1];
    let layer_frame_max = layer_sorted[layer_sorted.len() - 1];
    println!(
        "cold start: {VARIANTS} pipelines over {} frames, {PER_FRAME} new per frame\n  \
         PSO creation per frame: mean {pso_mean:.3} ms, max {pso_max:.3} ms, sd {pso_sd:.3} ms \
         (synchronous compilation would add {sync_ms:.1} ms)\n  \
         all layer + fallback-driver work per frame (incl. up to {VARIANTS} binds): mean {mean:.3} ms, \
         max {max:.3} ms, sd {sd:.3} ms\n  \
         layer-only work per frame: p99 {layer_frame_p99:.3} ms, max {layer_frame_max:.3} ms\n  \
         vkCreateGraphicsPipelines: p99 {p99:.1} us, max {worst:.1} us; layer-only p50 {layer_p50:.1} us, \
         p99 {layer_p99:.1} us, max {layer_max:.1} us\n  \
         remaining swaps finished {drain_ms:.0} ms after the last frame; hitches avoided {}",
        frame_ms.len(),
        s.hitches_avoided
    );
    // Sub-frame dispatch: the layer's own render-thread work fits in a 60 Hz frame
    // (p99 over the 100 frames, so one OS preemption cannot fail the run), and a
    // typical frame including the driver's fallback compile beats compiling the
    // specialized pipelines synchronously by a wide margin.
    assert!(
        layer_frame_p99 < FRAME_BUDGET_MS,
        "layer frame p99 {layer_frame_p99:.3} ms"
    );
    let mut pso_sorted = pso_ms.clone();
    pso_sorted.sort_by(f64::total_cmp);
    let pso_median = pso_sorted[pso_sorted.len() / 2];
    assert!(
        pso_median * 3.0 < sync_ms,
        "median PSO time {pso_median:.3} ms vs {sync_ms:.1} ms"
    );
    assert!(
        layer_p99 < 1000.0,
        "layer-only creation p99 {layer_p99:.1} us"
    );
    // The ARCHITECTURE.md §9.2 target (< 0.5 ms frame-time deviation from PSO
    // creation) is a release-build target; debug builds only report it.
    if !cfg!(debug_assertions) {
        assert!(pso_sd < 0.5, "PSO-creation frame-time sd {pso_sd:.3} ms");
    }
    assert_eq!(s.swaps, VARIANTS as u64, "{s:?}");
    assert_eq!(s.hitches_avoided, frame_ms.len() as u64);
    // Every proxy now binds its specialized pipeline.
    for &p in proxies.iter().step_by(97) {
        let bound = h.bind(p);
        let f = fake();
        let spec = f.pipelines.get(&bound).expect("live");
        assert!(spec
            .stages
            .iter()
            .all(|(_, w)| w.as_slice() != ubershader_words()));
    }

    for p in proxies {
        h.destroy_pipeline(p);
    }
    let mut owned = fs;
    owned.sort_unstable();
    owned.dedup();
    for m in owned {
        h.destroy_module(m);
    }
    h.destroy_module(vs);
    h.destroy();
    assert!(
        fake().pipelines.is_empty(),
        "every fallback and specialized pipeline destroyed"
    );
    assert!(fake().modules.is_empty());
}
