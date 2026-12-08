// SPDX-License-Identifier: GPL-3.0-or-later
//! Lock-free telemetry counters.
//!
//! Every recording method is a handful of atomic operations: no allocation,
//! no lock, no formatting, so it may be called from the render thread
//! (`CONTRIBUTING.md` §4). Reading takes a [`Snapshot`], which is formatted
//! off-thread by the reporter or the overlay.
//!
//! Counters use `Ordering::Relaxed` throughout: each is an independent
//! statistic, no reader derives a happens-before edge from them, and a
//! snapshot is allowed to be torn across counters by a few events.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

/// Number of frame times kept for the frame-time statistics.
pub const FRAME_HISTORY: usize = 128;

/// Which repair a translated shader received.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Repair {
    /// Divergent implicit derivative made quad-uniform (foliage flicker fix).
    Derivative,
    /// NaN guard (legacy `0 * x = 0` multiply or NaN-safe output).
    NanGuard,
    /// Precision fix (fp16 widening, denormal flush emulation).
    Precision,
    /// Wave64 code lowered to Wave32.
    WaveLowering,
}

/// What happened to a shader module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModuleOutcome {
    /// Routed to PrismIR translation (lift, repair, re-emit).
    Translated,
    /// Passed through unchanged (no frontend for its format).
    Passthrough,
    /// Translation of a module previously reported as `Translated` failed
    /// (counted separately; does not count as another module).
    Failed,
}

/// How a pipeline was created.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineOutcome {
    /// Every stage was ready: created directly.
    Direct,
    /// Created with the fallback; the specialized pipeline compiles in the background.
    Fallback,
    /// No fallback was possible and the render thread waited for compilation.
    Stalled,
}

/// The collector. Share it as `Arc<Telemetry>`.
#[derive(Debug)]
pub struct Telemetry {
    epoch: Instant,
    modules_seen: AtomicU64,
    translated: AtomicU64,
    passthrough: AtomicU64,
    translate_failures: AtomicU64,
    repair_derivative: AtomicU64,
    repair_nan: AtomicU64,
    repair_precision: AtomicU64,
    wave_lowerings: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    cache_corrupt: AtomicU64,
    queue_depth: AtomicU64,
    pipelines_direct: AtomicU64,
    pipelines_fallback: AtomicU64,
    pipelines_stalled: AtomicU64,
    swaps: AtomicU64,
    specialize_failures: AtomicU64,
    binds_fallback: AtomicU64,
    binds_specialized: AtomicU64,
    frames: AtomicU64,
    hitches_avoided: AtomicU64,
    frame_used_fallback: AtomicBool,
    last_present_ns: AtomicU64,
    frame_us: [AtomicU32; FRAME_HISTORY],
    dispatch_count: AtomicU64,
    dispatch_total_ns: AtomicU64,
    dispatch_max_ns: AtomicU64,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self::new()
    }
}

fn add(c: &AtomicU64, n: u64) {
    // Relaxed: independent statistic (module docs).
    c.fetch_add(n, Ordering::Relaxed);
}

fn get(c: &AtomicU64) -> u64 {
    // Relaxed: independent statistic (module docs).
    c.load(Ordering::Relaxed)
}

impl Telemetry {
    /// A collector with all counters at zero.
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            modules_seen: AtomicU64::new(0),
            translated: AtomicU64::new(0),
            passthrough: AtomicU64::new(0),
            translate_failures: AtomicU64::new(0),
            repair_derivative: AtomicU64::new(0),
            repair_nan: AtomicU64::new(0),
            repair_precision: AtomicU64::new(0),
            wave_lowerings: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            cache_corrupt: AtomicU64::new(0),
            queue_depth: AtomicU64::new(0),
            pipelines_direct: AtomicU64::new(0),
            pipelines_fallback: AtomicU64::new(0),
            pipelines_stalled: AtomicU64::new(0),
            swaps: AtomicU64::new(0),
            specialize_failures: AtomicU64::new(0),
            binds_fallback: AtomicU64::new(0),
            binds_specialized: AtomicU64::new(0),
            frames: AtomicU64::new(0),
            hitches_avoided: AtomicU64::new(0),
            frame_used_fallback: AtomicBool::new(false),
            last_present_ns: AtomicU64::new(0),
            frame_us: std::array::from_fn(|_| AtomicU32::new(0)),
            dispatch_count: AtomicU64::new(0),
            dispatch_total_ns: AtomicU64::new(0),
            dispatch_max_ns: AtomicU64::new(0),
        }
    }

    /// A shader module was created.
    pub fn module(&self, outcome: ModuleOutcome) {
        match outcome {
            ModuleOutcome::Translated => {
                add(&self.modules_seen, 1);
                add(&self.translated, 1);
            }
            ModuleOutcome::Passthrough => {
                add(&self.modules_seen, 1);
                add(&self.passthrough, 1);
            }
            // Reported later for a module already counted as `Translated`.
            ModuleOutcome::Failed => add(&self.translate_failures, 1),
        }
    }

    /// `n` repairs of one kind were applied.
    pub fn repair(&self, kind: Repair, n: u64) {
        add(
            match kind {
                Repair::Derivative => &self.repair_derivative,
                Repair::NanGuard => &self.repair_nan,
                Repair::Precision => &self.repair_precision,
                Repair::WaveLowering => &self.wave_lowerings,
            },
            n,
        );
    }

    /// Absolute `.psoc` statistics (the cache owns the counts; this mirrors them).
    pub fn set_cache(&self, hits: u64, misses: u64, corrupt: u64, queue_depth: u64) {
        // Relaxed: mirrored gauges, see module docs.
        self.cache_hits.store(hits, Ordering::Relaxed);
        self.cache_misses.store(misses, Ordering::Relaxed);
        self.cache_corrupt.store(corrupt, Ordering::Relaxed);
        self.queue_depth.store(queue_depth, Ordering::Relaxed);
    }

    /// A pipeline was created.
    pub fn pipeline(&self, outcome: PipelineOutcome) {
        add(
            match outcome {
                PipelineOutcome::Direct => &self.pipelines_direct,
                PipelineOutcome::Fallback => &self.pipelines_fallback,
                PipelineOutcome::Stalled => &self.pipelines_stalled,
            },
            1,
        );
    }

    /// A specialized pipeline replaced its fallback (`ok`), or failed to compile.
    pub fn specialized(&self, ok: bool) {
        add(
            if ok {
                &self.swaps
            } else {
                &self.specialize_failures
            },
            1,
        );
    }

    /// A pipeline was bound on the render thread.
    pub fn bind(&self, fallback: bool) {
        if fallback {
            add(&self.binds_fallback, 1);
            // Relaxed: per-frame flag consumed by `present` on the same queue thread.
            self.frame_used_fallback.store(true, Ordering::Relaxed);
        } else {
            add(&self.binds_specialized, 1);
        }
    }

    /// Render-thread time spent inside one layer entry point.
    pub fn dispatch(&self, ns: u64) {
        add(&self.dispatch_count, 1);
        add(&self.dispatch_total_ns, ns);
        // Relaxed: independent maximum.
        self.dispatch_max_ns.fetch_max(ns, Ordering::Relaxed);
    }

    /// Frame boundary (`vkQueuePresentKHR`).
    pub fn present(&self) {
        let now = u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX);
        // Relaxed: only the presenting thread reads and writes this timestamp.
        let prev = self.last_present_ns.swap(now, Ordering::Relaxed);
        // Relaxed: frame counter is an independent statistic.
        let frame = self.frames.fetch_add(1, Ordering::Relaxed);
        if prev != 0 {
            let us = u32::try_from(now.saturating_sub(prev) / 1000).unwrap_or(u32::MAX);
            let slot = usize::try_from(frame % FRAME_HISTORY as u64).unwrap_or(0);
            if let Some(s) = self.frame_us.get(slot) {
                // Relaxed: ring entries are independent samples.
                s.store(us, Ordering::Relaxed);
            }
        }
        // Relaxed: see `bind`.
        if self.frame_used_fallback.swap(false, Ordering::Relaxed) {
            add(&self.hitches_avoided, 1);
        }
    }

    /// A consistent-enough copy of every counter.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        let frames = get(&self.frames);
        let samples =
            usize::try_from(frames.saturating_sub(1).min(FRAME_HISTORY as u64)).unwrap_or(0);
        let times: Vec<f64> = self
            .frame_us
            .iter()
            .take(samples)
            // Relaxed: ring entries are independent samples.
            .map(|s| f64::from(s.load(Ordering::Relaxed)) / 1000.0)
            .collect();
        let (mean, max, stddev) = stats(&times);
        let count = get(&self.dispatch_count);
        Snapshot {
            modules_seen: get(&self.modules_seen),
            translated: get(&self.translated),
            passthrough: get(&self.passthrough),
            translate_failures: get(&self.translate_failures),
            repair_derivative: get(&self.repair_derivative),
            repair_nan: get(&self.repair_nan),
            repair_precision: get(&self.repair_precision),
            wave_lowerings: get(&self.wave_lowerings),
            cache_hits: get(&self.cache_hits),
            cache_misses: get(&self.cache_misses),
            cache_corrupt: get(&self.cache_corrupt),
            queue_depth: get(&self.queue_depth),
            pipelines_direct: get(&self.pipelines_direct),
            pipelines_fallback: get(&self.pipelines_fallback),
            pipelines_stalled: get(&self.pipelines_stalled),
            swaps: get(&self.swaps),
            specialize_failures: get(&self.specialize_failures),
            binds_fallback: get(&self.binds_fallback),
            binds_specialized: get(&self.binds_specialized),
            frames,
            hitches_avoided: get(&self.hitches_avoided),
            frame_ms_mean: mean,
            frame_ms_max: max,
            frame_ms_stddev: stddev,
            dispatch_us_mean: if count == 0 {
                0.0
            } else {
                ns_to_us(get(&self.dispatch_total_ns)) / ns_to_us(count * 1000)
            },
            dispatch_us_max: ns_to_us(get(&self.dispatch_max_ns)),
        }
    }
}

#[allow(clippy::cast_precision_loss)] // statistics; precision loss above 2^53 ns is irrelevant
fn ns_to_us(ns: u64) -> f64 {
    ns as f64 / 1000.0
}

#[allow(clippy::cast_precision_loss)] // at most FRAME_HISTORY samples
fn stats(v: &[f64]) -> (f64, f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let max = v.iter().copied().fold(0.0, f64::max);
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, max, var.sqrt())
}

/// A copy of the counters.
#[derive(Clone, Debug, Default, PartialEq)]
#[allow(missing_docs)] // field names are the documentation; see `Telemetry`
pub struct Snapshot {
    pub modules_seen: u64,
    pub translated: u64,
    pub passthrough: u64,
    pub translate_failures: u64,
    pub repair_derivative: u64,
    pub repair_nan: u64,
    pub repair_precision: u64,
    pub wave_lowerings: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_corrupt: u64,
    pub queue_depth: u64,
    pub pipelines_direct: u64,
    pub pipelines_fallback: u64,
    pub pipelines_stalled: u64,
    pub swaps: u64,
    pub specialize_failures: u64,
    pub binds_fallback: u64,
    pub binds_specialized: u64,
    pub frames: u64,
    pub hitches_avoided: u64,
    pub frame_ms_mean: f64,
    pub frame_ms_max: f64,
    pub frame_ms_stddev: f64,
    pub dispatch_us_mean: f64,
    pub dispatch_us_max: f64,
}

impl Snapshot {
    /// `.psoc` hit rate in percent (0 when nothing was looked up).
    #[must_use]
    #[allow(clippy::cast_precision_loss)] // a percentage
    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 * 100.0 / total as f64
        }
    }

    /// Pipelines still waiting for their specialized version.
    #[must_use]
    pub fn pending_swaps(&self) -> u64 {
        self.pipelines_fallback
            .saturating_sub(self.swaps + self.specialize_failures)
    }

    /// One log line (`prism-hud` reporter format).
    #[must_use]
    pub fn log_line(&self) -> String {
        format!(
            "prism-hud frame={} shaders={} translated={} passthrough={} failed={} \
             repairs[deriv={} nan={} precision={} wave64to32={}] \
             cache[hit={:.1}% hits={} misses={} corrupt={}] queue={} \
             pipelines[direct={} fallback={} swapped={} pending={} stalled={} failed={}] \
             binds[fallback={} specialized={}] hitches_avoided={} \
             frame_ms[mean={:.2} max={:.2} sd={:.2}] dispatch_us[mean={:.1} max={:.1}]",
            self.frames,
            self.modules_seen,
            self.translated,
            self.passthrough,
            self.translate_failures,
            self.repair_derivative,
            self.repair_nan,
            self.repair_precision,
            self.wave_lowerings,
            self.cache_hit_rate(),
            self.cache_hits,
            self.cache_misses,
            self.cache_corrupt,
            self.queue_depth,
            self.pipelines_direct,
            self.pipelines_fallback,
            self.swaps,
            self.pending_swaps(),
            self.pipelines_stalled,
            self.specialize_failures,
            self.binds_fallback,
            self.binds_specialized,
            self.hitches_avoided,
            self.frame_ms_mean,
            self.frame_ms_max,
            self.frame_ms_stddev,
            self.dispatch_us_mean,
            self.dispatch_us_max,
        )
    }

    /// The overlay panel text, one entry per line.
    #[must_use]
    pub fn panel_lines(&self) -> Vec<String> {
        vec![
            format!("PRISMIR  FRAME {}", self.frames),
            format!(
                "SHADERS {}  XLAT {}  PASS {}",
                self.modules_seen, self.translated, self.passthrough
            ),
            format!(
                "REPAIR DERIV {} NAN {} WAVE {}",
                self.repair_derivative, self.repair_nan, self.wave_lowerings
            ),
            format!(
                "CACHE {:.0}%  QUEUE {}",
                self.cache_hit_rate(),
                self.queue_depth
            ),
            format!(
                "PSO FALLBACK {} SWAP {} WAIT {}",
                self.pipelines_fallback,
                self.swaps,
                self.pending_swaps()
            ),
            format!(
                "HITCHES AVOIDED {}  STALLS {}",
                self.hitches_avoided, self.pipelines_stalled
            ),
            format!(
                "FRAME {:.1}MS MAX {:.1}MS",
                self.frame_ms_mean, self.frame_ms_max
            ),
        ]
    }
}
