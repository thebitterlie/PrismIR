// SPDX-License-Identifier: GPL-3.0-or-later
//! Environment configuration.
//!
//! | Variable | Effect |
//! |---|---|
//! | `PRISM_ENABLE` | `1` activates the implicit layer (checked by the loader via the manifest); `0` turns an explicitly enabled layer into a pass-through |
//! | `PRISM_DISABLE` | `1` always wins: pass-through |
//! | `PRISM_REPAIR` | `1` runs the artifact-repair passes on translated shaders |
//! | `PRISM_STRICT_PRECISION` | `1` restricts repairs to semantics-preserving ones |
//! | `PRISM_TARGET_WAVE` | `32` lowers Wave64 machine code to Wave32 |
//! | `PRISM_CACHE_PATH` | `.psoc` file for translated modules (none: in-memory only) |
//! | `PRISM_ASYNC` | `0` disables the ubershader fallback (pipelines are created synchronously) |
//! | `PRISM_WORKERS` | background compile threads (default: cores − 1, at most 4) |
//! | `PRISM_MAX_PIPELINES` | proxy-pipeline slots per device (default 65 536) |
//! | `PRISM_HUD` | `1` starts the telemetry log reporter |
//! | `PRISM_HUD_LOG` | reporter output file (default: standard error) |
//! | `PRISM_HUD_INTERVAL_MS` | reporter period (default 1000) |

use std::path::PathBuf;

use prism_ir::WaveWidth;

/// Layer configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // independent switches
pub struct LayerConfig {
    /// Intercept anything at all.
    pub enabled: bool,
    /// Run repair passes.
    pub repair: bool,
    /// Strict precision.
    pub strict_precision: bool,
    /// Wave lowering target.
    pub target_wave: Option<WaveWidth>,
    /// `.psoc` path.
    pub cache_path: Option<PathBuf>,
    /// Ubershader fallback + background specialization.
    pub async_pipelines: bool,
    /// Background threads.
    pub workers: usize,
    /// Proxy slots.
    pub max_pipelines: usize,
    /// Telemetry reporter.
    pub hud: bool,
    /// Reporter file.
    pub hud_log: Option<PathBuf>,
    /// Reporter period in milliseconds.
    pub hud_interval_ms: u64,
}

impl Default for LayerConfig {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(2, std::num::NonZeroUsize::get);
        Self {
            enabled: true,
            repair: false,
            strict_precision: false,
            target_wave: None,
            cache_path: None,
            async_pipelines: true,
            workers: cores.saturating_sub(1).clamp(1, 4),
            max_pipelines: 65_536,
            hud: false,
            hud_log: None,
            hud_interval_ms: 1000,
        }
    }
}

impl LayerConfig {
    /// Reads the process environment.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    /// Reads configuration through `get` (tests pass a map).
    #[must_use]
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let mut c = Self::default();
        let flag = |k: &str| get(k).map(|v| v.trim() == "1");
        let num = |k: &str| get(k).and_then(|v| v.trim().parse::<u64>().ok());
        c.enabled = flag("PRISM_DISABLE") != Some(true)
            && get("PRISM_ENABLE").is_none_or(|v| v.trim() != "0");
        c.repair = flag("PRISM_REPAIR").unwrap_or(false);
        c.strict_precision = flag("PRISM_STRICT_PRECISION").unwrap_or(false);
        c.target_wave = match num("PRISM_TARGET_WAVE") {
            Some(32) => Some(WaveWidth::Wave32),
            Some(64) => Some(WaveWidth::Wave64),
            _ => None,
        };
        c.cache_path = get("PRISM_CACHE_PATH")
            .filter(|p| !p.trim().is_empty())
            .map(PathBuf::from);
        c.async_pipelines = get("PRISM_ASYNC").is_none_or(|v| v.trim() != "0");
        if let Some(w) = num("PRISM_WORKERS").and_then(|w| usize::try_from(w).ok()) {
            c.workers = w.clamp(1, 64);
        }
        if let Some(m) = num("PRISM_MAX_PIPELINES").and_then(|m| usize::try_from(m).ok()) {
            c.max_pipelines = m.clamp(16, 1 << 22);
        }
        c.hud = flag("PRISM_HUD").unwrap_or(false);
        c.hud_log = get("PRISM_HUD_LOG")
            .filter(|p| !p.trim().is_empty())
            .map(PathBuf::from);
        if let Some(ms) = num("PRISM_HUD_INTERVAL_MS") {
            c.hud_interval_ms = ms.clamp(10, 60_000);
        }
        c
    }
}
