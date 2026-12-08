// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-hud` — PrismIR diagnostic HUD and telemetry.
//!
//! * [`telemetry`]: lock-free, allocation-free counters recorded by the layer
//!   on the render thread (translations, repairs, `.psoc` hit rate, compile
//!   queue depth, fallback/specialized binds, hitches avoided, frame times).
//! * [`report`]: a background log reporter (`PRISM_HUD=1`).
//! * [`overlay`]: the overlay panel, rasterized on the CPU into the swapchain
//!   format with an in-repo bitmap font, plus the copy region a Vulkan
//!   overlay pass uploads.

#![forbid(unsafe_code)]

pub mod overlay;
pub mod report;
pub mod telemetry;

pub use report::LogReporter;
pub use telemetry::{ModuleOutcome, PipelineOutcome, Repair, Snapshot, Telemetry};

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
