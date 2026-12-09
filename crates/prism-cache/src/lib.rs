// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-cache` — zero-stutter pipeline cache (`ARCHITECTURE.md` §9).
//!
//! * [`key`] — deterministic SHA-256 cache keys over source, options, device and version;
//! * [`store`] — the crash-safe `.psoc` append-only store with CRC-32/SHA-256 verification;
//! * [`async_compiler`] — prioritised background compilation with fallback swap-in;
//! * [`hash`] — self-contained SHA-256 and CRC-32.
//!
//! The crate is safe Rust; the lock-free and memory-mapped parts the
//! architecture allows `unsafe` for are not needed yet.

#![forbid(unsafe_code)]

pub mod async_compiler;
pub mod hash;
pub mod key;
pub mod store;

pub use async_compiler::{
    AsyncCompiler, CompileFn, Job, MetricsSnapshot, Priority, Ticket, TicketState, ValidateFn,
};
pub use key::{CacheKey, CompileFlags, DeviceCaps, Target};
pub use store::{Lookup, OpenReport, PsocStore, RecordKind, StoreIdentity};

/// Crate version, exposed for diagnostics and `.psoc` provenance records.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
