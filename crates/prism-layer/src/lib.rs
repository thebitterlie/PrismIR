// SPDX-License-Identifier: GPL-3.0-or-later
//! `prism-layer` — the Vulkan layer `VK_LAYER_PRISM_intercept`.
//!
//! Built as a `cdylib` and loaded through `VkLayer_prism_implicit.json`
//! (activated by `PRISM_ENABLE=1`, vetoed by `PRISM_DISABLE=1`) or
//! `VkLayer_prism_explicit.json`. It intercepts shader-module and pipeline
//! creation (see [`device`] for the policy), resolves proxy pipelines on the
//! render thread without locks ([`proxy`]), and feeds the `prism-hud`
//! telemetry. Configuration: [`config`].
//!
//! `unsafe` is confined to the FFI boundary ([`entry`], [`snapshot`],
//! [`device`]); every block carries a `// SAFETY:` argument (`CONTRIBUTING.md` §3).

pub mod config;
pub mod device;
pub mod entry;
pub mod proxy;
pub mod snapshot;
pub mod translate;
pub mod vk;

pub use config::LayerConfig;

/// Crate version, exposed for diagnostics and `.psoc` provenance records.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Layer name registered with the loader.
pub const LAYER_NAME: &str = "VK_LAYER_PRISM_intercept";
