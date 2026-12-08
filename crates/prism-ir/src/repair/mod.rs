// SPDX-License-Identifier: GPL-3.0-or-later
//! Artifact-elimination passes (`ARCHITECTURE.md` §5).
//!
//! Order: [`derivfix`] → [`ieee`] → [`precision`] → dead-code elimination,
//! with [`crate::verify()`] after every pass.

pub mod derivfix;
pub mod ieee;
pub mod precision;

pub use derivfix::fix_divergent_derivatives;
pub use ieee::{sanitize, NanPolicy};
pub use precision::{legalize, FloatCaps};

use crate::diag::Diagnostic;
use crate::function::Function;
use crate::passes::dead_code_elimination;
use crate::verify::{verify, VerifyError};
use crate::{structure, uniformity};

/// Which repairs to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepairOptions {
    /// Run DerivFix. It only rewrites derivatives whose original value was undefined, so it is on even in strict mode.
    pub fix_derivatives: bool,
    /// Value-changing NaN/Inf repairs (legacy-multiply lowering always runs).
    pub nan: NanPolicy,
    /// Target float capabilities.
    pub caps: FloatCaps,
}

impl RepairOptions {
    /// Every repair, for a device with full float controls.
    pub const REPAIR: Self = Self {
        fix_derivatives: true,
        nan: NanPolicy::REPAIR,
        caps: FloatCaps::FULL,
    };
    /// Semantics-preserving only (`--strict-precision`).
    pub const STRICT: Self = Self {
        fix_derivatives: true,
        nan: NanPolicy::STRICT,
        caps: FloatCaps::FULL,
    };
}

/// Runs the artifact-elimination pipeline on `f` and annotates its regions.
///
/// # Errors
/// Returns the verifier findings if a pass produced invalid IR (a bug in the pass).
pub fn repair(f: &mut Function, opts: &RepairOptions) -> Result<Vec<Diagnostic>, Vec<VerifyError>> {
    let mut diags = Vec::new();
    if opts.fix_derivatives {
        diags.extend(fix_divergent_derivatives(f));
        verify(f)?;
    }
    diags.extend(sanitize(f, opts.nan));
    verify(f)?;
    diags.extend(legalize(f, opts.caps));
    verify(f)?;
    dead_code_elimination(f);
    let s = structure::analyze(f);
    uniformity::analyze(f, &s);
    structure::annotate(f, &s);
    verify(f)?;
    Ok(diags)
}
