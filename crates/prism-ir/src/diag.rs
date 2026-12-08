// SPDX-License-Identifier: GPL-3.0-or-later
//! Diagnostics shared by frontends, passes and `prism inspect` (`ARCHITECTURE.md` §5.5).

use core::fmt;

/// Diagnostic severity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Severity {
    /// Informational note.
    Info,
    /// Suspicious construct; output is still correct.
    Warning,
    /// Output may be wrong or translation was refused.
    Error,
}

/// One diagnostic with a stable code (e.g. `W-CFG-MASK-001`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// Stable machine-readable code.
    pub code: &'static str,
    /// Severity.
    pub severity: Severity,
    /// Byte offset in the source binary, if applicable.
    pub offset: Option<u32>,
    /// Human-readable message.
    pub message: String,
}

impl Diagnostic {
    /// Creates a diagnostic.
    #[must_use]
    pub fn new(
        code: &'static str,
        severity: Severity,
        offset: Option<u32>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            severity,
            offset,
            message: message.into(),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sev = match self.severity {
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Error => "error",
        };
        match self.offset {
            Some(off) => write!(f, "{sev}[{}] @0x{off:04x}: {}", self.code, self.message),
            None => write!(f, "{sev}[{}]: {}", self.code, self.message),
        }
    }
}
