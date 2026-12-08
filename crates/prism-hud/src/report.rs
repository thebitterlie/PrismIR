// SPDX-License-Identifier: GPL-3.0-or-later
//! Terminal / log telemetry reporter.
//!
//! A background thread snapshots the [`Telemetry`] at a fixed interval and
//! writes one [`Snapshot::log_line`](crate::Snapshot::log_line) per tick, so formatting and I/O never
//! happen on the render thread (`CONTRIBUTING.md` §4). A final line is written when
//! the reporter is dropped.

use std::io::Write;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::telemetry::Telemetry;

/// Running reporter; stops (after a final line) when dropped.
#[derive(Debug)]
pub struct LogReporter {
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl LogReporter {
    /// Starts reporting `telemetry` to `sink` every `interval`.
    ///
    /// # Errors
    /// If the thread cannot be spawned.
    pub fn spawn(
        telemetry: Arc<Telemetry>,
        interval: Duration,
        mut sink: Box<dyn Write + Send>,
    ) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::channel::<()>();
        let thread = std::thread::Builder::new()
            .name("prism-hud-report".into())
            .spawn(move || loop {
                let last = match rx.recv_timeout(interval) {
                    Err(RecvTimeoutError::Timeout) => false,
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => true,
                };
                // Telemetry is best effort: a failing sink must not take the host down.
                let _ = writeln!(sink, "{}", telemetry.snapshot().log_line());
                let _ = sink.flush();
                if last {
                    return;
                }
            })?;
        Ok(Self {
            stop: Some(tx),
            thread: Some(thread),
        })
    }
}

impl Drop for LogReporter {
    fn drop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
