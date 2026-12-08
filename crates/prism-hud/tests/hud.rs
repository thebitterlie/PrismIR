// SPDX-License-Identifier: GPL-3.0-or-later
//! Telemetry, reporter and overlay tests.

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use prism_hud::overlay::{glyph, Panel, PixelFormat, MARGIN};
use prism_hud::{LogReporter, ModuleOutcome, PipelineOutcome, Repair, Telemetry};

#[test]
fn counters_and_derived_metrics() {
    let t = Telemetry::new();
    t.module(ModuleOutcome::Translated);
    t.module(ModuleOutcome::Translated);
    t.module(ModuleOutcome::Passthrough);
    t.repair(Repair::Derivative, 2);
    t.repair(Repair::NanGuard, 1);
    t.repair(Repair::WaveLowering, 1);
    t.set_cache(3, 1, 0, 5);
    t.pipeline(PipelineOutcome::Fallback);
    t.pipeline(PipelineOutcome::Fallback);
    t.pipeline(PipelineOutcome::Direct);
    t.specialized(true);
    t.dispatch(2_000);
    t.dispatch(6_000);
    t.present();
    t.bind(true);
    t.present();
    t.bind(false);
    t.present();
    let s = t.snapshot();
    assert_eq!((s.modules_seen, s.translated, s.passthrough), (3, 2, 1));
    assert_eq!(
        (s.repair_derivative, s.repair_nan, s.wave_lowerings),
        (2, 1, 1)
    );
    assert!((s.cache_hit_rate() - 75.0).abs() < 1e-9);
    assert_eq!(s.queue_depth, 5);
    assert_eq!(s.pending_swaps(), 1);
    assert_eq!(s.frames, 3);
    assert_eq!(s.hitches_avoided, 1, "only the frame that bound a fallback");
    assert_eq!((s.binds_fallback, s.binds_specialized), (1, 1));
    assert!(
        (s.dispatch_us_mean - 4.0).abs() < 1e-9,
        "{}",
        s.dispatch_us_mean
    );
    assert!((s.dispatch_us_max - 6.0).abs() < 1e-9);
    let line = s.log_line();
    assert!(
        line.contains("repairs[deriv=2 nan=1 precision=0 wave64to32=1]"),
        "{line}"
    );
    assert!(line.contains("cache[hit=75.0%"), "{line}");
    assert!(line.contains("pending=1"), "{line}");
}

#[derive(Clone, Default)]
struct Sink(Arc<Mutex<Vec<u8>>>);

impl Write for Sink {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn reporter_writes_periodic_and_final_lines() {
    let t = Arc::new(Telemetry::new());
    let sink = Sink::default();
    let r =
        LogReporter::spawn(t.clone(), Duration::from_millis(5), Box::new(sink.clone())).unwrap();
    t.module(ModuleOutcome::Translated);
    std::thread::sleep(Duration::from_millis(40));
    t.module(ModuleOutcome::Translated);
    drop(r);
    let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines.len() >= 2, "{text}");
    assert!(lines.iter().all(|l| l.starts_with("prism-hud frame=")));
    assert!(lines.last().unwrap().contains("translated=2"), "{text}");
}

#[test]
fn font_covers_the_panel_alphabet() {
    let t = Telemetry::new();
    for line in t.snapshot().panel_lines() {
        for c in line.chars() {
            assert!(glyph(c).is_some(), "{c:?}");
        }
    }
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.%:-/".chars() {
        assert_ne!(glyph(c), glyph('?'), "{c} has its own glyph");
    }
}

#[test]
fn panel_rasterizes_text_and_clips_its_copy_region() {
    let lines = vec!["I".to_owned()];
    let rgba = Panel::from_lines(&lines, PixelFormat::Rgba8);
    let bgra = Panel::from_lines(&lines, PixelFormat::Bgra8);
    assert_eq!((rgba.width, rgba.height), (20, 26));
    assert_eq!(rgba.pixels.len(), 20 * 26 * 4);
    // Corner is background; the stem of the "I" (glyph column 2, row 3) is foreground.
    let bg = rgba.rgba_at(0, 0).unwrap();
    let stem = rgba.rgba_at(4 + 2 * 2, 4 + 2 + 3 * 2).unwrap();
    assert_ne!(bg, stem);
    assert_eq!(stem, [120, 255, 170, 255]);
    assert_eq!(
        bgra.rgba_at(8, 12),
        rgba.rgba_at(8, 12),
        "same picture in both formats"
    );
    assert_ne!(bgra.pixels, rgba.pixels);
    let full = Panel::from_snapshot(&Telemetry::new().snapshot(), PixelFormat::Bgra8);
    let r = full.copy_region(1920, 1080).unwrap();
    assert_eq!(
        (r.x, r.y, r.width, r.height),
        (MARGIN, MARGIN, full.width, full.height)
    );
    let clipped = full.copy_region(100, 50).unwrap();
    assert_eq!(
        (clipped.width, clipped.height, clipped.buffer_row_length),
        (92, 42, full.width)
    );
    assert!(full.copy_region(4, 4).is_none());
}
