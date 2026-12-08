// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariant: scanning an arbitrary `.psoc` image never panics, and every
//! reported record lies inside the file.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let scan = prism_cache::store::scan(data);
    assert!(scan.valid_end <= scan.file_len);
    for r in &scan.records {
        assert!(r.at < scan.file_len);
    }
});
