// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariant: the bitstream reader and module summary never panic or over-allocate.
#![no_main]

use libfuzzer_sys::fuzz_target;
use prism_frontend::dxil::{bitstream, summarize};

fuzz_target!(|data: &[u8]| {
    let _ = bitstream::parse_stream(data);
    if let Ok(s) = bitstream::parse_bitcode(data) {
        let _ = summarize(&s);
    }
});
