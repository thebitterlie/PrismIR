// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariants: no panic; every accepted instruction re-encodes bit-exactly and disassembles.
#![no_main]

use libfuzzer_sys::fuzz_target;
use prism_frontend::rdna2::{decode_one, encode, format_inst};
use prism_ir::WaveWidth;

fuzz_target!(|data: &[u8]| {
    if let Ok(inst) = decode_one(data, 0) {
        let mut out = Vec::new();
        encode(&inst, &mut out).expect("accepted instruction must re-encode");
        assert_eq!(out, data[..inst.size()]);
        let _ = format_inst(&inst, WaveWidth::Wave64);
    }
});
