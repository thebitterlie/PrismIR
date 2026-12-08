// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariant: container, program-header and module parsing never panic.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = prism_frontend::dxil::read_container(data);
});
