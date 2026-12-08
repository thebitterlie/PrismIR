// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariants: DXIL lifting never panics; lifted IR always verifies and survives the repair pipeline.
#![no_main]

use libfuzzer_sys::fuzz_target;
use prism_frontend::dxil::{lift_module, read_container};
use prism_ir::repair::{repair, RepairOptions};

fuzz_target!(|data: &[u8]| {
    let Ok(shader) = read_container(data) else { return };
    if let Ok(lifted) = lift_module(&shader.stream, &shader.module) {
        let mut f = lifted.function;
        repair(&mut f, &RepairOptions::REPAIR).expect("repair must keep valid IR valid");
    }
});
