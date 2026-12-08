// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariants: CFG reconstruction and lifting never panic, and lifted IR always verifies.
#![no_main]

use libfuzzer_sys::fuzz_target;
use prism_frontend::rdna2::{decode_all, lift, LiftOptions, MachineCfg};
use prism_ir::WaveWidth;

fuzz_target!(|data: &[u8]| {
    let Ok(insts) = decode_all(data) else { return };
    let Ok(cfg) = MachineCfg::build(&insts) else { return };
    for wave in [WaveWidth::Wave32, WaveWidth::Wave64] {
        let opts = LiftOptions { name: "fuzz".into(), wave, abi: None };
        if let Err(e) = lift(&insts, &cfg, &opts) {
            // Budget exhaustion is acceptable; a verifier failure is a lifter bug.
            assert!(!matches!(e, prism_frontend::rdna2::lift::LiftError::Verify(_)), "{e}");
        }
    }
});
