// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic cache keys (`ARCHITECTURE.md` §9.1, `CONTRIBUTING.md` §6).
//!
//! A key is the SHA-256 of a canonical, versioned encoding of everything that
//! influences the compiled output: the source bytecode, every compile option,
//! the target device's relevant capabilities and the PrismIR version. Fields
//! are tagged and length-prefixed, so no two different inputs share an
//! encoding; nothing host-dependent (pointers, timestamps, thread ids) enters.

use crate::hash::{hex, Sha256};

/// Version of the key encoding itself; bump when fields change meaning.
pub const KEY_SCHEMA: u32 = 1;

/// Output format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// SPIR-V 1.6.
    Spirv,
    /// DXIL in a DXBC container.
    Dxil,
}

/// Compile options that change the output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)] // independent switches, each part of the key
pub struct CompileFlags {
    /// Artifact repair enabled.
    pub repair: bool,
    /// Strict precision (semantics-preserving repairs only).
    pub strict_precision: bool,
    /// Wave64 → Wave32 target (`Some(32 | 64)`).
    pub target_wave: Option<u32>,
    /// Bindless lowering enabled.
    pub bindless: bool,
    /// Descriptor count used for bindless bounds.
    pub descriptor_count: Option<u32>,
    /// Instruction scheduling enabled.
    pub schedule: bool,
    /// Scheduling VGPR budget.
    pub vgpr_budget: Option<u32>,
}

/// Device properties the compiled output depends on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DeviceCaps {
    /// PCI vendor id (`0x1002` AMD, `0x10DE` NVIDIA, `0x8086` Intel).
    pub vendor_id: u32,
    /// PCI device id.
    pub device_id: u32,
    /// Driver/pipeline-cache UUID (`VkPhysicalDeviceProperties::pipelineCacheUUID`).
    pub driver_uuid: [u8; 16],
    /// Subgroup size the pipelines are created with.
    pub subgroup_size: u32,
    /// Native 16-bit float arithmetic.
    pub float16: bool,
}

impl DeviceCaps {
    /// A device from a vendor name (`amd`, `nvidia`, `intel`) with typical subgroup sizes.
    #[must_use]
    pub fn for_vendor(vendor: &str) -> Option<Self> {
        let (vendor_id, subgroup_size) = match vendor {
            "amd" => (0x1002, 64),
            "nvidia" => (0x10DE, 32),
            "intel" => (0x8086, 32),
            _ => return None,
        };
        Some(Self {
            vendor_id,
            subgroup_size,
            float16: true,
            ..Self::default()
        })
    }
}

/// A 256-bit content key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheKey(pub [u8; 32]);

impl CacheKey {
    /// Key of one compilation.
    #[must_use]
    pub fn compute(
        source: &[u8],
        target: Target,
        flags: &CompileFlags,
        device: &DeviceCaps,
        prism_version: &str,
    ) -> Self {
        let mut h = Sha256::new();
        let mut field = |tag: u8, bytes: &[u8]| {
            h.update(&[tag]);
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(bytes);
        };
        let opt = |v: Option<u32>| {
            v.map_or([0u8; 5], |x| {
                let b = x.to_le_bytes();
                [1, b[0], b[1], b[2], b[3]]
            })
        };
        field(0x00, b"PrismIR pipeline key");
        field(0x01, &KEY_SCHEMA.to_le_bytes());
        field(0x02, prism_version.as_bytes());
        field(0x03, source);
        field(
            0x04,
            &[match target {
                Target::Spirv => 1,
                Target::Dxil => 2,
            }],
        );
        field(
            0x05,
            &[
                u8::from(flags.repair),
                u8::from(flags.strict_precision),
                u8::from(flags.bindless),
                u8::from(flags.schedule),
            ],
        );
        field(0x06, &opt(flags.target_wave));
        field(0x07, &opt(flags.descriptor_count));
        field(0x08, &opt(flags.vgpr_budget));
        field(0x09, &device.vendor_id.to_le_bytes());
        field(0x0A, &device.device_id.to_le_bytes());
        field(0x0B, &device.driver_uuid);
        field(0x0C, &device.subgroup_size.to_le_bytes());
        field(0x0D, &[u8::from(device.float16)]);
        Self(h.finish())
    }

    /// Lower-case hex.
    #[must_use]
    pub fn to_hex(&self) -> String {
        hex(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_deterministic_and_sensitive_to_every_input() {
        let dev = DeviceCaps::for_vendor("nvidia").unwrap();
        let flags = CompileFlags {
            repair: true,
            target_wave: Some(32),
            ..CompileFlags::default()
        };
        let base = CacheKey::compute(b"shader", Target::Spirv, &flags, &dev, "0.0.1");
        assert_eq!(
            base,
            CacheKey::compute(b"shader", Target::Spirv, &flags, &dev, "0.0.1")
        );
        let variants = [
            CacheKey::compute(b"shadeR", Target::Spirv, &flags, &dev, "0.0.1"),
            CacheKey::compute(b"shader", Target::Dxil, &flags, &dev, "0.0.1"),
            CacheKey::compute(
                b"shader",
                Target::Spirv,
                &CompileFlags {
                    repair: false,
                    ..flags
                },
                &dev,
                "0.0.1",
            ),
            CacheKey::compute(
                b"shader",
                Target::Spirv,
                &CompileFlags {
                    target_wave: Some(64),
                    ..flags
                },
                &dev,
                "0.0.1",
            ),
            CacheKey::compute(
                b"shader",
                Target::Spirv,
                &CompileFlags {
                    target_wave: None,
                    ..flags
                },
                &dev,
                "0.0.1",
            ),
            CacheKey::compute(
                b"shader",
                Target::Spirv,
                &flags,
                &DeviceCaps::for_vendor("amd").unwrap(),
                "0.0.1",
            ),
            CacheKey::compute(
                b"shader",
                Target::Spirv,
                &flags,
                &DeviceCaps {
                    driver_uuid: [1; 16],
                    ..dev
                },
                "0.0.1",
            ),
            CacheKey::compute(b"shader", Target::Spirv, &flags, &dev, "0.0.2"),
        ];
        for v in variants {
            assert_ne!(v, base);
        }
        // `None` and `Some(0)` must not collide.
        let a = CacheKey::compute(
            b"s",
            Target::Spirv,
            &CompileFlags {
                vgpr_budget: None,
                ..CompileFlags::default()
            },
            &dev,
            "v",
        );
        let b = CacheKey::compute(
            b"s",
            Target::Spirv,
            &CompileFlags {
                vgpr_budget: Some(0),
                ..CompileFlags::default()
            },
            &dev,
            "v",
        );
        assert_ne!(a, b);
    }
}
