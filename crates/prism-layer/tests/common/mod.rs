// SPDX-License-Identifier: GPL-3.0-or-later
//! A fake Vulkan driver ("next layer") and a loader emulation, so the layer's
//! real `extern "system"` entry points run end to end without a GPU.
//!
//! The fake driver enforces what a driver would: it rejects shader modules
//! that are not SPIR-V (so DXBC must never reach it) and pipelines that name
//! unknown module handles (so the layer must substitute real ones). It
//! records every pipeline it creates, the thread it was created on, and the
//! state it was given, and can simulate compile cost.
#![allow(dead_code, clippy::missing_safety_doc)]
// The fake driver reads the layer's arrays element by element: offsetting a
// pointer into an array and reading the element it names are one logical step.
#![allow(clippy::multiple_unsafe_ops_per_block)]

use core::ffi::{c_char, c_void, CStr};
use core::ptr;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use prism_layer::entry;
use prism_layer::vk::*;

/// Serialises tests: the fake driver and the layer's device registry are process-wide.
pub static TEST_LOCK: Mutex<()> = Mutex::new(());

pub fn serial() -> MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One pipeline the fake driver created.
#[derive(Clone, Debug)]
pub struct FakePipeline {
    pub stages: Vec<(u32, Vec<u32>)>,
    pub thread: ThreadId,
    pub compute: bool,
    pub layout: Handle,
    pub viewport_count: u32,
    pub viewports: Vec<(f32, f32)>,
    pub blend_write_masks: Vec<u32>,
    pub dynamic: Vec<u32>,
    pub rendering_formats: Vec<u32>,
    pub entry_points: Vec<String>,
}

pub struct Fake {
    pub next: u64,
    pub modules: BTreeMap<Handle, Vec<u32>>,
    pub pipelines: BTreeMap<Handle, FakePipeline>,
    pub destroyed_pipelines: Vec<Handle>,
    pub rejected_modules: u64,
}

impl Fake {
    const fn empty() -> Self {
        Self {
            next: 0,
            modules: BTreeMap::new(),
            pipelines: BTreeMap::new(),
            destroyed_pipelines: Vec::new(),
            rejected_modules: 0,
        }
    }
}

pub static FAKE: Mutex<Fake> = Mutex::new(Fake::empty());
/// Simulated driver compile time for non-ubershader pipelines, in microseconds.
pub static COMPILE_COST_US: AtomicU64 = AtomicU64::new(0);
pub static LAST_BOUND: AtomicU64 = AtomicU64::new(0);
pub static BINDS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Time this thread spent inside the fake driver's pipeline creation (ns).
    pub static DRIVER_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Time the current thread has spent in the fake driver's pipeline creation.
pub fn driver_ns() -> u64 {
    DRIVER_NS.with(std::cell::Cell::get)
}
static NEXT_KEY: AtomicUsize = AtomicUsize::new(1);

pub fn fake() -> MutexGuard<'static, Fake> {
    FAKE.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn reset_fake() {
    *fake() = Fake::empty();
    COMPILE_COST_US.store(0, Ordering::Relaxed);
}

fn new_handle() -> Handle {
    let mut f = fake();
    f.next += 1;
    0x1000 + f.next * 0x10
}

/// A dispatchable object: its first word is the dispatch key.
pub fn object(key: usize) -> Dispatchable {
    Box::into_raw(Box::new([key, 0usize])).cast()
}

pub fn unique_key() -> usize {
    0xD15_0000 + NEXT_KEY.fetch_add(1, Ordering::Relaxed) * 64
}

/// # Safety
/// `f` is one of this module's `extern "system"` functions.
pub unsafe fn erase(f: *const ()) -> PFN_vkVoidFunction {
    // SAFETY: `f` is a function pointer; the caller casts it back by name.
    Some(unsafe { core::mem::transmute::<*const (), unsafe extern "system" fn()>(f) })
}

unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: the layer passes arrays that are valid per the Vulkan rules.
        unsafe { core::slice::from_raw_parts(p, n as usize) }
    }
}

unsafe extern "system" fn fake_gipa(_i: Dispatchable, name: *const c_char) -> PFN_vkVoidFunction {
    // SAFETY: the layer passes null-terminated names.
    let n = unsafe { CStr::from_ptr(name) }.to_bytes();
    let f: *const () = match n {
        b"vkCreateInstance" => fake_create_instance as *const (),
        b"vkDestroyInstance" => fake_noop2 as *const (),
        b"vkGetPhysicalDeviceProperties" => fake_props as *const (),
        b"vkCreateDevice" => fake_create_device as *const (),
        _ => return None,
    };
    // SAFETY: `f` is one of this module's functions with the signature `name` implies.
    unsafe { erase(f) }
}

pub unsafe extern "system" fn fake_gdpa(
    _d: Dispatchable,
    name: *const c_char,
) -> PFN_vkVoidFunction {
    // SAFETY: the layer passes null-terminated names.
    let n = unsafe { CStr::from_ptr(name) }.to_bytes();
    let f: *const () = match n {
        b"vkDestroyDevice" => fake_noop2 as *const (),
        b"vkCreateShaderModule" => fake_create_module as *const (),
        b"vkDestroyShaderModule" => fake_destroy_module as *const (),
        b"vkCreateGraphicsPipelines" => fake_create_graphics as *const (),
        b"vkCreateComputePipelines" => fake_create_compute as *const (),
        b"vkDestroyPipeline" => fake_destroy_pipeline as *const (),
        b"vkCmdBindPipeline" => fake_bind as *const (),
        b"vkCreateDescriptorSetLayout" | b"vkCreatePipelineLayout" => {
            fake_create_handle as *const ()
        }
        b"vkDestroyDescriptorSetLayout" | b"vkDestroyPipelineLayout" => {
            fake_destroy_handle as *const ()
        }
        b"vkQueuePresentKHR" => fake_present as *const (),
        b"vkCmdDraw" => fake_noop2 as *const (),
        _ => return None,
    };
    // SAFETY: as above.
    unsafe { erase(f) }
}

unsafe extern "system" fn fake_create_instance(
    _ci: *const VkInstanceCreateInfo,
    _a: *const c_void,
    out: *mut Dispatchable,
) -> VkResult {
    // SAFETY: the layer passes the application's output pointer.
    unsafe { *out = object(unique_key()) };
    VK_SUCCESS
}

unsafe extern "system" fn fake_noop2(_d: Dispatchable, _a: *const c_void) {}

unsafe extern "system" fn fake_props(_pd: Dispatchable, out: *mut c_void) {
    let p = out.cast::<u8>();
    // SAFETY: the layer passes a buffer larger than VkPhysicalDeviceProperties.
    unsafe {
        p.add(8).cast::<u32>().write_unaligned(0x1002);
    }
    // SAFETY: as above.
    unsafe {
        p.add(12).cast::<u32>().write_unaligned(0x73BF);
    }
    for i in 0..16u8 {
        // SAFETY: as above (bytes 276..292 are pipelineCacheUUID).
        unsafe { p.add(276 + usize::from(i)).write(0xA0 + i) };
    }
}

unsafe extern "system" fn fake_create_device(
    _pd: Dispatchable,
    _ci: *const VkDeviceCreateInfo,
    _a: *const c_void,
    out: *mut Dispatchable,
) -> VkResult {
    // SAFETY: the layer passes the application's output pointer.
    unsafe { *out = object(unique_key()) };
    VK_SUCCESS
}

unsafe extern "system" fn fake_create_module(
    _d: Dispatchable,
    ci: *const VkShaderModuleCreateInfo,
    _a: *const c_void,
    out: *mut Handle,
) -> VkResult {
    // SAFETY: valid create info from the layer.
    let ci = unsafe { &*ci };
    // SAFETY: `pCode` holds `codeSize` bytes.
    let words = unsafe { slice(ci.pCode, u32::try_from(ci.codeSize / 4).unwrap()) }.to_vec();
    if words.first() != Some(&0x0723_0203) {
        fake().rejected_modules += 1;
        return -1_000_012_000; // VK_ERROR_INVALID_SHADER_NV
    }
    let h = new_handle();
    fake().modules.insert(h, words);
    // SAFETY: valid output pointer.
    unsafe { *out = h };
    VK_SUCCESS
}

unsafe extern "system" fn fake_destroy_module(_d: Dispatchable, h: Handle, _a: *const c_void) {
    fake().modules.remove(&h);
}

pub fn ubershader_words() -> &'static [u32] {
    static U: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    U.get_or_init(|| prism_backend::ubershader::generate().unwrap().words)
}

fn spin(us: u64) {
    let start = Instant::now();
    while start.elapsed() < Duration::from_micros(us) {
        std::hint::spin_loop();
    }
}

unsafe extern "system" fn fake_create_graphics(
    _d: Dispatchable,
    _cache: Handle,
    count: u32,
    infos: *const VkGraphicsPipelineCreateInfo,
    _a: *const c_void,
    out: *mut Handle,
) -> VkResult {
    let entered = Instant::now();
    // SAFETY: forwards the layer's valid arguments.
    let r = unsafe { create_graphics_inner(count, infos, out) };
    let ns = u64::try_from(entered.elapsed().as_nanos()).unwrap_or(u64::MAX);
    DRIVER_NS.with(|c| c.set(c.get() + ns));
    r
}

unsafe fn create_graphics_inner(
    count: u32,
    infos: *const VkGraphicsPipelineCreateInfo,
    out: *mut Handle,
) -> VkResult {
    let uber = ubershader_words();
    for i in 0..count as usize {
        // SAFETY: `infos` holds `count` valid create infos.
        let ci = unsafe { &*infos.add(i) };
        let mut stages = Vec::new();
        let mut names = Vec::new();
        // SAFETY: `pStages` holds `stageCount` stages.
        for s in unsafe { slice(ci.pStages, ci.stageCount) } {
            let Some(words) = fake().modules.get(&s.module).cloned() else {
                return VK_ERROR_UNKNOWN; // unknown module handle
            };
            // SAFETY: stage names are null-terminated.
            names.push(
                unsafe { CStr::from_ptr(s.pName) }
                    .to_string_lossy()
                    .into_owned(),
            );
            stages.push((s.stage, words));
        }
        // SAFETY: `pDynamicState` is null or valid.
        let dynamic = unsafe { ci.pDynamicState.as_ref() }
            // SAFETY: the array holds `dynamicStateCount` values.
            .map(|d| unsafe { slice(d.pDynamicStates, d.dynamicStateCount) }.to_vec())
            .unwrap_or_default();
        // SAFETY: `pViewportState` is null or valid.
        let vs = unsafe { ci.pViewportState.as_ref() };
        let viewports = match vs {
            Some(v) if !dynamic.contains(&VK_DYNAMIC_STATE_VIEWPORT) => {
                // SAFETY: not dynamic, so `pViewports` holds `viewportCount` viewports.
                unsafe { slice(v.pViewports, v.viewportCount) }
                    .iter()
                    .map(|v| (v.width, v.height))
                    .collect()
            }
            _ => Vec::new(), // ignored when dynamic: must not be read
        };
        // SAFETY: `pColorBlendState` is null or valid.
        let blend = unsafe { ci.pColorBlendState.as_ref() }
            .map(|c| {
                // SAFETY: the array holds `attachmentCount` states.
                unsafe { slice(c.pAttachments, c.attachmentCount) }
                    .iter()
                    .map(|a| a.colorWriteMask)
                    .collect()
            })
            .unwrap_or_default();
        let rendering_formats = if ci.pNext.is_null() {
            Vec::new()
        } else {
            // SAFETY: the only extension the tests chain is VkPipelineRenderingCreateInfo.
            let r = unsafe { &*ci.pNext.cast::<VkPipelineRenderingCreateInfo>() };
            assert_eq!(r.sType, VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
            // SAFETY: the array holds `colorAttachmentCount` formats.
            unsafe { slice(r.pColorAttachmentFormats, r.colorAttachmentCount) }.to_vec()
        };
        let is_fallback = stages.iter().any(|(_, w)| w.as_slice() == uber);
        if !is_fallback {
            spin(COMPILE_COST_US.load(Ordering::Relaxed));
        }
        let h = new_handle();
        fake().pipelines.insert(
            h,
            FakePipeline {
                stages,
                thread: std::thread::current().id(),
                compute: false,
                layout: ci.layout,
                // SAFETY: as above.
                viewport_count: vs.map_or(0, |v| v.viewportCount),
                viewports,
                blend_write_masks: blend,
                dynamic,
                rendering_formats,
                entry_points: names,
            },
        );
        // SAFETY: `out` holds `count` handles.
        unsafe { *out.add(i) = h };
    }
    VK_SUCCESS
}

unsafe extern "system" fn fake_create_compute(
    _d: Dispatchable,
    _cache: Handle,
    count: u32,
    infos: *const VkComputePipelineCreateInfo,
    _a: *const c_void,
    out: *mut Handle,
) -> VkResult {
    for i in 0..count as usize {
        // SAFETY: `infos` holds `count` valid create infos.
        let ci = unsafe { &*infos.add(i) };
        let Some(words) = fake().modules.get(&ci.stage.module).cloned() else {
            return VK_ERROR_UNKNOWN;
        };
        let h = new_handle();
        fake().pipelines.insert(
            h,
            FakePipeline {
                stages: vec![(ci.stage.stage, words)],
                thread: std::thread::current().id(),
                compute: true,
                layout: ci.layout,
                viewport_count: 0,
                viewports: Vec::new(),
                blend_write_masks: Vec::new(),
                dynamic: Vec::new(),
                rendering_formats: Vec::new(),
                entry_points: Vec::new(),
            },
        );
        // SAFETY: `out` holds `count` handles.
        unsafe { *out.add(i) = h };
    }
    VK_SUCCESS
}

unsafe extern "system" fn fake_destroy_pipeline(_d: Dispatchable, h: Handle, _a: *const c_void) {
    let mut f = fake();
    assert!(
        f.pipelines.remove(&h).is_some(),
        "destroying unknown pipeline {h:#x}"
    );
    f.destroyed_pipelines.push(h);
}

/// Allocation-free: records only into atomics.
unsafe extern "system" fn fake_bind(_c: Dispatchable, _bp: u32, h: Handle) {
    LAST_BOUND.store(h, Ordering::Relaxed);
    BINDS.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "system" fn fake_create_handle(
    _d: Dispatchable,
    _ci: *const c_void,
    _a: *const c_void,
    out: *mut Handle,
) -> VkResult {
    // SAFETY: valid output pointer.
    unsafe { *out = new_handle() };
    VK_SUCCESS
}

unsafe extern "system" fn fake_destroy_handle(_d: Dispatchable, _h: Handle, _a: *const c_void) {}

unsafe extern "system" fn fake_present(_q: Dispatchable, _i: *const c_void) -> VkResult {
    VK_SUCCESS
}

/// A device created through the layer, as the loader would.
pub struct Harness {
    pub instance: Dispatchable,
    pub device: Dispatchable,
    pub queue: Dispatchable,
    pub cmd: Dispatchable,
}

impl Harness {
    pub fn new(cfg: prism_layer::LayerConfig) -> Self {
        entry::set_config_override(Some(cfg));
        let mut ilink = VkLayerInstanceLink {
            pNext: ptr::null_mut(),
            pfnNextGetInstanceProcAddr: fake_gipa,
            pfnNextGetPhysicalDeviceProcAddr: None,
        };
        let ilci = VkLayerInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO,
            pNext: ptr::null(),
            function: VK_LAYER_LINK_INFO,
            pLayerInfo: &mut ilink,
        };
        let ici = VkInstanceCreateInfo {
            sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext: ptr::from_ref(&ilci).cast(),
            flags: 0,
            pApplicationInfo: ptr::null(),
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
        };
        let mut instance = ptr::null_mut();
        // SAFETY: a complete create info with the loader link chain.
        let r = unsafe { entry::vkCreateInstance(&ici, ptr::null(), &mut instance) };
        assert_eq!(r, VK_SUCCESS);
        // SAFETY: the instance object starts with its key.
        let ikey = unsafe { *instance.cast::<usize>() };
        let physical = object(ikey);
        let mut dlink = VkLayerDeviceLink {
            pNext: ptr::null_mut(),
            pfnNextGetInstanceProcAddr: fake_gipa,
            pfnNextGetDeviceProcAddr: fake_gdpa,
        };
        let dlci = VkLayerDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
            pNext: ptr::null(),
            function: VK_LAYER_LINK_INFO,
            pLayerInfo: &mut dlink,
        };
        let dci = VkDeviceCreateInfo {
            sType: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            pNext: ptr::from_ref(&dlci).cast(),
            flags: 0,
            queueCreateInfoCount: 0,
            pQueueCreateInfos: ptr::null(),
            enabledLayerCount: 0,
            ppEnabledLayerNames: ptr::null(),
            enabledExtensionCount: 0,
            ppEnabledExtensionNames: ptr::null(),
            pEnabledFeatures: ptr::null(),
        };
        let mut device = ptr::null_mut();
        // SAFETY: a complete create info with the loader link chain.
        let r = unsafe { entry::vkCreateDevice(physical, &dci, ptr::null(), &mut device) };
        assert_eq!(r, VK_SUCCESS);
        // SAFETY: the device object starts with its key.
        let dkey = unsafe { *device.cast::<usize>() };
        Self {
            instance,
            device,
            queue: object(dkey),
            cmd: object(dkey),
        }
    }

    pub fn state(&self) -> &'static prism_layer::device::Device {
        // SAFETY: the device is live until `destroy`.
        unsafe { entry::device_state(self.device) }.expect("registered")
    }

    pub fn module(&self, bytes: &[u8]) -> Handle {
        let info = VkShaderModuleCreateInfo {
            sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            codeSize: bytes.len(),
            pCode: bytes.as_ptr().cast(),
        };
        let mut h = 0;
        // SAFETY: valid create info; bytes outlive the call.
        let r = unsafe { entry::vkCreateShaderModule(self.device, &info, ptr::null(), &mut h) };
        assert_eq!(r, VK_SUCCESS);
        h
    }

    /// A pipeline layout that follows (or not) the ubershader ABI.
    pub fn layout(&self, ubershader_abi: bool) -> Handle {
        let ty = |b: u32| {
            if b == 3 {
                VK_DESCRIPTOR_TYPE_SAMPLER
            } else {
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
            }
        };
        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..4)
            .map(|b| VkDescriptorSetLayoutBinding {
                binding: b,
                descriptorType: ty(b),
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
                pImmutableSamplers: ptr::null(),
            })
            .collect();
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            bindingCount: 4,
            pBindings: bindings.as_ptr(),
        };
        let mut set = 0;
        // SAFETY: valid create info.
        unsafe { entry::vkCreateDescriptorSetLayout(self.device, &dsl_ci, ptr::null(), &mut set) };
        let range = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
            offset: 0,
            size: if ubershader_abi { 48 } else { 16 },
        };
        let pl_ci = VkPipelineLayoutCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            setLayoutCount: 1,
            pSetLayouts: &set,
            pushConstantRangeCount: 1,
            pPushConstantRanges: &range,
        };
        let mut layout = 0;
        // SAFETY: valid create info.
        unsafe { entry::vkCreatePipelineLayout(self.device, &pl_ci, ptr::null(), &mut layout) };
        layout
    }

    /// A graphics pipeline with realistic state: dynamic viewport (with a
    /// dangling `pViewports` the layer must not read), two blend attachments
    /// and dynamic rendering formats.
    pub fn graphics(&self, vs: Handle, fs: Handle, layout: Handle) -> (VkResult, Handle) {
        let main = c"main";
        let stages = [
            VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_VERTEX_BIT,
                module: vs,
                pName: main.as_ptr(),
                pSpecializationInfo: ptr::null(),
            },
            VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                module: fs,
                pName: main.as_ptr(),
                pSpecializationInfo: ptr::null(),
            },
        ];
        let dyn_states = [VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR];
        let dynamic = VkPipelineDynamicStateCreateInfo {
            sType: 27,
            pNext: ptr::null(),
            flags: 0,
            dynamicStateCount: 2,
            pDynamicStates: dyn_states.as_ptr(),
        };
        let viewport = VkPipelineViewportStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            viewportCount: 1,
            pViewports: ptr::dangling(), // ignored (dynamic): must never be read
            scissorCount: 1,
            pScissors: ptr::dangling(),
        };
        let raster = VkPipelineRasterizationStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            depthClampEnable: 0,
            rasterizerDiscardEnable: 0,
            polygonMode: 0,
            cullMode: 0,
            frontFace: 0,
            depthBiasEnable: 0,
            depthBiasConstantFactor: 0.0,
            depthBiasClamp: 0.0,
            depthBiasSlopeFactor: 0.0,
            lineWidth: 1.0,
        };
        let attachments = [0xFu32, 0x7].map(|m| VkPipelineColorBlendAttachmentState {
            blendEnable: 0,
            srcColorBlendFactor: 1,
            dstColorBlendFactor: 0,
            colorBlendOp: 0,
            srcAlphaBlendFactor: 1,
            dstAlphaBlendFactor: 0,
            alphaBlendOp: 0,
            colorWriteMask: m,
        });
        let blend = VkPipelineColorBlendStateCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            logicOpEnable: 0,
            logicOp: 0,
            attachmentCount: 2,
            pAttachments: attachments.as_ptr(),
            blendConstants: [0.0; 4],
        };
        let formats = [44u32, 37]; // B8G8R8A8_UNORM, R8G8B8A8_UNORM
        let rendering = VkPipelineRenderingCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            pNext: ptr::null(),
            viewMask: 0,
            colorAttachmentCount: 2,
            pColorAttachmentFormats: formats.as_ptr(),
            depthAttachmentFormat: 0,
            stencilAttachmentFormat: 0,
        };
        let ci = VkGraphicsPipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            pNext: ptr::from_ref(&rendering).cast(),
            flags: 0,
            stageCount: 2,
            pStages: stages.as_ptr(),
            pVertexInputState: ptr::null(),
            pInputAssemblyState: ptr::null(),
            pTessellationState: ptr::dangling(), // ignored (no tessellation stages)
            pViewportState: &viewport,
            pRasterizationState: &raster,
            pMultisampleState: ptr::null(),
            pDepthStencilState: ptr::null(),
            pColorBlendState: &blend,
            pDynamicState: &dynamic,
            layout,
            renderPass: 0,
            subpass: 0,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let mut h = 0;
        // SAFETY: a valid create info whose arrays outlive the call.
        let r = unsafe {
            entry::vkCreateGraphicsPipelines(self.device, 0, 1, &ci, ptr::null(), &mut h)
        };
        (r, h)
    }

    pub fn compute(&self, cs: Handle) -> (VkResult, Handle) {
        let ci = VkComputePipelineCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                pNext: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: cs,
                pName: c"main".as_ptr(),
                pSpecializationInfo: ptr::null(),
            },
            layout: 0,
            basePipelineHandle: 0,
            basePipelineIndex: -1,
        };
        let mut h = 0;
        // SAFETY: valid create info.
        let r =
            unsafe { entry::vkCreateComputePipelines(self.device, 0, 1, &ci, ptr::null(), &mut h) };
        (r, h)
    }

    pub fn bind(&self, pipeline: Handle) -> Handle {
        // SAFETY: a command buffer of this device and a pipeline it created.
        unsafe { entry::vkCmdBindPipeline(self.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline) };
        LAST_BOUND.load(Ordering::Relaxed)
    }

    pub fn present(&self) {
        // SAFETY: a queue of this device; the fake ignores the present info.
        unsafe { entry::vkQueuePresentKHR(self.queue, ptr::null()) };
    }

    pub fn destroy_pipeline(&self, h: Handle) {
        // SAFETY: a pipeline of this device.
        unsafe { entry::vkDestroyPipeline(self.device, h, ptr::null()) };
    }

    pub fn destroy_module(&self, h: Handle) {
        // SAFETY: a module of this device.
        unsafe { entry::vkDestroyShaderModule(self.device, h, ptr::null()) };
    }

    pub fn destroy(self) {
        // SAFETY: the device and instance are live and idle.
        unsafe { entry::vkDestroyDevice(self.device, ptr::null()) };
        // SAFETY: as above.
        unsafe { entry::vkDestroyInstance(self.instance, ptr::null()) };
        entry::set_config_override(None);
    }
}

/// A minimal SPIR-V module whose `Output` variables carry the given
/// locations; `variant` makes otherwise identical modules distinct.
pub fn spirv_with_outputs(locations: &[u32], variant: u32) -> Vec<u8> {
    let mut w = vec![0x0723_0203, 0x0001_0600, 0, 1000, 0];
    for (i, loc) in (0u32..).zip(locations) {
        w.extend([(4 << 16) | 71, 100 + i, 30, *loc]); // OpDecorate %v Location loc
    }
    w.extend([(4 << 16) | 71, 999, 30, variant]); // distinct, not an output
    for i in 0..u32::try_from(locations.len()).unwrap() {
        w.extend([(4 << 16) | 59, 50, 100 + i, 3]); // OpVariable %ptr %v Output
    }
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn base_config() -> prism_layer::LayerConfig {
    prism_layer::LayerConfig {
        workers: 2,
        ..prism_layer::LayerConfig::default()
    }
}
