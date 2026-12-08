// SPDX-License-Identifier: GPL-3.0-or-later
//! Exported layer entry points (`extern "system"`).
//!
//! Every entry point validates its pointers, runs its body inside a panic
//! containment shim, and after a contained panic switches the process into
//! degraded pass-through mode (`CONTRIBUTING.md` §9.2).
// SPEC: VK-LOADER, "Layer Interface with the Loader" — vkNegotiateLoaderLayerInterfaceVersion,
//       layer chaining through VkLayerInstanceCreateInfo / VkLayerDeviceCreateInfo
//       (unverified section no.).
#![allow(non_snake_case)] // Vulkan entry-point names

use core::ffi::{c_char, c_void, CStr};
use core::ptr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use prism_cache::DeviceCaps;

use crate::config::LayerConfig;
use crate::device::{registry, Device, DeviceFns, RawDevice};
use crate::vk::*;

static DEGRADED: AtomicBool = AtomicBool::new(false);
static CONFIG_OVERRIDE: Mutex<Option<LayerConfig>> = Mutex::new(None);

/// Whether a panic was contained and the layer is now a pass-through.
#[must_use]
pub fn degraded() -> bool {
    // Relaxed: a sticky flag; observing it late only delays pass-through by one call.
    DEGRADED.load(Ordering::Relaxed)
}

/// Replaces the environment configuration for devices created from now on
/// (tests and embedding tools); `None` returns to the environment.
pub fn set_config_override(cfg: Option<LayerConfig>) {
    *CONFIG_OVERRIDE
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = cfg;
}

fn config() -> LayerConfig {
    CONFIG_OVERRIDE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
        .unwrap_or_else(LayerConfig::from_env)
}

/// Runs `body`; a panic is contained, switches the layer to degraded mode and runs `fallback`.
fn contain<R>(body: impl FnOnce() -> R, fallback: impl FnOnce() -> R) -> R {
    if degraded() {
        return fallback();
    }
    // AssertUnwindSafe: after a panic the layer never touches the state the body
    // was mutating again on this path (degraded mode only forwards to the driver).
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(r) => r,
        Err(_) => {
            // Relaxed: sticky flag, see `degraded`.
            DEGRADED.store(true, Ordering::Relaxed);
            fallback()
        }
    }
}

/// The loader dispatch key of a dispatchable handle (its first pointer-sized word).
///
/// # Safety
/// `h` is null or a live dispatchable Vulkan handle.
pub unsafe fn dispatch_key(h: Dispatchable) -> usize {
    if h.is_null() {
        return 0;
    }
    // SAFETY: every dispatchable object starts with the loader's dispatch-table
    // pointer (VK-LOADER, "Dispatchable Objects"); `h` is live per the contract.
    unsafe { h.cast::<usize>().read() }
}

/// Reinterprets a `PFN_vkVoidFunction` as the typed function pointer `T`.
///
/// # Safety
/// `T` is an `unsafe extern "system" fn` type matching the real signature of
/// the function the loader or next layer returned for that name.
unsafe fn typed<T: Copy>(f: PFN_vkVoidFunction) -> Option<T> {
    const { assert!(core::mem::size_of::<T>() == core::mem::size_of::<unsafe extern "system" fn()>()) };
    let f = f?;
    // SAFETY: both are function pointers of the same size; the caller guarantees
    // the signature, which is how the Vulkan loader interface types these pointers.
    Some(unsafe { core::mem::transmute_copy::<unsafe extern "system" fn(), T>(&f) })
}

/// Erases one of our entry points to `PFN_vkVoidFunction`.
fn erase(f: *const ()) -> PFN_vkVoidFunction {
    // SAFETY: `f` is always the address of one of this module's `extern "system"`
    // functions; the loader casts it back to that function's type by name.
    Some(unsafe { core::mem::transmute::<*const (), unsafe extern "system" fn()>(f) })
}

/// Looks `name` up through a `vkGet*ProcAddr` and types it.
///
/// # Safety
/// `gpa` is a valid `vkGet*ProcAddr` for `handle`, and `T` matches `name`'s signature.
unsafe fn load<T: Copy>(
    gpa: PFN_vkGetInstanceProcAddr,
    handle: Dispatchable,
    name: &CStr,
) -> Option<T> {
    // SAFETY: `gpa` is valid for `handle` and `name` is null-terminated.
    let f = unsafe { gpa(handle, name.as_ptr()) };
    // SAFETY: the caller guarantees `T` is `name`'s signature.
    unsafe { typed::<T>(f) }
}

/// Bytes of a null-terminated name.
///
/// # Safety
/// `p` is null or a valid null-terminated string.
unsafe fn name_bytes<'a>(p: *const c_char) -> &'a [u8] {
    if p.is_null() {
        return &[];
    }
    // SAFETY: non-null and null-terminated per the contract.
    unsafe { CStr::from_ptr(p) }.to_bytes()
}

/// Finds the loader link structure in a create-info `pNext` chain.
///
/// # Safety
/// `p_next` is null or a valid chain of Vulkan structures.
unsafe fn find_link(mut p_next: *const c_void, s_type: i32) -> *mut c_void {
    let mut guard = 0;
    while !p_next.is_null() && guard < 64 {
        // SAFETY: every element of a valid pNext chain starts with VkBaseInStructure.
        let base = unsafe { p_next.cast::<VkBaseInStructure>().read() };
        if base.sType == s_type {
            // VkLayerInstanceCreateInfo and VkLayerDeviceCreateInfo share the prefix
            // { sType, pNext, function }; only the link arm is accepted.
            // SAFETY: the sType identifies a loader create info with this layout prefix.
            let function = unsafe { p_next.cast::<VkLayerInstanceCreateInfo>().read().function };
            if function == VK_LAYER_LINK_INFO {
                return p_next.cast_mut();
            }
        }
        p_next = base.pNext.cast();
        guard += 1;
    }
    ptr::null_mut()
}

#[derive(Clone, Copy, Debug)]
struct Instance {
    key: usize,
    handle: usize,
    gipa: PFN_vkGetInstanceProcAddr,
    destroy: Option<PFN_vkDestroyInstance>,
    properties: Option<PFN_vkGetPhysicalDeviceProperties>,
}

static INSTANCES: Mutex<Vec<Instance>> = Mutex::new(Vec::new());

fn instances() -> std::sync::MutexGuard<'static, Vec<Instance>> {
    INSTANCES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Loader–layer interface negotiation.
///
/// # Safety
/// `p` is null or a valid `VkNegotiateLayerInterface` owned by the loader.
#[no_mangle]
pub unsafe extern "system" fn vkNegotiateLoaderLayerInterfaceVersion(
    p: *mut VkNegotiateLayerInterface,
) -> VkResult {
    if p.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: non-null and owned by the loader for the duration of the call.
    let n = unsafe { &mut *p };
    if n.sType != LAYER_NEGOTIATE_INTERFACE_STRUCT || n.loaderLayerInterfaceVersion < 2 {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    n.loaderLayerInterfaceVersion = n
        .loaderLayerInterfaceVersion
        .min(CURRENT_LOADER_LAYER_INTERFACE_VERSION);
    n.pfnGetInstanceProcAddr = Some(vkGetInstanceProcAddr);
    n.pfnGetDeviceProcAddr = Some(vkGetDeviceProcAddr);
    n.pfnGetPhysicalDeviceProcAddr = None;
    VK_SUCCESS
}

/// `vkGetInstanceProcAddr`.
///
/// # Safety
/// `instance` is null or live; `name` is null or a valid string.
#[no_mangle]
pub unsafe extern "system" fn vkGetInstanceProcAddr(
    instance: Dispatchable,
    name: *const c_char,
) -> PFN_vkVoidFunction {
    // SAFETY: `name` is null or a valid string (contract).
    let n = unsafe { name_bytes(name) };
    match n {
        b"vkGetInstanceProcAddr" => return erase(vkGetInstanceProcAddr as *const ()),
        b"vkCreateInstance" => return erase(vkCreateInstance as *const ()),
        b"vkDestroyInstance" => return erase(vkDestroyInstance as *const ()),
        b"vkCreateDevice" => return erase(vkCreateDevice as *const ()),
        b"vkGetDeviceProcAddr" => return erase(vkGetDeviceProcAddr as *const ()),
        _ => {}
    }
    // SAFETY: `instance` is null or live (contract).
    let key = unsafe { dispatch_key(instance) };
    let found = instances().iter().find(|i| i.key == key).copied();
    match found {
        // SAFETY: forwards to the next layer's GIPA with the caller's valid arguments.
        Some(i) => unsafe { (i.gipa)(instance, name) },
        None => None,
    }
}

/// `vkCreateInstance`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification, and the chain contains the loader's link info.
#[no_mangle]
pub unsafe extern "system" fn vkCreateInstance(
    info: *const VkInstanceCreateInfo,
    allocator: *const c_void,
    out: *mut Dispatchable,
) -> VkResult {
    if info.is_null() || out.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: `info` is non-null and a valid VkInstanceCreateInfo (contract).
    let chain = unsafe { (*info).pNext };
    // SAFETY: the pNext chain of a valid create info is valid.
    let link_info = unsafe { find_link(chain, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO) }
        .cast::<VkLayerInstanceCreateInfo>();
    if link_info.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: `find_link` returned a VkLayerInstanceCreateInfo with the link arm.
    let link = unsafe { (*link_info).pLayerInfo };
    if link.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: the loader's link element is valid for the duration of the call.
    let next_gipa = unsafe { (*link).pfnNextGetInstanceProcAddr };
    // SAFETY: the loader's link element is valid for the duration of the call.
    let after = unsafe { (*link).pNext };
    // Advance the chain for the next layer (the loader expects each layer to do this).
    // SAFETY: the link structure belongs to the loader, which designed it to be advanced.
    unsafe { (*link_info).pLayerInfo = after };
    // SAFETY: `next_gipa` is the next layer's GIPA; the name's signature is PFN_vkCreateInstance.
    let Some(create) =
        (unsafe { load::<PFN_vkCreateInstance>(next_gipa, ptr::null_mut(), c"vkCreateInstance") })
    else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: forwards the application's valid arguments.
    let r = unsafe { create(info, allocator, out) };
    if r != VK_SUCCESS {
        return r;
    }
    // SAFETY: the next layer just wrote a live instance to `out`.
    let instance = unsafe { *out };
    // SAFETY: `instance` is live.
    let key = unsafe { dispatch_key(instance) };
    // SAFETY: `next_gipa` is valid for the new instance; signatures match the names.
    let destroy =
        unsafe { load::<PFN_vkDestroyInstance>(next_gipa, instance, c"vkDestroyInstance") };
    // SAFETY: as above.
    let properties = unsafe {
        load::<PFN_vkGetPhysicalDeviceProperties>(
            next_gipa,
            instance,
            c"vkGetPhysicalDeviceProperties",
        )
    };
    instances().push(Instance {
        key,
        handle: instance as usize,
        gipa: next_gipa,
        destroy,
        properties,
    });
    VK_SUCCESS
}

/// `vkDestroyInstance`.
///
/// # Safety
/// `instance` is null or live and no longer in use.
#[no_mangle]
pub unsafe extern "system" fn vkDestroyInstance(instance: Dispatchable, allocator: *const c_void) {
    // SAFETY: `instance` is null or live (contract).
    let key = unsafe { dispatch_key(instance) };
    let found = {
        let mut list = instances();
        list.iter()
            .position(|i| i.key == key)
            .map(|at| list.remove(at))
    };
    if let Some(destroy) = found.and_then(|i| i.destroy) {
        // SAFETY: forwards the caller's arguments to the next layer.
        unsafe { destroy(instance, allocator) };
    }
}

/// Reads vendor id, device id and pipeline-cache UUID of a physical device.
fn device_caps(inst: Option<&Instance>, physical: Dispatchable) -> DeviceCaps {
    use crate::vk::physical_device_properties as pdp;
    let mut caps = DeviceCaps::default();
    let Some(get) = inst.and_then(|i| i.properties) else {
        return caps;
    };
    let mut buf = vec![0u64; pdp::SCRATCH_SIZE / 8];
    // SAFETY: `physical` is live; the buffer is 8-byte aligned and larger than
    // VkPhysicalDeviceProperties, which is all the driver writes.
    unsafe { get(physical, buf.as_mut_ptr().cast()) };
    let bytes: Vec<u8> = buf.iter().flat_map(|w| w.to_le_bytes()).collect();
    let u32_at = |at: usize| {
        bytes
            .get(at..at + 4)
            .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    caps.vendor_id = u32_at(pdp::VENDOR_ID);
    caps.device_id = u32_at(pdp::DEVICE_ID);
    if let Some(uuid) = bytes.get(pdp::PIPELINE_CACHE_UUID..pdp::PIPELINE_CACHE_UUID + 16) {
        caps.driver_uuid.copy_from_slice(uuid);
    }
    let vendor = match caps.vendor_id {
        0x1002 => "amd",
        0x10DE => "nvidia",
        _ => "intel",
    };
    if let Some(d) = DeviceCaps::for_vendor(vendor) {
        caps.subgroup_size = d.subgroup_size;
        caps.float16 = d.float16;
    }
    caps
}

/// `vkCreateDevice`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification, and the chain contains the loader's link info.
#[no_mangle]
pub unsafe extern "system" fn vkCreateDevice(
    physical: Dispatchable,
    info: *const VkDeviceCreateInfo,
    allocator: *const c_void,
    out: *mut Dispatchable,
) -> VkResult {
    if info.is_null() || out.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: `info` is non-null and a valid VkDeviceCreateInfo (contract).
    let chain = unsafe { (*info).pNext };
    // SAFETY: the pNext chain of a valid create info is valid.
    let link_info = unsafe { find_link(chain, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO) }
        .cast::<VkLayerDeviceCreateInfo>();
    if link_info.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: `find_link` returned a VkLayerDeviceCreateInfo with the link arm.
    let link = unsafe { (*link_info).pLayerInfo };
    if link.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: the loader's link element is valid for the call.
    let next_gipa = unsafe { (*link).pfnNextGetInstanceProcAddr };
    // SAFETY: as above.
    let next_gdpa = unsafe { (*link).pfnNextGetDeviceProcAddr };
    // SAFETY: as above.
    let after = unsafe { (*link).pNext };
    // SAFETY: the loader designed the chain to be advanced by each layer.
    unsafe { (*link_info).pLayerInfo = after };
    // SAFETY: `physical` is live.
    let key = unsafe { dispatch_key(physical) };
    let inst = {
        let list = instances();
        list.iter()
            .find(|i| i.key == key)
            .or_else(|| list.first())
            .copied()
    };
    let inst_handle = inst.map_or(ptr::null_mut(), |i| i.handle as Dispatchable);
    // SAFETY: `next_gipa` is the next layer's GIPA; the signature matches the name.
    let Some(create) =
        (unsafe { load::<PFN_vkCreateDevice>(next_gipa, inst_handle, c"vkCreateDevice") })
    else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: forwards the application's valid arguments.
    let r = unsafe { create(physical, info, allocator, out) };
    if r != VK_SUCCESS {
        return r;
    }
    // SAFETY: the next layer wrote a live device.
    let device = unsafe { *out };
    let caps = device_caps(inst.as_ref(), physical);
    // SAFETY: GDPA and GIPA share a signature; `next_gdpa` is valid for `device`.
    let fns = unsafe { load_device_fns(next_gdpa, device) };
    let Some(fns) = fns else {
        // A core 1.0 entry point is missing: refuse rather than half-intercept.
        // SAFETY: the next layer's GDPA is valid for the device it created.
        let destroy = unsafe { load::<PFN_vkDestroyDevice>(next_gdpa, device, c"vkDestroyDevice") };
        if let Some(destroy) = destroy {
            // SAFETY: destroys the device created above, which nothing else has seen.
            unsafe { destroy(device, allocator) };
        }
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: `device` is live.
    let dkey = unsafe { dispatch_key(device) };
    let state = Device::new(RawDevice(device as usize), dkey, fns, config(), caps);
    if let Err(state) = registry::insert(Box::new(state)) {
        drop(state);
        // SAFETY: as above: destroys the device that cannot be tracked.
        unsafe { (fns.destroy_device)(device, allocator) };
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VK_SUCCESS
}

/// Resolves every next-layer device function the layer forwards to.
///
/// # Safety
/// `gdpa` is valid for `device`.
unsafe fn load_device_fns(
    gdpa: PFN_vkGetDeviceProcAddr,
    device: Dispatchable,
) -> Option<DeviceFns> {
    macro_rules! get {
        ($name:literal, $ty:ty) => {
            // SAFETY: `gdpa` is valid for `device` and `$ty` is the signature of `$name`.
            unsafe { load::<$ty>(gdpa, device, $name) }
        };
    }
    Some(DeviceFns {
        gdpa,
        destroy_device: get!(c"vkDestroyDevice", PFN_vkDestroyDevice)?,
        create_shader_module: get!(c"vkCreateShaderModule", PFN_vkCreateShaderModule)?,
        destroy_shader_module: get!(c"vkDestroyShaderModule", PFN_vkDestroyShaderModule)?,
        create_graphics_pipelines: get!(
            c"vkCreateGraphicsPipelines",
            PFN_vkCreateGraphicsPipelines
        )?,
        create_compute_pipelines: get!(c"vkCreateComputePipelines", PFN_vkCreateComputePipelines)?,
        destroy_pipeline: get!(c"vkDestroyPipeline", PFN_vkDestroyPipeline)?,
        cmd_bind_pipeline: get!(c"vkCmdBindPipeline", PFN_vkCmdBindPipeline)?,
        create_descriptor_set_layout: get!(
            c"vkCreateDescriptorSetLayout",
            PFN_vkCreateDescriptorSetLayout
        )?,
        destroy_descriptor_set_layout: get!(
            c"vkDestroyDescriptorSetLayout",
            PFN_vkDestroyDescriptorSetLayout
        )?,
        create_pipeline_layout: get!(c"vkCreatePipelineLayout", PFN_vkCreatePipelineLayout)?,
        destroy_pipeline_layout: get!(c"vkDestroyPipelineLayout", PFN_vkDestroyPipelineLayout)?,
        queue_present: get!(c"vkQueuePresentKHR", PFN_vkQueuePresentKHR),
    })
}

/// The registered state of the device owning a dispatchable handle.
///
/// # Safety
/// `h` is null or a live dispatchable handle of a device (or its queue / command buffer).
unsafe fn device_of(h: Dispatchable) -> Option<&'static Device> {
    // SAFETY: `h` is null or live (contract).
    registry::get(unsafe { dispatch_key(h) })
}

/// `vkGetDeviceProcAddr`.
///
/// # Safety
/// `device` is live; `name` is null or a valid string.
#[no_mangle]
pub unsafe extern "system" fn vkGetDeviceProcAddr(
    device: Dispatchable,
    name: *const c_char,
) -> PFN_vkVoidFunction {
    // SAFETY: `device` is live (contract).
    let dev = (unsafe { device_of(device) })?;
    // SAFETY: `name` is null or a valid string (contract).
    let n = unsafe { name_bytes(name) };
    let ours: Option<*const ()> = match n {
        b"vkGetDeviceProcAddr" => Some(vkGetDeviceProcAddr as *const ()),
        b"vkDestroyDevice" => Some(vkDestroyDevice as *const ()),
        _ if !dev.active || degraded() => None,
        b"vkCreateShaderModule" => Some(vkCreateShaderModule as *const ()),
        b"vkDestroyShaderModule" => Some(vkDestroyShaderModule as *const ()),
        b"vkCreateGraphicsPipelines" => Some(vkCreateGraphicsPipelines as *const ()),
        b"vkCreateComputePipelines" => Some(vkCreateComputePipelines as *const ()),
        b"vkDestroyPipeline" => Some(vkDestroyPipeline as *const ()),
        b"vkCmdBindPipeline" => Some(vkCmdBindPipeline as *const ()),
        b"vkCreateDescriptorSetLayout" => Some(vkCreateDescriptorSetLayout as *const ()),
        b"vkDestroyDescriptorSetLayout" => Some(vkDestroyDescriptorSetLayout as *const ()),
        b"vkCreatePipelineLayout" => Some(vkCreatePipelineLayout as *const ()),
        b"vkDestroyPipelineLayout" => Some(vkDestroyPipelineLayout as *const ()),
        b"vkQueuePresentKHR" if dev.fns.queue_present.is_some() => {
            Some(vkQueuePresentKHR as *const ())
        }
        _ => None,
    };
    match ours {
        Some(f) => erase(f),
        // SAFETY: forwards to the next layer's GDPA with the caller's valid arguments.
        None => unsafe { (dev.fns.gdpa)(device, name) },
    }
}

/// `vkDestroyDevice`.
///
/// # Safety
/// `device` is null or live, with every child object destroyed and no use in flight.
#[no_mangle]
pub unsafe extern "system" fn vkDestroyDevice(device: Dispatchable, allocator: *const c_void) {
    // SAFETY: `device` is null or live (contract).
    let key = unsafe { dispatch_key(device) };
    let Some(state) = registry::remove(key) else {
        return;
    };
    let destroy = state.fns.destroy_device;
    // Joins the layer's threads and releases every driver object it owns.
    drop(state);
    // SAFETY: forwards the caller's arguments after the layer released its objects.
    unsafe { destroy(device, allocator) };
}

/// `vkCreateShaderModule`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkCreateShaderModule(
    device: Dispatchable,
    info: *const VkShaderModuleCreateInfo,
    allocator: *const c_void,
    out: *mut Handle,
) -> VkResult {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    if info.is_null() || out.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: non-null and valid (contract).
    let ci = unsafe { &*info };
    let forward = || {
        // SAFETY: forwards the caller's valid arguments.
        unsafe { (dev.fns.create_shader_module)(device, info, allocator, out) }
    };
    if ci.pCode.is_null() || ci.codeSize == 0 {
        return forward();
    }
    // SAFETY: valid usage: `pCode` points to `codeSize` bytes.
    let bytes = unsafe { core::slice::from_raw_parts(ci.pCode.cast::<u8>(), ci.codeSize) };
    contain(
        || {
            // SAFETY: `out` is non-null and valid for one write (contract).
            let out = unsafe { &mut *out };
            // SAFETY: the application's valid create info, code and allocator.
            unsafe { dev.create_shader_module(ci, bytes, allocator, out) }
        },
        forward,
    )
}

/// `vkDestroyShaderModule`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkDestroyShaderModule(
    device: Dispatchable,
    module: Handle,
    allocator: *const c_void,
) {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return;
    };
    if !dev.destroy_shader_module(module) {
        // SAFETY: a module the layer does not track: forward unchanged.
        unsafe { (dev.fns.destroy_shader_module)(device, module, allocator) };
    }
}

/// `vkCreateGraphicsPipelines`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkCreateGraphicsPipelines(
    device: Dispatchable,
    cache: Handle,
    count: u32,
    infos: *const VkGraphicsPipelineCreateInfo,
    allocator: *const c_void,
    pipelines: *mut Handle,
) -> VkResult {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let n = usize::try_from(count).unwrap_or(0);
    if n == 0 {
        return VK_SUCCESS;
    }
    if infos.is_null() || pipelines.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: valid usage: `infos` holds `count` create infos.
    let infos_s = unsafe { core::slice::from_raw_parts(infos, n) };
    // SAFETY: valid usage: `pipelines` holds `count` writable handles.
    let outs = unsafe { core::slice::from_raw_parts_mut(pipelines, n) };
    contain(
        || {
            let mut result = VK_SUCCESS;
            for (ci, out) in infos_s.iter().zip(outs.iter_mut()) {
                // SAFETY: each element of a valid create-info array is valid.
                let r = unsafe { dev.create_graphics(cache, ci, allocator, out) };
                if r != VK_SUCCESS {
                    *out = VK_NULL_HANDLE;
                    result = r;
                }
            }
            result
        },
        || {
            // SAFETY: degraded pass-through of the caller's valid arguments.
            unsafe {
                (dev.fns.create_graphics_pipelines)(
                    device, cache, count, infos, allocator, pipelines,
                )
            }
        },
    )
}

/// `vkCreateComputePipelines`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkCreateComputePipelines(
    device: Dispatchable,
    cache: Handle,
    count: u32,
    infos: *const VkComputePipelineCreateInfo,
    allocator: *const c_void,
    pipelines: *mut Handle,
) -> VkResult {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    let n = usize::try_from(count).unwrap_or(0);
    if n == 0 {
        return VK_SUCCESS;
    }
    if infos.is_null() || pipelines.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: valid usage: `infos` holds `count` create infos.
    let infos_s = unsafe { core::slice::from_raw_parts(infos, n) };
    // SAFETY: valid usage: `pipelines` holds `count` writable handles.
    let outs = unsafe { core::slice::from_raw_parts_mut(pipelines, n) };
    contain(
        || {
            let mut result = VK_SUCCESS;
            for (ci, out) in infos_s.iter().zip(outs.iter_mut()) {
                // SAFETY: each element of a valid create-info array is valid.
                let r = unsafe { dev.create_compute(cache, ci, allocator, out) };
                if r != VK_SUCCESS {
                    *out = VK_NULL_HANDLE;
                    result = r;
                }
            }
            result
        },
        || {
            // SAFETY: degraded pass-through of the caller's valid arguments.
            unsafe {
                (dev.fns.create_compute_pipelines)(
                    device, cache, count, infos, allocator, pipelines,
                )
            }
        },
    )
}

/// `vkDestroyPipeline`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkDestroyPipeline(
    device: Dispatchable,
    pipeline: Handle,
    allocator: *const c_void,
) {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return;
    };
    if !dev.destroy_proxy(pipeline) {
        // SAFETY: not a proxy: forward unchanged.
        unsafe { (dev.fns.destroy_pipeline)(device, pipeline, allocator) };
    }
}

/// `vkCmdBindPipeline` — render-thread hot path: no allocation, no lock.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkCmdBindPipeline(
    cmd: Dispatchable,
    bind_point: u32,
    pipeline: Handle,
) {
    // SAFETY: `cmd` is a live command buffer of a device created through this layer.
    let Some(dev) = (unsafe { device_of(cmd) }) else {
        return;
    };
    let h = match dev.proxies().get(pipeline) {
        Some((_, slot)) => {
            let (h, fallback) = slot.resolve();
            dev.telemetry().bind(fallback);
            h
        }
        None => pipeline,
    };
    // SAFETY: forwards the caller's command buffer and bind point with a live driver pipeline.
    unsafe { (dev.fns.cmd_bind_pipeline)(cmd, bind_point, h) };
}

/// `vkQueuePresentKHR` — frame boundary for telemetry.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkQueuePresentKHR(
    queue: Dispatchable,
    info: *const c_void,
) -> VkResult {
    // SAFETY: `queue` is a live queue of a device created through this layer.
    let Some(dev) = (unsafe { device_of(queue) }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    dev.telemetry().present();
    match dev.fns.queue_present {
        // SAFETY: forwards the caller's valid arguments.
        Some(f) => unsafe { f(queue, info) },
        None => VK_ERROR_INITIALIZATION_FAILED,
    }
}

/// `vkCreateDescriptorSetLayout` (records ubershader ABI compatibility).
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkCreateDescriptorSetLayout(
    device: Dispatchable,
    info: *const VkDescriptorSetLayoutCreateInfo,
    allocator: *const c_void,
    out: *mut Handle,
) -> VkResult {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: forwards the caller's valid arguments.
    let r = unsafe { (dev.fns.create_descriptor_set_layout)(device, info, allocator, out) };
    if r == VK_SUCCESS && !info.is_null() && !out.is_null() {
        contain(
            || {
                // SAFETY: non-null and valid (contract).
                let ci = unsafe { &*info };
                let bindings = if ci.pBindings.is_null() || ci.bindingCount == 0 {
                    &[][..]
                } else {
                    // SAFETY: valid usage: `pBindings` holds `bindingCount` bindings.
                    unsafe {
                        core::slice::from_raw_parts(
                            ci.pBindings,
                            usize::try_from(ci.bindingCount).unwrap_or(0),
                        )
                    }
                };
                // SAFETY: the driver wrote the new handle to `out`.
                let h = unsafe { *out };
                dev.record_set_layout(h, bindings);
            },
            || {},
        );
    }
    r
}

/// `vkDestroyDescriptorSetLayout`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkDestroyDescriptorSetLayout(
    device: Dispatchable,
    layout: Handle,
    allocator: *const c_void,
) {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return;
    };
    dev.forget_set_layout(layout);
    // SAFETY: forwards the caller's valid arguments.
    unsafe { (dev.fns.destroy_descriptor_set_layout)(device, layout, allocator) };
}

/// `vkCreatePipelineLayout` (records ubershader ABI compatibility).
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkCreatePipelineLayout(
    device: Dispatchable,
    info: *const VkPipelineLayoutCreateInfo,
    allocator: *const c_void,
    out: *mut Handle,
) -> VkResult {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return VK_ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: forwards the caller's valid arguments.
    let r = unsafe { (dev.fns.create_pipeline_layout)(device, info, allocator, out) };
    if r == VK_SUCCESS && !info.is_null() && !out.is_null() {
        contain(
            || {
                // SAFETY: non-null and valid (contract).
                let ci = unsafe { &*info };
                let sets = if ci.pSetLayouts.is_null() || ci.setLayoutCount == 0 {
                    &[][..]
                } else {
                    // SAFETY: valid usage: `pSetLayouts` holds `setLayoutCount` handles.
                    unsafe {
                        core::slice::from_raw_parts(
                            ci.pSetLayouts,
                            usize::try_from(ci.setLayoutCount).unwrap_or(0),
                        )
                    }
                };
                let ranges = if ci.pPushConstantRanges.is_null() || ci.pushConstantRangeCount == 0 {
                    &[][..]
                } else {
                    // SAFETY: valid usage: the array holds `pushConstantRangeCount` ranges.
                    unsafe {
                        core::slice::from_raw_parts(
                            ci.pPushConstantRanges,
                            usize::try_from(ci.pushConstantRangeCount).unwrap_or(0),
                        )
                    }
                };
                // SAFETY: the driver wrote the new handle to `out`.
                let h = unsafe { *out };
                dev.record_pipeline_layout(h, sets, ranges);
            },
            || {},
        );
    }
    r
}

/// `vkDestroyPipelineLayout`.
///
/// # Safety
/// Arguments are valid per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn vkDestroyPipelineLayout(
    device: Dispatchable,
    layout: Handle,
    allocator: *const c_void,
) {
    // SAFETY: `device` is live (contract).
    let Some(dev) = (unsafe { device_of(device) }) else {
        return;
    };
    dev.forget_pipeline_layout(layout);
    // SAFETY: forwards the caller's valid arguments.
    unsafe { (dev.fns.destroy_pipeline_layout)(device, layout, allocator) };
}

/// The layer state of a device created through this layer (tests and tools).
///
/// # Safety
/// `device` is null or a live device.
pub unsafe fn device_state(device: Dispatchable) -> Option<&'static Device> {
    // SAFETY: forwarded contract.
    unsafe { device_of(device) }
}
