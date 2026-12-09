// SPDX-License-Identifier: GPL-3.0-or-later
//! The subset of the Vulkan C ABI the layer touches, written from the
//! specification (no generated bindings, no third-party headers).
//!
//! Struct layouts follow the C declarations member by member; every struct is
//! `#[repr(C)]` and only ever read through pointers the application or the
//! next layer handed us, or built by the layer itself.
// SPEC: VK-1.3, §"Shaders", §"Pipelines", §"Descriptor Sets" (unverified section no.).
// SPEC: VK-LOADER, "Architecture of the Vulkan Loader Interfaces" — Layer Interface:
//       VkLayerInstanceCreateInfo / VkLayerDeviceCreateInfo chain links and
//       vkNegotiateLoaderLayerInterfaceVersion (unverified section no.).
#![allow(non_camel_case_types, non_snake_case, missing_docs)] // C ABI names

use core::ffi::{c_char, c_void};

pub type VkResult = i32;
pub const VK_SUCCESS: VkResult = 0;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: VkResult = -1;
pub const VK_ERROR_INITIALIZATION_FAILED: VkResult = -3;
pub const VK_ERROR_INCOMPATIBLE_DRIVER: VkResult = -9;
pub const VK_ERROR_UNKNOWN: VkResult = -13;

/// Dispatchable handle (`VkInstance`, `VkPhysicalDevice`, `VkDevice`, `VkQueue`, `VkCommandBuffer`).
pub type Dispatchable = *mut c_void;
/// Non-dispatchable handle (always 64-bit).
pub type Handle = u64;
pub const VK_NULL_HANDLE: Handle = 0;

pub type PFN_vkVoidFunction = Option<unsafe extern "system" fn()>;
pub type PFN_vkGetInstanceProcAddr =
    unsafe extern "system" fn(Dispatchable, *const c_char) -> PFN_vkVoidFunction;
pub type PFN_vkGetDeviceProcAddr =
    unsafe extern "system" fn(Dispatchable, *const c_char) -> PFN_vkVoidFunction;
pub type PFN_GetPhysicalDeviceProcAddr =
    Option<unsafe extern "system" fn(Dispatchable, *const c_char) -> PFN_vkVoidFunction>;

pub type PFN_vkCreateInstance = unsafe extern "system" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut Dispatchable,
) -> VkResult;
pub type PFN_vkDestroyInstance = unsafe extern "system" fn(Dispatchable, *const c_void);
pub type PFN_vkCreateDevice = unsafe extern "system" fn(
    Dispatchable,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut Dispatchable,
) -> VkResult;
pub type PFN_vkDestroyDevice = unsafe extern "system" fn(Dispatchable, *const c_void);
pub type PFN_vkGetPhysicalDeviceProperties = unsafe extern "system" fn(Dispatchable, *mut c_void);
pub type PFN_vkCreateShaderModule = unsafe extern "system" fn(
    Dispatchable,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut Handle,
) -> VkResult;
pub type PFN_vkDestroyShaderModule = unsafe extern "system" fn(Dispatchable, Handle, *const c_void);
pub type PFN_vkCreateGraphicsPipelines = unsafe extern "system" fn(
    Dispatchable,
    Handle,
    u32,
    *const VkGraphicsPipelineCreateInfo,
    *const c_void,
    *mut Handle,
) -> VkResult;
pub type PFN_vkCreateComputePipelines = unsafe extern "system" fn(
    Dispatchable,
    Handle,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut Handle,
) -> VkResult;
pub type PFN_vkDestroyPipeline = unsafe extern "system" fn(Dispatchable, Handle, *const c_void);
pub type PFN_vkCmdBindPipeline = unsafe extern "system" fn(Dispatchable, u32, Handle);
pub type PFN_vkCreateDescriptorSetLayout = unsafe extern "system" fn(
    Dispatchable,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut Handle,
) -> VkResult;
pub type PFN_vkDestroyDescriptorSetLayout =
    unsafe extern "system" fn(Dispatchable, Handle, *const c_void);
pub type PFN_vkCreatePipelineLayout = unsafe extern "system" fn(
    Dispatchable,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut Handle,
) -> VkResult;
pub type PFN_vkDestroyPipelineLayout =
    unsafe extern "system" fn(Dispatchable, Handle, *const c_void);
pub type PFN_vkQueuePresentKHR = unsafe extern "system" fn(Dispatchable, *const c_void) -> VkResult;

// Structure types.
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: i32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: i32 = 3;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: i32 = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: i32 = 18;
pub const VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: i32 = 19;
pub const VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: i32 = 20;
pub const VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO: i32 = 22;
pub const VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO: i32 = 23;
pub const VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: i32 = 24;
pub const VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: i32 = 26;
pub const VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO: i32 = 28;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: i32 = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: i32 = 30;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: i32 = 32;
pub const VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO: i32 = 47;
pub const VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO: i32 = 48;
pub const VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO: i32 = 1_000_044_002;
/// `VkLayerFunction::VK_LAYER_LINK_INFO`.
pub const VK_LAYER_LINK_INFO: i32 = 0;
/// `LAYER_NEGOTIATE_INTERFACE_STRUCT`.
pub const LAYER_NEGOTIATE_INTERFACE_STRUCT: i32 = 1;
/// Loader–layer interface version implemented.
pub const CURRENT_LOADER_LAYER_INTERFACE_VERSION: u32 = 2;

// Enums and flags.
pub const VK_SHADER_STAGE_VERTEX_BIT: u32 = 0x01;
pub const VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: u32 = 0x02;
pub const VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: u32 = 0x04;
pub const VK_SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
pub const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
pub const VK_PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_PIPELINE_CREATE_DERIVATIVE_BIT: u32 = 0x04;
pub const VK_DESCRIPTOR_TYPE_SAMPLER: u32 = 0;
pub const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
pub const VK_DYNAMIC_STATE_VIEWPORT: u32 = 0;
pub const VK_DYNAMIC_STATE_SCISSOR: u32 = 1;
pub const VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT: u32 = 1_000_267_003;
pub const VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT: u32 = 1_000_267_004;
pub const VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE: u32 = 1_000_377_001;
pub const VK_DYNAMIC_STATE_VERTEX_INPUT_EXT: u32 = 1_000_352_000;
pub const VK_FORMAT_UNDEFINED: u32 = 0;

/// `VkBaseInStructure`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkBaseInStructure {
    pub sType: i32,
    pub pNext: *const VkBaseInStructure,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkInstanceCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pApplicationInfo: *const c_void,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkDeviceCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const c_void,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const c_void,
}

/// `VkLayerInstanceLink` (loader interface).
#[repr(C)]
#[derive(Debug)]
pub struct VkLayerInstanceLink {
    pub pNext: *mut VkLayerInstanceLink,
    pub pfnNextGetInstanceProcAddr: PFN_vkGetInstanceProcAddr,
    pub pfnNextGetPhysicalDeviceProcAddr: PFN_GetPhysicalDeviceProcAddr,
}

/// `VkLayerInstanceCreateInfo` with the `VK_LAYER_LINK_INFO` arm of its union
/// (the union is pointer-aligned; only its first pointer is accessed).
#[repr(C)]
#[derive(Debug)]
pub struct VkLayerInstanceCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub function: i32,
    pub pLayerInfo: *mut VkLayerInstanceLink,
}

/// `VkLayerDeviceLink` (loader interface).
#[repr(C)]
#[derive(Debug)]
pub struct VkLayerDeviceLink {
    pub pNext: *mut VkLayerDeviceLink,
    pub pfnNextGetInstanceProcAddr: PFN_vkGetInstanceProcAddr,
    pub pfnNextGetDeviceProcAddr: PFN_vkGetDeviceProcAddr,
}

/// `VkLayerDeviceCreateInfo` with the `VK_LAYER_LINK_INFO` arm of its union.
#[repr(C)]
#[derive(Debug)]
pub struct VkLayerDeviceCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub function: i32,
    pub pLayerInfo: *mut VkLayerDeviceLink,
}

/// `VkNegotiateLayerInterface`.
#[repr(C)]
#[derive(Debug)]
pub struct VkNegotiateLayerInterface {
    pub sType: i32,
    pub pNext: *mut c_void,
    pub loaderLayerInterfaceVersion: u32,
    pub pfnGetInstanceProcAddr: Option<PFN_vkGetInstanceProcAddr>,
    pub pfnGetDeviceProcAddr: Option<PFN_vkGetDeviceProcAddr>,
    pub pfnGetPhysicalDeviceProcAddr: PFN_GetPhysicalDeviceProcAddr,
}

/// Byte offsets into `VkPhysicalDeviceProperties` (prefix only; the layer
/// passes a buffer larger than the whole structure).
pub mod physical_device_properties {
    pub const VENDOR_ID: usize = 8;
    pub const DEVICE_ID: usize = 12;
    pub const PIPELINE_CACHE_UUID: usize = 276;
    /// Upper bound used for the scratch buffer (the structure is under 1 KiB).
    pub const SCRATCH_SIZE: usize = 4096;
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkShaderModuleCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub codeSize: usize,
    pub pCode: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkSpecializationMapEntry {
    pub constantID: u32,
    pub offset: u32,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkSpecializationInfo {
    pub mapEntryCount: u32,
    pub pMapEntries: *const VkSpecializationMapEntry,
    pub dataSize: usize,
    pub pData: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineShaderStageCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: Handle,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const VkSpecializationInfo,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVertexInputBindingDescription {
    pub binding: u32,
    pub stride: u32,
    pub inputRate: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkVertexInputAttributeDescription {
    pub location: u32,
    pub binding: u32,
    pub format: u32,
    pub offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineVertexInputStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub vertexBindingDescriptionCount: u32,
    pub pVertexBindingDescriptions: *const VkVertexInputBindingDescription,
    pub vertexAttributeDescriptionCount: u32,
    pub pVertexAttributeDescriptions: *const VkVertexInputAttributeDescription,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineInputAssemblyStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub topology: u32,
    pub primitiveRestartEnable: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineTessellationStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub patchControlPoints: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkViewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub minDepth: f32,
    pub maxDepth: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkRect2D {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineViewportStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub viewportCount: u32,
    pub pViewports: *const VkViewport,
    pub scissorCount: u32,
    pub pScissors: *const VkRect2D,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineRasterizationStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub depthClampEnable: u32,
    pub rasterizerDiscardEnable: u32,
    pub polygonMode: u32,
    pub cullMode: u32,
    pub frontFace: u32,
    pub depthBiasEnable: u32,
    pub depthBiasConstantFactor: f32,
    pub depthBiasClamp: f32,
    pub depthBiasSlopeFactor: f32,
    pub lineWidth: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineMultisampleStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub rasterizationSamples: u32,
    pub sampleShadingEnable: u32,
    pub minSampleShading: f32,
    pub pSampleMask: *const u32,
    pub alphaToCoverageEnable: u32,
    pub alphaToOneEnable: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkStencilOpState {
    pub failOp: u32,
    pub passOp: u32,
    pub depthFailOp: u32,
    pub compareOp: u32,
    pub compareMask: u32,
    pub writeMask: u32,
    pub reference: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineDepthStencilStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub depthTestEnable: u32,
    pub depthWriteEnable: u32,
    pub depthCompareOp: u32,
    pub depthBoundsTestEnable: u32,
    pub stencilTestEnable: u32,
    pub front: VkStencilOpState,
    pub back: VkStencilOpState,
    pub minDepthBounds: f32,
    pub maxDepthBounds: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineColorBlendAttachmentState {
    pub blendEnable: u32,
    pub srcColorBlendFactor: u32,
    pub dstColorBlendFactor: u32,
    pub colorBlendOp: u32,
    pub srcAlphaBlendFactor: u32,
    pub dstAlphaBlendFactor: u32,
    pub alphaBlendOp: u32,
    pub colorWriteMask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineColorBlendStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub logicOpEnable: u32,
    pub logicOp: u32,
    pub attachmentCount: u32,
    pub pAttachments: *const VkPipelineColorBlendAttachmentState,
    pub blendConstants: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineDynamicStateCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub dynamicStateCount: u32,
    pub pDynamicStates: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineRenderingCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub viewMask: u32,
    pub colorAttachmentCount: u32,
    pub pColorAttachmentFormats: *const u32,
    pub depthAttachmentFormat: u32,
    pub stencilAttachmentFormat: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkGraphicsPipelineCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stageCount: u32,
    pub pStages: *const VkPipelineShaderStageCreateInfo,
    pub pVertexInputState: *const VkPipelineVertexInputStateCreateInfo,
    pub pInputAssemblyState: *const VkPipelineInputAssemblyStateCreateInfo,
    pub pTessellationState: *const VkPipelineTessellationStateCreateInfo,
    pub pViewportState: *const VkPipelineViewportStateCreateInfo,
    pub pRasterizationState: *const VkPipelineRasterizationStateCreateInfo,
    pub pMultisampleState: *const VkPipelineMultisampleStateCreateInfo,
    pub pDepthStencilState: *const VkPipelineDepthStencilStateCreateInfo,
    pub pColorBlendState: *const VkPipelineColorBlendStateCreateInfo,
    pub pDynamicState: *const VkPipelineDynamicStateCreateInfo,
    pub layout: Handle,
    pub renderPass: Handle,
    pub subpass: u32,
    pub basePipelineHandle: Handle,
    pub basePipelineIndex: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkComputePipelineCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: Handle,
    pub basePipelineHandle: Handle,
    pub basePipelineIndex: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptorType: u32,
    pub descriptorCount: u32,
    pub stageFlags: u32,
    pub pImmutableSamplers: *const Handle,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub bindingCount: u32,
    pub pBindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPushConstantRange {
    pub stageFlags: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPipelineLayoutCreateInfo {
    pub sType: i32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const Handle,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const VkPushConstantRange,
}
