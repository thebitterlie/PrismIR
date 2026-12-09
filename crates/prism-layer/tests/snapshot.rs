// SPDX-License-Identifier: GPL-3.0-or-later
//! `GraphicsSnapshot::capture` never reads members the specification declares
//! ignored: applications may leave dangling pointers in them. Every ignored
//! member below is `ptr::dangling()`, so reading one faults the test process.
// SPEC: VK-1.3, §"Graphics Pipelines", VkGraphicsPipelineCreateInfo member
//       descriptions (unverified section no.).

use core::ptr;

use prism_layer::snapshot::{GraphicsSnapshot, Unsupported};
use prism_layer::vk::*;

fn stages() -> [VkPipelineShaderStageCreateInfo; 2] {
    [VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT].map(|stage| {
        VkPipelineShaderStageCreateInfo {
            sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            pNext: ptr::null(),
            flags: 0,
            stage,
            module: 0x1000 + u64::from(stage),
            pName: c"main".as_ptr(),
            pSpecializationInfo: ptr::null(),
        }
    })
}

fn raster() -> VkPipelineRasterizationStateCreateInfo {
    VkPipelineRasterizationStateCreateInfo {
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
    }
}

fn dynamic(states: &[u32]) -> VkPipelineDynamicStateCreateInfo {
    VkPipelineDynamicStateCreateInfo {
        sType: 27, // VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO
        pNext: ptr::null(),
        flags: 0,
        dynamicStateCount: u32::try_from(states.len()).unwrap(),
        pDynamicStates: states.as_ptr(),
    }
}

fn rendering(color_formats: &[u32], depth: u32) -> VkPipelineRenderingCreateInfo {
    VkPipelineRenderingCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        pNext: ptr::null(),
        viewMask: 0,
        colorAttachmentCount: u32::try_from(color_formats.len()).unwrap(),
        pColorAttachmentFormats: color_formats.as_ptr(),
        depthAttachmentFormat: depth,
        stencilAttachmentFormat: VK_FORMAT_UNDEFINED,
    }
}

/// A create info whose optional members are all dangling.
fn create_info(
    stages: &[VkPipelineShaderStageCreateInfo; 2],
    raster: &VkPipelineRasterizationStateCreateInfo,
    dynamic: &VkPipelineDynamicStateCreateInfo,
    rendering: Option<&VkPipelineRenderingCreateInfo>,
) -> VkGraphicsPipelineCreateInfo {
    VkGraphicsPipelineCreateInfo {
        sType: VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        pNext: rendering.map_or(ptr::null(), |r| ptr::from_ref(r).cast()),
        flags: 0,
        stageCount: 2,
        pStages: stages.as_ptr(),
        pVertexInputState: ptr::dangling(),
        pInputAssemblyState: ptr::null(),
        pTessellationState: ptr::dangling(),
        pViewportState: ptr::null(),
        pRasterizationState: raster,
        pMultisampleState: ptr::null(),
        pDepthStencilState: ptr::dangling(),
        pColorBlendState: ptr::dangling(),
        pDynamicState: dynamic,
        layout: 0x2000,
        renderPass: VK_NULL_HANDLE,
        subpass: 0,
        basePipelineHandle: VK_NULL_HANDLE,
        basePipelineIndex: -1,
    }
}

#[test]
fn ignored_members_without_attachments_are_never_read() {
    let (stages, raster) = (stages(), raster());
    let dynamic = dynamic(&[VK_DYNAMIC_STATE_VERTEX_INPUT_EXT]);
    // No VkPipelineRenderingCreateInfo at all: no attachments.
    let ci = create_info(&stages, &raster, &dynamic, None);
    // SAFETY: every member the specification does not declare ignored is valid.
    let mut snap = unsafe { GraphicsSnapshot::capture(&ci) }.unwrap();
    let copy = snap.create_info();
    assert!(copy.pVertexInputState.is_null());
    assert!(copy.pDepthStencilState.is_null());
    assert!(copy.pColorBlendState.is_null());
    assert!(copy.pTessellationState.is_null());

    // Dynamic rendering without color, depth or stencil attachments.
    let r = rendering(&[], VK_FORMAT_UNDEFINED);
    let ci = create_info(&stages, &raster, &dynamic, Some(&r));
    // SAFETY: as above.
    let mut snap = unsafe { GraphicsSnapshot::capture(&ci) }.unwrap();
    let copy = snap.create_info();
    assert!(copy.pDepthStencilState.is_null());
    assert!(copy.pColorBlendState.is_null());
}

#[test]
fn used_attachment_state_is_copied() {
    let (stages, raster) = (stages(), raster());
    let dynamic = dynamic(&[VK_DYNAMIC_STATE_VERTEX_INPUT_EXT]);
    let formats = [44u32]; // B8G8R8A8_UNORM
    let r = rendering(&formats, 126); // D32_SFLOAT
    let attachment = VkPipelineColorBlendAttachmentState {
        blendEnable: 0,
        srcColorBlendFactor: 1,
        dstColorBlendFactor: 0,
        colorBlendOp: 0,
        srcAlphaBlendFactor: 1,
        dstAlphaBlendFactor: 0,
        alphaBlendOp: 0,
        colorWriteMask: 0xF,
    };
    let blend = VkPipelineColorBlendStateCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        logicOpEnable: 0,
        logicOp: 0,
        attachmentCount: 1,
        pAttachments: &attachment,
        blendConstants: [0.0; 4],
    };
    let mut ci = create_info(&stages, &raster, &dynamic, Some(&r));
    ci.pColorBlendState = &blend;
    ci.pDepthStencilState = ptr::null(); // valid: no depth-stencil state given
                                         // SAFETY: every member the specification does not declare ignored is valid.
    let mut snap = unsafe { GraphicsSnapshot::capture(&ci) }.unwrap();
    let copy = snap.create_info();
    assert!(!copy.pColorBlendState.is_null());
    // SAFETY: points into the snapshot, which is alive and not mutated meanwhile.
    let b = unsafe { &*copy.pColorBlendState };
    assert_eq!(b.attachmentCount, 1);
    // SAFETY: as above; the attachment array holds `attachmentCount` entries.
    assert_eq!(unsafe { (*b.pAttachments).colorWriteMask }, 0xF);
}

#[test]
fn render_pass_objects_are_not_captured() {
    let (stages, raster) = (stages(), raster());
    let dynamic = dynamic(&[VK_DYNAMIC_STATE_VERTEX_INPUT_EXT]);
    let mut ci = create_info(&stages, &raster, &dynamic, None);
    ci.renderPass = 0x3000;
    // SAFETY: the render pass check comes before any pointer is read.
    let r = unsafe { GraphicsSnapshot::capture(&ci) };
    assert_eq!(r.unwrap_err(), Unsupported::RenderPassObject);
}
