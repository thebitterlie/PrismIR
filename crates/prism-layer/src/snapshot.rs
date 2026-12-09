// SPDX-License-Identifier: GPL-3.0-or-later
//! Deep copies of pipeline create infos.
//!
//! The specialized pipeline is created on a worker thread after
//! `vkCreateGraphicsPipelines` has returned, when the application's create
//! info may already be gone. [`GraphicsSnapshot::capture`] copies everything
//! the call needs into memory the snapshot owns; [`GraphicsSnapshot::create_info`]
//! re-points the copied structures at that memory for the duration of a borrow.
//!
//! Only core state plus `VkPipelineRenderingCreateInfo` is understood. Any
//! other `pNext` structure, more than [`MAX_STAGES`] stages, or a pipeline
//! created against a `VkRenderPass` object makes the capture fail, and the
//! layer then creates the pipeline synchronously instead of behind the
//! ubershader. Pointers that the specification says are ignored are never
//! read, because an application may leave garbage in them: tessellation state
//! without tessellation stages, vertex input state under dynamic vertex input,
//! viewport arrays under dynamic viewport state, fragment-output state under
//! rasterizer discard, depth-stencil state without a depth or stencil
//! attachment and color-blend state without color attachments.
//!
//! The attachment rules need the attachments the pipeline renders to. With
//! dynamic rendering they are in `VkPipelineRenderingCreateInfo` (absent: no
//! attachments). With a render pass object they live in the render pass,
//! which the layer does not track, so such pipelines are not captured.
// SPEC: VK-1.3, §"Graphics Pipelines", VkGraphicsPipelineCreateInfo valid usage
//       on ignored members (unverified section no.).

use core::ffi::{c_char, c_void, CStr};
use core::ptr;
use std::ffi::CString;

use crate::vk::*;

/// Most shader stages a graphics pipeline can have that the snapshot supports.
pub const MAX_STAGES: usize = 8;
const MAX_ELEMENTS: u32 = 4096;
const MAX_SPEC_DATA: usize = 64 * 1024;

/// Why a create info cannot be snapshotted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsupported {
    /// An extension structure the layer does not understand.
    UnknownExtension(i32),
    /// More stages or array elements than supported.
    TooLarge,
    /// A required member is null.
    MissingState,
    /// A stage the ubershader path does not handle (e.g. mesh shading).
    UnsupportedStage(u32),
    /// Created against a `VkRenderPass`: which state is ignored depends on its
    /// subpass attachments, which the layer does not track.
    RenderPassObject,
}

/// Reads one `T`.
///
/// # Safety
/// `p` is null or valid for reading one `T`.
unsafe fn read<T: Copy>(p: *const T) -> Option<T> {
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null and, by the caller's contract, valid for one read of `T`.
    Some(unsafe { p.read_unaligned() })
}

/// Copies `n` consecutive `T`.
///
/// # Safety
/// `p` is null or valid for reading `n` consecutive `T`.
unsafe fn copy_n<T: Copy>(p: *const T, n: u32) -> Result<Vec<T>, Unsupported> {
    if n > MAX_ELEMENTS {
        return Err(Unsupported::TooLarge);
    }
    if n == 0 || p.is_null() {
        return Ok(Vec::new());
    }
    let len = usize::try_from(n).map_err(|_| Unsupported::TooLarge)?;
    // SAFETY: non-null and, by the caller's contract, valid for `n` reads of `T`;
    // `n` ≤ MAX_ELEMENTS so the byte length cannot overflow.
    let s = unsafe { core::slice::from_raw_parts(p, len) };
    Ok(s.to_vec())
}

fn no_ext(p_next: *const c_void) -> Result<(), Unsupported> {
    if p_next.is_null() {
        Ok(())
    } else {
        // The sType is not read here; the caller reports it when it can.
        Err(Unsupported::UnknownExtension(-1))
    }
}

#[derive(Debug)]
struct SpecCopy {
    info: VkSpecializationInfo,
    entries: Vec<VkSpecializationMapEntry>,
    data: Vec<u8>,
}

/// Copies one shader stage (shared with compute).
///
/// # Safety
/// `s` comes from a valid `VkPipelineShaderStageCreateInfo` (its pointers are
/// valid per the Vulkan valid-usage rules).
unsafe fn capture_stage(
    s: &VkPipelineShaderStageCreateInfo,
) -> Result<(VkPipelineShaderStageCreateInfo, CString, Option<SpecCopy>), Unsupported> {
    no_ext(s.pNext)?;
    if s.pName.is_null() {
        return Err(Unsupported::MissingState);
    }
    // SAFETY: `pName` is non-null and valid usage requires a null-terminated UTF-8 string.
    let name = unsafe { CStr::from_ptr(s.pName) }.to_owned();
    // SAFETY: `pSpecializationInfo` is null or valid (valid usage).
    let spec = match unsafe { read(s.pSpecializationInfo) } {
        None => None,
        Some(info) => {
            if info.dataSize > MAX_SPEC_DATA {
                return Err(Unsupported::TooLarge);
            }
            // SAFETY: valid usage: `pMapEntries` holds `mapEntryCount` entries.
            let entries = unsafe { copy_n(info.pMapEntries, info.mapEntryCount) }?;
            let n = u32::try_from(info.dataSize).map_err(|_| Unsupported::TooLarge)?;
            let data = if n > MAX_ELEMENTS {
                // Larger than the element cap but within MAX_SPEC_DATA: copy as bytes directly.
                if info.pData.is_null() {
                    Vec::new()
                } else {
                    // SAFETY: valid usage: `pData` holds `dataSize` bytes; dataSize ≤ 64 KiB.
                    unsafe { core::slice::from_raw_parts(info.pData.cast::<u8>(), info.dataSize) }
                        .to_vec()
                }
            } else {
                // SAFETY: valid usage: `pData` holds `dataSize` bytes.
                unsafe { copy_n(info.pData.cast::<u8>(), n) }?
            };
            Some(SpecCopy {
                info: VkSpecializationInfo {
                    pMapEntries: ptr::null(),
                    pData: ptr::null(),
                    ..info
                },
                entries,
                data,
            })
        }
    };
    let copy = VkPipelineShaderStageCreateInfo {
        pName: ptr::null(),
        pSpecializationInfo: ptr::null(),
        ..*s
    };
    Ok((copy, name, spec))
}

fn patch_stage(
    st: &mut VkPipelineShaderStageCreateInfo,
    name: &CString,
    spec: &mut Option<SpecCopy>,
) {
    st.pName = name.as_ptr();
    st.pSpecializationInfo = match spec {
        Some(s) => {
            s.info.pMapEntries = s.entries.as_ptr();
            s.info.pData = s.data.as_ptr().cast();
            &s.info
        }
        None => ptr::null(),
    };
}

/// Owned copy of a `VkGraphicsPipelineCreateInfo`.
#[derive(Debug)]
pub struct GraphicsSnapshot {
    info: VkGraphicsPipelineCreateInfo,
    stages: Vec<VkPipelineShaderStageCreateInfo>,
    names: Vec<CString>,
    specs: Vec<Option<SpecCopy>>,
    vertex_input: Option<(
        VkPipelineVertexInputStateCreateInfo,
        Vec<VkVertexInputBindingDescription>,
        Vec<VkVertexInputAttributeDescription>,
    )>,
    input_assembly: Option<VkPipelineInputAssemblyStateCreateInfo>,
    tessellation: Option<VkPipelineTessellationStateCreateInfo>,
    viewport: Option<(
        VkPipelineViewportStateCreateInfo,
        Vec<VkViewport>,
        Vec<VkRect2D>,
    )>,
    rasterization: Option<VkPipelineRasterizationStateCreateInfo>,
    multisample: Option<(VkPipelineMultisampleStateCreateInfo, Vec<u32>)>,
    depth_stencil: Option<VkPipelineDepthStencilStateCreateInfo>,
    color_blend: Option<(
        VkPipelineColorBlendStateCreateInfo,
        Vec<VkPipelineColorBlendAttachmentState>,
    )>,
    dynamic: Option<(VkPipelineDynamicStateCreateInfo, Vec<u32>)>,
    rendering: Option<(VkPipelineRenderingCreateInfo, Vec<u32>)>,
}

// SAFETY: `capture` nulls every pointer it copies, so a snapshot holds no
// pointer into application memory; `create_info` only re-points the copied
// structures at heap data the snapshot itself owns, for the duration of a
// `&mut self` borrow. Moving the snapshot to another thread therefore moves
// sole ownership of everything any of its pointers can refer to.
unsafe impl Send for GraphicsSnapshot {}

impl GraphicsSnapshot {
    /// Copies `ci`.
    ///
    /// # Safety
    /// `ci` is a valid `VkGraphicsPipelineCreateInfo`: every pointer it holds
    /// that the specification does not declare ignored is null or valid.
    ///
    /// # Errors
    /// [`Unsupported`] if the create info uses something the snapshot cannot copy.
    #[allow(clippy::too_many_lines)] // one block per state structure
    pub unsafe fn capture(ci: &VkGraphicsPipelineCreateInfo) -> Result<Self, Unsupported> {
        if ci.renderPass != VK_NULL_HANDLE {
            return Err(Unsupported::RenderPassObject);
        }
        // Extension chain: only VkPipelineRenderingCreateInfo, alone.
        let rendering = if ci.pNext.is_null() {
            None
        } else {
            // SAFETY: valid usage: every pNext member points to a structure starting with VkBaseInStructure.
            let base = unsafe { read(ci.pNext.cast::<VkBaseInStructure>()) }
                .ok_or(Unsupported::MissingState)?;
            if base.sType != VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO {
                return Err(Unsupported::UnknownExtension(base.sType));
            }
            // SAFETY: the sType identifies the structure as VkPipelineRenderingCreateInfo.
            let r = unsafe { read(ci.pNext.cast::<VkPipelineRenderingCreateInfo>()) }
                .ok_or(Unsupported::MissingState)?;
            no_ext(r.pNext)?;
            // SAFETY: valid usage: `pColorAttachmentFormats` holds `colorAttachmentCount` formats.
            let formats = unsafe { copy_n(r.pColorAttachmentFormats, r.colorAttachmentCount) }?;
            Some((
                VkPipelineRenderingCreateInfo {
                    pColorAttachmentFormats: ptr::null(),
                    ..r
                },
                formats,
            ))
        };

        let n_stages = usize::try_from(ci.stageCount).map_err(|_| Unsupported::TooLarge)?;
        if n_stages > MAX_STAGES {
            return Err(Unsupported::TooLarge);
        }
        // SAFETY: valid usage: `pStages` holds `stageCount` stage create infos.
        let raw_stages = unsafe { copy_n(ci.pStages, ci.stageCount) }?;
        let mut stages = Vec::with_capacity(n_stages);
        let mut names = Vec::with_capacity(n_stages);
        let mut specs = Vec::with_capacity(n_stages);
        let mut all_stages = 0u32;
        for s in &raw_stages {
            const GRAPHICS: u32 = VK_SHADER_STAGE_VERTEX_BIT
                | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT
                | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
                | 0x08 // geometry
                | VK_SHADER_STAGE_FRAGMENT_BIT;
            if s.stage & !GRAPHICS != 0 || s.stage == 0 {
                return Err(Unsupported::UnsupportedStage(s.stage));
            }
            all_stages |= s.stage;
            // SAFETY: `s` is an element of the application's valid stage array.
            let (st, name, spec) = unsafe { capture_stage(s) }?;
            stages.push(st);
            names.push(name);
            specs.push(spec);
        }

        // SAFETY: `pDynamicState` is null or valid (valid usage).
        let dynamic = match unsafe { read(ci.pDynamicState) } {
            None => None,
            Some(d) => {
                no_ext(d.pNext)?;
                // SAFETY: valid usage: `pDynamicStates` holds `dynamicStateCount` values.
                let states = unsafe { copy_n(d.pDynamicStates, d.dynamicStateCount) }?;
                Some((
                    VkPipelineDynamicStateCreateInfo {
                        pDynamicStates: ptr::null(),
                        ..d
                    },
                    states,
                ))
            }
        };
        let is_dynamic = |s: u32| dynamic.as_ref().is_some_and(|(_, v)| v.contains(&s));

        // SAFETY: `pRasterizationState` is null or valid (valid usage).
        let rasterization = unsafe { read(ci.pRasterizationState) };
        let Some(raster) = rasterization else {
            return Err(Unsupported::MissingState);
        };
        no_ext(raster.pNext)?;
        let discard = raster.rasterizerDiscardEnable != 0
            && !is_dynamic(VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE);

        // SPEC: VK-1.3, §"Graphics Pipelines", VkGraphicsPipelineCreateInfo member
        //       descriptions: pVertexInputState is ignored when
        //       VK_DYNAMIC_STATE_VERTEX_INPUT_EXT is dynamic (unverified section no.).
        let vertex_input = if is_dynamic(VK_DYNAMIC_STATE_VERTEX_INPUT_EXT) {
            None // ignored: never read
        } else {
            // SAFETY: `pVertexInputState` is null or valid when vertex input is static.
            unsafe { read(ci.pVertexInputState) }
        };
        let vertex_input = match vertex_input {
            None => None,
            Some(v) => {
                no_ext(v.pNext)?;
                // SAFETY: valid usage: the binding array holds `vertexBindingDescriptionCount` entries.
                let b = unsafe {
                    copy_n(
                        v.pVertexBindingDescriptions,
                        v.vertexBindingDescriptionCount,
                    )
                }?;
                // SAFETY: valid usage: the attribute array holds `vertexAttributeDescriptionCount` entries.
                let a = unsafe {
                    copy_n(
                        v.pVertexAttributeDescriptions,
                        v.vertexAttributeDescriptionCount,
                    )
                }?;
                Some((
                    VkPipelineVertexInputStateCreateInfo {
                        pVertexBindingDescriptions: ptr::null(),
                        pVertexAttributeDescriptions: ptr::null(),
                        ..v
                    },
                    b,
                    a,
                ))
            }
        };
        // SAFETY: `pInputAssemblyState` is null or valid (valid usage).
        let input_assembly = unsafe { read(ci.pInputAssemblyState) };
        if let Some(ia) = &input_assembly {
            no_ext(ia.pNext)?;
        }
        let tess_stages =
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        let tessellation = if all_stages & tess_stages == 0 {
            None // ignored without tessellation stages: never read
        } else {
            // SAFETY: with tessellation stages the member is required to be valid.
            let t = unsafe { read(ci.pTessellationState) }.ok_or(Unsupported::MissingState)?;
            no_ext(t.pNext)?;
            Some(t)
        };

        // SPEC: VK-1.3, §"Graphics Pipelines", VkGraphicsPipelineCreateInfo member
        //       descriptions: pDepthStencilState is ignored if no depth/stencil
        //       attachment is used and pColorBlendState if no color attachment is;
        //       §"Dynamic Rendering": without VkPipelineRenderingCreateInfo the
        //       pipeline has no attachments (unverified section nos.).
        let (has_color, has_depth_stencil) = rendering.as_ref().map_or((false, false), |(r, _)| {
            (
                r.colorAttachmentCount != 0,
                r.depthAttachmentFormat != VK_FORMAT_UNDEFINED
                    || r.stencilAttachmentFormat != VK_FORMAT_UNDEFINED,
            )
        });

        let (viewport, multisample, depth_stencil, color_blend) = if discard {
            (None, None, None, None) // ignored under rasterizer discard: never read
        } else {
            // SAFETY: `pViewportState` is null or valid when rasterization is enabled.
            let viewport = match unsafe { read(ci.pViewportState) } {
                None => None,
                Some(v) => {
                    no_ext(v.pNext)?;
                    let vp = if is_dynamic(VK_DYNAMIC_STATE_VIEWPORT)
                        || is_dynamic(VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
                    {
                        Vec::new() // ignored when dynamic: never read
                    } else {
                        // SAFETY: valid usage: `pViewports` holds `viewportCount` viewports.
                        unsafe { copy_n(v.pViewports, v.viewportCount) }?
                    };
                    let sc = if is_dynamic(VK_DYNAMIC_STATE_SCISSOR)
                        || is_dynamic(VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
                    {
                        Vec::new()
                    } else {
                        // SAFETY: valid usage: `pScissors` holds `scissorCount` rectangles.
                        unsafe { copy_n(v.pScissors, v.scissorCount) }?
                    };
                    Some((
                        VkPipelineViewportStateCreateInfo {
                            pViewports: ptr::null(),
                            pScissors: ptr::null(),
                            ..v
                        },
                        vp,
                        sc,
                    ))
                }
            };
            // SAFETY: `pMultisampleState` is null or valid when rasterization is enabled.
            let multisample = match unsafe { read(ci.pMultisampleState) } {
                None => None,
                Some(m) => {
                    no_ext(m.pNext)?;
                    let words = m.rasterizationSamples.div_ceil(32);
                    // SAFETY: valid usage: `pSampleMask` is null or holds ⌈samples / 32⌉ words.
                    let mask = unsafe { copy_n(m.pSampleMask, words) }?;
                    Some((
                        VkPipelineMultisampleStateCreateInfo {
                            pSampleMask: ptr::null(),
                            ..m
                        },
                        mask,
                    ))
                }
            };
            let depth_stencil = if has_depth_stencil {
                // SAFETY: with a depth or stencil attachment the member is null or valid.
                unsafe { read(ci.pDepthStencilState) }
            } else {
                None // ignored without a depth/stencil attachment: never read
            };
            if let Some(d) = &depth_stencil {
                no_ext(d.pNext)?;
            }
            let color_blend = if has_color {
                // SAFETY: with color attachments the member is null or valid.
                unsafe { read(ci.pColorBlendState) }
            } else {
                None // ignored without color attachments: never read
            };
            let color_blend = match color_blend {
                None => None,
                Some(c) => {
                    no_ext(c.pNext)?;
                    // SAFETY: valid usage: `pAttachments` holds `attachmentCount` states.
                    let att = unsafe { copy_n(c.pAttachments, c.attachmentCount) }?;
                    Some((
                        VkPipelineColorBlendStateCreateInfo {
                            pAttachments: ptr::null(),
                            ..c
                        },
                        att,
                    ))
                }
            };
            (viewport, multisample, depth_stencil, color_blend)
        };

        let info = VkGraphicsPipelineCreateInfo {
            pNext: ptr::null(),
            flags: ci.flags & !VK_PIPELINE_CREATE_DERIVATIVE_BIT,
            pStages: ptr::null(),
            pVertexInputState: ptr::null(),
            pInputAssemblyState: ptr::null(),
            pTessellationState: ptr::null(),
            pViewportState: ptr::null(),
            pRasterizationState: ptr::null(),
            pMultisampleState: ptr::null(),
            pDepthStencilState: ptr::null(),
            pColorBlendState: ptr::null(),
            pDynamicState: ptr::null(),
            basePipelineHandle: VK_NULL_HANDLE,
            basePipelineIndex: -1,
            ..*ci
        };
        Ok(Self {
            info,
            stages,
            names,
            specs,
            vertex_input,
            input_assembly,
            tessellation,
            viewport,
            rasterization: Some(raster),
            multisample,
            depth_stencil,
            color_blend,
            dynamic,
            rendering,
        })
    }

    /// The copied stages (pointers inside are not valid outside [`Self::create_info`]).
    #[must_use]
    pub fn stages(&self) -> &[VkPipelineShaderStageCreateInfo] {
        &self.stages
    }

    /// Replaces the module of stage `index`.
    pub fn set_module(&mut self, index: usize, module: Handle) {
        if let Some(s) = self.stages.get_mut(index) {
            s.module = module;
        }
    }

    /// The create info, with every pointer aimed at this snapshot's own data.
    pub fn create_info(&mut self) -> &VkGraphicsPipelineCreateInfo {
        for ((st, name), spec) in self.stages.iter_mut().zip(&self.names).zip(&mut self.specs) {
            patch_stage(st, name, spec);
        }
        let i = &mut self.info;
        i.pStages = self.stages.as_ptr();
        i.pNext = self.rendering.as_mut().map_or(ptr::null(), |(r, f)| {
            r.pColorAttachmentFormats = if f.is_empty() {
                ptr::null()
            } else {
                f.as_ptr()
            };
            ptr::from_ref(r).cast()
        });
        i.pVertexInputState = self.vertex_input.as_mut().map_or(ptr::null(), |(v, b, a)| {
            v.pVertexBindingDescriptions = b.as_ptr();
            v.pVertexAttributeDescriptions = a.as_ptr();
            ptr::from_ref(v)
        });
        i.pInputAssemblyState = self
            .input_assembly
            .as_ref()
            .map_or(ptr::null(), ptr::from_ref);
        i.pTessellationState = self
            .tessellation
            .as_ref()
            .map_or(ptr::null(), ptr::from_ref);
        i.pViewportState = self.viewport.as_mut().map_or(ptr::null(), |(v, vp, sc)| {
            v.pViewports = if vp.is_empty() {
                ptr::null()
            } else {
                vp.as_ptr()
            };
            v.pScissors = if sc.is_empty() {
                ptr::null()
            } else {
                sc.as_ptr()
            };
            ptr::from_ref(v)
        });
        i.pRasterizationState = self
            .rasterization
            .as_ref()
            .map_or(ptr::null(), ptr::from_ref);
        i.pMultisampleState = self.multisample.as_mut().map_or(ptr::null(), |(m, mask)| {
            m.pSampleMask = if mask.is_empty() {
                ptr::null()
            } else {
                mask.as_ptr()
            };
            ptr::from_ref(m)
        });
        i.pDepthStencilState = self
            .depth_stencil
            .as_ref()
            .map_or(ptr::null(), ptr::from_ref);
        i.pColorBlendState = self.color_blend.as_mut().map_or(ptr::null(), |(c, a)| {
            c.pAttachments = a.as_ptr();
            ptr::from_ref(c)
        });
        i.pDynamicState = self.dynamic.as_mut().map_or(ptr::null(), |(d, s)| {
            d.pDynamicStates = s.as_ptr();
            ptr::from_ref(d)
        });
        &self.info
    }
}

/// Owned copy of a `VkComputePipelineCreateInfo` (no extension structures).
#[derive(Debug)]
pub struct ComputeSnapshot {
    info: VkComputePipelineCreateInfo,
    name: CString,
    spec: Option<SpecCopy>,
}

// SAFETY: as for `GraphicsSnapshot`: no pointer into application memory survives capture.
unsafe impl Send for ComputeSnapshot {}

impl ComputeSnapshot {
    /// Copies `ci`.
    ///
    /// # Safety
    /// `ci` is a valid `VkComputePipelineCreateInfo`.
    ///
    /// # Errors
    /// [`Unsupported`] for extension structures.
    pub unsafe fn capture(ci: &VkComputePipelineCreateInfo) -> Result<Self, Unsupported> {
        no_ext(ci.pNext)?;
        // SAFETY: the stage is part of the caller's valid create info.
        let (stage, name, spec) = unsafe { capture_stage(&ci.stage) }?;
        Ok(Self {
            info: VkComputePipelineCreateInfo {
                stage,
                flags: ci.flags & !VK_PIPELINE_CREATE_DERIVATIVE_BIT,
                basePipelineHandle: VK_NULL_HANDLE,
                basePipelineIndex: -1,
                ..*ci
            },
            name,
            spec,
        })
    }

    /// Replaces the module.
    pub fn set_module(&mut self, module: Handle) {
        self.info.stage.module = module;
    }

    /// The create info, pointing into this snapshot.
    pub fn create_info(&mut self) -> &VkComputePipelineCreateInfo {
        patch_stage(&mut self.info.stage, &self.name, &mut self.spec);
        &self.info
    }
}

/// Entry-point name pointer of a stage (diagnostics only).
#[must_use]
pub fn main_name() -> *const c_char {
    c"main".as_ptr()
}
