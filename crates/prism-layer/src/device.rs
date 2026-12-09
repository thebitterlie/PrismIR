// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-device layer state and the pipeline-creation policy.
//!
//! * `vkCreateShaderModule`: SPIR-V goes to the driver unchanged; DXBC and
//!   PrismIR envelopes are queued for translation on the [`AsyncCompiler`]
//!   (backed by the `.psoc` store) and the application receives a layer-owned
//!   handle at once.
//! * `vkCreateGraphicsPipelines`: when the pipeline layout follows the
//!   ubershader ABI (`PrismMaterial` push constants, set 0 bindings 0–3) and
//!   the vertex stage writes locations 0 and 1, the layer creates a *fallback*
//!   pipeline whose fragment stage is the pre-built ubershader, returns a
//!   proxy handle, and creates the specialized pipeline on a worker once its
//!   modules are translated. Otherwise it creates the pipeline synchronously,
//!   waiting for translation if it must (a counted stall).
//! * `vkCmdBindPipeline`: resolves proxies lock-free ([`crate::proxy`]).

use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use core::ffi::c_void;
use core::ptr;

use prism_cache::{
    AsyncCompiler, CacheKey, CompileFlags, DeviceCaps, Job, Priority, PsocStore, RecordKind,
    StoreIdentity, Target, Ticket, TicketState,
};
use prism_hud::{LogReporter, ModuleOutcome, PipelineOutcome, Repair, Telemetry};

use crate::config::LayerConfig;
use crate::proxy::ProxyTable;
use crate::snapshot::{GraphicsSnapshot, MAX_STAGES};
use crate::translate::{self, SourceKind, TranslateOptions};
use crate::vk::*;

/// How long a synchronous pipeline creation waits for translation.
const STALL_TIMEOUT: Duration = Duration::from_secs(30);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Next-layer entry points of one device.
#[derive(Clone, Copy, Debug)]
pub struct DeviceFns {
    pub gdpa: PFN_vkGetDeviceProcAddr,
    pub destroy_device: PFN_vkDestroyDevice,
    pub create_shader_module: PFN_vkCreateShaderModule,
    pub destroy_shader_module: PFN_vkDestroyShaderModule,
    pub create_graphics_pipelines: PFN_vkCreateGraphicsPipelines,
    pub create_compute_pipelines: PFN_vkCreateComputePipelines,
    pub destroy_pipeline: PFN_vkDestroyPipeline,
    pub cmd_bind_pipeline: PFN_vkCmdBindPipeline,
    pub create_descriptor_set_layout: PFN_vkCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: PFN_vkDestroyDescriptorSetLayout,
    pub create_pipeline_layout: PFN_vkCreatePipelineLayout,
    pub destroy_pipeline_layout: PFN_vkDestroyPipelineLayout,
    pub queue_present: Option<PFN_vkQueuePresentKHR>,
}

/// Raw `VkDevice` that may cross threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawDevice(pub usize);

impl RawDevice {
    /// As the dispatchable pointer.
    #[must_use]
    pub fn ptr(self) -> Dispatchable {
        self.0 as Dispatchable
    }
}

/// Creates a driver shader module from SPIR-V words.
fn create_module(fns: &DeviceFns, device: RawDevice, words: &[u32]) -> Option<Handle> {
    let info = VkShaderModuleCreateInfo {
        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: ptr::null(),
        flags: 0,
        codeSize: words.len() * 4,
        pCode: words.as_ptr(),
    };
    let mut out = VK_NULL_HANDLE;
    // SAFETY: `info` is a complete VkShaderModuleCreateInfo whose code pointer
    // covers `codeSize` bytes; `out` is a valid output location; `device` is
    // the live device this function pointer was resolved for.
    let r = unsafe { (fns.create_shader_module)(device.ptr(), &info, ptr::null(), &mut out) };
    (r == VK_SUCCESS).then_some(out)
}

/// A shader module the layer knows about.
#[derive(Debug)]
pub struct Module {
    fns: DeviceFns,
    device: RawDevice,
    /// Driver module created from the application's SPIR-V.
    original: Handle,
    /// Locations written by the module's `Output` variables (SPIR-V only).
    pub vs_outputs: Vec<u32>,
    /// Translation in flight (DXBC / envelope).
    ticket: Option<Ticket>,
    translated: OnceLock<Option<Handle>>,
}

/// Where a module stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModuleStatus {
    /// A driver module is (or can be made) available now.
    Ready,
    /// Translation is queued or running.
    Pending,
    /// Translation failed; there is no driver module.
    Failed,
}

impl Module {
    /// Status without blocking.
    #[must_use]
    pub fn status(&self) -> ModuleStatus {
        match &self.ticket {
            None => ModuleStatus::Ready,
            Some(t) => match t.state() {
                TicketState::Queued | TicketState::Compiling => ModuleStatus::Pending,
                TicketState::Ready => ModuleStatus::Ready,
                TicketState::Failed => ModuleStatus::Failed,
            },
        }
    }

    /// The driver module, creating it from the translated SPIR-V on first use.
    #[must_use]
    pub fn driver_module(&self) -> Option<Handle> {
        let Some(t) = &self.ticket else {
            return Some(self.original);
        };
        *self.translated.get_or_init(|| {
            let bytes = t.module()?;
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            create_module(&self.fns, self.device, &words)
        })
    }

    fn ticket(&self) -> Option<&Ticket> {
        self.ticket.as_ref()
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        let destroy = |h: Handle| {
            if h != VK_NULL_HANDLE {
                // SAFETY: `h` is a driver module this layer created (or took over from the
                // application's destroy call) on this device, and no pipeline creation can
                // still use it: the last reference to the module is being dropped.
                unsafe { (self.fns.destroy_shader_module)(self.device.ptr(), h, ptr::null()) };
            }
        };
        destroy(self.original);
        if let Some(Some(h)) = self.translated.get() {
            destroy(*h);
        }
    }
}

/// A specialized pipeline waiting for its modules.
struct PipelineJob {
    slot: u32,
    snapshot: GraphicsSnapshot,
    modules: Vec<Option<Arc<Module>>>,
    bumped: bool,
}

impl PipelineJob {
    fn ready(&self) -> bool {
        self.modules
            .iter()
            .flatten()
            .all(|m| m.status() != ModuleStatus::Pending)
    }
}

/// State shared with the background threads.
struct Shared {
    device: RawDevice,
    fns: DeviceFns,
    proxies: ProxyTable,
    telemetry: Arc<Telemetry>,
    compiler: AsyncCompiler,
}

impl Shared {
    /// Copies the compile-queue and `.psoc` counters into the telemetry.
    fn mirror_metrics(&self, pending_pipelines: usize) {
        let m = self.compiler.metrics();
        self.telemetry.set_cache(
            m.cache_hits,
            m.compiles,
            m.cache_corrupt,
            u64::try_from(m.queue_depth + m.in_flight + pending_pipelines).unwrap_or(u64::MAX),
        );
    }

    fn destroy_pipeline(&self, h: Handle) {
        if h != VK_NULL_HANDLE {
            // SAFETY: `h` is a driver pipeline this layer created on this device and
            // no longer hands out (the proxy that referenced it is retired).
            unsafe { (self.fns.destroy_pipeline)(self.device.ptr(), h, ptr::null()) };
        }
    }

    /// Builds one specialized pipeline (worker thread).
    fn build(&self, mut job: PipelineJob) {
        let slot = job.slot;
        if self.proxies.retired(slot) {
            self.proxies.release(slot);
            return;
        }
        let Some(s) = self.proxies.slot(slot) else {
            return;
        };
        for (i, m) in job.modules.iter().enumerate() {
            if let Some(m) = m {
                match m.driver_module() {
                    Some(h) => job.snapshot.set_module(i, h),
                    None => {
                        s.fail();
                        self.telemetry.specialized(false);
                        self.proxies.release(slot);
                        return;
                    }
                }
            }
        }
        let ci = job.snapshot.create_info();
        let mut out = VK_NULL_HANDLE;
        // SAFETY: `ci` points into the job's snapshot, which `create_info` has just
        // re-pointed at memory it owns and which outlives this call; the device is
        // live (threads are joined before it is destroyed); `out` is valid.
        let r = unsafe {
            (self.fns.create_graphics_pipelines)(
                self.device.ptr(),
                VK_NULL_HANDLE,
                1,
                ci,
                ptr::null(),
                &mut out,
            )
        };
        if r == VK_SUCCESS {
            if s.publish(out) {
                self.telemetry.specialized(true);
            } else {
                self.destroy_pipeline(out);
            }
        } else {
            s.fail();
            self.telemetry.specialized(false);
        }
        drop(job);
        self.proxies.release(slot);
    }
}

/// One device.
pub struct Device {
    /// Dispatch key of the device and its queues and command buffers.
    pub key: usize,
    /// Whether the layer intercepts anything on this device.
    pub active: bool,
    pub(crate) fns: DeviceFns,
    cfg: LayerConfig,
    caps: DeviceCaps,
    shared: Arc<Shared>,
    modules: Mutex<HashMap<Handle, Arc<Module>>>,
    set_layouts: Mutex<HashMap<Handle, bool>>,
    pipeline_layouts: Mutex<HashMap<Handle, bool>>,
    ubershader: Handle,
    jobs: Option<Sender<PipelineJob>>,
    threads: Vec<JoinHandle<()>>,
    reporter: Option<LogReporter>,
}

impl core::fmt::Debug for Device {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Device")
            .field("key", &self.key)
            .field("active", &self.active)
            .field("caps", &self.caps)
            .finish_non_exhaustive()
    }
}

impl Device {
    /// Creates the layer state for a device the next layer has created.
    #[must_use]
    pub fn new(
        device: RawDevice,
        key: usize,
        fns: DeviceFns,
        cfg: LayerConfig,
        caps: DeviceCaps,
    ) -> Self {
        let telemetry = Arc::new(Telemetry::new());
        let opts = TranslateOptions {
            repair: cfg.repair,
            strict_precision: cfg.strict_precision,
            target_wave: cfg.target_wave,
        };
        let t = Arc::clone(&telemetry);
        let compile: Arc<prism_cache::CompileFn> = Arc::new(move |job: &Job| {
            let out = translate::translate(&job.source, &opts).inspect_err(|_| {
                t.module(ModuleOutcome::Failed);
            })?;
            t.repair(Repair::Derivative, out.repairs.derivative);
            t.repair(Repair::NanGuard, out.repairs.nan);
            t.repair(Repair::Precision, out.repairs.precision);
            t.repair(Repair::WaveLowering, out.repairs.wave);
            Ok(prism_backend::spirv::to_bytes(&out.words))
        });
        let store = cfg.cache_path.as_ref().and_then(|p| {
            let id = StoreIdentity {
                prism_version: prism_cache::VERSION.into(),
                device: caps,
            };
            PsocStore::open(p, &id).ok().map(|(s, _)| s)
        });
        // A `.psoc` file may have been rewritten by anyone who can write to it, and its
        // record hashes are no defence against that: re-verify cached SPIR-V before it
        // reaches the driver, exactly as freshly translated modules are verified.
        let validate: Arc<prism_cache::ValidateFn> = Arc::new(|_job: &Job, bytes: &[u8]| {
            if bytes.is_empty() || bytes.len() % 4 != 0 {
                return false;
            }
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            prism_backend::spirv::verify(&words).is_ok()
        });
        let compiler = AsyncCompiler::with_validator(cfg.workers, store, compile, validate);
        let shared = Arc::new(Shared {
            device,
            fns,
            proxies: ProxyTable::new(cfg.max_pipelines),
            telemetry: Arc::clone(&telemetry),
            compiler,
        });
        let ubershader = prism_backend::ubershader::generate()
            .ok()
            .and_then(|u| create_module(&fns, device, &u.words))
            .unwrap_or(VK_NULL_HANDLE);
        let mut d = Self {
            key,
            active: cfg.enabled,
            fns,
            caps,
            shared,
            modules: Mutex::new(HashMap::new()),
            set_layouts: Mutex::new(HashMap::new()),
            pipeline_layouts: Mutex::new(HashMap::new()),
            ubershader,
            jobs: None,
            threads: Vec::new(),
            reporter: None,
            cfg,
        };
        if d.active && d.cfg.async_pipelines && ubershader != VK_NULL_HANDLE {
            d.start_threads();
        }
        if d.cfg.hud {
            let sink: Box<dyn std::io::Write + Send> = match &d.cfg.hud_log {
                Some(p) => match std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                {
                    Ok(f) => Box::new(f),
                    Err(_) => Box::new(std::io::stderr()),
                },
                None => Box::new(std::io::stderr()),
            };
            d.reporter = LogReporter::spawn(
                Arc::clone(&telemetry),
                Duration::from_millis(d.cfg.hud_interval_ms),
                sink,
            )
            .ok();
        }
        d
    }

    fn start_threads(&mut self) {
        let (job_tx, job_rx) = mpsc::channel::<PipelineJob>();
        let (ready_tx, ready_rx) = mpsc::channel::<PipelineJob>();
        let ready_rx = Arc::new(Mutex::new(ready_rx));
        let shared = Arc::clone(&self.shared);
        if let Ok(h) = std::thread::Builder::new()
            .name("prism-pso-scheduler".into())
            .spawn(move || schedule(&shared, &job_rx, &ready_tx))
        {
            self.threads.push(h);
        } else {
            return;
        }
        for i in 0..self.cfg.workers {
            let shared = Arc::clone(&self.shared);
            let rx = Arc::clone(&ready_rx);
            let spawned = std::thread::Builder::new()
                .name(format!("prism-pso-{i}"))
                .spawn(move || loop {
                    let job = lock(&rx).recv();
                    match job {
                        Ok(job) => shared.build(job),
                        Err(_) => return,
                    }
                });
            if let Ok(h) = spawned {
                self.threads.push(h);
            }
        }
        self.jobs = Some(job_tx);
    }

    /// Telemetry of this device.
    #[must_use]
    pub fn telemetry(&self) -> &Arc<Telemetry> {
        &self.shared.telemetry
    }

    /// A telemetry snapshot with fresh compile-queue and `.psoc` counters
    /// (the background scheduler mirrors them every few milliseconds otherwise).
    #[must_use]
    pub fn snapshot(&self) -> prism_hud::Snapshot {
        self.shared.mirror_metrics(0);
        self.shared.telemetry.snapshot()
    }

    /// Proxy table (render-thread resolution).
    #[must_use]
    pub fn proxies(&self) -> &ProxyTable {
        &self.shared.proxies
    }

    /// Device capabilities used for cache keys.
    #[must_use]
    pub fn caps(&self) -> DeviceCaps {
        self.caps
    }

    /// Raw device handle.
    #[must_use]
    pub fn raw(&self) -> RawDevice {
        self.shared.device
    }

    fn flags(&self) -> CompileFlags {
        CompileFlags {
            repair: self.cfg.repair,
            strict_precision: self.cfg.strict_precision,
            target_wave: self.cfg.target_wave.map(|w| w.lanes()),
            ..CompileFlags::default()
        }
    }

    /// `vkCreateShaderModule` with the application's bytes.
    ///
    /// # Safety
    /// `info` is the application's valid create info, `bytes` its code, and
    /// `allocator` null or valid.
    pub unsafe fn create_shader_module(
        &self,
        info: &VkShaderModuleCreateInfo,
        bytes: &[u8],
        allocator: *const c_void,
        out: &mut Handle,
    ) -> VkResult {
        let kind = translate::classify(bytes);
        if !matches!(kind, SourceKind::Dxbc | SourceKind::Rdna2) {
            // SAFETY: forwards the application's own, valid arguments unchanged.
            let r = unsafe {
                (self.fns.create_shader_module)(self.shared.device.ptr(), info, allocator, out)
            };
            if r == VK_SUCCESS && kind == SourceKind::Spirv {
                let words: Vec<u32> = bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let m = Arc::new(Module {
                    fns: self.fns,
                    device: self.shared.device,
                    original: *out,
                    vs_outputs: translate::output_locations(&words),
                    ticket: None,
                    translated: OnceLock::new(),
                });
                lock(&self.modules).insert(*out, m);
                self.telemetry().module(ModuleOutcome::Passthrough);
            }
            return r;
        }
        let key = CacheKey::compute(
            bytes,
            Target::Spirv,
            &self.flags(),
            &self.caps,
            prism_cache::VERSION,
        );
        let ticket = self.shared.compiler.request(
            Job {
                key,
                kind: RecordKind::Spirv,
                source: bytes.to_vec(),
                label: format!("{kind:?} module {}", &key.to_hex()[..12]),
            },
            Priority::Visible,
        );
        let m = Arc::new(Module {
            fns: self.fns,
            device: self.shared.device,
            original: VK_NULL_HANDLE,
            vs_outputs: Vec::new(),
            ticket: Some(ticket),
            translated: OnceLock::new(),
        });
        // A heap address of ours can never equal a live driver handle.
        let handle = Arc::as_ptr(&m) as u64;
        lock(&self.modules).insert(handle, m);
        self.telemetry().module(ModuleOutcome::Translated);
        *out = handle;
        VK_SUCCESS
    }

    /// `vkDestroyShaderModule`: returns `true` if the layer owned the handle.
    /// The driver module is destroyed when no pending pipeline still needs it.
    pub fn destroy_shader_module(&self, h: Handle) -> bool {
        lock(&self.modules).remove(&h).is_some()
    }

    /// Records whether a descriptor-set layout matches the ubershader's set 0.
    pub fn record_set_layout(&self, h: Handle, bindings: &[VkDescriptorSetLayoutBinding]) {
        let has = |binding: u32, ty: u32| {
            bindings.iter().any(|b| {
                b.binding == binding
                    && b.descriptorType == ty
                    && b.descriptorCount >= 1
                    && b.stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT != 0
            })
        };
        let ok = (0..3).all(|b| has(b, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE))
            && has(3, VK_DESCRIPTOR_TYPE_SAMPLER);
        lock(&self.set_layouts).insert(h, ok);
    }

    /// Forgets a descriptor-set layout.
    pub fn forget_set_layout(&self, h: Handle) {
        lock(&self.set_layouts).remove(&h);
    }

    /// Records whether a pipeline layout follows the ubershader ABI.
    pub fn record_pipeline_layout(
        &self,
        h: Handle,
        set_layouts: &[Handle],
        ranges: &[VkPushConstantRange],
    ) {
        let set0 = set_layouts
            .first()
            .is_some_and(|s| lock(&self.set_layouts).get(s).copied().unwrap_or(false));
        let push = ranges.iter().any(|r| {
            r.stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT != 0 && r.offset == 0 && r.size >= 48
        });
        lock(&self.pipeline_layouts).insert(h, set0 && push);
    }

    /// Forgets a pipeline layout.
    pub fn forget_pipeline_layout(&self, h: Handle) {
        lock(&self.pipeline_layouts).remove(&h);
    }

    fn lookup(&self, stages: &[VkPipelineShaderStageCreateInfo]) -> Vec<Option<Arc<Module>>> {
        let map = lock(&self.modules);
        stages.iter().map(|s| map.get(&s.module).cloned()).collect()
    }

    /// The module to give the driver for a stage, waiting for translation if
    /// needed (`stalled` is set when it had to wait). `None` if translation failed.
    fn resolve_blocking(
        stage: &VkPipelineShaderStageCreateInfo,
        m: Option<&Arc<Module>>,
        stalled: &mut bool,
    ) -> Option<Handle> {
        let Some(m) = m else {
            return Some(stage.module);
        };
        if m.status() == ModuleStatus::Pending {
            *stalled = true;
            if let Some(t) = m.ticket() {
                t.wait(STALL_TIMEOUT);
            }
        }
        m.driver_module()
    }

    /// Whether a fallback pipeline can stand in for this create info.
    fn ubershader_eligible(
        &self,
        ci: &VkGraphicsPipelineCreateInfo,
        stages: &[VkPipelineShaderStageCreateInfo],
        modules: &[Option<Arc<Module>>],
    ) -> bool {
        if self.jobs.is_none() || self.ubershader == VK_NULL_HANDLE || stages.len() > MAX_STAGES {
            return false;
        }
        if !lock(&self.pipeline_layouts)
            .get(&ci.layout)
            .copied()
            .unwrap_or(false)
        {
            return false;
        }
        let mut has_fragment = false;
        for (s, m) in stages.iter().zip(modules) {
            if s.stage == VK_SHADER_STAGE_FRAGMENT_BIT {
                has_fragment = true;
                continue;
            }
            // Every other stage is bound as is, so it must be usable now.
            let Some(m) = m else { return false };
            if m.status() != ModuleStatus::Ready {
                return false;
            }
            if s.stage == VK_SHADER_STAGE_VERTEX_BIT
                && !(m.vs_outputs.contains(&0) && m.vs_outputs.contains(&1))
            {
                return false;
            }
        }
        has_fragment
    }

    /// One `VkGraphicsPipelineCreateInfo` (render thread).
    ///
    /// # Safety
    /// `ci` is a valid create info and `allocator` is null or valid.
    pub unsafe fn create_graphics(
        &self,
        cache: Handle,
        ci: &VkGraphicsPipelineCreateInfo,
        allocator: *const c_void,
        out: &mut Handle,
    ) -> VkResult {
        let start = Instant::now();
        let n = usize::try_from(ci.stageCount).unwrap_or(usize::MAX);
        let stages: Vec<VkPipelineShaderStageCreateInfo> = if ci.pStages.is_null() || n == 0 {
            Vec::new()
        } else {
            // SAFETY: valid usage: `pStages` holds `stageCount` stage create infos.
            unsafe { core::slice::from_raw_parts(ci.pStages, n) }.to_vec()
        };
        let modules = self.lookup(&stages);
        let mut base = *ci;
        base.flags &= !VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        base.basePipelineHandle = VK_NULL_HANDLE;
        base.basePipelineIndex = -1;

        if self.ubershader_eligible(ci, &stages, &modules) {
            // Every non-fragment stage of a layer-owned module must resolve to a driver
            // module: the layer's own handle is a heap address, never a driver object, and
            // must not reach the driver. If one cannot be created, take the synchronous path.
            let fb_stages: Option<Vec<VkPipelineShaderStageCreateInfo>> = stages
                .iter()
                .zip(&modules)
                .map(|(s, m)| {
                    let mut s = *s;
                    if s.stage == VK_SHADER_STAGE_FRAGMENT_BIT {
                        s.module = self.ubershader;
                        s.pName = c"main".as_ptr();
                        s.pSpecializationInfo = ptr::null();
                    } else if let Some(m) = m {
                        s.module = m.driver_module()?;
                    }
                    Some(s)
                })
                .collect();
            // SAFETY: the caller guarantees `ci` is valid.
            let snapshot = unsafe { GraphicsSnapshot::capture(ci) };
            if let (Ok(snapshot), Some(fb_stages)) = (snapshot, fb_stages) {
                let mut fb = base;
                fb.pStages = fb_stages.as_ptr();
                let mut fallback = VK_NULL_HANDLE;
                // SAFETY: `fb` is the application's valid create info with its stage
                // array replaced by `fb_stages` (alive for the call) whose fragment
                // stage names the layer's verified ubershader module.
                let r = unsafe {
                    (self.fns.create_graphics_pipelines)(
                        self.shared.device.ptr(),
                        cache,
                        1,
                        &fb,
                        allocator,
                        &mut fallback,
                    )
                };
                if r == VK_SUCCESS {
                    if let Some(slot) = self
                        .proxies()
                        .claim(fallback, VK_PIPELINE_BIND_POINT_GRAPHICS)
                    {
                        let job = PipelineJob {
                            slot,
                            snapshot,
                            modules,
                            bumped: false,
                        };
                        if let Some(tx) = &self.jobs {
                            if let Err(e) = tx.send(job) {
                                // Scheduler gone (shutdown): keep the fallback for good.
                                let job = e.0;
                                if let Some(s) = self.proxies().slot(job.slot) {
                                    s.fail();
                                }
                                self.proxies().release(job.slot);
                            }
                        }
                        *out = self.proxies().handle(slot);
                        self.telemetry().pipeline(PipelineOutcome::Fallback);
                        self.telemetry().dispatch(elapsed_ns(start));
                        return VK_SUCCESS;
                    }
                    // Table full: fall through to the synchronous path.
                    self.shared.destroy_pipeline(fallback);
                }
            }
        }

        let mut stalled = false;
        let mut real = stages.clone();
        for (s, m) in real.iter_mut().zip(&modules) {
            match Self::resolve_blocking(s, m.as_ref(), &mut stalled) {
                Some(h) => s.module = h,
                None => {
                    *out = VK_NULL_HANDLE;
                    return VK_ERROR_UNKNOWN;
                }
            }
        }
        let mut direct = base;
        if !real.is_empty() {
            direct.pStages = real.as_ptr();
        }
        // SAFETY: the application's valid create info with only the stage modules
        // substituted by driver modules (array alive for the call).
        let r = unsafe {
            (self.fns.create_graphics_pipelines)(
                self.shared.device.ptr(),
                cache,
                1,
                &direct,
                allocator,
                out,
            )
        };
        self.telemetry().pipeline(if stalled {
            PipelineOutcome::Stalled
        } else {
            PipelineOutcome::Direct
        });
        self.telemetry().dispatch(elapsed_ns(start));
        r
    }

    /// One `VkComputePipelineCreateInfo` (no fallback exists for compute).
    ///
    /// # Safety
    /// `ci` is a valid create info and `allocator` is null or valid.
    pub unsafe fn create_compute(
        &self,
        cache: Handle,
        ci: &VkComputePipelineCreateInfo,
        allocator: *const c_void,
        out: &mut Handle,
    ) -> VkResult {
        let start = Instant::now();
        let m = lock(&self.modules).get(&ci.stage.module).cloned();
        let mut stalled = false;
        let Some(module) = Self::resolve_blocking(&ci.stage, m.as_ref(), &mut stalled) else {
            *out = VK_NULL_HANDLE;
            return VK_ERROR_UNKNOWN;
        };
        let mut c = *ci;
        c.stage.module = module;
        c.flags &= !VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        c.basePipelineHandle = VK_NULL_HANDLE;
        c.basePipelineIndex = -1;
        // SAFETY: the application's valid create info with the module substituted.
        let r = unsafe {
            (self.fns.create_compute_pipelines)(
                self.shared.device.ptr(),
                cache,
                1,
                &c,
                allocator,
                out,
            )
        };
        self.telemetry().pipeline(if stalled {
            PipelineOutcome::Stalled
        } else {
            PipelineOutcome::Direct
        });
        self.telemetry().dispatch(elapsed_ns(start));
        r
    }

    /// `vkDestroyPipeline`: returns `true` if `h` was a proxy (and is now destroyed).
    pub fn destroy_proxy(&self, h: Handle) -> bool {
        let Some((index, _)) = self.proxies().get(h) else {
            return false;
        };
        if let Some(r) = self.proxies().retire(index) {
            self.shared.destroy_pipeline(r.fallback);
            if let Some(s) = r.specialized {
                self.shared.destroy_pipeline(s);
            }
        }
        true
    }

    /// Waits until no specialization work is pending (tests and tools).
    pub fn drain(&self, timeout: Duration) -> bool {
        let start = Instant::now();
        loop {
            let s = self.telemetry().snapshot();
            if s.pending_swaps() == 0 {
                return true;
            }
            if start.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // Stop the scheduler (it drops pending jobs) and the workers.
        self.jobs = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        self.reporter = None;
        lock(&self.modules).clear();
        if self.ubershader != VK_NULL_HANDLE {
            // SAFETY: the ubershader module was created by this layer on this device,
            // and every pipeline job that could reference it has been joined.
            unsafe {
                (self.fns.destroy_shader_module)(
                    self.shared.device.ptr(),
                    self.ubershader,
                    ptr::null(),
                );
            };
        }
    }
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Background scheduler: holds jobs until their modules are translated,
/// promotes the ones the render thread is drawing with the fallback, and
/// hands ready jobs to the workers (drawn ones first).
fn schedule(shared: &Shared, rx: &Receiver<PipelineJob>, ready: &Sender<PipelineJob>) {
    let mut pending: Vec<PipelineJob> = Vec::new();
    let mut last_metrics = Instant::now();
    loop {
        let wait = if pending.is_empty() {
            Duration::from_millis(50)
        } else {
            Duration::from_millis(1)
        };
        match rx.recv_timeout(wait) {
            Ok(job) => pending.push(job),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        while let Ok(job) = rx.try_recv() {
            pending.push(job);
        }
        // In place: no reallocation per tick (the scan runs every millisecond).
        let mut now_ready: Vec<PipelineJob> = Vec::new();
        let mut i = 0;
        while let Some(job) = pending.get_mut(i) {
            if shared.proxies.retired(job.slot) {
                let job = pending.swap_remove(i);
                shared.proxies.release(job.slot);
                continue;
            }
            let wanted = shared
                .proxies
                .slot(job.slot)
                .is_some_and(crate::proxy::Slot::wanted);
            if wanted && !job.bumped {
                for t in job.modules.iter().flatten().filter_map(|m| m.ticket()) {
                    shared.compiler.bump(t, Priority::ActiveFrame);
                }
                job.bumped = true;
            }
            if job.ready() {
                now_ready.push(pending.swap_remove(i));
            } else {
                i += 1;
            }
        }
        // Drawn-with-fallback pipelines first.
        now_ready.sort_by_key(|j| !j.bumped);
        for job in now_ready {
            if let Err(e) = ready.send(job) {
                shared.proxies.release(e.0.slot);
            }
        }
        if last_metrics.elapsed() >= Duration::from_millis(5) {
            shared.mirror_metrics(pending.len());
            last_metrics = Instant::now();
        }
    }
    for job in pending {
        if let Some(s) = shared.proxies.slot(job.slot) {
            s.fail();
        }
        shared.proxies.release(job.slot);
    }
}

/// Lock-free registry of devices by dispatch key (render-thread lookups).
pub mod registry {
    use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

    use super::Device;

    const MAX_DEVICES: usize = 32;

    struct Entry {
        key: AtomicUsize,
        device: AtomicPtr<Device>,
    }

    #[allow(clippy::declare_interior_mutable_const)] // array initialiser only
    const EMPTY: Entry = Entry {
        key: AtomicUsize::new(0),
        device: AtomicPtr::new(core::ptr::null_mut()),
    };
    static DEVICES: [Entry; MAX_DEVICES] = [EMPTY; MAX_DEVICES];

    /// Registers a device; returns it back if the registry is full.
    ///
    /// # Errors
    /// The device, when all slots are taken.
    pub fn insert(device: Box<Device>) -> Result<(), Box<Device>> {
        let key = device.key;
        for e in &DEVICES {
            // AcqRel/Acquire: claiming the slot must not be reordered with the pointer store.
            if e.key
                .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                // Release: publishes the fully constructed device to `get`'s Acquire load.
                e.device.store(Box::into_raw(device), Ordering::Release);
                return Ok(());
            }
        }
        Err(device)
    }

    /// The device with dispatch key `key` (O(MAX_DEVICES), no lock, no allocation).
    #[must_use]
    pub fn get(key: usize) -> Option<&'static Device> {
        for e in &DEVICES {
            // Acquire: pairs with `insert`'s Release stores.
            if e.key.load(Ordering::Acquire) == key {
                let p = e.device.load(Ordering::Acquire);
                if p.is_null() {
                    return None;
                }
                // SAFETY: `p` came from `Box::into_raw` in `insert` and is only freed by
                // `remove`, which the application may call only once every other use of
                // the device has finished (VK-1.3 external synchronization of vkDestroyDevice).
                return Some(unsafe { &*p });
            }
        }
        None
    }

    /// Unregisters a device and returns ownership of it.
    pub fn remove(key: usize) -> Option<Box<Device>> {
        for e in &DEVICES {
            // Acquire: pairs with `insert`.
            if e.key.load(Ordering::Acquire) == key {
                // AcqRel: takes the pointer exactly once.
                let p = e.device.swap(core::ptr::null_mut(), Ordering::AcqRel);
                // Release: the slot may be reused after the pointer is cleared.
                e.key.store(0, Ordering::Release);
                if p.is_null() {
                    return None;
                }
                // SAFETY: `p` came from `Box::into_raw` in `insert` and the swap above
                // guarantees no other `remove` obtains it.
                return Some(unsafe { Box::from_raw(p) });
            }
        }
        None
    }
}
