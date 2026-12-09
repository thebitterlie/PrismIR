// SPDX-License-Identifier: GPL-3.0-or-later
//! Asynchronous background compilation with priorities and fallback swap-in
//! (`ARCHITECTURE.md` §9.2).
//!
//! * [`AsyncCompiler::request`] enqueues a pipeline; the returned [`Ticket`]
//!   is polled by the render thread with [`Ticket::state`] / [`Ticket::current`]:
//!   an atomic load plus a `OnceLock` read — no lock, no allocation. Until the
//!   specialized module is ready, `current` hands out the fallback (the
//!   ubershader), so a draw never waits for the compiler.
//! * Workers pop the highest-priority job (`ActiveFrame` > `Visible` >
//!   `Prefetch`, FIFO within a class), consult the `.psoc` store first, and
//!   compile and store on a miss. A corrupt cache entry is recompiled.
//! * [`Metrics`] reports queue depth, completions, cache hits/corruptions,
//!   failures and compile latency.
//!
//! Submission takes a short mutex on the queue; that is pipeline-creation
//! time, not the per-draw path. A lock-free MPMC ring replaces it in
//! Milestone 6 together with the layer's allocation-free hot path.

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::key::CacheKey;
use crate::store::{Lookup, PsocStore, RecordKind};

/// Scheduling class of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Priority {
    /// Speculative (`prism prewarm`, level streaming).
    Prefetch = 0,
    /// Visible soon (e.g. inside the view frustum margin).
    Visible = 1,
    /// Drawn this frame with the fallback ubershader.
    ActiveFrame = 2,
}

/// One compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    /// Content key.
    pub key: CacheKey,
    /// What the payload will be.
    pub kind: RecordKind,
    /// Source bytecode.
    pub source: Vec<u8>,
    /// Human-readable label for diagnostics.
    pub label: String,
}

/// The compile function run on worker threads.
pub type CompileFn = dyn Fn(&Job) -> Result<Vec<u8>, String> + Send + Sync;

/// Checks a payload read from the `.psoc` store before it is handed out.
///
/// The store's hashes only detect accidental damage: whoever can write the
/// file can also rewrite a record's hash. The validator is the trust check
/// (e.g. the SPIR-V verifier); a rejected payload is recompiled.
pub type ValidateFn = dyn Fn(&Job, &[u8]) -> bool + Send + Sync;

/// State of a ticket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TicketState {
    /// Waiting in the queue.
    Queued,
    /// A worker is on it.
    Compiling,
    /// The specialized module is available.
    Ready,
    /// Compilation failed; the fallback stays in use.
    Failed,
}

const QUEUED: u8 = 0;
const COMPILING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

#[derive(Debug)]
struct Slot {
    state: AtomicU8,
    priority: AtomicU8,
    from_cache: AtomicBool,
    result: OnceLock<Result<Arc<Vec<u8>>, String>>,
}

/// Render-thread handle to one pipeline.
#[derive(Clone, Debug)]
pub struct Ticket(Arc<Slot>);

impl Ticket {
    /// Current state (lock-free).
    #[must_use]
    pub fn state(&self) -> TicketState {
        // Acquire pairs with the worker's Release store so `result` is visible once READY is seen.
        match self.0.state.load(Ordering::Acquire) {
            QUEUED => TicketState::Queued,
            COMPILING => TicketState::Compiling,
            READY => TicketState::Ready,
            _ => TicketState::Failed,
        }
    }

    /// The specialized module, once ready.
    #[must_use]
    pub fn module(&self) -> Option<&Arc<Vec<u8>>> {
        if self.state() != TicketState::Ready {
            return None;
        }
        self.0.result.get().and_then(|r| r.as_ref().ok())
    }

    /// The module to bind now: the specialized one when ready, otherwise `fallback`.
    #[must_use]
    pub fn current<'a>(&'a self, fallback: &'a Arc<Vec<u8>>) -> &'a Arc<Vec<u8>> {
        self.module().unwrap_or(fallback)
    }

    /// The compile error, if compilation failed.
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.0
            .result
            .get()
            .and_then(|r| r.as_ref().err())
            .map(String::as_str)
    }

    /// `true` if the module came from the `.psoc` store.
    #[must_use]
    pub fn from_cache(&self) -> bool {
        // Relaxed: informational flag written before the Release store of the state.
        self.0.from_cache.load(Ordering::Relaxed)
    }

    /// Blocks until the ticket leaves the queue/compiling states or `timeout` elapses (tools and tests only).
    pub fn wait(&self, timeout: Duration) -> TicketState {
        let start = Instant::now();
        loop {
            let s = self.state();
            if matches!(s, TicketState::Ready | TicketState::Failed) || start.elapsed() >= timeout {
                return s;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Counters (all monotonic except the queue depth).
#[derive(Debug, Default)]
pub struct Metrics {
    queue_depth: AtomicUsize,
    in_flight: AtomicUsize,
    completed: AtomicU64,
    cache_hits: AtomicU64,
    cache_corrupt: AtomicU64,
    failures: AtomicU64,
    compile_us_total: AtomicU64,
    compile_us_max: AtomicU64,
    compiles: AtomicU64,
}

/// A consistent-enough copy of the counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetricsSnapshot {
    /// Jobs waiting.
    pub queue_depth: usize,
    /// Jobs being processed.
    pub in_flight: usize,
    /// Tickets finished (ready or failed).
    pub completed: u64,
    /// Served from the `.psoc` store.
    pub cache_hits: u64,
    /// Cache entries that failed verification and were recompiled.
    pub cache_corrupt: u64,
    /// Failed compilations.
    pub failures: u64,
    /// Compilations actually run.
    pub compiles: u64,
    /// Mean compile latency in microseconds.
    pub mean_compile_us: u64,
    /// Worst compile latency in microseconds.
    pub max_compile_us: u64,
}

impl Metrics {
    fn snapshot(&self) -> MetricsSnapshot {
        // Relaxed throughout: these are statistics; no other memory depends on them.
        let compiles = self.compiles.load(Ordering::Relaxed);
        MetricsSnapshot {
            queue_depth: self.queue_depth.load(Ordering::Relaxed),
            in_flight: self.in_flight.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_corrupt: self.cache_corrupt.load(Ordering::Relaxed),
            failures: self.failures.load(Ordering::Relaxed),
            compiles,
            mean_compile_us: self
                .compile_us_total
                .load(Ordering::Relaxed)
                .checked_div(compiles)
                .unwrap_or(0),
            max_compile_us: self.compile_us_max.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug)]
struct QItem {
    priority: u8,
    seq: u64,
    ticket: Ticket,
    job: Arc<Job>,
}

impl PartialEq for QItem {
    fn eq(&self, o: &Self) -> bool {
        self.priority == o.priority && self.seq == o.seq
    }
}
impl Eq for QItem {}
impl PartialOrd for QItem {
    fn partial_cmp(&self, o: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(o))
    }
}
impl Ord for QItem {
    fn cmp(&self, o: &Self) -> CmpOrdering {
        // Higher priority first; older (smaller seq) first within a priority.
        self.priority
            .cmp(&o.priority)
            .then_with(|| o.seq.cmp(&self.seq))
    }
}

#[derive(Default)]
struct Queue {
    heap: BinaryHeap<QItem>,
    seq: u64,
    tickets: BTreeMap<CacheKey, (Ticket, Arc<Job>)>,
}

struct Shared {
    queue: Mutex<Queue>,
    cv: Condvar,
    store: Option<Mutex<PsocStore>>,
    compile: Arc<CompileFn>,
    validate: Option<Arc<ValidateFn>>,
    metrics: Metrics,
    shutdown: AtomicBool,
}

/// The background compiler.
pub struct AsyncCompiler {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl core::fmt::Debug for AsyncCompiler {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AsyncCompiler")
            .field("workers", &self.workers.len())
            .field("metrics", &self.shared.metrics.snapshot())
            .finish()
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    // A panicking compile function must not take the whole cache down: recover the guard.
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl AsyncCompiler {
    /// Starts `workers` threads (at least one). Cached payloads are only
    /// checked for their record kind; see [`Self::with_validator`].
    #[must_use]
    pub fn new(workers: usize, store: Option<PsocStore>, compile: Arc<CompileFn>) -> Self {
        Self::build(workers, store, compile, None)
    }

    /// Like [`Self::new`], but every payload served from the `.psoc` store must
    /// also pass `validate`; a rejected one counts as corrupt and is recompiled.
    #[must_use]
    pub fn with_validator(
        workers: usize,
        store: Option<PsocStore>,
        compile: Arc<CompileFn>,
        validate: Arc<ValidateFn>,
    ) -> Self {
        Self::build(workers, store, compile, Some(validate))
    }

    fn build(
        workers: usize,
        store: Option<PsocStore>,
        compile: Arc<CompileFn>,
        validate: Option<Arc<ValidateFn>>,
    ) -> Self {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue::default()),
            cv: Condvar::new(),
            store: store.map(Mutex::new),
            compile,
            validate,
            metrics: Metrics::default(),
            shutdown: AtomicBool::new(false),
        });
        let workers = (0..workers.max(1))
            .map(|n| {
                let s = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("prism-compile-{n}"))
                    .spawn(move || worker(&s))
                    .unwrap_or_else(|e| panic!("cannot spawn compile worker: {e}"))
            })
            .collect();
        Self { shared, workers }
    }

    /// Requests `job` at `priority`; repeated requests for one key share a ticket and may raise its priority.
    pub fn request(&self, job: Job, priority: Priority) -> Ticket {
        let mut q = lock(&self.shared.queue);
        if let Some((t, j)) = q.tickets.get(&job.key).cloned() {
            drop(q);
            self.promote(&t, &j, priority);
            return t;
        }
        let ticket = Ticket(Arc::new(Slot {
            state: AtomicU8::new(QUEUED),
            priority: AtomicU8::new(priority as u8),
            from_cache: AtomicBool::new(false),
            result: OnceLock::new(),
        }));
        let job = Arc::new(job);
        q.seq += 1;
        let seq = q.seq;
        q.tickets
            .insert(job.key, (ticket.clone(), Arc::clone(&job)));
        q.heap.push(QItem {
            priority: priority as u8,
            seq,
            ticket: ticket.clone(),
            job,
        });
        // Relaxed: statistics only.
        self.shared
            .metrics
            .queue_depth
            .fetch_add(1, Ordering::Relaxed);
        drop(q);
        self.shared.cv.notify_one();
        ticket
    }

    fn promote(&self, t: &Ticket, job: &Arc<Job>, priority: Priority) {
        // Relaxed: the priority byte is only a hint; queue order is decided under the queue mutex.
        let old = t.0.priority.fetch_max(priority as u8, Ordering::Relaxed);
        if old >= priority as u8 || t.state() != TicketState::Queued {
            return;
        }
        let mut q = lock(&self.shared.queue);
        q.seq += 1;
        let seq = q.seq;
        // The stale lower-priority copy is skipped by workers once this one is taken.
        q.heap.push(QItem {
            priority: priority as u8,
            seq,
            ticket: t.clone(),
            job: Arc::clone(job),
        });
        drop(q);
        self.shared.cv.notify_one();
    }

    /// Raises the priority of an existing ticket (e.g. its material became visible).
    pub fn bump(&self, t: &Ticket, priority: Priority) {
        let job = lock(&self.shared.queue)
            .tickets
            .values()
            .find(|(x, _)| Arc::ptr_eq(&x.0, &t.0))
            .map(|(_, j)| Arc::clone(j));
        if let Some(j) = job {
            self.promote(t, &j, priority);
        }
    }

    /// Counter snapshot.
    #[must_use]
    pub fn metrics(&self) -> MetricsSnapshot {
        self.shared.metrics.snapshot()
    }

    /// Waits until no job is queued or running, or `timeout` elapses. Returns `true` when idle.
    pub fn drain(&self, timeout: Duration) -> bool {
        let start = Instant::now();
        loop {
            let m = self.metrics();
            if m.queue_depth == 0 && m.in_flight == 0 {
                return true;
            }
            if start.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for AsyncCompiler {
    fn drop(&mut self) {
        // SeqCst: the flag must be seen by workers waking from the condition variable.
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.cv.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn finish(s: &Shared, t: &Ticket, result: Result<Arc<Vec<u8>>, String>) {
    let ok = result.is_ok();
    let _ = t.0.result.set(result);
    // Release publishes `result` to render threads that observe the new state with Acquire.
    t.0.state
        .store(if ok { READY } else { FAILED }, Ordering::Release);
    // Relaxed: statistics only.
    s.metrics.completed.fetch_add(1, Ordering::Relaxed);
    if !ok {
        s.metrics.failures.fetch_add(1, Ordering::Relaxed);
    }
}

/// Whether a payload from the store may be served for `job`.
fn trusted(s: &Shared, job: &Job, kind: RecordKind, data: &[u8]) -> bool {
    if kind != job.kind {
        return false;
    }
    s.validate.as_ref().is_none_or(|v| {
        // A panicking validator rejects the payload instead of killing the worker.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| v(job, data))).unwrap_or(false)
    })
}

fn worker(s: &Shared) {
    loop {
        let item = {
            let mut q = lock(&s.queue);
            loop {
                if s.shutdown.load(Ordering::SeqCst) {
                    return;
                }
                if let Some(item) = q.heap.pop() {
                    // Skip superseded duplicates (a promoted ticket is queued twice).
                    if item
                        .ticket
                        .0
                        .state
                        .compare_exchange(QUEUED, COMPILING, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        s.metrics.queue_depth.fetch_sub(1, Ordering::Relaxed);
                        s.metrics.in_flight.fetch_add(1, Ordering::Relaxed);
                        break item;
                    }
                    continue;
                }
                q = s.cv.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let job = &item.job;
        let mut cached = None;
        if let Some(store) = &s.store {
            match lock(store).get(&job.key) {
                Ok(Lookup::Hit(kind, data)) if trusted(s, job, kind, &data) => cached = Some(data),
                // Wrong kind or rejected by the validator: as untrustworthy as a bad hash.
                Ok(Lookup::Hit(..) | Lookup::Corrupt) => {
                    s.metrics.cache_corrupt.fetch_add(1, Ordering::Relaxed);
                }
                Ok(Lookup::Miss) | Err(_) => {}
            }
        }
        let result = if let Some(data) = cached {
            item.ticket.0.from_cache.store(true, Ordering::Relaxed);
            s.metrics.cache_hits.fetch_add(1, Ordering::Relaxed);
            Ok(Arc::new(data))
        } else {
            let start = Instant::now();
            let compiled =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (s.compile)(job)))
                    .unwrap_or_else(|_| Err("compile function panicked".into()));
            let us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
            s.metrics.compiles.fetch_add(1, Ordering::Relaxed);
            s.metrics.compile_us_total.fetch_add(us, Ordering::Relaxed);
            s.metrics.compile_us_max.fetch_max(us, Ordering::Relaxed);
            if let (Ok(bytes), Some(store)) = (&compiled, &s.store) {
                // A failed write only costs a recompile next time.
                let _ = lock(store).put(&job.key, job.kind, bytes);
            }
            compiled.map(Arc::new)
        };
        finish(s, &item.ticket, result);
        s.metrics.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}
