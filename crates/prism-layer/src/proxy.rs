// SPDX-License-Identifier: GPL-3.0-or-later
//! Proxy pipelines: the lock-free render-thread side of the ubershader swap.
//!
//! A pipeline created behind the ubershader is returned to the application
//! as a *proxy handle*: the address of a [`Slot`] in a table allocated once
//! per device. `vkCmdBindPipeline` resolves a proxy with a range check and one
//! `Acquire` load of the slot's active handle — no lock, no allocation, O(1) — and
//! binds whatever is current: the fallback until the worker publishes the
//! specialized pipeline with a `Release` store, the specialized one after.
//!
//! Both driver pipelines stay alive until the application destroys the proxy,
//! so a command buffer recorded with the fallback stays valid after the swap.
//!
//! Lifetime: a slot has two references while a background job is pending (the
//! application's and the job's) and one otherwise; whoever drops the last
//! reference returns the slot to the free list.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

use crate::vk::{Handle, VK_NULL_HANDLE};

/// Slot is unused.
pub const FREE: u8 = 0;
/// Fallback bound; specialization pending.
pub const FALLBACK: u8 = 1;
/// Specialized pipeline published.
pub const SPECIALIZED: u8 = 2;
/// Specialization failed; the fallback stays.
pub const FAILED: u8 = 3;
/// Destroyed by the application; waiting for its job to finish.
pub const RETIRED: u8 = 4;

/// One proxy pipeline.
#[derive(Debug)]
pub struct Slot {
    state: AtomicU8,
    refs: AtomicU32,
    /// The handle `vkCmdBindPipeline` binds.
    active: AtomicU64,
    fallback: AtomicU64,
    specialized: AtomicU64,
    /// Bound at least once while still on the fallback (promotes its compile).
    wanted: AtomicBool,
    bind_point: AtomicU32,
}

impl Slot {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(FREE),
            refs: AtomicU32::new(0),
            active: AtomicU64::new(VK_NULL_HANDLE),
            fallback: AtomicU64::new(VK_NULL_HANDLE),
            specialized: AtomicU64::new(VK_NULL_HANDLE),
            wanted: AtomicBool::new(false),
            bind_point: AtomicU32::new(0),
        }
    }

    /// Current state.
    #[must_use]
    pub fn state(&self) -> u8 {
        // Acquire: pairs with the Release in `publish`, so `active` is current once SPECIALIZED is seen.
        self.state.load(Ordering::Acquire)
    }

    /// The pipeline to bind now and whether it is the fallback (render thread).
    #[must_use]
    pub fn resolve(&self) -> (Handle, bool) {
        // Acquire: pairs with the Release store in `publish`.
        let h = self.active.load(Ordering::Acquire);
        let fallback = self.state() == FALLBACK;
        if fallback {
            // Relaxed: a scheduling hint read by the background scheduler; no data depends on it.
            self.wanted.store(true, Ordering::Relaxed);
        }
        (h, fallback)
    }

    /// Whether the render thread has bound this proxy while it was on the fallback.
    #[must_use]
    pub fn wanted(&self) -> bool {
        // Relaxed: scheduling hint only.
        self.wanted.load(Ordering::Relaxed)
    }

    /// Bind point recorded at creation.
    #[must_use]
    pub fn bind_point(&self) -> u32 {
        // Relaxed: written before the handle is returned to the application, which
        // synchronises with the render thread through its own command recording.
        self.bind_point.load(Ordering::Relaxed)
    }

    /// Publishes the specialized pipeline. Returns `false` (and publishes
    /// nothing) if the application destroyed the proxy meanwhile; the caller
    /// then owns `specialized` and must destroy it.
    pub fn publish(&self, specialized: Handle) -> bool {
        // Relaxed: ordered before the state CAS below, whose Release publishes it.
        self.specialized.store(specialized, Ordering::Relaxed);
        // Release: makes the specialized handle visible to binders that Acquire it.
        self.active.store(specialized, Ordering::Release);
        // AcqRel: Release publishes the handle; Acquire observes a concurrent RETIRED.
        self.state
            .compare_exchange(FALLBACK, SPECIALIZED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Marks the specialization as failed (the fallback stays bound).
    pub fn fail(&self) {
        // AcqRel/Acquire: see `publish`; failure only changes the state word.
        let _ = self
            .state
            .compare_exchange(FALLBACK, FAILED, Ordering::AcqRel, Ordering::Acquire);
    }
}

/// What the application's `vkDestroyPipeline` must destroy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Retired {
    /// Fallback pipeline.
    pub fallback: Handle,
    /// Specialized pipeline, if it was published.
    pub specialized: Option<Handle>,
}

/// Fixed-size proxy table.
#[derive(Debug)]
pub struct ProxyTable {
    slots: Box<[Slot]>,
    next: AtomicU32,
    free: Mutex<Vec<u32>>,
}

impl ProxyTable {
    /// A table with `capacity` slots (allocated now, never resized).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.clamp(1, u32::MAX as usize);
        Self {
            slots: (0..capacity).map(|_| Slot::new()).collect(),
            next: AtomicU32::new(0),
            free: Mutex::new(Vec::new()),
        }
    }

    fn base(&self) -> u64 {
        self.slots.as_ptr() as u64
    }

    fn stride() -> u64 {
        core::mem::size_of::<Slot>() as u64
    }

    /// Proxy handle of slot `index`.
    #[must_use]
    pub fn handle(&self, index: u32) -> Handle {
        self.base() + u64::from(index) * Self::stride()
    }

    /// The slot a proxy handle names, if `h` is one of this table's handles (O(1)).
    #[must_use]
    pub fn get(&self, h: Handle) -> Option<(u32, &Slot)> {
        let off = h.checked_sub(self.base())?;
        if off % Self::stride() != 0 {
            return None;
        }
        let index = u32::try_from(off / Self::stride()).ok()?;
        let slot = self.slots.get(usize::try_from(index).ok()?)?;
        (slot.state() != FREE).then_some((index, slot))
    }

    /// Slot by index.
    #[must_use]
    pub fn slot(&self, index: u32) -> Option<&Slot> {
        self.slots.get(usize::try_from(index).ok()?)
    }

    /// Claims a slot for a new proxy whose `fallback` is bound until a job
    /// publishes the specialized pipeline. Returns the slot index, or `None`
    /// when the table is full.
    pub fn claim(&self, fallback: Handle, bind_point: u32) -> Option<u32> {
        // Relaxed: the counter only hands out distinct indices; slot contents
        // are published by the Release store of the state below.
        let fresh = self.next.fetch_add(1, Ordering::Relaxed);
        let index = if usize::try_from(fresh).is_ok_and(|i| i < self.slots.len()) {
            fresh
        } else {
            // Keep the counter from wrapping back into the fresh range.
            // Relaxed: same reasoning as above.
            self.next.store(
                u32::try_from(self.slots.len()).unwrap_or(u32::MAX),
                Ordering::Relaxed,
            );
            self.free
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .pop()?
        };
        let slot = self.slot(index)?;
        // Relaxed: all of these are published by the Release store of the state.
        slot.refs.store(2, Ordering::Relaxed);
        slot.fallback.store(fallback, Ordering::Relaxed);
        slot.specialized.store(VK_NULL_HANDLE, Ordering::Relaxed);
        slot.active.store(fallback, Ordering::Relaxed);
        slot.wanted.store(false, Ordering::Relaxed);
        slot.bind_point.store(bind_point, Ordering::Relaxed);
        // Release: publishes the fields above to any thread that Acquires the state.
        slot.state.store(FALLBACK, Ordering::Release);
        Some(index)
    }

    /// The application destroyed proxy `index`: returns the driver pipelines
    /// it may destroy now (the specialized one only if it was published).
    pub fn retire(&self, index: u32) -> Option<Retired> {
        let slot = self.slot(index)?;
        // AcqRel: Acquire sees a published specialized handle; Release orders the retirement.
        let prev = slot.state.swap(RETIRED, Ordering::AcqRel);
        if prev == FREE || prev == RETIRED {
            return None;
        }
        // Relaxed: ordered by the AcqRel swap above.
        let fallback = slot.fallback.load(Ordering::Relaxed);
        let specialized = (prev == SPECIALIZED).then(|| slot.specialized.load(Ordering::Relaxed));
        self.release(index);
        Some(Retired {
            fallback,
            specialized,
        })
    }

    /// Whether the application destroyed proxy `index` (the job should stop).
    #[must_use]
    pub fn retired(&self, index: u32) -> bool {
        self.slot(index).is_none_or(|s| s.state() == RETIRED)
    }

    /// Drops one reference; the last one frees the slot.
    pub fn release(&self, index: u32) {
        let Some(slot) = self.slot(index) else { return };
        // AcqRel: the final decrement must see every other holder's writes before reuse.
        if slot.refs.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Release: the slot is reusable once FREE is observed.
            slot.state.store(FREE, Ordering::Release);
            self.free
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(index);
        }
    }

    /// Number of slots.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claim_publish_retire_and_reuse() {
        let t = ProxyTable::new(2);
        let a = t.claim(10, 0).unwrap();
        let ha = t.handle(a);
        let (ia, sa) = t.get(ha).unwrap();
        assert_eq!(ia, a);
        assert_eq!(sa.resolve(), (10, true));
        assert!(sa.wanted());
        assert!(sa.publish(20));
        assert_eq!(sa.resolve(), (20, false));
        t.release(a); // job done
        assert_eq!(
            t.retire(a),
            Some(Retired {
                fallback: 10,
                specialized: Some(20)
            })
        );
        assert!(t.get(ha).is_none(), "freed");
        assert!(t.get(ha + 1).is_none() && t.get(7).is_none());
        let b = t.claim(30, 1).unwrap();
        let c = t.claim(40, 0).unwrap();
        assert_ne!(b, c);
        assert_eq!(t.claim(50, 0), None, "full");
        // Destroyed before the job finished: the job's publish fails and the slot frees on release.
        assert_eq!(
            t.retire(b),
            Some(Retired {
                fallback: 30,
                specialized: None
            })
        );
        assert!(t.retired(b));
        assert!(!t.slot(b).unwrap().publish(31));
        t.release(b);
        assert!(t.claim(60, 0).is_some(), "reused");
    }
}
