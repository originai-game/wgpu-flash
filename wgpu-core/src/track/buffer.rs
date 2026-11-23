//! Buffer trackers (wgpu-flash: stateless).
//!
//! A buffer has one *home* state, all the read states its usage allows
//! ([`home`]), and it is in that state between commands. A command that
//! uses it otherwise moves it out of home ([`BufferTracker::set_single`]),
//! and [`BufferTracker::home_all`] brings everything it moved back once the
//! command (or pass) is done. So a tracker only knows the few buffers out of
//! home right now: there is no per-buffer state to look up, merge or fix up
//! at submission, and encoders can be submitted in any order.

use alloc::{
    sync::{Arc, Weak},
    vec::{Drain, Vec},
};

use hal::BufferBarrier;
use wgt::{BufferUsages, BufferUses};

use super::{PendingTransition, TrackerIndex};
use crate::resource::RawResourceAccess as _;
use crate::{
    resource::{Buffer, Trackable},
    snatch::SnatchGuard,
    track::{skip_barrier, ResourceUsageCompatibilityError, ResourceUses},
};

impl ResourceUses for BufferUses {
    const EXCLUSIVE: Self = Self::EXCLUSIVE;

    type Selector = ();
}

/// The state a buffer with `usage` is in between commands: every read state
/// its usage allows, or its mapping's for a mappable buffer.
pub(crate) fn home(usage: BufferUsages) -> BufferUses {
    if usage.contains(BufferUsages::MAP_READ) {
        return BufferUses::MAP_READ;
    }
    if usage.contains(BufferUsages::MAP_WRITE) {
        return BufferUses::MAP_WRITE;
    }
    let mut s = BufferUses::empty();
    for (u, st) in [
        (BufferUsages::COPY_SRC, BufferUses::COPY_SRC),
        (BufferUsages::VERTEX, BufferUses::VERTEX),
        (BufferUsages::INDEX, BufferUses::INDEX),
        (BufferUsages::UNIFORM, BufferUses::UNIFORM),
        (BufferUsages::STORAGE, BufferUses::STORAGE_READ_ONLY),
        (BufferUsages::INDIRECT, BufferUses::INDIRECT),
    ] {
        if usage.contains(u) {
            s |= st;
        }
    }
    if s.is_empty() {
        BufferUses::COPY_DST
    } else {
        s
    }
}

/// Stores a bind group's buffers + their usages (within the bind group).
#[derive(Debug)]
pub(crate) struct BufferBindGroupState {
    buffers: Vec<(Arc<Buffer>, BufferUses)>,
}
impl BufferBindGroupState {
    pub fn new() -> Self {
        Self {
            buffers: Vec::new(),
        }
    }

    pub(crate) fn optimize(&mut self) {}

    /// Returns an iterator over the tracked buffers. May contain duplicates.
    pub fn used_resources(&self) -> impl Iterator<Item = &Arc<Buffer>> {
        self.buffers.iter().map(|(b, _)| b)
    }

    /// Adds the given resource with the given state.
    pub fn insert_single(&mut self, buffer: Arc<Buffer>, state: BufferUses) {
        self.buffers.push((buffer, state));
    }
}

/// The buffers one usage scope (a dispatch, a pass) uses, with their uses.
/// Nothing is validated: uses of one buffer are united.
#[derive(Debug, Default)]
pub(crate) struct BufferUsageScope {
    uses: Vec<(Arc<Buffer>, BufferUses)>,
}

impl BufferUsageScope {
    pub fn clear(&mut self) {
        self.uses.clear();
    }

    pub fn set_size(&mut self, _size: usize) {}

    pub fn set_ordered_uses_mask(&mut self, _ordered_uses_mask: BufferUses) {}

    fn add(&mut self, buffer: &Arc<Buffer>, state: BufferUses) {
        match self.uses.iter_mut().find(|(b, _)| Arc::ptr_eq(b, buffer)) {
            Some((_, s)) => *s |= state,
            None => self.uses.push((buffer.clone(), state)),
        }
    }

    /// # Safety
    ///
    /// None: kept for the callers' sake.
    pub unsafe fn merge_bind_group(
        &mut self,
        bind_group: &BufferBindGroupState,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        for (buffer, state) in &bind_group.buffers {
            self.add(buffer, *state);
        }
        Ok(())
    }

    pub fn merge_usage_scope(
        &mut self,
        scope: &Self,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        for (buffer, state) in &scope.uses {
            self.add(buffer, *state);
        }
        Ok(())
    }

    pub fn merge_single(
        &mut self,
        buffer: &Arc<Buffer>,
        new_state: BufferUses,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        self.add(buffer, new_state);
        Ok(())
    }

    pub fn remove_usage(&mut self, buffer: &Buffer, usage: BufferUses) {
        if let Some((_, s)) = self
            .uses
            .iter_mut()
            .find(|(b, _)| core::ptr::eq(Arc::as_ptr(b), buffer))
        {
            s.remove(usage);
        }
    }

    /// Takes `buffer`'s entry out of the scope.
    fn take(&mut self, index: TrackerIndex) -> Option<(Arc<Buffer>, BufferUses)> {
        let at = self
            .uses
            .iter()
            .position(|(b, _)| b.tracker_index() == index)?;
        Some(self.uses.swap_remove(at))
    }
}

/// The buffers an encoder used, and the few of them out of home now.
pub(crate) struct BufferTracker {
    used: Vec<Arc<Buffer>>,
    /// Bit per tracker index: in `used`.
    seen: Vec<u64>,
    out: Vec<(Arc<Buffer>, BufferUses)>,
    temp: Vec<(Arc<Buffer>, PendingTransition<BufferUses>)>,
    ordered_uses_mask: BufferUses,
}

impl BufferTracker {
    pub fn new(ordered_uses_mask: BufferUses) -> Self {
        Self {
            used: Vec::new(),
            seen: Vec::new(),
            out: Vec::new(),
            temp: Vec::new(),
            ordered_uses_mask,
        }
    }

    pub fn set_size(&mut self, _size: usize) {}

    pub fn contains(&self, buffer: &Buffer) -> bool {
        let i = buffer.tracker_index().as_usize();
        self.seen
            .get(i / 64)
            .is_some_and(|w| w & (1 << (i % 64)) != 0)
    }

    pub fn used_resources(&self) -> impl Iterator<Item = &Arc<Buffer>> + '_ {
        self.used.iter()
    }

    pub fn drain_resources(&mut self) -> Drain<'_, Arc<Buffer>> {
        debug_assert!(self.out.is_empty() && self.temp.is_empty());
        self.seen.fill(0);
        self.used.drain(..)
    }

    fn note(&mut self, buffer: &Arc<Buffer>) {
        let i = buffer.tracker_index().as_usize();
        if self.seen.len() <= i / 64 {
            self.seen.resize(i / 64 + 1, 0);
        }
        if self.seen[i / 64] & (1 << (i % 64)) == 0 {
            self.seen[i / 64] |= 1 << (i % 64);
            self.used.push(buffer.clone());
        }
    }

    /// Moves `buffer` to `state`, queueing the barrier.
    fn go(&mut self, buffer: &Arc<Buffer>, state: BufferUses) {
        self.note(buffer);
        let home = home(buffer.usage);
        let at = self.out.iter().position(|(b, _)| Arc::ptr_eq(b, buffer));
        let from = at.map_or(home, |i| self.out[i].1);
        if !skip_barrier(from, self.ordered_uses_mask, state) {
            self.temp.push((
                buffer.clone(),
                PendingTransition {
                    id: buffer.tracker_index().as_usize() as u32,
                    selector: (),
                    usage: hal::StateTransition { from, to: state },
                },
            ));
        }
        match (at, state == home) {
            (Some(i), true) => {
                self.out.swap_remove(i);
            }
            (Some(i), false) => self.out[i].1 = state,
            (None, true) => {}
            (None, false) => self.out.push((buffer.clone(), state)),
        }
    }

    /// Writes the barriers queued so far into `raw`.
    pub fn flush(&mut self, raw: &mut dyn hal::DynCommandEncoder, snatch_guard: &SnatchGuard) {
        if self.temp.is_empty() {
            return;
        }
        let temp = core::mem::take(&mut self.temp);
        let barriers = temp
            .iter()
            .filter_map(|(buffer, pending)| {
                Some(BufferBarrier {
                    buffer: buffer.raw(snatch_guard)?,
                    usage: pending.usage.clone(),
                })
            })
            .collect::<Vec<_>>();
        unsafe { raw.transition_buffers(&barriers) };
        drop(barriers);
        self.temp = temp;
        self.temp.clear();
    }

    /// Moves `buffer` to `state`; the barrier, if one is needed.
    pub fn set_single(
        &mut self,
        buffer: &Arc<Buffer>,
        state: BufferUses,
    ) -> Option<PendingTransition<BufferUses>> {
        let before = self.temp.len();
        self.go(buffer, state);
        (self.temp.len() > before)
            .then(|| self.temp.pop())
            .flatten()
            .map(|(_, p)| p)
    }

    /// Records `buffer` as in `state` without a barrier (where it already is).
    pub fn adopt(&mut self, buffer: &Arc<Buffer>, state: BufferUses) {
        self.note(buffer);
        if !state.is_empty() && state != home(buffer.usage) {
            self.out.retain(|(b, _)| !Arc::ptr_eq(b, buffer));
            self.out.push((buffer.clone(), state));
        }
    }

    /// Moves every buffer of `scope` to its uses there.
    pub fn set_from_usage_scope(&mut self, scope: &BufferUsageScope) {
        for (buffer, state) in &scope.uses {
            self.go(buffer, *state);
        }
    }

    /// Moves the buffers of `scope` named by `index_source` to their uses
    /// there and takes them out of the scope.
    pub fn set_and_remove_from_usage_scope_sparse(
        &mut self,
        scope: &mut BufferUsageScope,
        index_source: impl IntoIterator<Item = TrackerIndex>,
    ) {
        for index in index_source {
            if let Some((buffer, state)) = scope.take(index) {
                self.go(&buffer, state);
            }
        }
    }

    /// Brings every buffer out of home back, queueing the barriers.
    pub fn home_all(&mut self) {
        for (buffer, from) in core::mem::take(&mut self.out) {
            self.temp.push((
                buffer.clone(),
                PendingTransition {
                    id: buffer.tracker_index().as_usize() as u32,
                    selector: (),
                    usage: hal::StateTransition {
                        from,
                        to: home(buffer.usage),
                    },
                },
            ));
        }
    }

    pub(crate) fn is_home(&self) -> bool {
        self.out.is_empty()
    }
}

/// The device's: the queue's own writes (an encoder of its own), and every
/// buffer made, which a lost device destroys.
pub(crate) struct DeviceBufferTracker {
    pub(crate) writes: BufferTracker,
    made: Vec<Weak<Buffer>>,
}

impl DeviceBufferTracker {
    pub fn new(ordered_uses_mask: BufferUses) -> Self {
        Self {
            writes: BufferTracker::new(ordered_uses_mask),
            made: Vec::new(),
        }
    }

    pub fn used_resources(&self) -> impl Iterator<Item = &Weak<Buffer>> + '_ {
        self.made.iter()
    }

    /// A buffer made, in `state` (empty: at home); the queue's writes bring
    /// it home.
    pub fn insert_single(&mut self, buffer: &Arc<Buffer>, state: BufferUses) {
        if self.made.len() >= 64 && self.made.len().is_power_of_two() {
            self.made.retain(|b| b.strong_count() > 0);
        }
        self.made.push(Arc::downgrade(buffer));
        self.writes.adopt(buffer, state);
    }

    pub fn set_single(
        &mut self,
        buffer: &Arc<Buffer>,
        state: BufferUses,
    ) -> Option<PendingTransition<BufferUses>> {
        self.writes.set_single(buffer, state)
    }

    pub fn home_all(&mut self) {
        self.writes.home_all();
    }

    pub fn flush(&mut self, raw: &mut dyn hal::DynCommandEncoder, snatch_guard: &SnatchGuard) {
        self.writes.flush(raw, snatch_guard);
    }

    pub(crate) fn is_home(&self) -> bool {
        self.writes.is_home()
    }
}
