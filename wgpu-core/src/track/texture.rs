//! Texture trackers (wgpu-flash: stateless).
//!
//! As with buffers (`buffer.rs`), a texture has one *home* state
//! ([`home`]) it is in between commands. A command that uses some of its
//! subresources otherwise moves them out of home, and `home_all` brings them
//! back when the command (or pass) is done. A tracker knows only the few
//! textures out of home right now, each with a state per subresource; nothing
//! is merged, validated or fixed up at submission.
//!
//! `UNINITIALIZED` is a texture's state when it is made (and a surface
//! texture's when it is acquired) until its first command brings it home.

use alloc::{
    sync::{Arc, Weak},
    vec::{Drain, Vec},
};

use hal::TextureBarrier;
use wgt::{TextureSelector, TextureUsages, TextureUses};

use super::PendingTransition;
use crate::{
    resource::{RawResourceAccess, Texture, TextureView, Trackable},
    snatch::SnatchGuard,
    track::{skip_barrier, ResourceUsageCompatibilityError, ResourceUses},
};

impl ResourceUses for TextureUses {
    const EXCLUSIVE: Self = Self::EXCLUSIVE;

    type Selector = TextureSelector;
}

/// The state `texture` is in between commands: sampled when it can be (a
/// texture with a storage usage is sampled in its storage reads' layout, so
/// one state serves both), else read as storage, else what it is made for.
pub(crate) fn home(texture: &Texture) -> TextureUses {
    let usage = texture.desc.usage;
    if usage.contains(TextureUsages::TEXTURE_BINDING) {
        TextureUses::RESOURCE
    } else if usage.contains(TextureUsages::STORAGE_BINDING) {
        TextureUses::STORAGE_READ_ONLY
    } else if usage.contains(TextureUsages::RENDER_ATTACHMENT) {
        if texture.desc.format.is_depth_stencil_format() {
            TextureUses::DEPTH_STENCIL_WRITE
        } else {
            TextureUses::COLOR_TARGET
        }
    } else if usage.contains(TextureUsages::COPY_SRC) {
        TextureUses::COPY_SRC
    } else {
        TextureUses::COPY_DST
    }
}

/// Stores a bind group's texture views + their usages (within the bind group).
#[derive(Debug)]
pub(crate) struct TextureViewBindGroupState {
    views: Vec<(Arc<TextureView>, TextureUses)>,
}
impl TextureViewBindGroupState {
    pub fn new() -> Self {
        Self { views: Vec::new() }
    }

    pub(crate) fn optimize(&mut self) {}

    /// Adds the given resource with the given state.
    pub fn insert_single(&mut self, view: Arc<TextureView>, usage: TextureUses) {
        self.views.push((view, usage));
    }

    /// Returns an iterator over the parent textures of the tracked views. May contain
    /// duplicates.
    pub fn used_textures(&self) -> impl Iterator<Item = &Arc<Texture>> {
        self.views.iter().map(|(v, _)| &v.parent)
    }
}

/// The textures one usage scope (a dispatch, a pass) uses, with their uses.
/// Nothing is validated: uses of one subresource range are united.
#[derive(Debug, Default)]
pub(crate) struct TextureUsageScope {
    uses: Vec<(Arc<Texture>, TextureSelector, TextureUses)>,
}

impl TextureUsageScope {
    pub fn clear(&mut self) {
        self.uses.clear();
    }

    pub fn set_size(&mut self, _size: usize) {}

    pub fn set_ordered_uses_mask(&mut self, _ordered_uses_mask: TextureUses) {}

    pub(crate) fn is_empty(&self) -> bool {
        self.uses.is_empty()
    }

    fn add(&mut self, texture: &Arc<Texture>, selector: TextureSelector, state: TextureUses) {
        match self
            .uses
            .iter_mut()
            .find(|(t, s, _)| Arc::ptr_eq(t, texture) && *s == selector)
        {
            Some((_, _, u)) => *u |= state,
            None => self.uses.push((texture.clone(), selector, state)),
        }
    }

    pub fn merge_usage_scope(
        &mut self,
        scope: &Self,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        for (texture, selector, state) in &scope.uses {
            self.add(texture, selector.clone(), *state);
        }
        Ok(())
    }

    /// # Safety
    ///
    /// None: kept for the callers' sake.
    pub unsafe fn merge_bind_group(
        &mut self,
        bind_group: &TextureViewBindGroupState,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        for (view, state) in &bind_group.views {
            self.add(&view.parent, view.selector.clone(), *state);
        }
        Ok(())
    }

    /// # Safety
    ///
    /// None: kept for the callers' sake.
    pub unsafe fn merge_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: Option<TextureSelector>,
        new_state: TextureUses,
    ) -> Result<(), ResourceUsageCompatibilityError> {
        let selector = selector.unwrap_or_else(|| texture.full_range.clone());
        self.add(texture, selector, new_state);
        Ok(())
    }

    fn take_texture(
        &mut self,
        texture: &Texture,
    ) -> Vec<(Arc<Texture>, TextureSelector, TextureUses)> {
        let mut taken = Vec::new();
        let mut i = 0;
        while i < self.uses.len() {
            if core::ptr::eq(Arc::as_ptr(&self.uses[i].0), texture) {
                taken.push(self.uses.swap_remove(i));
            } else {
                i += 1;
            }
        }
        taken
    }
}

pub(crate) trait TextureTrackerSetSingle {
    fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>>;
}

/// A texture out of home: a state per subresource (`mip * layers + layer`).
struct Out {
    texture: Arc<Texture>,
    states: Vec<TextureUses>,
}

/// The textures an encoder used, and the few of them out of home now.
pub(crate) struct TextureTracker {
    used: Vec<Arc<Texture>>,
    /// Bit per tracker index: in `used`.
    seen: Vec<u64>,
    out: Vec<Out>,
    temp: Vec<(Arc<Texture>, PendingTransition<TextureUses>)>,
    ret: Vec<PendingTransition<TextureUses>>,
    ordered_uses_mask: TextureUses,
}

impl TextureTracker {
    pub fn new(ordered_uses_mask: TextureUses) -> Self {
        Self {
            used: Vec::new(),
            seen: Vec::new(),
            out: Vec::new(),
            temp: Vec::new(),
            ret: Vec::new(),
            ordered_uses_mask,
        }
    }

    pub fn set_size(&mut self, _size: usize) {}

    pub fn contains(&self, texture: &Texture) -> bool {
        let i = texture.tracker_index().as_usize();
        self.seen
            .get(i / 64)
            .is_some_and(|w| w & (1 << (i % 64)) != 0)
    }

    pub fn used_resources(&self) -> impl Iterator<Item = &Arc<Texture>> + '_ {
        self.used.iter()
    }

    pub fn drain_resources(&mut self) -> Drain<'_, Arc<Texture>> {
        debug_assert!(self.out.is_empty() && self.temp.is_empty());
        self.seen.fill(0);
        self.used.drain(..)
    }

    fn note(&mut self, texture: &Arc<Texture>) {
        let i = texture.tracker_index().as_usize();
        if self.seen.len() <= i / 64 {
            self.seen.resize(i / 64 + 1, 0);
        }
        if self.seen[i / 64] & (1 << (i % 64)) == 0 {
            self.seen[i / 64] |= 1 << (i % 64);
            self.used.push(texture.clone());
        }
    }

    fn out_states(&mut self, texture: &Arc<Texture>) -> usize {
        if let Some(i) = self
            .out
            .iter()
            .position(|o| Arc::ptr_eq(&o.texture, texture))
        {
            return i;
        }
        let r = &texture.full_range;
        let n = (r.mips.end * r.layers.end) as usize;
        self.out.push(Out {
            texture: texture.clone(),
            states: alloc::vec![home(texture); n],
        });
        self.out.len() - 1
    }

    /// Moves `selector` of `texture` to `state`, queueing the barriers (one
    /// per run of layers of a mip that were in one state).
    fn go(&mut self, texture: &Arc<Texture>, selector: &TextureSelector, state: TextureUses) {
        self.note(texture);
        let home = home(texture);
        let layers = texture.full_range.layers.end;
        let mips = selector.mips.start..selector.mips.end.min(texture.full_range.mips.end);
        let lay = selector.layers.start..selector.layers.end.min(layers);
        let at = self.out_states(texture);
        let ordered = self.ordered_uses_mask;
        let id = texture.tracker_index().as_usize() as u32;
        for mip in mips {
            let mut layer = lay.start;
            while layer < lay.end {
                let from = self.out[at].states[(mip * layers + layer) as usize];
                let mut end = layer + 1;
                while end < lay.end && self.out[at].states[(mip * layers + end) as usize] == from {
                    end += 1;
                }
                if !skip_barrier(from, ordered, state) {
                    self.temp.push((
                        texture.clone(),
                        PendingTransition {
                            id,
                            selector: TextureSelector {
                                mips: mip..mip + 1,
                                layers: layer..end,
                            },
                            usage: hal::StateTransition { from, to: state },
                        },
                    ));
                }
                for l in layer..end {
                    self.out[at].states[(mip * layers + l) as usize] = state;
                }
                layer = end;
            }
        }
        if self.out[at].states.iter().all(|&s| s == home) {
            self.out.swap_remove(at);
        }
    }

    /// Records `texture` as in `state` without a barrier (where it already is).
    pub fn adopt(&mut self, texture: &Arc<Texture>, state: TextureUses) {
        self.note(texture);
        self.out.retain(|o| !Arc::ptr_eq(&o.texture, texture));
        if state != home(texture) {
            let r = &texture.full_range;
            self.out.push(Out {
                texture: texture.clone(),
                states: alloc::vec![state; (r.mips.end * r.layers.end) as usize],
            });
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
            .filter_map(|(texture, pending)| {
                let raw = texture.try_raw(snatch_guard).ok()?;
                Some(
                    PendingTransition {
                        id: pending.id,
                        selector: pending.selector.clone(),
                        usage: pending.usage.clone(),
                    }
                    .into_hal(raw),
                )
            })
            .collect::<Vec<TextureBarrier<'_, dyn hal::DynTexture>>>();
        unsafe { raw.transition_textures(&barriers) };
        drop(barriers);
        self.temp = temp;
        self.temp.clear();
    }

    pub fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>> {
        let before = self.temp.len();
        self.go(texture, &selector, new_state);
        self.ret.clear();
        self.ret.extend(self.temp.drain(before..).map(|(_, p)| p));
        self.ret.drain(..)
    }

    /// Moves every texture of `scope` to its uses there.
    pub fn set_from_usage_scope(&mut self, scope: &TextureUsageScope) {
        for (texture, selector, state) in &scope.uses {
            self.go(texture, selector, *state);
        }
    }

    /// Moves the textures of `scope` the group's views are of to their uses
    /// there, and takes them out of the scope.
    pub fn set_and_remove_from_usage_scope_sparse(
        &mut self,
        scope: &mut TextureUsageScope,
        bind_group_state: &TextureViewBindGroupState,
    ) {
        for (view, _) in bind_group_state.views.iter() {
            for (texture, selector, state) in scope.take_texture(&view.parent) {
                self.go(&texture, &selector, state);
            }
        }
    }

    /// Brings every texture out of home back, queueing the barriers.
    pub fn home_all(&mut self) {
        let out: Vec<Arc<Texture>> = self.out.iter().map(|o| o.texture.clone()).collect();
        for texture in out {
            let full = texture.full_range.clone();
            self.go(&texture, &full, home(&texture));
        }
    }

    pub(crate) fn is_home(&self) -> bool {
        self.out.is_empty()
    }
}

impl TextureTrackerSetSingle for TextureTracker {
    fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>> {
        self.set_single(texture, selector, new_state)
    }
}

/// The device's: the queue's own writes (an encoder of its own), and every
/// texture made, which a lost device destroys.
pub(crate) struct DeviceTextureTracker {
    pub(crate) writes: TextureTracker,
    made: Vec<Weak<Texture>>,
}

impl DeviceTextureTracker {
    pub fn new(ordered_uses_mask: TextureUses) -> Self {
        Self {
            writes: TextureTracker::new(ordered_uses_mask),
            made: Vec::new(),
        }
    }

    pub fn used_resources(&self) -> impl Iterator<Item = &Weak<Texture>> + '_ {
        self.made.iter()
    }

    /// A texture made (or acquired), in `state`; the queue's writes bring it
    /// home.
    pub fn insert_single(&mut self, texture: &Arc<Texture>, state: TextureUses) {
        if self.made.len() >= 64 && self.made.len().is_power_of_two() {
            self.made.retain(|t| t.strong_count() > 0);
        }
        self.made.push(Arc::downgrade(texture));
        self.writes.adopt(texture, state);
    }

    pub fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>> {
        self.writes.set_single(texture, selector, new_state)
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

    /// The barrier taking surface texture `texture` from where it is (home,
    /// or as acquired) to `PRESENT`, where it stays until it is acquired
    /// again (`insert_single`).
    pub fn present(&mut self, texture: &Arc<Texture>) -> Vec<PendingTransition<TextureUses>> {
        let full = texture.full_range.clone();
        let pending: Vec<_> = self
            .writes
            .set_single(texture, full, TextureUses::PRESENT)
            .collect();
        self.writes
            .out
            .retain(|o| !Arc::ptr_eq(&o.texture, texture));
        pending
    }

    /// [`Self::present`]'s barriers for every texture of `scope`.
    pub fn present_scope<'a>(
        &mut self,
        scope: &'a TextureUsageScope,
        snatch_guard: &'a SnatchGuard<'a>,
    ) -> Vec<TextureBarrier<'a, dyn hal::DynTexture>> {
        let mut barriers = Vec::new();
        for (texture, _, _) in &scope.uses {
            let Ok(raw) = texture.try_raw(snatch_guard) else {
                continue;
            };
            barriers.extend(self.present(texture).into_iter().map(|p| p.into_hal(raw)));
        }
        barriers
    }
}

impl TextureTrackerSetSingle for DeviceTextureTracker {
    fn set_single(
        &mut self,
        texture: &Arc<Texture>,
        selector: TextureSelector,
        new_state: TextureUses,
    ) -> Drain<'_, PendingTransition<TextureUses>> {
        self.set_single(texture, selector, new_state)
    }
}
