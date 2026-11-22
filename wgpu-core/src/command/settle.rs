//! wgpu-flash: what the GPU writes is left readable right after the write.
//!
//! A live render pass (`live.rs`) binds what it reads without a barrier, so
//! every write ends with one into the resource's *settled* state: all the
//! read states its usage allows. A render pass's attachments and the storage
//! its bind groups write settle when it ends, a compute pass's storage writes
//! when it ends, and a copy's source and destination or a clear's right after
//! it (queue uploads do the same, in `PendingWrites::settle`).
//!
//! An encoder's tracker meets every resource in its settled state, so the
//! first barrier goes in inline where the resource is used
//! (`track/texture.rs`, `track/buffer.rs`), never ahead of the reads that
//! came before it; later barriers come from the tracker as before. A storage
//! write inside a render pass is declared ahead of the pass with
//! `CommandEncoder::transition_resources`, as nothing can transition inside
//! one.

use alloc::sync::Arc;

use smallvec::SmallVec;
use wgt::{BufferUsages, BufferUses, TextureSelector, TextureUsages, TextureUses};

use crate::{
    binding_model::BindGroup,
    resource::{Buffer, RawResourceAccess as _, Texture},
    snatch::SnatchGuard,
    track::Tracker,
};

/// The read states a buffer with `usage` settles in (none for a mappable
/// one, which the mapping tracks).
pub(crate) fn buffer_uses(usage: BufferUsages) -> BufferUses {
    let mut s = BufferUses::empty();
    if usage.intersects(BufferUsages::MAP_READ | BufferUsages::MAP_WRITE) {
        return s;
    }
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
    s
}

/// The read state a texture with `usage` settles in. A texture that is
/// also a storage texture is sampled in the layout its storage reads use
/// (`wgpu_hal::vulkan::conv::derive_image_layout`), so one state serves both.
pub(crate) fn texture_uses(usage: TextureUsages) -> TextureUses {
    if usage.contains(TextureUsages::TEXTURE_BINDING) {
        TextureUses::RESOURCE
    } else if usage.contains(TextureUsages::STORAGE_BINDING) {
        TextureUses::STORAGE_READ_ONLY
    } else {
        TextureUses::empty()
    }
}

/// Settles `buffer` in `tracker`, with its barrier in `raw`.
pub(crate) fn buffer(
    raw: &mut dyn hal::DynCommandEncoder,
    tracker: &mut Tracker,
    buffer: &Arc<Buffer>,
    guard: &SnatchGuard,
) {
    let to = buffer_uses(buffer.usage);
    if to.is_empty() || buffer.try_raw(guard).is_err() {
        return;
    }
    if let Some(pending) = tracker.buffers.set_single(buffer, to) {
        let barrier = pending.into_hal(buffer, guard);
        unsafe { raw.transition_buffers(&[barrier]) };
    }
}

/// Settles `selector` of `texture` (all of it: `None`) in `tracker`, with
/// its barriers in `raw`.
pub(crate) fn texture(
    raw: &mut dyn hal::DynCommandEncoder,
    tracker: &mut Tracker,
    texture: &Arc<Texture>,
    selector: Option<TextureSelector>,
    guard: &SnatchGuard,
) {
    let to = texture_uses(texture.desc.usage);
    if to.is_empty() {
        return;
    }
    let Ok(raw_texture) = texture.try_raw(guard) else {
        return;
    };
    let selector = selector.unwrap_or_else(|| texture.full_range.clone());
    let barriers = tracker
        .textures
        .set_single(texture, selector, to)
        .map(|pending| pending.into_hal(raw_texture))
        .collect::<SmallVec<[_; 4]>>();
    if !barriers.is_empty() {
        unsafe { raw.transition_textures(&barriers) };
    }
}

/// Whether `group` binds storage it writes.
pub(crate) fn writes(group: &BindGroup) -> bool {
    group.used.buffers.written().next().is_some() || group.used.views.written().next().is_some()
}

/// Settles the storage `group` writes.
pub(crate) fn group(
    raw: &mut dyn hal::DynCommandEncoder,
    tracker: &mut Tracker,
    group: &BindGroup,
    guard: &SnatchGuard,
) {
    for b in group.used.buffers.written() {
        buffer(raw, tracker, b, guard);
    }
    for v in group.used.views.written() {
        texture(raw, tracker, &v.parent, Some(v.selector.clone()), guard);
    }
}
