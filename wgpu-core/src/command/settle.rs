//! wgpu-flash: every resource is back in its home state after each command.
//!
//! A buffer's or texture's home state is every read state its usage allows
//! (`track::buffer::home`, `track::texture::home`). A command moves what it
//! uses out of home and [`home`] brings it back as the command ends, so
//! between commands everything is readable: a live render pass
//! (`live.rs`) binds what it reads without a barrier, and encoders can be
//! submitted in any order with nothing fixed up at submission. The one
//! exception is `CommandEncoder::transition_resources`: what it declares
//! stays out of home until the next pass ends, which is how a storage write
//! inside a render pass (where nothing can transition) is declared.
use crate::{snatch::SnatchGuard, track::Tracker};

/// Brings everything `tracker` moved out of home back, with the barriers in
/// `raw`.
pub(crate) fn home(
    raw: &mut dyn hal::DynCommandEncoder,
    tracker: &mut Tracker,
    guard: &SnatchGuard,
) {
    if tracker.buffers.is_home() && tracker.textures.is_home() {
        return;
    }
    tracker.buffers.home_all();
    tracker.textures.home_all();
    tracker.buffers.flush(raw, guard);
    tracker.textures.flush(raw, guard);
}
