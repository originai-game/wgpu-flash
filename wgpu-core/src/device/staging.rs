//! Persistently mapped upload memory for `Queue::write_buffer` and
//! `Queue::write_texture`.
//!
//! Writes bump-allocate from the current chunk. A chunk that has been read by
//! a submission is reused once the device fence shows that submission done;
//! the fence is only read when a write needs a new chunk. Host writes made
//! before `vkQueueSubmit` (and its Metal and DX12 equivalents) are visible to
//! the submission, so staged data needs no barrier.
//!
//! GL maps a buffer with `glMapBufferRange` and cannot copy from it while it
//! stays mapped, so on GL, and for writes larger than a chunk, the queue keeps
//! making one `StagingBuffer` per write.

use alloc::{boxed::Box, collections::VecDeque, sync::Arc, vec::Vec};
use core::{mem::ManuallyDrop, ptr::NonNull};

use super::{Device, DeviceError};
use crate::{resource_log, SubmissionIndex};

/// Size of one chunk, and the largest write the ring takes.
pub(crate) const CHUNK_SIZE: u64 = 4 << 20;

/// Chunks kept for reuse beyond the ones in flight.
const MAX_FREE: usize = 8;

#[derive(Debug)]
struct Chunk {
    raw: ManuallyDrop<Box<dyn hal::DynBuffer>>,
    ptr: NonNull<u8>,
    is_coherent: bool,
}

#[derive(Debug)]
pub(crate) struct StagingRing {
    device: Arc<Device>,
    enabled: bool,
    cur: Option<Chunk>,
    used: u64,
    /// Chunks filled since the last submission.
    filled: Vec<Chunk>,
    /// Chunks read by a submission, oldest first.
    in_flight: VecDeque<(SubmissionIndex, Chunk)>,
    free: Vec<Chunk>,
    completed: SubmissionIndex,
}

/// Where a write was staged: `offset` into the current chunk, and the mapped
/// pointer to write `size` bytes to.
pub(crate) struct Staged {
    pub offset: u64,
    pub ptr: NonNull<u8>,
}

// SAFETY: the mapped pointers are only written while `PendingWrites` is locked.
unsafe impl Send for StagingRing {}
unsafe impl Sync for StagingRing {}

impl StagingRing {
    pub(crate) fn new(device: &Arc<Device>) -> Self {
        Self {
            device: device.clone(),
            enabled: device.backend() != wgt::Backend::Gl,
            cur: None,
            used: 0,
            filled: Vec::new(),
            in_flight: VecDeque::new(),
            free: Vec::new(),
            completed: 0,
        }
    }

    /// Reserves `size` bytes aligned to `align`, or returns `None` when the
    /// write must use its own staging buffer.
    pub(crate) fn alloc(&mut self, size: u64, align: u64) -> Result<Option<Staged>, DeviceError> {
        if !self.enabled || size > CHUNK_SIZE {
            return Ok(None);
        }
        let mut offset = self.used.next_multiple_of(align);
        if self.cur.is_none() || offset + size > CHUNK_SIZE {
            if let Some(full) = self.cur.take() {
                self.filled.push(full);
            }
            self.cur = Some(self.next_chunk()?);
            offset = 0;
        }
        self.used = offset + size;
        let chunk = self.cur.as_ref().unwrap();
        // SAFETY: `offset + size <= CHUNK_SIZE`, the mapped size.
        let ptr = unsafe { NonNull::new_unchecked(chunk.ptr.as_ptr().add(offset as usize)) };
        Ok(Some(Staged { offset, ptr }))
    }

    /// The chunk the last `alloc` returned.
    pub(crate) fn raw(&self) -> &dyn hal::DynBuffer {
        self.cur.as_ref().unwrap().raw.as_ref()
    }

    /// Makes `offset..offset + size` of the current chunk visible to the GPU.
    pub(crate) fn flush(&self, offset: u64, size: u64) {
        let chunk = self.cur.as_ref().unwrap();
        if !chunk.is_coherent {
            #[allow(clippy::single_range_in_vec_init)]
            unsafe {
                self.device
                    .raw()
                    .flush_mapped_ranges(chunk.raw.as_ref(), &[offset..offset + size])
            };
        }
    }

    /// Records that every chunk written so far is read by `index`.
    pub(crate) fn submitted(&mut self, index: SubmissionIndex) {
        for chunk in self.filled.drain(..) {
            self.in_flight.push_back((index, chunk));
        }
        if let Some(chunk) = self.cur.take() {
            self.in_flight.push_back((index, chunk));
            self.used = 0;
        }
    }

    fn next_chunk(&mut self) -> Result<Chunk, DeviceError> {
        if let Some(&(index, _)) = self.in_flight.front() {
            if index > self.completed {
                if let Ok(done) = unsafe {
                    self.device
                        .raw()
                        .get_fence_value(self.device.fence.as_ref())
                } {
                    self.completed = done;
                }
            }
            while let Some(&(index, _)) = self.in_flight.front() {
                if index > self.completed {
                    break;
                }
                let (_, chunk) = self.in_flight.pop_front().unwrap();
                if self.free.len() < MAX_FREE {
                    self.free.push(chunk);
                } else {
                    self.destroy(chunk);
                }
            }
        }
        if let Some(chunk) = self.free.pop() {
            return Ok(chunk);
        }
        let device = self.device.raw();
        let desc = hal::BufferDescriptor {
            label: crate::hal_label(
                Some("(wgpu internal) Staging ring"),
                self.device.instance_flags,
            ),
            size: CHUNK_SIZE,
            usage: wgt::BufferUses::MAP_WRITE | wgt::BufferUses::COPY_SRC,
            memory_flags: hal::MemoryFlags::PREFER_COHERENT,
        };
        let raw =
            unsafe { device.create_buffer(&desc) }.map_err(|e| self.device.handle_hal_error(e))?;
        let mapping = match unsafe { device.map_buffer(raw.as_ref(), 0..CHUNK_SIZE) } {
            Ok(mapping) => mapping,
            Err(e) => {
                unsafe { device.destroy_buffer(raw) };
                return Err(self.device.handle_hal_error(e));
            }
        };
        Ok(Chunk {
            raw: ManuallyDrop::new(raw),
            ptr: mapping.ptr,
            is_coherent: mapping.is_coherent,
        })
    }

    fn destroy(&self, mut chunk: Chunk) {
        resource_log!("Destroy raw staging ring chunk");
        let raw = unsafe { ManuallyDrop::take(&mut chunk.raw) };
        unsafe {
            self.device.raw().unmap_buffer(raw.as_ref());
            self.device.raw().destroy_buffer(raw);
        }
    }
}

impl Drop for StagingRing {
    /// The queue waits for idle before its pending writes drop.
    fn drop(&mut self) {
        let chunks = self
            .cur
            .take()
            .into_iter()
            .chain(self.filled.drain(..))
            .chain(self.in_flight.drain(..).map(|(_, c)| c))
            .chain(self.free.drain(..))
            .collect::<Vec<_>>();
        for chunk in chunks {
            self.destroy(chunk);
        }
    }
}
