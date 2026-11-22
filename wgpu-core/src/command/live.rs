//! wgpu-flash's render pass: each command goes straight to wgpu-hal as it is
//! called, with no recording, replay or validation.
//!
//! A live pass takes its encoder's [`CommandBufferMutable`] for as long as it
//! is open (the encoder is [`CommandEncoderStatus::LockedLive`] meanwhile) and
//! begins the hal render pass at once. Its barriers are the attachments' and
//! whatever the caller declared before the pass with
//! `CommandEncoder::transition_resources`: what the pass binds is not
//! tracked, and is readable as every write settles (`settle.rs`). Resources the pass refers to are kept alive by the encoder's
//! tracker until its submission is done.
//!
//! A device with indirect draw validation (DX12) still records its passes:
//! the validation's compute pass has to run ahead of the draws.

use alloc::{boxed::Box, sync::Arc};
use core::mem;

use smallvec::SmallVec;
use wgt::{BufferAddress, DynamicOffset, TextureSelector};

use super::query::QueryResetMap;
use super::settle;
use super::{
    render::{RenderPassError, RenderPassErrorInner, RenderPassInfo},
    render_command::ArcRenderCommand,
    BasePass, CommandBufferMutable, DrawCommandFamily, MapPassErr, PassErrorScope, RenderPass,
};
use crate::{
    binding_model::{BindGroup, PipelineLayout},
    device::Device,
    hal_label,
    pipeline::PipelineFlags,
    resource::{Buffer, ParentDevice as _, QuerySet, RawResourceAccess as _, Texture},
    snatch::SnatchGuard,
};

pub(crate) struct LivePass {
    pub(super) data: CommandBufferMutable,
    device: Arc<Device>,
    layout: Option<Arc<PipelineLayout>>,
    groups: [Option<(Arc<BindGroup>, SmallVec<[DynamicOffset; 4]>)>; hal::MAX_BIND_GROUPS],
    /// Slots whose group is bound in the hal encoder for the current layout.
    bound: u32,
    stencil_reference: u32,
    pipeline_flags: PipelineFlags,
    occlusion_query_set: Option<Arc<QuerySet>>,
    active_query: Option<(Arc<QuerySet>, u32)>,
    /// The attachments, settled when the pass ends (`settle.rs`).
    attachments: SmallVec<[(Arc<Texture>, TextureSelector); 4]>,
    /// The groups bound that write storage, settled when the pass ends.
    written: SmallVec<[Arc<BindGroup>; 2]>,
}

// SAFETY: a live pass holds what its encoder's mutex holds while the pass
// is closed (`CommandBufferMutable`), and is used from one thread at a time
// like any pass. Spelled out, as the auto traits' recursion through the hub
// otherwise overflows.
unsafe impl Send for LivePass {}
unsafe impl Sync for LivePass {}

impl core::fmt::Debug for LivePass {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("LivePass")
    }
}

impl LivePass {
    /// Begins `pass` in `data`'s hal encoder. On failure, gives `data` back.
    pub(super) fn start(
        pass: &mut RenderPass,
        mut data: CommandBufferMutable,
    ) -> Result<Box<Self>, (CommandBufferMutable, RenderPassError)> {
        let device = data.encoder.device.clone();
        let attachments = pass
            .color_attachments
            .iter()
            .flatten()
            .flat_map(|at| core::iter::once(&at.view).chain(at.resolve_target.as_ref()))
            .chain(pass.depth_stencil_attachment.as_ref().map(|at| &at.view))
            .map(|view| (view.parent.clone(), view.selector.clone()))
            .collect();
        let res = (|| {
            let snatch_guard = device.snatchable_lock.read();
            let indices = &device.tracker_indices;
            data.trackers.buffers.set_size(indices.buffers.size());
            data.trackers.textures.set_size(indices.textures.size());
            data.trackers.live = true;
            let raw = data.encoder.open_if_closed()?;
            // The pass's occlusion queries are reset ahead of it, all of them.
            let mut resets = QueryResetMap::new();
            if let Some(set) = pass.occlusion_query_set.as_ref() {
                for i in 0..set.desc.count {
                    resets.use_query_set(set, i);
                }
            }
            let mut pending_resets = QueryResetMap::new();
            let mut scope = device.new_usage_scope();
            RenderPassInfo::start(
                &device,
                hal_label(pass.base.label.as_deref(), device.instance_flags),
                &pass.color_attachments,
                pass.depth_stencil_attachment.take(),
                pass.timestamp_writes.take(),
                pass.occlusion_query_set.clone(),
                raw,
                &mut data.trackers,
                &mut pending_resets,
                &snatch_guard,
                &mut data.query_set_writes,
                pass.multiview_mask,
                &mut scope,
                Some(&resets),
            )
        })();
        match res {
            Ok(_) => Ok(Box::new(Self {
                data,
                device,
                layout: None,
                groups: Default::default(),
                bound: 0,
                stencil_reference: 0,
                pipeline_flags: PipelineFlags::empty(),
                occlusion_query_set: pass.occlusion_query_set.take(),
                active_query: None,
                attachments,
                written: SmallVec::new(),
            })),
            Err(e) => Err((data, e.map_pass_err(PassErrorScope::Pass))),
        }
    }

    /// Ends the hal render pass, settles what it wrote and gives the
    /// encoder's state back.
    pub(super) fn end(self: Box<Self>) -> CommandBufferMutable {
        let mut this = *self;
        let guard = this.device.snatchable_lock.read();
        let data = &mut this.data;
        let raw = data.encoder.raw.as_mut();
        unsafe { raw.end_render_pass() };
        for (texture, selector) in this.attachments.drain(..) {
            settle::texture(raw, &mut data.trackers, &texture, Some(selector), &guard);
        }
        for group in &this.written {
            settle::group(raw, &mut data.trackers, group, &guard);
        }
        drop(guard);
        this.data
    }

    fn raw(&mut self) -> &mut dyn hal::DynCommandEncoder {
        self.data.encoder.raw.as_mut()
    }

    /// Binds slot `index`'s group, when the current layout takes it there.
    fn bind(&mut self, guard: &SnatchGuard, index: usize) -> Result<(), RenderPassErrorInner> {
        self.bound &= !(1 << index);
        let (Some(layout), Some((group, offsets))) = (&self.layout, &self.groups[index]) else {
            return Ok(());
        };
        match layout
            .bind_group_layouts
            .get(index)
            .and_then(Option::as_ref)
        {
            Some(bgl) if bgl.is_equal(&group.layout) => {}
            _ => return Ok(()),
        }
        self.bound |= 1 << index;
        let layout = layout.raw()?;
        let group = group.try_raw(guard)?;
        unsafe {
            self.data
                .encoder
                .raw
                .set_bind_group(layout, index as u32, group, offsets)
        };
        Ok(())
    }

    fn buffer<'a>(
        guard: &'a SnatchGuard,
        buffer: &'a Buffer,
    ) -> Result<&'a dyn hal::DynBuffer, RenderPassErrorInner> {
        Ok(buffer.try_raw(guard)?)
    }

    fn keep(&mut self, buffer: Arc<Buffer>) {
        self.data.trackers.keep_alive.push(buffer);
    }

    pub(super) fn exec(
        &mut self,
        base: &BasePass<ArcRenderCommand, RenderPassError>,
        command: ArcRenderCommand,
    ) -> Result<(), RenderPassErrorInner> {
        let device = self.device.clone();
        let guard = device.snatchable_lock.read();
        match command {
            ArcRenderCommand::SetBindGroup {
                index,
                num_dynamic_offsets,
                bind_group,
            } => {
                let i = index as usize;
                let offsets =
                    &base.dynamic_offsets[base.dynamic_offsets.len() - num_dynamic_offsets..];
                let Some(group) = bind_group else {
                    self.groups[i] = None;
                    return Ok(());
                };
                let group = self.data.trackers.bind_groups.insert_single(group).clone();
                if settle::writes(&group) && !self.written.iter().any(|w| Arc::ptr_eq(w, &group)) {
                    self.written.push(group.clone());
                }
                self.groups[i] = Some((group, SmallVec::from_slice(offsets)));
                self.bind(&guard, i)?;
            }
            ArcRenderCommand::SetPipeline(pipeline) => {
                let pipeline = self
                    .data
                    .trackers
                    .render_pipelines
                    .insert_single(pipeline)
                    .clone();
                unsafe { self.raw().set_render_pipeline(pipeline.raw()?) };
                self.pipeline_flags = pipeline.flags;
                if pipeline.flags.contains(PipelineFlags::STENCIL_REFERENCE) {
                    let value = self.stencil_reference;
                    unsafe { self.raw().set_stencil_reference(value) };
                }
                let layout = pipeline.layout()?;
                // Groups stay bound up to the first set whose layout changes
                // (Vulkan's pipeline layout compatibility).
                let first = match &self.layout {
                    Some(old) if Arc::ptr_eq(old, layout) => hal::MAX_BIND_GROUPS,
                    Some(old) if old.immediate_size == layout.immediate_size => (0
                        ..hal::MAX_BIND_GROUPS)
                        .find(|&i| {
                            let a = old.bind_group_layouts.get(i).and_then(Option::as_ref);
                            let b = layout.bind_group_layouts.get(i).and_then(Option::as_ref);
                            match (a, b) {
                                (Some(a), Some(b)) => !a.is_equal(b),
                                (None, None) => false,
                                _ => true,
                            }
                        })
                        .unwrap_or(hal::MAX_BIND_GROUPS),
                    _ => 0,
                };
                let rebind = !self.bound | (!0u32 << first);
                self.layout = Some(layout.clone());
                for i in 0..hal::MAX_BIND_GROUPS {
                    if rebind & (1 << i) != 0 {
                        self.bind(&guard, i)?;
                    }
                }
            }
            ArcRenderCommand::SetIndexBuffer {
                buffer,
                index_format,
                offset,
                size,
            } => {
                {
                    let (binding, _) = buffer
                        .binding(offset, size, &guard)
                        .map_err(super::RenderCommandError::from)?;
                    unsafe {
                        hal::DynCommandEncoder::set_index_buffer(
                            self.data.encoder.raw.as_mut(),
                            binding,
                            index_format,
                        )
                    };
                }
                self.keep(buffer);
            }
            ArcRenderCommand::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                // An unbound slot is left as it is: nothing draws from it.
                if let Some(buffer) = buffer {
                    {
                        let (binding, _) = buffer
                            .binding(offset, size, &guard)
                            .map_err(super::RenderCommandError::from)?;
                        unsafe {
                            hal::DynCommandEncoder::set_vertex_buffer(
                                self.data.encoder.raw.as_mut(),
                                slot,
                                binding,
                            )
                        };
                    }
                    self.keep(buffer);
                }
            }
            ArcRenderCommand::SetBlendConstant(c) => {
                let array = [c.r as f32, c.g as f32, c.b as f32, c.a as f32];
                unsafe { self.raw().set_blend_constants(&array) };
            }
            ArcRenderCommand::SetStencilReference(value) => {
                self.stencil_reference = value;
                if self
                    .pipeline_flags
                    .contains(PipelineFlags::STENCIL_REFERENCE)
                {
                    unsafe { self.raw().set_stencil_reference(value) };
                }
            }
            ArcRenderCommand::SetViewport {
                rect,
                depth_min,
                depth_max,
            } => {
                let r = hal::Rect {
                    x: rect.x,
                    y: rect.y,
                    w: rect.w,
                    h: rect.h,
                };
                unsafe { self.raw().set_viewport(&r, depth_min..depth_max) };
            }
            ArcRenderCommand::SetScissor(rect) => {
                let r = hal::Rect {
                    x: rect.x,
                    y: rect.y,
                    w: rect.w,
                    h: rect.h,
                };
                unsafe { self.raw().set_scissor_rect(&r) };
            }
            ArcRenderCommand::SetImmediate {
                offset,
                size_bytes,
                values_offset,
            } => {
                let Some(layout) = self.layout.clone() else {
                    return Err(super::pass::MissingPipeline.into());
                };
                let start = values_offset.unwrap_or(0) as usize;
                let end = start + (size_bytes / wgt::IMMEDIATE_DATA_ALIGNMENT) as usize;
                let data = &base.immediates_data[start..end];
                unsafe {
                    self.data
                        .encoder
                        .raw
                        .set_immediates(layout.raw()?, offset, data)
                };
            }
            ArcRenderCommand::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => unsafe {
                self.raw()
                    .draw(first_vertex, vertex_count, first_instance, instance_count)
            },
            ArcRenderCommand::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => unsafe {
                self.raw().draw_indexed(
                    first_index,
                    index_count,
                    base_vertex,
                    first_instance,
                    instance_count,
                )
            },
            ArcRenderCommand::DrawMeshTasks {
                group_count_x,
                group_count_y,
                group_count_z,
            } => unsafe {
                self.raw()
                    .draw_mesh_tasks(group_count_x, group_count_y, group_count_z)
            },
            ArcRenderCommand::DrawIndirect {
                buffer,
                offset,
                count,
                family,
                ..
            } => {
                self.indirect(&guard, &buffer, offset, count, family)?;
                self.keep(buffer);
            }
            ArcRenderCommand::MultiDrawIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_buffer_offset,
                max_count,
                family,
            } => {
                {
                    let raw = Self::buffer(&guard, &buffer)?;
                    let count_raw = Self::buffer(&guard, &count_buffer)?;
                    let enc = self.data.encoder.raw.as_mut();
                    unsafe {
                        match family {
                            DrawCommandFamily::Draw => enc.draw_indirect_count(
                                raw,
                                offset,
                                count_raw,
                                count_buffer_offset,
                                max_count,
                            ),
                            DrawCommandFamily::DrawIndexed => enc.draw_indexed_indirect_count(
                                raw,
                                offset,
                                count_raw,
                                count_buffer_offset,
                                max_count,
                            ),
                            DrawCommandFamily::DrawMeshTasks => enc.draw_mesh_tasks_indirect_count(
                                raw,
                                offset,
                                count_raw,
                                count_buffer_offset,
                                max_count,
                            ),
                        }
                    }
                }
                self.keep(buffer);
                self.keep(count_buffer);
            }
            ArcRenderCommand::PushDebugGroup { color: _, len } => {
                self.data.debug_scope_depth += 1;
                if let Some(label) = self.label(base, len) {
                    unsafe { self.data.encoder.raw.begin_debug_marker(label) };
                }
            }
            ArcRenderCommand::PopDebugGroup => {
                self.data.debug_scope_depth = self.data.debug_scope_depth.saturating_sub(1);
                if !self.discards_labels() {
                    unsafe { self.raw().end_debug_marker() };
                }
            }
            ArcRenderCommand::InsertDebugMarker { color: _, len } => {
                if let Some(label) = self.label(base, len) {
                    unsafe { self.data.encoder.raw.insert_debug_marker(label) };
                }
            }
            ArcRenderCommand::WriteTimestamp {
                query_set,
                query_index,
            } => {
                let query_set = self
                    .data
                    .trackers
                    .query_sets
                    .insert_single(query_set)
                    .clone();
                unsafe {
                    self.data
                        .encoder
                        .raw
                        .write_timestamp(query_set.try_raw(&guard)?, query_index)
                };
            }
            ArcRenderCommand::BeginOcclusionQuery { query_index } => {
                let set = self
                    .occlusion_query_set
                    .clone()
                    .ok_or(RenderPassErrorInner::MissingOcclusionQuerySet)?;
                unsafe {
                    self.data
                        .encoder
                        .raw
                        .begin_query(set.try_raw(&guard)?, query_index)
                };
                self.active_query = Some((set, query_index));
            }
            ArcRenderCommand::BeginPipelineStatisticsQuery {
                query_set,
                query_index,
            } => {
                let set = self
                    .data
                    .trackers
                    .query_sets
                    .insert_single(query_set)
                    .clone();
                unsafe {
                    self.data
                        .encoder
                        .raw
                        .begin_query(set.try_raw(&guard)?, query_index)
                };
                self.active_query = Some((set, query_index));
            }
            ArcRenderCommand::EndOcclusionQuery | ArcRenderCommand::EndPipelineStatisticsQuery => {
                if let Some((set, index)) = self.active_query.take() {
                    unsafe { self.data.encoder.raw.end_query(set.try_raw(&guard)?, index) };
                }
            }
            ArcRenderCommand::ExecuteBundle(bundle) => {
                let bundle = self.data.trackers.bundles.insert_single(bundle).clone();
                let mut batcher = crate::indirect_validation::DrawBatcher::new();
                unsafe {
                    bundle.execute(
                        self.data.encoder.raw.as_mut(),
                        &mut self.data.indirect_draw_validation_resources,
                        &mut batcher,
                        &guard,
                    )
                }
                .map_err(|e| match e {
                    super::bundle::ExecutionError::Device(e) => RenderPassErrorInner::Device(e),
                    super::bundle::ExecutionError::DestroyedResource(e) => {
                        super::RenderCommandError::DestroyedResource(e).into()
                    }
                    super::bundle::ExecutionError::Unimplemented(what) => {
                        super::RenderCommandError::Unimplemented(what).into()
                    }
                })?;
                // A bundle leaves nothing bound.
                self.layout = None;
                self.bound = 0;
            }
        }
        Ok(())
    }

    fn indirect(
        &mut self,
        guard: &SnatchGuard,
        buffer: &Buffer,
        offset: BufferAddress,
        count: u32,
        family: DrawCommandFamily,
    ) -> Result<(), RenderPassErrorInner> {
        let raw = Self::buffer(guard, buffer)?;
        let enc = self.data.encoder.raw.as_mut();
        unsafe {
            match family {
                DrawCommandFamily::Draw => enc.draw_indirect(raw, offset, count),
                DrawCommandFamily::DrawIndexed => enc.draw_indexed_indirect(raw, offset, count),
                DrawCommandFamily::DrawMeshTasks => {
                    enc.draw_mesh_tasks_indirect(raw, offset, count)
                }
            }
        }
        Ok(())
    }

    fn discards_labels(&self) -> bool {
        self.device
            .instance_flags
            .contains(wgt::InstanceFlags::DISCARD_HAL_LABELS)
    }

    fn label<'b>(
        &self,
        base: &'b BasePass<ArcRenderCommand, RenderPassError>,
        len: usize,
    ) -> Option<&'b str> {
        if self.discards_labels() {
            return None;
        }
        let start = base.string_data.len() - len;
        core::str::from_utf8(&base.string_data[start..]).ok()
    }
}

/// Records `command` in `base`, or runs it when the pass is live. A live
/// pass keeps none of its data: what the command refers to in `base` is
/// cleared once it has run.
pub(super) fn record(
    live: &mut Option<Box<LivePass>>,
    base: &mut BasePass<ArcRenderCommand, RenderPassError>,
    command: ArcRenderCommand,
) {
    let Some(live) = live.as_deref_mut() else {
        base.commands.push(command);
        return;
    };
    if let Err(e) = live.exec(base, command) {
        base.error
            .get_or_insert(e.map_pass_err(PassErrorScope::Pass));
    }
    base.dynamic_offsets.clear();
    base.string_data.clear();
    base.immediates_data.clear();
}

/// Moves a live pass's encoder state out of `status`.
pub(super) fn take_locked(status: &mut super::CommandEncoderStatus) -> CommandBufferMutable {
    match mem::replace(status, super::CommandEncoderStatus::LockedLive) {
        super::CommandEncoderStatus::Locked(data) => data,
        _ => unreachable!("a pass starts on a locked encoder"),
    }
}
