use crate::diagnostic::internal::DiagnosticsRecorder;
use crate::render_phase::TrackedRenderPass;
use crate::render_resource::{CommandEncoder, RenderPassDescriptor};
use crate::renderer::{wgpu_wrapper, RenderDevice};
use alloc::borrow::Cow;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::change_detection::Tick;
use bevy_ecs::component::ComponentId;
use bevy_ecs::prelude::*;
use bevy_ecs::query::{QueryData, QueryFilter, QueryState};
use bevy_ecs::system::{
    Deferred, SystemAccess, SystemBuffer, SystemMeta, SystemName, SystemParam,
    SystemParamValidationError,
};
use bevy_ecs::world::unsafe_world_cell::UnsafeWorldCell;
use bevy_ecs::world::DeferredWorld;
#[cfg(feature = "trace")]
use bevy_log::info_span;
#[cfg(not(target_arch = "wasm32"))]
use bevy_tasks::ComputeTaskPool;
use core::marker::PhantomData;
use wgpu::CommandBuffer;

#[derive(Default)]
struct PendingCommandBuffersInner {
    commands: Vec<PendingCommandBuffer>,
    /// Whether [`PendingCommandBuffers::finish`] has handed out command buffers since the last
    /// [`PendingCommandBuffers::take_finished_any`].
    finished_any: bool,
}

enum PendingCommandBuffer {
    Buffer(CommandBuffer),
    /// mythics-engine patch: an encoder whose finishing was begun on the
    /// pool when it joined the frame's list ([`FRAME_ENCODERS_ARE_FINISHED`]).
    #[cfg(not(target_arch = "wasm32"))]
    Finishing(bevy_tasks::Task<CommandBuffer>),
    Encoder {
        encoder: CommandEncoder,
        // mythics-engine patch: the profiler names it whether or not Bevy traces.
        name: Cow<'static, str>,
    },
}

wgpu_wrapper!(struct WgpuPendingCommandBuffersInner(PendingCommandBuffersInner));

/// A resource that holds command buffers and encoders that are pending submission to the render queue.
#[derive(Resource)]
pub struct PendingCommandBuffers(WgpuPendingCommandBuffersInner);

impl Default for PendingCommandBuffers {
    fn default() -> Self {
        Self(WgpuPendingCommandBuffersInner::new(
            PendingCommandBuffersInner::default(),
        ))
    }
}

impl PendingCommandBuffers {
    pub fn push(&mut self, buffers: impl IntoIterator<Item = CommandBuffer>) {
        self.0
            .commands
            .extend(buffers.into_iter().map(PendingCommandBuffer::Buffer));
    }

    fn append(&mut self, commands: &mut Vec<PendingCommandBuffer>) {
        // mythics-engine patch: an encoder is finished from the moment
        // its system is done with it.
        #[cfg(not(target_arch = "wasm32"))]
        if FRAME_ENCODERS_ARE_FINISHED.load(core::sync::atomic::Ordering::Relaxed)
            == ENCODERS_FINISHED_AS_THEY_CLOSE
        {
            self.0.commands.extend(commands.drain(..).map(begun));
            return;
        }
        self.0.commands.append(commands);
    }

    pub fn push_encoder(&mut self, encoder: CommandEncoder, name: impl Into<Cow<'static, str>>) {
        let command = PendingCommandBuffer::Encoder {
            encoder,
            name: name.into(),
        };
        // mythics-engine patch: as in `append`.
        #[cfg(not(target_arch = "wasm32"))]
        let command = if FRAME_ENCODERS_ARE_FINISHED.load(core::sync::atomic::Ordering::Relaxed)
            == ENCODERS_FINISHED_AS_THEY_CLOSE
        {
            begun(command)
        } else {
            command
        };
        self.0.commands.push(command);
    }

    pub fn finish(&mut self) -> impl Iterator<Item = CommandBuffer> {
        #[cfg(feature = "trace")]
        let _finish_command_buffers_span = info_span!("finish_command_buffers").entered();
        // mythics-engine patch: spans for the profiler.
        let _timed = mythics_patches::spans::part("finish_command_buffers");

        self.0.finished_any |= !self.0.commands.is_empty();
        let commands = self.0.commands.drain(..);

        #[cfg(target_arch = "wasm32")]
        {
            finish_sequential(commands)
        }

        // mythics-engine patch: when the frame's encoders are finished.
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Every encoder's finishing begun already, or to be done in turn:
            // each is waited for in its place, with no tasks made to wait.
            let begun_or_in_turn = FRAME_ENCODERS_ARE_FINISHED
                .load(core::sync::atomic::Ordering::Relaxed)
                != ENCODERS_FINISHED_AT_THE_END
                || commands
                    .as_slice()
                    .iter()
                    .all(|command| !matches!(command, PendingCommandBuffer::Encoder { .. }));
            if begun_or_in_turn {
                commands
                    .map(|command| match command {
                        PendingCommandBuffer::Buffer(command_buffer) => command_buffer,
                        PendingCommandBuffer::Encoder { encoder, .. } => encoder.finish(),
                        PendingCommandBuffer::Finishing(task) => bevy_tasks::block_on(task),
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
            } else {
                finish_parallel(commands).collect::<Vec<_>>().into_iter()
            }
        }
    }

    /// Returns whether [`finish`](Self::finish) has handed out command buffers, which its caller
    /// submits, since the last call of this method.
    pub(crate) fn take_finished_any(&mut self) -> bool {
        core::mem::take(&mut self.0.finished_any)
    }

    pub fn is_empty(&self) -> bool {
        self.0.commands.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.commands.len()
    }
}

/// mythics-engine patch: when the frame's command encoders are finished.
///
/// `wgpu` writes a pass down for the driver when its encoder is finished, not
/// when the pass is recorded, so finishing is where most of an encoder's cost
/// is. Upstream keeps every encoder of the frame until the frame is handed to
/// the card, then finishes each as a task of its own on the compute pool
/// (`finish_parallel`) and waits for them all: some thirty tasks a frame under
/// one encoder a render system, and the render thread stands still for as
/// long as they take together.
///
/// [`ENCODERS_FINISHED_AS_THEY_CLOSE`] begins an encoder's task when its
/// system is done with it, so the pool works on it while the render thread
/// records the passes that follow, and the hand-over waits only for what is
/// not done yet. The command buffers are submitted in the same order.
/// [`ENCODERS_FINISHED_AT_THE_END`] is upstream; [`ENCODERS_FINISHED_IN_TURN`]
/// finishes them one after another on the thread that hands the frame over,
/// which a run uses to measure the three against each other.
pub static FRAME_ENCODERS_ARE_FINISHED: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(ENCODERS_FINISHED_AS_THEY_CLOSE);

/// As Bevy 0.20.1 comes: all at the hand-over, each a task on the pool.
pub const ENCODERS_FINISHED_AT_THE_END: u8 = 0;
/// One after another at the hand-over, on the thread that asks.
pub const ENCODERS_FINISHED_IN_TURN: u8 = 1;
/// Each from the moment its system is done with it, on the pool.
pub const ENCODERS_FINISHED_AS_THEY_CLOSE: u8 = 2;

/// mythics-engine patch: spans for the profiler. An encoder is finished on a thread of the
/// pool, so whose it is has to be said with it.
fn finishing(name: &str) -> Option<mythics_patches::spans::Span> {
    mythics_patches::spans::recording()
        .then(|| mythics_patches::spans::part(&alloc::format!("finish_command_buffer: {name}")))
}

/// `command` with its finishing begun on the pool, if it is an encoder.
#[cfg(not(target_arch = "wasm32"))]
fn begun(command: PendingCommandBuffer) -> PendingCommandBuffer {
    match command {
        PendingCommandBuffer::Encoder {
            encoder,
            name,
        } => PendingCommandBuffer::Finishing(ComputeTaskPool::get().spawn(async move {
            #[cfg(feature = "trace")]
            let _span = info_span!("finish_command_buffer", system = name.as_ref()).entered();
            let _timed = finishing(&name);
            encoder.finish()
        })),
        other => other,
    }
}

/// Finishes pending command buffers sequentially, preserving their order.
///
/// Used on wasm, where wgpu command encoders and buffers are `!Send` and so
/// cannot be finished across task pool threads.
#[cfg(target_arch = "wasm32")]
fn finish_sequential(
    commands: impl Iterator<Item = PendingCommandBuffer>,
) -> impl Iterator<Item = CommandBuffer> {
    commands.into_iter().map(|command| match command {
        PendingCommandBuffer::Buffer(command_buffer) => command_buffer,
        PendingCommandBuffer::Encoder { encoder, .. } => encoder.finish(),
    })
}

/// Finishes pending command encoders in parallel on the [`ComputeTaskPool`],
/// then reassembles the command buffers in their original order.
#[cfg(not(target_arch = "wasm32"))]
fn finish_parallel(
    commands: impl Iterator<Item = PendingCommandBuffer>,
) -> impl Iterator<Item = CommandBuffer> {
    let mut command_buffers = Vec::with_capacity(commands.size_hint().0);
    let mut finished_encoders = ComputeTaskPool::get().scope(|scope| {
        for (index, command) in commands.into_iter().enumerate() {
            match command {
                PendingCommandBuffer::Buffer(command_buffer) => {
                    command_buffers.push((index, command_buffer));
                }
                // mythics-engine patch: begun earlier; waited for here.
                PendingCommandBuffer::Finishing(task) => {
                    scope.spawn(async move { (index, task.await) });
                }
                PendingCommandBuffer::Encoder {
                    encoder,
                    name,
                } => {
                    scope.spawn(async move {
                        #[cfg(feature = "trace")]
                        let _span =
                            info_span!("finish_command_buffer", system = name.as_ref()).entered();
                        let _timed = finishing(&name);
                        (index, encoder.finish())
                    });
                }
            }
        }
    });

    command_buffers.append(&mut finished_encoders);
    command_buffers.sort_unstable_by_key(|(index, _)| *index);
    command_buffers
        .into_iter()
        .map(|(_, command_buffer)| command_buffer)
}

#[derive(Default)]
struct RenderContextStateInner {
    command_encoder: Option<CommandEncoder>,
    commands: Vec<PendingCommandBuffer>,
    render_device: Option<RenderDevice>,
}

impl RenderContextStateInner {
    fn flush_encoder(&mut self) {
        if let Some(encoder) = self.command_encoder.take() {
            self.commands.push(PendingCommandBuffer::Encoder {
                encoder,
                name: "RenderContextState::flush_encoder".into(),
            });
        }
    }
}

wgpu_wrapper!(struct WgpuRenderContextStateInner(RenderContextStateInner));

/// A resource that holds the current render context state, including command encoder and command buffers.
/// This is used internally by the [`RenderContext`] system parameter. Implements [`SystemBuffer`] to
/// append command buffers and unfinished encoders in topological system order. Pending encoders are
/// finished in parallel immediately before submission.
pub struct RenderContextState(WgpuRenderContextStateInner);

impl Default for RenderContextState {
    fn default() -> Self {
        Self(WgpuRenderContextStateInner::new(
            RenderContextStateInner::default(),
        ))
    }
}

impl RenderContextState {
    fn flush_encoder(&mut self) {
        self.0.flush_encoder();
    }

    fn command_encoder(&mut self, label: &str) -> &mut CommandEncoder {
        let render_device = self
            .0
            .render_device
            .clone()
            .expect("RenderDevice must be set before accessing command_encoder");

        self.0.command_encoder.get_or_insert_with(|| {
            render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        })
    }
}

impl SystemBuffer for RenderContextState {
    fn queue(&mut self, _system_meta: &SystemMeta, mut world: DeferredWorld) {
        #[cfg(feature = "trace")]
        let _span =
            info_span!("RenderContextState::apply", system = %_system_meta.name()).entered();

        let inner = &mut *self.0;

        inner.flush_encoder();

        for command in &mut inner.commands {
            if let PendingCommandBuffer::Encoder { name, .. } = command {
                *name = _system_meta.name().clone().into();
            }
        }

        if !inner.commands.is_empty() {
            let mut pending = world.resource_mut::<PendingCommandBuffers>();
            pending.append(&mut inner.commands);
        }

        inner.render_device = None;
    }
}

/// A system parameter that provides access to a command encoder and render device for issuing
/// rendering commands inside any system running beneath the root [`super::RenderGraph`] schedule in the
/// [`super::render_system`] system.
#[derive(SystemParam)]
pub struct RenderContext<'w, 's> {
    state: Deferred<'s, RenderContextState>,
    system_name: SystemName,
    render_device: Res<'w, RenderDevice>,
    diagnostics_recorder: Option<Res<'w, DiagnosticsRecorder>>,
}

impl<'w, 's> RenderContext<'w, 's> {
    fn ensure_device(&mut self) {
        if self.state.0.render_device.is_none() {
            self.state.0.render_device = Some(self.render_device.clone());
        }
    }

    /// Returns the render device associated with this render context.
    pub fn render_device(&self) -> &RenderDevice {
        &self.render_device
    }

    /// Returns the diagnostics recorder, if available.
    pub fn diagnostic_recorder(&self) -> Option<Res<'w, DiagnosticsRecorder>> {
        self.diagnostics_recorder.as_ref().map(Res::clone)
    }

    /// Returns the current command encoder, creating one if it does not already exist.
    pub fn command_encoder(&mut self) -> &mut CommandEncoder {
        self.ensure_device();
        self.state.command_encoder(self.system_name.as_str())
    }

    /// Begins a tracked render pass with the given descriptor.
    pub fn begin_tracked_render_pass<'a>(
        &'a mut self,
        descriptor: RenderPassDescriptor<'_>,
    ) -> TrackedRenderPass<'a> {
        self.ensure_device();

        let command_encoder = self.state.0.command_encoder.get_or_insert_with(|| {
            self.render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(self.system_name.as_str()),
                })
        });

        let render_pass = command_encoder.begin_render_pass(&descriptor);
        TrackedRenderPass::new(&self.render_device, render_pass)
    }

    /// Adds a finished command buffer to be submitted later.
    pub fn add_command_buffer(&mut self, command_buffer: CommandBuffer) {
        self.state.flush_encoder();
        self.state
            .0
            .commands
            .push(PendingCommandBuffer::Buffer(command_buffer));
    }
}

/// A system parameter that can be used to explicitly flush pending command buffers to the render queue.
/// This is typically not necessary, as command buffers are automatically flushed at the end of each
/// render system. However, in some cases it may be useful to flush command buffers earlier.
#[derive(SystemParam)]
pub struct FlushCommands<'w> {
    pending: ResMut<'w, PendingCommandBuffers>,
    queue: Res<'w, super::RenderQueue>,
}

impl<'w> FlushCommands<'w> {
    /// Flushes all pending command buffers to the render queue.
    pub fn flush(&mut self) {
        let mut buffers = self.pending.finish().peekable();
        if buffers.peek().is_some() {
            self.queue.submit(buffers);
        }
    }
}

/// The entity corresponding to the current view being rendered.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Deref, DerefMut)]
pub struct CurrentView(pub Entity);

/// A query that fetches components for the entity corresponding to the current view being rendered,
/// as defined by the [`CurrentView`] resource, equivalent to `query.get(current_view.entity())`.
pub struct ViewQuery<'w, 's, D: QueryData, F: QueryFilter = ()> {
    entity: Entity,
    item: D::Item<'w, 's>,
    _filter: PhantomData<F>,
}

impl<'w, 's, D: QueryData, F: QueryFilter> ViewQuery<'w, 's, D, F> {
    #[inline]
    pub fn entity(&self) -> Entity {
        self.entity
    }

    #[inline]
    pub fn into_inner(self) -> D::Item<'w, 's> {
        self.item
    }
}

pub struct ViewQueryState<D: QueryData, F: QueryFilter> {
    resource_id: ComponentId,
    query_state: QueryState<D, F>,
}

// SAFETY: ViewQuery accesses the CurrentView resource (read) and query components.
// Access is properly registered in init_access.
unsafe impl<'a, D: QueryData + 'static, F: QueryFilter + 'static> SystemParam
    for ViewQuery<'a, '_, D, F>
{
    type State = ViewQueryState<D, F>;
    type Item<'w, 's> = ViewQuery<'w, 's, D, F>;

    fn init_state(world: &mut World) -> Self::State {
        ViewQueryState {
            resource_id: world
                .components_registrator()
                .register_component::<CurrentView>(),
            query_state: QueryState::new(world),
        }
    }

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        world: &mut World,
    ) {
        let component_access_set = system_access.require_shared_access::<Self>(system_meta);
        component_access_set.add_resource_read(state.resource_id);

        <Query<'_, '_, D, F> as SystemParam>::init_access(
            &state.query_state,
            system_meta,
            system_access,
            world,
        );
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Result<Self::Item<'w, 's>, SystemParamValidationError> {
        // SAFETY: We have registered resource read access in init_access
        let current_view = unsafe { world.get_resource::<CurrentView>() };

        let Some(current_view) = current_view else {
            return Err(SystemParamValidationError::skipped::<Self>(
                "CurrentView resource not present",
            ));
        };

        let entity = current_view.entity();

        // SAFETY: Query state access is properly registered in init_access.
        // The caller ensures the world matches the one used in init_state.
        let item = unsafe { state.query_state.get_unchecked(world, entity) }.map_err(|_| {
            SystemParamValidationError::skipped::<Self>("Current view entity does not match query")
        })?;

        Ok(ViewQuery {
            entity,
            item,
            _filter: PhantomData,
        })
    }
}

// SAFETY: ViewQuery with ReadOnlyQueryData only reads from the world.
unsafe impl<'w, 's, D: bevy_ecs::query::ReadOnlyQueryData + 'static, F: QueryFilter + 'static>
    bevy_ecs::system::ReadOnlySystemParam for ViewQuery<'w, 's, D, F>
{
}
