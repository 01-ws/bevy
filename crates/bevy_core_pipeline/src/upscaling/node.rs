use crate::{blit::BlitPipeline, upscaling::ViewUpscalingPipeline};
use bevy_camera::{CameraOutputMode, ClearColor, ClearColorConfig};
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_resource::{BindGroup, PipelineCache, RenderPassDescriptor, TextureViewId},
    renderer::{RenderContext, ViewQuery},
    view::{FinishedInOnePass, IsOnTheWindow, ViewTarget},
};

// mythics-engine patch: the kept bind groups are held for each view, two
// a view. Upstream kept one for the system. A view's main texture is one of
// two by turns (`ViewTarget::post_process_write`), and which one a frame ends
// on carries over to the next frame, so a camera with an odd number of such
// writes a frame (tonemapping alone, say) ends on the other texture every
// frame and the one kept bind group was made again every frame; and two
// cameras that do not share a main texture (a world camera and an interface
// camera) each replaced the other's.
#[derive(Default)]
pub struct UpscalingBindGroupCache {
    cached: EntityHashMap<Vec<(TextureViewId, BindGroup)>>,
}

pub fn upscaling(
    view: ViewQuery<(
        &ViewTarget,
        &ViewUpscalingPipeline,
        Option<&ExtractedCamera>,
        // mythics-engine patch: a camera draws on the window itself, and the picture is
        // finished in one pass: there is nothing to bring to the window then.
        Has<IsOnTheWindow>,
        Has<FinishedInOnePass>,
    )>,
    // mythics-engine patch: the views there are, to let go of the bind
    // groups of one that is gone.
    views: Query<(), With<ViewTarget>>,
    pipeline_cache: Res<PipelineCache>,
    blit_pipeline: Res<BlitPipeline>,
    clear_color_global: Res<ClearColor>,
    mut cache: Local<UpscalingBindGroupCache>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();
    let (target, upscaling_target, camera, is_on_the_window, is_finished) = view.into_inner();
    if is_on_the_window || is_finished {
        return;
    }

    let clear_color = if let Some(camera) = camera {
        match camera.output_mode {
            CameraOutputMode::Write { clear_color, .. } => clear_color,
            CameraOutputMode::Skip => return,
        }
    } else {
        ClearColorConfig::Default
    };
    let clear_color = match clear_color {
        ClearColorConfig::Default => Some(clear_color_global.0),
        ClearColorConfig::Custom(color) => Some(color),
        ClearColorConfig::None => None,
    };
    let converted_clear_color = clear_color.map(Into::into);

    // texture to be upscaled to the output texture
    let main_texture_view = target.main_texture_view();

    let main_texture_view_id = main_texture_view.id();
    let kept = cache.cached.entry(view_entity).or_default();
    if !kept.iter().any(|(id, _)| *id == main_texture_view_id) {
        let bind_group = blit_pipeline.create_bind_group(
            ctx.render_device(),
            main_texture_view,
            &pipeline_cache,
        );
        // A third texture is a new target (the window was resized): the bind
        // groups over the old two are let go with it.
        if kept.len() >= 2 {
            kept.clear();
        }
        kept.push((main_texture_view_id, bind_group));
        // A bind group holds its texture: none is kept for a view that is gone.
        cache.cached.retain(|entity, _| views.contains(*entity));
    }
    let Some((_, bind_group)) = cache.cached.get(&view_entity).and_then(|kept| {
        kept.iter()
            .find(|(id, _)| *id == main_texture_view_id)
    }) else {
        return;
    };

    let Some(out_attachment) = target.out_texture_color_attachment(converted_clear_color) else {
        return;
    };

    let pass_descriptor = RenderPassDescriptor {
        label: Some("upscaling"),
        color_attachments: &[Some(out_attachment)],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    };

    let Some(pipeline) = pipeline_cache.get_render_pipeline(upscaling_target.0) else {
        // we need to do some work on the swapchain to avoid uninitialized-drawable
        // artifacts (a pink/magenta screen) on Metal platforms
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        ctx.command_encoder().begin_render_pass(&pass_descriptor);
        return;
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "upscaling");

    {
        let mut render_pass = ctx.command_encoder().begin_render_pass(&pass_descriptor);

        if let Some(camera) = camera
            && let Some(viewport) = &camera.viewport
        {
            let size = viewport.physical_size;
            let position = viewport.physical_position;
            render_pass.set_scissor_rect(position.x, position.y, size.x, size.y);
        }

        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }

    time_span.end(ctx.command_encoder());
}
