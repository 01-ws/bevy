use crate::tonemapping::{
    TonemappingLuts, TonemappingPipeline, ViewFinishPipeline, ViewTonemappingPipeline,
};

use bevy_ecs::prelude::*;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_asset::RenderAssets,
    render_resource::{
        BindGroup, BindGroupEntries, BufferId, LoadOp, Operations, PipelineCache,
        RenderPassColorAttachment, RenderPassDescriptor, StoreOp, TextureViewId,
    },
    renderer::{RenderContext, ViewQuery},
    texture::{FallbackImage, GpuImage},
    view::{FinishedInOnePass, ViewTarget, ViewUniformOffset, ViewUniforms},
};

use super::{get_lut_bindings, Tonemapping};

/// Cached bind group state for tonemapping.
// mythics-engine patch: up to four bind groups are kept. Upstream kept
// one. The source is one of the view's two main textures by turns, and which
// one a frame starts on carries over from the frame before, so with an odd
// number of post-process writes a frame the source was the other texture every
// frame and the one kept bind group was made again every frame.
#[derive(Default)]
pub struct TonemappingBindGroupCache {
    cached: Vec<(BufferId, TextureViewId, TextureViewId, BindGroup)>,
    last_tonemapping: Option<Tonemapping>,
    /// mythics-engine patch: the picture is finished in one pass, with these settings.
    vignette: Option<BufferId>,
    /// mythics-engine patch: and enlarged on its way.
    upscaled: bool,
}

pub fn tonemapping(
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewUniformOffset,
        &ViewTarget,
        &ViewTonemappingPipeline,
        &Tonemapping,
        Option<&FinishedInOnePass>,
        Option<&ViewFinishPipeline>,
    )>,
    pipeline_cache: Res<PipelineCache>,
    tonemapping_pipeline: Res<TonemappingPipeline>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    fallback_image: Res<FallbackImage>,
    view_uniforms: Res<ViewUniforms>,
    tonemapping_luts: Res<TonemappingLuts>,
    mut cache: Local<TonemappingBindGroupCache>,
    mut ctx: RenderContext,
) {
    let (
        camera,
        view_uniform_offset,
        target,
        view_tonemapping_pipeline,
        tonemapping,
        finished,
        finish_pipeline,
    ) = view.into_inner();

    if !tonemapping.is_enabled() {
        return;
    }

    if !camera.hdr {
        return;
    }

    // mythics-engine patch: the picture is finished in one pass, with a pipeline of its own.
    let pipeline_id = match (finished, finish_pipeline) {
        (Some(_), Some(pipeline)) => pipeline.0,
        _ => view_tonemapping_pipeline.0,
    };
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_id) else {
        return;
    };

    let view_uniforms_buffer = &view_uniforms.uniforms;
    let view_uniforms_id = view_uniforms_buffer.buffer().unwrap().id();

    // mythics-engine patch: the picture is finished in one pass. It is written to the window
    // then, and the main texture stays the one it was.
    let vignette = finished.and_then(|finished| finished.vignette.as_ref());
    let on_the_window = finished.and_then(|_| target.finish_on_the_window());
    let (source, attachment) = match on_the_window {
        Some(attachment) => (target.main_texture_view(), attachment),
        None => {
            let post_process = target.post_process_write();
            (
                post_process.source,
                RenderPassColorAttachment {
                    view: post_process.destination,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Default::default()), // TODO shouldn't need to be cleared
                        store: StoreOp::Store,
                    },
                },
            )
        }
    };
    // Which layout the kept bind groups are of, and over whose settings.
    let vignette_id = vignette.map(|buffer| buffer.id());
    let upscaled = finished.is_some_and(|finished| finished.upscaled);
    if cache.vignette != vignette_id || cache.upscaled != upscaled {
        cache.vignette = vignette_id;
        cache.upscaled = upscaled;
        cache.cached.clear();
    }

    let tonemapping_changed = cache.last_tonemapping != Some(*tonemapping);
    if tonemapping_changed {
        cache.last_tonemapping = Some(*tonemapping);
        cache.cached.clear();
    }

    let source_id = source.id();
    let fallback_lut_id = fallback_image.d3.texture_view.id();
    let kept = cache
        .cached
        .iter()
        .position(|(buffer_id, texture_id, lut_id, _)| {
            view_uniforms_id == *buffer_id && source_id == *texture_id && *lut_id != fallback_lut_id
        });
    let kept = match kept {
        Some(kept) => kept,
        None => {
            let lut_bindings =
                get_lut_bindings(&gpu_images, &tonemapping_luts, tonemapping, &fallback_image);

            let layout = tonemapping_pipeline.layout(vignette.is_some(), upscaled);
            let layout = pipeline_cache.get_bind_group_layout(layout);
            let sampler = tonemapping_pipeline.sampler(upscaled);
            let bind_group = match vignette {
                Some(vignette) => ctx.render_device().create_bind_group(
                    None,
                    &layout,
                    &BindGroupEntries::sequential((
                        view_uniforms_buffer,
                        source,
                        sampler,
                        lut_bindings.0,
                        lut_bindings.1,
                        vignette.as_entire_binding(),
                    )),
                ),
                None => ctx.render_device().create_bind_group(
                    None,
                    &layout,
                    &BindGroupEntries::sequential((
                        view_uniforms_buffer,
                        source,
                        sampler,
                        lut_bindings.0,
                        lut_bindings.1,
                    )),
                ),
            };

            // Two for each view that is tonemapped; more than four are other
            // textures (a window resized), and the old ones are let go.
            if cache.cached.len() >= 4 {
                cache.cached.clear();
            }
            cache
                .cached
                .push((view_uniforms_id, source_id, lut_bindings.0.id(), bind_group));
            cache.cached.len() - 1
        }
    };
    let bind_group = &cache.cached[kept].3;

    let pass_descriptor = RenderPassDescriptor {
        label: Some("tonemapping"),
        color_attachments: &[Some(attachment)],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "tonemapping");

    {
        let mut render_pass = ctx.command_encoder().begin_render_pass(&pass_descriptor);

        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, bind_group, &[view_uniform_offset.offset]);
        render_pass.draw(0..3, 0..1);
    }

    time_span.end(ctx.command_encoder());
}
