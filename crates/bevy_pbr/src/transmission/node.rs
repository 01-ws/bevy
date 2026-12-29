use crate::{ScreenSpaceTransmission, Transmissive3d, ViewTransmissionTexture};

use bevy_camera::{MainPassResolutionOverride, Viewport};
use bevy_ecs::prelude::*;
use bevy_image::ToExtents;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_phase::ViewSortedRenderPhases,
    render_resource::{RenderPassDescriptor, StoreOp},
    renderer::{RenderContext, ViewQuery},
    view::{ExtractedView, ViewDepthStencilTexture, ViewTarget},
};
use core::ops::Range;
use tracing::error;
#[cfg(feature = "trace")]
use tracing::info_span;

/// mythics-engine patch: the multisampled picture is resolved once.
///
/// Before the opaque pass: where this pass will copy the picture, the opaque
/// pass resolves it as it ends. A pass begun for the resolve alone would read
/// every sample back.
pub fn announce_the_transmissive_copy(
    view: ViewQuery<(&ExtractedView, &ScreenSpaceTransmission, &ViewTarget)>,
    transmissive_phases: Res<ViewSortedRenderPhases<Transmissive3d>>,
) {
    let (extracted_view, transmission_settings, target) = view.into_inner();
    if transmission_settings.steps > 0
        && transmissive_phases
            .get(&extracted_view.retained_view_entity)
            .is_some_and(|phase| !phase.items.is_empty())
    {
        target.resolve_with_the_next_pass();
    }
}

pub fn main_transmissive_pass_3d(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ExtractedView,
        &ScreenSpaceTransmission,
        &ViewTarget,
        Option<&ViewTransmissionTexture>,
        &ViewDepthStencilTexture,
        Option<&MainPassResolutionOverride>,
    )>,
    transmissive_phases: Res<ViewSortedRenderPhases<Transmissive3d>>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();

    let (
        camera,
        extracted_view,
        transmission_settings,
        target,
        transmission,
        depth,
        resolution_override,
    ) = view.into_inner();

    let Some(transmissive_phase) = transmissive_phases.get(&extracted_view.retained_view_entity)
    else {
        return;
    };

    let Some(physical_target_size) = camera.physical_target_size else {
        return;
    };

    #[cfg(feature = "trace")]
    let _main_transmissive_pass_3d_span = info_span!("main_transmissive_pass_3d").entered();

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    // mythics-engine patch: the multisampled picture is resolved once.
    // With nothing to draw no pass is begun, and no attachment is taken for one.
    if transmissive_phase.items.is_empty() {
        return;
    }

    // mythics-engine patch: the multisampled picture is resolved once.
    // The colour attachment is taken for each pass begun, since each leaves
    // the picture unresolved again; the depth attachment once, as upstream.
    let depth_stencil_attachment = Some(depth.get_attachment_after_the_prepass(StoreOp::Store));

    if !transmissive_phase.items.is_empty() {
        let steps = transmission_settings.steps;
        if steps > 0 {
            let transmission =
                transmission.expect("`ViewTransmissionTexture` should exist at this point");

            // `transmissive_phase.items` are depth sorted, so we split them into N = `steps`
            // ranges, rendering them back-to-front in multiple steps, allowing multiple levels of transparency.
            for range in split_range(0..transmissive_phase.items.len(), steps) {
                // mythics-engine patch: the multisampled picture is
                // resolved once. The copy reads the resolved picture, so what
                // the passes before this one left is resolved first.
                if let Some(attachment) = target.take_unresolved_color_attachment() {
                    let time_span =
                        diagnostics.time_span(ctx.command_encoder(), "resolve_before_transmission");
                    drop(
                        ctx.command_encoder()
                            .begin_render_pass(&RenderPassDescriptor {
                                label: Some("resolve_before_transmission"),
                                color_attachments: &[Some(attachment)],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                                multiview_mask: None,
                            }),
                    );
                    time_span.end(ctx.command_encoder());
                }
                // Copy the main texture to the transmission texture
                ctx.command_encoder().copy_texture_to_texture(
                    target.main_texture().as_image_copy(),
                    transmission.texture.as_image_copy(),
                    physical_target_size.to_extents(),
                );

                let color_attachments = [Some(target.get_color_attachment_resolved_later())];
                let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
                    label: Some("main_transmissive_pass_3d"),
                    color_attachments: &color_attachments,
                    depth_stencil_attachment: depth_stencil_attachment.clone(),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let pass_span =
                    diagnostics.pass_span(&mut render_pass, "main_transmissive_pass_3d");

                if let Some(viewport) = camera.viewport.as_ref() {
                    render_pass.set_camera_viewport(viewport);
                }

                if let Err(err) =
                    transmissive_phase.render_range(&mut render_pass, world, view_entity, range)
                {
                    error!("Error encountered while rendering the transmissive phase {err:?}");
                }

                pass_span.end(&mut render_pass);
            }
        } else {
            let color_attachments = [Some(target.get_color_attachment_resolved_later())];
            let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("main_transmissive_pass_3d"),
                color_attachments: &color_attachments,
                depth_stencil_attachment,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let pass_span = diagnostics.pass_span(&mut render_pass, "main_transmissive_pass_3d");

            if let Some(viewport) =
                Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
            {
                render_pass.set_camera_viewport(&viewport);
            }

            if let Err(err) = transmissive_phase.render(&mut render_pass, world, view_entity) {
                error!("Error encountered while rendering the transmissive phase {err:?}");
            }

            pass_span.end(&mut render_pass);
        }
    }
}

/// Splits a [`Range`] into at most `max_num_splits` sub-ranges without overlaps
///
/// Properly takes into account remainders of inexact divisions (by adding extra
/// elements to the initial sub-ranges as needed)
fn split_range(range: Range<usize>, max_num_splits: usize) -> impl Iterator<Item = Range<usize>> {
    let len = range.end - range.start;
    assert!(len > 0, "to be split, a range must not be empty");
    assert!(max_num_splits > 0, "max_num_splits must be at least 1");
    let num_splits = max_num_splits.min(len);
    let step = len / num_splits;
    let mut rem = len % num_splits;
    let mut start = range.start;

    (0..num_splits).map(move |_| {
        let extra = if rem > 0 {
            rem -= 1;
            1
        } else {
            0
        };
        let end = (start + step + extra).min(range.end);
        let result = start..end;
        start = end;
        result
    })
}
