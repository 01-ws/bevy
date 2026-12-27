use crate::core_2d::{Opaque2d, Transparent2d};
use bevy_ecs::prelude::*;
use bevy_log::error;
#[cfg(feature = "trace")]
use bevy_log::info_span;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_phase::{ViewBinnedRenderPhases, ViewSortedRenderPhases},
    render_resource::{RenderPassDescriptor, StoreOp},
    renderer::{RenderContext, ViewQuery},
    view::{ExtractedView, ViewDepthStencilTexture, ViewTarget},
};

use super::AlphaMask2d;

/// bevy-render-targets patch: `false` records the opaque 2D pass in every
/// frame as upstream does, for one run measured both ways.
pub static OPAQUE_2D_PASS_WITHOUT_DRAWS_IS_SKIPPED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(true);

pub fn main_opaque_pass_2d(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ExtractedView,
        &ViewTarget,
        &ViewDepthStencilTexture,
    )>,
    opaque_phases: Res<ViewBinnedRenderPhases<Opaque2d>>,
    alpha_mask_phases: Res<ViewBinnedRenderPhases<AlphaMask2d>>,
    // bevy-render-targets patch: read to know whether the pass that follows
    // this one will be recorded.
    transparent_phases: Res<ViewSortedRenderPhases<Transparent2d>>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();
    let (camera, extracted_view, target, depth) = view.into_inner();

    let (Some(opaque_phase), Some(alpha_mask_phase)) = (
        opaque_phases.get(&extracted_view.retained_view_entity),
        alpha_mask_phases.get(&extracted_view.retained_view_entity),
    ) else {
        return;
    };

    // bevy-render-targets patch: a pass with nothing to draw is not recorded
    // when the transparent pass will be. Upstream began it for its clear alone,
    // which cost the frame an encoder and a pass; the view's colour and depth
    // are cleared by whichever pass asks for them first
    // (`ColorAttachment::get_attachment`), so the transparent pass, which is
    // recorded whenever it has an item, clears them instead. With no
    // transparent item either this pass stays, so that the view is still
    // cleared before it is written to the window.
    if OPAQUE_2D_PASS_WITHOUT_DRAWS_IS_SKIPPED.load(core::sync::atomic::Ordering::Relaxed)
        && opaque_phase.is_empty()
        && alpha_mask_phase.is_empty()
        && transparent_phases
            .get(&extracted_view.retained_view_entity)
            .is_some_and(|transparent_phase| !transparent_phase.items.is_empty())
    {
        return;
    }

    #[cfg(feature = "trace")]
    let _span = info_span!("main_opaque_pass_2d").entered();

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let color_attachments = [Some(target.get_color_attachment())];
    let depth_stencil_attachment = Some(depth.get_attachment(StoreOp::Store));

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("main_opaque_pass_2d"),
        color_attachments: &color_attachments,
        depth_stencil_attachment,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_pass, "main_opaque_pass_2d");

    if let Some(viewport) = camera.viewport.as_ref() {
        render_pass.set_camera_viewport(viewport);
    }

    if !opaque_phase.is_empty() {
        #[cfg(feature = "trace")]
        let _opaque_span = info_span!("opaque_main_pass_2d").entered();
        if let Err(err) = opaque_phase.render(&mut render_pass, world, view_entity) {
            error!("Error encountered while rendering the 2d opaque phase {err:?}");
        }
    }

    if !alpha_mask_phase.is_empty() {
        #[cfg(feature = "trace")]
        let _alpha_mask_span = info_span!("alpha_mask_main_pass_2d").entered();
        if let Err(err) = alpha_mask_phase.render(&mut render_pass, world, view_entity) {
            error!("Error encountered while rendering the 2d alpha mask phase {err:?}");
        }
    }

    pass_span.end(&mut render_pass);
}
