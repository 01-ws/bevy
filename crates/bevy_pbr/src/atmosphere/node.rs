use bevy_camera::{MainPassResolutionOverride, Viewport};
use bevy_ecs::system::{Local, Query, Res};
use bevy_math::{UVec2, Vec3Swizzles};
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    extract_component::DynamicUniformIndex,
    render_resource::{
        ComputePass, ComputePassDescriptor, PipelineCache, RenderPassDepthStencilAttachment,
        RenderPassDescriptor,
    },
    renderer::{RenderContext, ViewQuery},
    view::{ExtractedView, ViewDepthStencilTexture, ViewTarget, ViewUniformOffset},
};

use crate::{resources::GpuAtmosphere, ExtractedDirectionalLight, ViewLightsUniformOffset};

use super::{
    resources::{
        AtmosphereBindGroups, AtmosphereBindGroupsKey, AtmosphereLutPipelines,
        AtmosphereTransformsOffset, RenderSkyPipelineId,
    },
    GpuAtmosphereSettings,
};

/// bevy-render-targets patch: the sky's fixed tables are kept.
///
/// Of the four tables the pass makes each frame, two are made of nothing a
/// frame changes: transmittance and multiscattering read the atmosphere, its
/// medium and their own settings, and neither the view nor the lights. They
/// were 98,304 of the pass's 182,528 shader runs. They are made when what
/// they are made of is other than what the two textures hold, and that is
/// all; the sky-view and aerial-view tables, which follow the camera and the
/// sun, are made each frame as before. `false` makes all four each frame as
/// upstream does, for one run measured both ways.
pub static FIXED_SKY_TABLES_ARE_KEPT: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(true);

/// bevy-render-targets patch: the sky-view table is kept while the sky is the same.
///
/// It holds the sky by direction, and not by where the camera looks, so it changes with the
/// air, the suns and the place the camera stands at ([`super::environment::sky_made_of`]).
/// Its 80,000 texels were raymarched every frame; they were nearly all that was left of the
/// pass. The aerial-view table does follow the camera and is made each frame.
pub static SKY_VIEW_TABLE_IS_KEPT: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(true);

/// What the two fixed tables of one pair of textures were made of: all their
/// bind groups bind (the textures themselves among it), the values the
/// shaders read of the atmosphere and of the settings, and the device.
#[derive(Clone, Copy, PartialEq)]
pub struct FixedSkyTablesKey {
    bound: AtmosphereBindGroupsKey,
    atmosphere: [u32; 5],
    settings: [u32; 7],
    device: u64,
}

pub fn atmosphere_luts(
    // What each pair of textures holds. By texture and not by view: the
    // texture cache hands a view whichever textures are free.
    mut held: Local<Vec<FixedSkyTablesKey>>,
    // The same of each sky-view table: its texture, and what it was made of.
    mut skies: Local<Vec<(bevy_render::render_resource::TextureViewId, Vec<u64>)>>,
    suns: Query<&ExtractedDirectionalLight>,
    view: ViewQuery<(
        &GpuAtmosphere,
        &GpuAtmosphereSettings,
        &AtmosphereBindGroups,
        &DynamicUniformIndex<GpuAtmosphere>,
        &DynamicUniformIndex<GpuAtmosphereSettings>,
        &AtmosphereTransformsOffset,
        &ViewUniformOffset,
        &ViewLightsUniformOffset,
        &ExtractedView,
    )>,
    pipelines: Res<AtmosphereLutPipelines>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (
        atmosphere,
        settings,
        bind_groups,
        atmosphere_uniforms_offset,
        settings_uniforms_offset,
        atmosphere_transforms_offset,
        view_uniforms_offset,
        lights_uniforms_offset,
        extracted_view,
    ) = view.into_inner();

    let (
        Some(transmittance_lut_pipeline),
        Some(multiscattering_lut_pipeline),
        Some(sky_view_lut_pipeline),
        Some(aerial_view_lut_pipeline),
    ) = (
        pipeline_cache.get_compute_pipeline(pipelines.transmittance_lut),
        pipeline_cache.get_compute_pipeline(pipelines.multiscattering_lut),
        pipeline_cache.get_compute_pipeline(pipelines.sky_view_lut),
        pipeline_cache.get_compute_pipeline(pipelines.aerial_view_lut),
    )
    else {
        return;
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let command_encoder = ctx.command_encoder();

    let mut luts_pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("atmosphere_luts"),
        timestamp_writes: None,
    });
    let pass_span = diagnostics.pass_span(&mut luts_pass, "atmosphere_luts");

    fn dispatch_2d(compute_pass: &mut ComputePass, size: UVec2) {
        const WORKGROUP_SIZE: u32 = 16;
        let workgroups_x = size.x.div_ceil(WORKGROUP_SIZE);
        let workgroups_y = size.y.div_ceil(WORKGROUP_SIZE);
        compute_pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
    }

    // bevy-render-targets patch: the sky's fixed tables are kept.
    let fixed_key = FixedSkyTablesKey {
        bound: bind_groups.tables_key(),
        atmosphere: [
            atmosphere.ground_albedo.x.to_bits(),
            atmosphere.ground_albedo.y.to_bits(),
            atmosphere.ground_albedo.z.to_bits(),
            atmosphere.inner_radius.to_bits(),
            atmosphere.outer_radius.to_bits(),
        ],
        settings: [
            settings.transmittance_lut_size.x,
            settings.transmittance_lut_size.y,
            settings.multiscattering_lut_size.x,
            settings.multiscattering_lut_size.y,
            settings.transmittance_lut_samples,
            settings.multiscattering_lut_dirs,
            settings.multiscattering_lut_samples,
        ],
        device: mythics_patches::devices_made(),
    };
    let fixed_are_held = FIXED_SKY_TABLES_ARE_KEPT.load(core::sync::atomic::Ordering::Relaxed)
        && held.contains(&fixed_key);
    if !fixed_are_held {
        // Whatever these two textures held, they hold this now.
        let textures = fixed_key.bound.fixed_tables();
        held.retain(|key| {
            let other = key.bound.fixed_tables();
            !textures.contains(&other[0]) && !textures.contains(&other[1])
        });
        if held.len() >= 16 {
            held.clear();
        }
        held.push(fixed_key);
    }

    // Transmittance LUT

    if !fixed_are_held {
    luts_pass.set_pipeline(transmittance_lut_pipeline);
    luts_pass.set_bind_group(
        0,
        &bind_groups.transmittance_lut,
        &[
            atmosphere_uniforms_offset.index(),
            settings_uniforms_offset.index(),
        ],
    );

    dispatch_2d(&mut luts_pass, settings.transmittance_lut_size);

    // Multiscattering LUT

    luts_pass.set_pipeline(multiscattering_lut_pipeline);
    luts_pass.set_bind_group(
        0,
        &bind_groups.multiscattering_lut,
        &[
            atmosphere_uniforms_offset.index(),
            settings_uniforms_offset.index(),
        ],
    );

    luts_pass.dispatch_workgroups(
        settings.multiscattering_lut_size.x,
        settings.multiscattering_lut_size.y,
        1,
    );
    }

    // Sky View LUT

    // bevy-render-targets patch: the sky-view table is kept while the sky is the same. It is
    // made of the fixed tables too: with those anew it is made anew.
    let table = bind_groups.tables_key().sky_view_table();
    let sky = super::environment::sky_made_of(
        1.0, atmosphere, settings, bind_groups, extracted_view, &suns,
    );
    let sky_is_held = fixed_are_held
        && SKY_VIEW_TABLE_IS_KEPT.load(core::sync::atomic::Ordering::Relaxed)
        && skies.iter().any(|(of, held)| *of == table && *held == sky);
    if !sky_is_held {
        skies.retain(|(of, _)| *of != table);
        if skies.len() >= 16 {
            skies.clear();
        }
        skies.push((table, sky));
        bevy_log::debug!("the sky-view table is made: {} held", skies.len());

    luts_pass.set_pipeline(sky_view_lut_pipeline);
    luts_pass.set_bind_group(
        0,
        &bind_groups.sky_view_lut,
        &[
            atmosphere_uniforms_offset.index(),
            settings_uniforms_offset.index(),
            atmosphere_transforms_offset.index(),
            view_uniforms_offset.offset,
            lights_uniforms_offset.offset,
        ],
    );

    dispatch_2d(&mut luts_pass, settings.sky_view_lut_size);
    }

    // Aerial View LUT

    luts_pass.set_pipeline(aerial_view_lut_pipeline);
    luts_pass.set_bind_group(
        0,
        &bind_groups.aerial_view_lut,
        &[
            atmosphere_uniforms_offset.index(),
            settings_uniforms_offset.index(),
            view_uniforms_offset.offset,
            lights_uniforms_offset.offset,
        ],
    );

    dispatch_2d(&mut luts_pass, settings.aerial_view_lut_size.xy());
    pass_span.end(&mut luts_pass);
}

pub fn render_sky(
    view: ViewQuery<(
        &ExtractedCamera,
        &AtmosphereBindGroups,
        &ViewTarget,
        &DynamicUniformIndex<GpuAtmosphere>,
        &DynamicUniformIndex<GpuAtmosphereSettings>,
        &AtmosphereTransformsOffset,
        &ViewUniformOffset,
        &ViewLightsUniformOffset,
        &RenderSkyPipelineId,
        Option<&MainPassResolutionOverride>,
        // bevy-render-targets patch: the sky once a pixel on a multisampled view.
        &ViewDepthStencilTexture,
    )>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (
        camera,
        atmosphere_bind_groups,
        view_target,
        atmosphere_uniforms_offset,
        settings_uniforms_offset,
        atmosphere_transforms_offset,
        view_uniforms_offset,
        lights_uniforms_offset,
        render_sky_pipeline_id,
        resolution_override,
        view_depth,
    ) = view.into_inner();

    // bevy-render-targets patch: the sky once a pixel on a multisampled
    // view. One draw of every sample, or two that share the pass: the
    // samples that are sky, then those that hold a thing.
    let pipelines = match (render_sky_pipeline_id.whole, render_sky_pipeline_id.parts) {
        (_, Some((sky, things))) => [
            pipeline_cache.get_render_pipeline(sky),
            pipeline_cache.get_render_pipeline(things),
        ],
        (Some(whole), None) => [pipeline_cache.get_render_pipeline(whole), None],
        (None, None) => return,
    };
    let once_a_pixel = render_sky_pipeline_id.parts.is_some();
    let (Some(render_sky_pipeline), true) =
        (pipelines[0], pipelines[1].is_some() || !once_a_pixel)
    else {
        return;
    }; //TODO: warning

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let command_encoder = ctx.command_encoder();

    let mut render_sky_pass = command_encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("render_sky"),
        // bevy-render-targets patch: the multisampled picture is resolved once.
        color_attachments: &[Some(view_target.get_color_attachment_resolved_later())],
        // bevy-render-targets patch: the sky once a pixel on a multisampled
        // view. The view's depth, read and not written (the pass reads it as
        // a texture too), so that each of the two draws reaches only its own
        // samples.
        depth_stencil_attachment: once_a_pixel.then(|| RenderPassDepthStencilAttachment {
            view: view_depth.attachment.depth_stencil_views().attachment_view(),
            depth_ops: None,
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_sky_pass, "render_sky");

    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
    {
        render_sky_pass.set_viewport(
            viewport.physical_position.x as f32,
            viewport.physical_position.y as f32,
            viewport.physical_size.x as f32,
            viewport.physical_size.y as f32,
            // bevy-render-targets patch: the sky once a pixel on a
            // multisampled view. The two draws are told apart at depth 0,
            // wherever the camera's viewport would put the triangle.
            if once_a_pixel { 0.0 } else { viewport.depth.start },
            if once_a_pixel { 1.0 } else { viewport.depth.end },
        );
    }

    render_sky_pass.set_pipeline(render_sky_pipeline);
    render_sky_pass.set_bind_group(
        0,
        &atmosphere_bind_groups.render_sky,
        &[
            atmosphere_uniforms_offset.index(),
            settings_uniforms_offset.index(),
            atmosphere_transforms_offset.index(),
            view_uniforms_offset.offset,
            lights_uniforms_offset.offset,
        ],
    );
    render_sky_pass.draw(0..3, 0..1);
    if let Some(things) = pipelines[1] {
        render_sky_pass.set_pipeline(things);
        render_sky_pass.draw(0..3, 0..1);
    }
    pass_span.end(&mut render_sky_pass);
}
