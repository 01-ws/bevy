use crate::{
    resources::{
        AtmosphereSampler, AtmosphereTextures, AtmosphereTransform, AtmosphereTransforms,
        AtmosphereTransformsOffset, GpuAtmosphere,
    },
    ExtractedAtmosphere, GpuAtmosphereSettings, GpuLights, LightMeta, ViewLightsUniformOffset,
};
use bevy_asset::{load_embedded_asset, AssetServer, Assets, Handle, RenderAssetUsages};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    lifecycle::{Insert, Remove},
    observer::On,
    query::{Has, With},
    resource::Resource,
    system::{Commands, Query, Res, ResMut},
    template::FromTemplate,
};
use bevy_image::Image;
use bevy_light::{
    AtmosphereEnvironmentMapLight, EnvironmentMapLight, GeneratedEnvironmentMapLight,
};
use bevy_math::{Quat, UVec2};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    extract_component::{ComponentUniforms, DynamicUniformIndex, ExtractComponent},
    render_asset::RenderAssets,
    render_resource::{binding_types::*, *},
    renderer::{RenderContext, RenderDevice, ViewQuery},
    texture::{CachedTexture, GpuImage},
    view::{ViewUniform, ViewUniformOffset, ViewUniforms},
    RenderApp,
};
use bevy_utils::default;
use tracing::warn;

// Render world representation of an environment map light for the atmosphere
#[derive(Component, ExtractComponent, Clone, FromTemplate)]
#[extract_app(RenderApp)]
#[extract_component_sync_target((Self, AtmosphereProbeTextures, AtmosphereProbeBindGroups))]
pub struct AtmosphereEnvironmentMap {
    pub environment_map: Handle<Image>,
    pub size: UVec2,
}

#[derive(Component)]
pub struct AtmosphereProbeTextures {
    pub environment: TextureView,
    pub transmittance_lut: CachedTexture,
    pub multiscattering_lut: CachedTexture,
    pub sky_view_lut: CachedTexture,
    pub aerial_view_lut: CachedTexture,
}

#[derive(Component)]
pub struct AtmosphereProbeBindGroups {
    pub environment: BindGroup,
    /// bevy-render-targets patch: the sky's bind groups are kept. The five
    /// uniform buffers, the four tables, the sampler and the cubemap this one
    /// was made from.
    key: (
        [Option<BufferId>; 5],
        [TextureViewId; 4],
        SamplerId,
        TextureViewId,
    ),
}

impl AtmosphereProbeBindGroups {
    /// bevy-render-targets patch: the sky's light is kept. Which textures and
    /// buffers it binds, as bits.
    fn bits(&self) -> impl Iterator<Item = u64> {
        use core::hash::{BuildHasher, Hash, Hasher};
        let mut hasher = bevy_platform::hash::FixedHasher.build_hasher();
        self.key.hash(&mut hasher);
        core::iter::once(hasher.finish())
    }
}

/// bevy-render-targets patch: the sky's light is kept.
///
/// All that the sky's cubemap is drawn of, as bits: the atmosphere, its
/// settings and tables, the device, the suns, how bright the view is exposed,
/// and where it stands: to 256 m along the ground, over which a sky some
/// kilometres deep does not change to be seen, and to `height_step` metres of
/// height. 8 do for the light; the table the sky itself is drawn from has its
/// horizon where the height puts it, and has 1.
pub(super) fn sky_made_of(
    height_step: f32,
    atmosphere: &GpuAtmosphere,
    settings: &GpuAtmosphereSettings,
    bind_groups: &crate::resources::AtmosphereBindGroups,
    view: &bevy_render::view::ExtractedView,
    suns: &Query<&crate::ExtractedDirectionalLight>,
) -> Vec<u64> {
    use bevy_color::ColorToComponents;
    // Nought is one number here: `-0.0` has other bits, and a camera in the middle of a level
    // goes from the one to the other with every step.
    let bits = |value: f32| u64::from((value + 0.0).to_bits());
    let place = view.world_from_view.translation();
    let mut made_of = vec![
        mythics_patches::devices_made(),
        bind_groups.tables_bits(),
        bits((place.x / 256.0).round()),
        bits((place.y / height_step).round()),
        bits((place.z / 256.0).round()),
        u64::from(settings.sky_view_lut_samples),
        u64::from(settings.sky_max_samples),
        u64::from(settings.rendering_method),
        bits(atmosphere.inner_radius),
        bits(atmosphere.outer_radius),
    ];
    made_of.extend(atmosphere.ground_albedo.to_array().map(bits));
    made_of.extend(atmosphere.world_to_atmosphere.to_cols_array().map(bits));
    for sun in suns {
        made_of.extend(sun.color.to_f32_array().map(bits));
        made_of.extend(sun.transform.back().to_array().map(bits));
        made_of.extend([
            bits(sun.illuminance),
            bits(sun.sun_disk_angular_size),
            bits(sun.sun_disk_intensity),
        ]);
    }
    made_of
}

#[derive(Resource)]
pub struct AtmosphereProbeLayouts {
    pub environment: BindGroupLayoutDescriptor,
}

#[derive(Resource)]
pub struct AtmosphereProbePipeline {
    pub environment: CachedComputePipelineId,
}

pub fn init_atmosphere_probe_layout(mut commands: Commands) {
    let environment = BindGroupLayoutDescriptor::new(
        "environment_bind_group_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                // uniforms
                (0, uniform_buffer::<GpuAtmosphere>(true)),
                (1, uniform_buffer::<GpuAtmosphereSettings>(true)),
                (2, uniform_buffer::<AtmosphereTransform>(true)),
                (3, uniform_buffer::<ViewUniform>(true)),
                (4, uniform_buffer::<GpuLights>(true)),
                // atmosphere luts and sampler
                (8, texture_2d(TextureSampleType::default())), // transmittance
                (9, texture_2d(TextureSampleType::default())), // multiscattering
                (10, texture_2d(TextureSampleType::default())), // sky view
                (11, texture_3d(TextureSampleType::default())), // aerial view
                (12, sampler(SamplerBindingType::Filtering)),
                // output 2D array texture
                (
                    13,
                    texture_storage_2d_array(
                        TextureFormat::Rgba16Float,
                        StorageTextureAccess::WriteOnly,
                    ),
                ),
            ),
        ),
    );

    commands.insert_resource(AtmosphereProbeLayouts { environment });
}

pub(super) fn prepare_atmosphere_probe_bind_groups(
    probes: Query<
        (
            Entity,
            &AtmosphereProbeTextures,
            // bevy-render-targets patch: the sky's bind groups are kept
            Option<&AtmosphereProbeBindGroups>,
        ),
        With<AtmosphereEnvironmentMap>,
    >,
    render_device: Res<RenderDevice>,
    layouts: Res<AtmosphereProbeLayouts>,
    atmosphere_sampler: Res<AtmosphereSampler>,
    view_uniforms: Res<ViewUniforms>,
    lights_uniforms: Res<LightMeta>,
    atmosphere_transforms: Res<AtmosphereTransforms>,
    atmosphere_uniforms: Res<ComponentUniforms<GpuAtmosphere>>,
    settings_uniforms: Res<ComponentUniforms<GpuAtmosphereSettings>>,
    pipeline_cache: Res<PipelineCache>,
    mut commands: Commands,
) {
    // bevy-render-targets patch: the sky's bind groups are kept. Upstream
    // makes each probe's again each frame.
    let kept_from_frame_to_frame = crate::resources::ATMOSPHERE_BIND_GROUPS_ARE_KEPT
        .load(core::sync::atomic::Ordering::Relaxed);
    let uniforms = [
        atmosphere_uniforms.uniforms().buffer().map(Buffer::id),
        settings_uniforms.uniforms().buffer().map(Buffer::id),
        atmosphere_transforms.uniforms().buffer().map(Buffer::id),
        view_uniforms.uniforms.buffer().map(Buffer::id),
        lights_uniforms.view_gpu_lights.buffer().map(Buffer::id),
    ];

    for (entity, textures, kept) in &probes {
        let key = (
            uniforms,
            [
                textures.transmittance_lut.default_view.id(),
                textures.multiscattering_lut.default_view.id(),
                textures.sky_view_lut.default_view.id(),
                textures.aerial_view_lut.default_view.id(),
            ],
            (**atmosphere_sampler).id(),
            textures.environment.id(),
        );
        if kept_from_frame_to_frame && kept.is_some_and(|kept| kept.key == key) {
            continue;
        }

        let environment = render_device.create_bind_group(
            "environment_bind_group",
            &pipeline_cache.get_bind_group_layout(&layouts.environment),
            &BindGroupEntries::with_indices((
                // uniforms
                (0, atmosphere_uniforms.binding().unwrap()),
                (1, settings_uniforms.binding().unwrap()),
                (2, atmosphere_transforms.uniforms().binding().unwrap()),
                (3, view_uniforms.uniforms.binding().unwrap()),
                (4, lights_uniforms.view_gpu_lights.binding().unwrap()),
                // atmosphere luts and sampler
                (8, &textures.transmittance_lut.default_view),
                (9, &textures.multiscattering_lut.default_view),
                (10, &textures.sky_view_lut.default_view),
                (11, &textures.aerial_view_lut.default_view),
                (12, &**atmosphere_sampler),
                // output 2D array texture
                (13, &textures.environment),
            )),
        );

        commands
            .entity(entity)
            .insert(AtmosphereProbeBindGroups { environment, key });
    }
}

pub(super) fn prepare_probe_textures(
    view_textures: Query<&AtmosphereTextures, With<ExtractedAtmosphere>>,
    probes: Query<(
        Entity,
        &AtmosphereEnvironmentMap,
        Option<&AtmosphereTextures>,
        Has<ExtractedAtmosphere>,
        Option<&AtmosphereProbeTextures>,
    )>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    mut commands: Commands,
) {
    for (probe, render_env_map, own, is_view, held) in &probes {
        // bevy-render-targets patch: a probe on a view borrows that view's
        // own LUTs. Upstream borrows those of the first atmosphere view there
        // is, once, for good; where that is another camera, and one that is
        // not drawing (its LUTs are never written), the sky light is black
        // for as long as the probe lives. A probe that is not on a view
        // borrows the first view's, as upstream.
        let view_textures = match (own, is_view) {
            (Some(own), _) => own,
            // Its own LUTs are made this frame or the next.
            (None, true) => continue,
            (None, false) => match view_textures.iter().next() {
                Some(first) => first,
                None => continue,
            },
        };
        // bevy-render-targets patch: the LUTs are borrowed again when the
        // view's are no longer the ones held. Upstream borrows them once. A
        // view's LUTs come from the texture cache, which frees a texture
        // nobody asked for in three frames and hands out a new one the next
        // time: a window that is not drawn for a few frames (while it opens,
        // minimised, hidden) gets new LUTs, and a probe still holding the old
        // ones reads textures nothing writes any more.
        if held.is_some_and(|held| {
            held.transmittance_lut.texture.id() == view_textures.transmittance_lut.texture.id()
                && held.multiscattering_lut.texture.id()
                    == view_textures.multiscattering_lut.texture.id()
                && held.sky_view_lut.texture.id() == view_textures.sky_view_lut.texture.id()
                && held.aerial_view_lut.texture.id() == view_textures.aerial_view_lut.texture.id()
        }) {
            continue;
        }
        let Some(environment) = gpu_images.get(&render_env_map.environment_map) else {
            continue;
        };

        let environment_view = environment.texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });

        commands.entity(probe).insert(AtmosphereProbeTextures {
            environment: environment_view,
            transmittance_lut: view_textures.transmittance_lut.clone(),
            multiscattering_lut: view_textures.multiscattering_lut.clone(),
            sky_view_lut: view_textures.sky_view_lut.clone(),
            aerial_view_lut: view_textures.aerial_view_lut.clone(),
        });
    }
}

pub fn init_atmosphere_probe_pipeline(
    pipeline_cache: Res<PipelineCache>,
    layouts: Res<AtmosphereProbeLayouts>,
    asset_server: Res<AssetServer>,
    mut commands: Commands,
) {
    let environment = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("environment_pipeline".into()),
        layout: vec![layouts.environment.clone()],
        shader: load_embedded_asset!(asset_server.as_ref(), "environment.wesl"),
        ..default()
    });
    commands.insert_resource(AtmosphereProbePipeline { environment });
}

// Ensure power-of-two dimensions to avoid edge update issues on cubemap faces
pub fn validate_environment_map_size(size: UVec2) -> UVec2 {
    let new_size = UVec2::new(
        size.x.max(1).next_power_of_two(),
        size.y.max(1).next_power_of_two(),
    );
    if new_size != size {
        warn!(
            "Non-power-of-two AtmosphereEnvironmentMapLight size {}, correcting to {new_size}",
            size
        );
    }
    new_size
}

/// When [`AtmosphereEnvironmentMapLight`] is added to an entity, setup
/// [`AtmosphereEnvironmentMap`] and [`GeneratedEnvironmentMapLight`].
pub fn on_insert_atmosphere_environment_map_light(
    insert: On<Insert<AtmosphereEnvironmentMapLight>>,
    lights: Query<(
        &AtmosphereEnvironmentMapLight,
        Has<AtmosphereEnvironmentMap>,
    )>,
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
) {
    let Ok((env_map_light, already_added_env_map)) = lights.get(insert.entity) else {
        return;
    };
    let Ok(mut entity) = commands.get_entity(insert.entity) else {
        return;
    };

    // Handle case where someone inserts a new AtmosphereEnvironmentMapLight component
    // on an entity that already has a AtmosphereEnvironmentMapLight component
    if already_added_env_map {
        entity.try_remove::<(
            AtmosphereEnvironmentMap,
            GeneratedEnvironmentMapLight,
            EnvironmentMapLight,
        )>();
    }

    let new_size = validate_environment_map_size(env_map_light.size);
    let mut environment_image = Image::new_fill(
        Extent3d {
            width: new_size.x,
            height: new_size.y,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        &[0; 8],
        TextureFormat::Rgba16Float,
        RenderAssetUsages::all(),
    );
    environment_image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    });
    environment_image.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC;

    let environment_handle = images.add(environment_image);

    entity.insert((
        AtmosphereEnvironmentMap {
            environment_map: environment_handle.clone(),
            size: new_size,
        },
        GeneratedEnvironmentMapLight {
            environment_map: environment_handle,
            intensity: env_map_light.intensity,
            rotation: Quat::IDENTITY,
            affects_lightmapped_mesh_diffuse: env_map_light.affects_lightmapped_mesh_diffuse,
        },
    ));
}

/// When [`AtmosphereEnvironmentMapLight`] is removed from an entity,
/// remove the related components.
pub fn on_remove_atmosphere_environment_map_light(
    remove: On<Remove<AtmosphereEnvironmentMapLight>>,
    mut commands: Commands,
) {
    if let Ok(mut entity) = commands.get_entity(remove.entity) {
        entity.try_remove::<(
            AtmosphereEnvironmentMap,
            GeneratedEnvironmentMapLight,
            EnvironmentMapLight,
        )>();
    }
}

pub fn atmosphere_environment(
    view: ViewQuery<(
        Entity,
        &DynamicUniformIndex<GpuAtmosphere>,
        &DynamicUniformIndex<GpuAtmosphereSettings>,
        &AtmosphereTransformsOffset,
        &ViewUniformOffset,
        &ViewLightsUniformOffset,
    )>,
    probe_query: Query<(
        Entity,
        &AtmosphereProbeBindGroups,
        &AtmosphereEnvironmentMap,
        Has<ExtractedAtmosphere>,
    )>,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<AtmosphereProbePipeline>,
    // bevy-render-targets patch: the sky's light is kept
    tables: Res<crate::resources::AtmosphereLutPipelines>,
    made_of: Query<(
        &GpuAtmosphere,
        &GpuAtmosphereSettings,
        &crate::resources::AtmosphereBindGroups,
        &bevy_render::view::ExtractedView,
    )>,
    suns: Query<&crate::ExtractedDirectionalLight>,
    mut skies: ResMut<crate::generate::SkyLightsHeld>,
    mut ctx: RenderContext,
) {
    let Some(environment_pipeline) = pipeline_cache.get_compute_pipeline(pipelines.environment)
    else {
        return;
    };

    let (
        view_entity,
        atmosphere_uniforms_offset,
        settings_uniforms_offset,
        atmosphere_transforms_offset,
        view_uniforms_offset,
        lights_uniforms_offset,
    ) = view.into_inner();

    // bevy-render-targets patch: the sky's light is kept. What the sky over
    // this view is made of, against what each of its cubemaps was drawn of.
    if let Ok((atmosphere, settings, bind_groups, seen_from)) = made_of.get(view_entity) {
        let mut sky = sky_made_of(8.0, atmosphere, settings, bind_groups, seen_from, &suns);
        // The tables are drawn once their four pipelines are compiled, which can be after
        // this one is: a cubemap drawn before that is of an empty sky, and is no map to keep.
        let tables_are_drawn = [
            tables.transmittance_lut,
            tables.multiscattering_lut,
            tables.sky_view_lut,
            tables.aerial_view_lut,
        ]
        .into_iter()
        .all(|table| pipeline_cache.get_compute_pipeline(table).is_some());
        sky.push(u64::from(tables_are_drawn));
        for (probe, bind_groups, _, is_view) in probe_query.iter() {
            if is_view && probe != view_entity {
                continue;
            }
            let mut now = sky.clone();
            now.extend(bind_groups.bits());
            let held = skies.0.entry(probe).or_insert_with(|| crate::generate::SkyLightHeld {
                made_of: Vec::new(),
                filtered_into: None,
                passes: crate::generate::SKY_LIGHT_PASSES,
            });
            if held.made_of != now {
                held.made_of = now;
                held.passes = crate::generate::SKY_LIGHT_PASSES;
            }
        }
        skies.0.retain(|probe, _| probe_query.contains(*probe));
    }
    if probe_query
        .iter()
        .all(|(probe, _, _, is_view)| (is_view && probe != view_entity) || skies.stands(probe))
    {
        return;
    }

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "atmosphere_environment");

    for (probe, bind_groups, env_map_light, is_view) in probe_query.iter() {
        // bevy-render-targets patch: a probe on a view is drawn from that
        // view, with its LUTs and its uniforms, not once more from every
        // other atmosphere view with theirs.
        if (is_view && probe != view_entity) || skies.stands(probe) {
            continue;
        }
        let command_encoder = ctx.command_encoder();
        let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("environment_pass"),
            timestamp_writes: None,
        });

        pass.set_pipeline(environment_pipeline);
        pass.set_bind_group(
            0,
            &bind_groups.environment,
            &[
                atmosphere_uniforms_offset.index(),
                settings_uniforms_offset.index(),
                atmosphere_transforms_offset.index(),
                view_uniforms_offset.offset,
                lights_uniforms_offset.offset,
            ],
        );

        pass.dispatch_workgroups(
            env_map_light.size.x / 8,
            env_map_light.size.y / 8,
            6, // 6 cubemap faces
        );
    }

    time_span.end(ctx.command_encoder());
}
