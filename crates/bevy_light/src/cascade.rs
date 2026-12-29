//! Provides shadow cascade configuration and construction helpers.

use bevy_camera::{Camera, Projection};
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_math::{ops, Mat4, Quat, Vec3, Vec3A, Vec4};
use bevy_mesh::Mesh3d;
use bevy_time::{Real, Time};
use bevy_reflect::prelude::*;
use bevy_transform::components::GlobalTransform;

use crate::{DirectionalLight, DirectionalLightShadowMap, NotShadowCaster};

/// Controls how cascaded shadow mapping works.
/// Prefer using [`CascadeShadowConfigBuilder`] to construct an instance.
///
/// ```
/// # use bevy_light::CascadeShadowConfig;
/// # use bevy_light::CascadeShadowConfigBuilder;
/// # use bevy_utils::default;
/// #
/// let config: CascadeShadowConfig = CascadeShadowConfigBuilder {
///   maximum_distance: 100.0,
///   ..default()
/// }.into();
/// ```
#[derive(Component, Clone, Debug, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct CascadeShadowConfig {
    /// The (positive) distance to the far boundary of each cascade.
    pub bounds: Vec<f32>,
    /// The proportion of overlap each cascade has with the previous cascade.
    pub overlap_proportion: f32,
    /// The (positive) distance to the near boundary of the first cascade.
    pub minimum_distance: f32,
}

impl Default for CascadeShadowConfig {
    fn default() -> Self {
        CascadeShadowConfigBuilder::default().into()
    }
}

fn calculate_cascade_bounds(
    num_cascades: usize,
    nearest_bound: f32,
    shadow_maximum_distance: f32,
) -> Vec<f32> {
    if num_cascades == 1 {
        return vec![shadow_maximum_distance];
    }
    let base = ops::powf(
        shadow_maximum_distance / nearest_bound,
        1.0 / (num_cascades - 1) as f32,
    );
    (0..num_cascades)
        .map(|i| nearest_bound * ops::powf(base, i as f32))
        .collect()
}

/// Builder for [`CascadeShadowConfig`].
#[derive(Clone)]
pub struct CascadeShadowConfigBuilder {
    /// The number of shadow cascades.
    /// More cascades increases shadow quality by mitigating perspective aliasing - a phenomenon where areas
    /// nearer the camera are covered by fewer shadow map texels than areas further from the camera, causing
    /// blocky looking shadows.
    ///
    /// This does come at the cost increased rendering overhead, however this overhead is still less
    /// than if you were to use fewer cascades and much larger shadow map textures to achieve the
    /// same quality level.
    ///
    /// In case rendered geometry covers a relatively narrow and static depth relative to camera, it may
    /// make more sense to use fewer cascades and a higher resolution shadow map texture as perspective aliasing
    /// is not as much an issue. Be sure to adjust `minimum_distance` and `maximum_distance` appropriately.
    pub num_cascades: usize,
    /// The minimum shadow distance, which can help improve the texel resolution of the first cascade.
    /// Areas nearer to the camera than this will likely receive no shadows.
    ///
    /// NOTE: Due to implementation details, this usually does not impact shadow quality as much as
    /// `first_cascade_far_bound` and `maximum_distance`. At many view frustum field-of-views, the
    /// texel resolution of the first cascade is dominated by the width / height of the view frustum plane
    /// at `first_cascade_far_bound` rather than the depth of the frustum from `minimum_distance` to
    /// `first_cascade_far_bound`.
    pub minimum_distance: f32,
    /// The maximum shadow distance.
    /// Areas further from the camera than this will likely receive no shadows.
    pub maximum_distance: f32,
    /// Sets the far bound of the first cascade, relative to the view origin.
    /// In-between cascades will be exponentially spaced relative to the maximum shadow distance.
    /// NOTE: This is ignored if there is only one cascade, the maximum distance takes precedence.
    pub first_cascade_far_bound: f32,
    /// Sets the overlap proportion between cascades.
    /// The overlap is used to make the transition from one cascade's shadow map to the next
    /// less abrupt by blending between both shadow maps.
    pub overlap_proportion: f32,
}

impl CascadeShadowConfigBuilder {
    /// Returns the cascade config as specified by this builder.
    pub fn build(&self) -> CascadeShadowConfig {
        assert!(
            self.num_cascades > 0,
            "num_cascades must be positive, but was {}",
            self.num_cascades
        );
        assert!(
            self.minimum_distance >= 0.0,
            "maximum_distance must be non-negative, but was {}",
            self.minimum_distance
        );
        assert!(
            self.num_cascades == 1 || self.minimum_distance < self.first_cascade_far_bound,
            "minimum_distance must be less than first_cascade_far_bound, but was {}",
            self.minimum_distance
        );
        assert!(
            self.maximum_distance > self.minimum_distance,
            "maximum_distance must be greater than minimum_distance, but was {}",
            self.maximum_distance
        );
        assert!(
            (0.0..1.0).contains(&self.overlap_proportion),
            "overlap_proportion must be in [0.0, 1.0) but was {}",
            self.overlap_proportion
        );
        CascadeShadowConfig {
            bounds: calculate_cascade_bounds(
                self.num_cascades,
                self.first_cascade_far_bound,
                self.maximum_distance,
            ),
            overlap_proportion: self.overlap_proportion,
            minimum_distance: self.minimum_distance,
        }
    }
}

impl Default for CascadeShadowConfigBuilder {
    fn default() -> Self {
        // The defaults are chosen to be similar to be Unity, Unreal, and Godot.
        // Unity: first cascade far bound = 10.05, maximum distance = 150.0
        // Unreal Engine 5: maximum distance = 200.0
        // Godot: first cascade far bound = 10.0, maximum distance = 100.0
        Self {
            // Currently only support one cascade in WebGL 2.
            num_cascades: if cfg!(all(
                feature = "webgl",
                target_arch = "wasm32",
                not(feature = "webgpu")
            )) {
                1
            } else {
                4
            },
            minimum_distance: 0.1,
            maximum_distance: 150.0,
            first_cascade_far_bound: 10.0,
            overlap_proportion: 0.2,
        }
    }
}

impl From<CascadeShadowConfigBuilder> for CascadeShadowConfig {
    fn from(builder: CascadeShadowConfigBuilder) -> Self {
        builder.build()
    }
}

/// A [`DirectionalLight`]'s per-view list of [`Cascade`]s.
#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Debug, Default, Clone)]
pub struct Cascades {
    /// Map from a view to the configuration of each of its [`Cascade`]s.
    pub cascades: EntityHashMap<Vec<Cascade>>,
}

/// A single cascade of a view's shadow map cascade. Several of these are
/// used to cover most of the view to ensure most geometry gets shadows, with
/// some overlap for blending at cascade transitions. Farther away cascades
/// are larger and have a lower effective shadowmap texel per world unit
/// resolution. All cascades have the same pixel dimensions however.
#[derive(Clone, Debug, Default, Reflect)]
#[reflect(Clone, Default)]
pub struct Cascade {
    /// The transform of the light, i.e. the view to world matrix.
    pub world_from_cascade: Mat4,
    /// The orthographic projection for this cascade.
    pub clip_from_cascade: Mat4,
    /// The view-projection matrix for this cascade, converting world space into light clip space.
    /// Importantly, this is derived and stored separately from `view_transform` and `projection` to
    /// ensure shadow stability.
    pub clip_from_world: Mat4,
    /// Size of each shadow map texel in world units.
    pub texel_size: f32,
}

/// mythics-engine patch: a sun's shadow map that is kept.
///
/// Upstream lays the map over what the camera sees, so every step and every
/// turn of the camera makes it another map, drawn anew each frame though
/// nothing that casts has moved. With this on a light its one map lies over a
/// field of the world instead, and is drawn again only when it would look
/// otherwise: the light has turned by [`step`](Self::step), casters have come
/// or gone, the viewer has walked [`walk`](Self::walk) (what is too small to
/// cast, and how finely a caster is drawn, go by the distance from the
/// viewer), or [`refresh`](Self::refresh) seconds have passed.
///
/// For lights whose casters stand still: one that moves keeps the shadow it
/// had until the next drawing. Only a light with a single cascade keeps one.
#[derive(Component, Clone, Debug, Reflect)]
#[reflect(Component, Debug, Clone)]
pub struct KeptShadowMap {
    /// The middle of the field and half its size, in the world.
    pub middle: Vec3,
    pub half: Vec3,
    /// How far the light turns before its map is drawn again, in radians.
    pub step: f32,
    /// Seconds between two drawings of a light that goes on turning.
    pub least: f32,
    pub walk: f32,
    pub refresh: f32,
    /// The way the light stood when the map was last drawn, from where, when,
    /// and among how many casters.
    held: Option<(Quat, Vec3, f32, usize)>,
    /// When casters last came or went, for as long as the map is drawn after.
    unsettled: Option<f32>,
    /// Counts the drawings: another number is another map.
    drawing: u32,
}

impl KeptShadowMap {
    pub fn over(middle: Vec3, half: Vec3) -> Self {
        Self {
            middle,
            half,
            step: 0.4_f32.to_radians(),
            least: 0.06,
            walk: 12.0,
            refresh: 10.0,
            held: None,
            unsettled: None,
            drawing: 0,
        }
    }

    pub fn drawing(&self) -> u32 {
        self.drawing
    }

    /// Whether the map is to be drawn again, and what it is drawn of from here on.
    fn is_due(&mut self, light: Quat, viewer: Vec3, now: f32, casters: usize) -> bool {
        let due = match self.held {
            None => true,
            Some((held, from, at, known)) => {
                let since = now - at;
                let turned = held.angle_between(light);
                if casters != known {
                    self.unsettled = Some(now);
                }
                // What has just come may have no pipeline and no finer model yet: drawn
                // four times a second until three seconds have gone by without another.
                let settling = self.unsettled.is_some_and(|changed| now - changed < 3.0);
                if !settling && self.unsettled.take().is_some() {
                    true
                } else {
                    (settling && since >= 0.25)
                        || (turned >= self.step && (since >= self.least || turned > 0.1))
                        || from.distance_squared(viewer) > self.walk * self.walk
                        || since >= self.refresh
                }
            }
        };
        if due {
            self.held = Some((light, viewer, now, casters));
            self.drawing = self.drawing.wrapping_add(1);
        }
        due
    }

    fn cascade(&self, light: Quat, texture_size: f32) -> Cascade {
        let world_from_light = Mat4::from_quat(light);
        let light_from_world = world_from_light.transpose();
        let (mut min, mut max) = (Vec3A::splat(f32::MAX), Vec3A::splat(f32::MIN));
        for corner in 0..8 {
            let side = Vec3::new(
                if corner & 1 == 0 { -1.0 } else { 1.0 },
                if corner & 2 == 0 { -1.0 } else { 1.0 },
                if corner & 4 == 0 { -1.0 } else { 1.0 },
            );
            let at = light_from_world.transform_point3a(Vec3A::from(self.middle + self.half * side));
            min = min.min(at);
            max = max.max(at);
        }
        let across = (max.x - min.x).max(max.y - min.y).ceil();
        cascade_over(min, max, across, texture_size, world_from_light)
    }
}

/// Sets up [`Cascades`] for all shadow mapped [`DirectionalLight`]s.
pub fn build_directional_light_cascades(
    directional_light_shadow_map: Res<DirectionalLightShadowMap>,
    views: Query<(Entity, &GlobalTransform, &Projection, &Camera)>,
    // mythics-engine patch: a sun's shadow map that is kept, for whom
    scene_views: Query<(), With<bevy_camera::Camera3d>>,
    mut lights: Query<(
        &GlobalTransform,
        &DirectionalLight,
        &CascadeShadowConfig,
        &mut Cascades,
        // mythics-engine patch: a sun's shadow map that is kept
        Option<&mut KeptShadowMap>,
    )>,
    casters: Query<(), (With<Mesh3d>, Without<NotShadowCaster>)>,
    time: Option<Res<Time<Real>>>,
    mut size_before: Local<usize>,
) {
    let views = views
        .iter()
        .filter_map(|(entity, transform, projection, camera)| {
            if camera.is_active {
                Some((entity, projection, transform.to_matrix()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();

    let size_changed = core::mem::replace(&mut *size_before, directional_light_shadow_map.size) != directional_light_shadow_map.size;
    for (transform, directional_light, cascades_config, mut cascades, kept) in &mut lights {
        if !directional_light.shadow_maps_enabled {
            continue;
        }
        // mythics-engine patch: a sun's shadow map that is kept. Where it need not be
        // drawn again nothing of the light is touched, and nothing is extracted anew.
        if let Some(mut kept) = kept.filter(|_| cascades_config.bounds.len() == 1)
            // Who walks is the camera that sees the scene, not the one of an interface
            // over it, which stands still and may well be the first of them.
            && let Some((_, _, world_from_view)) =
                views.iter().find(|(view, ..)| scene_views.contains(*view)).or(views.first())
        {
            let now = time.as_ref().map_or(0.0, |time| time.elapsed_secs());
            let light = transform.rotation();
            let same_views = cascades.cascades.len() == views.len()
                && views.iter().all(|(view, ..)| cascades.cascades.contains_key(view));
            // Its own change does not concern anyone.
            let kept = kept.bypass_change_detection();
            if size_changed || !same_views {
                kept.held = None;
            }
            if kept.is_due(light, world_from_view.w_axis.truncate(), now, casters.iter().len()) {
                let cascade = kept.cascade(light, directional_light_shadow_map.size as f32);
                cascades.cascades.clear();
                for (view, ..) in &views {
                    cascades.cascades.insert(*view, vec![cascade.clone()]);
                }
            }
            continue;
        }
        cascades.cascades.clear();

        // It is very important to the numerical and thus visual stability of shadows that
        // `world_from_light` has orthogonal upper-left 3x3 and zero translation.
        // Even though only the direction (i.e. rotation) of the light matters, we don't constrain
        // users to not change any other aspects of the transform - there's no guarantee
        // `transform.to_matrix()` will give us a matrix with our desired properties.
        // Instead, we directly create a good matrix from just the rotation.
        let world_from_light = Mat4::from_quat(transform.rotation());
        // The transpose is the inverse for orthogonal matrices.
        let light_from_world = world_from_light.transpose();

        for (view_entity, projection, world_from_view) in views.iter().copied() {
            let light_view_from_camera = light_from_world * world_from_view;
            let overlap_factor = 1.0 - cascades_config.overlap_proportion;
            let far_bounds = cascades_config.bounds.iter();
            let near_bounds = [cascades_config.minimum_distance]
                .into_iter()
                .chain(far_bounds.clone().map(|bound| overlap_factor * bound));
            let view_cascades = near_bounds
                .zip(far_bounds)
                .map(|(near_bound, far_bound)| {
                    // Negate bounds as -z is camera forward direction.
                    let corners = projection.get_frustum_corners(-near_bound, -far_bound);
                    calculate_cascade(
                        corners,
                        directional_light_shadow_map.size as f32,
                        world_from_light,
                        light_view_from_camera,
                    )
                })
                .collect();
            cascades.cascades.insert(view_entity, view_cascades);
        }
    }
}

/// Returns a [`Cascade`] for the frustum defined by `frustum_corners`.
///
/// The corner vertices should be specified in the following order:
/// first the bottom right, top right, top left, bottom left for the near plane, then similar for the far plane.
///
/// See this [reference](https://developer.download.nvidia.com/SDK/10.5/opengl/src/cascaded_shadow_maps/doc/cascaded_shadow_maps.pdf) for more details.
fn calculate_cascade(
    frustum_corners: [Vec3A; 8],
    cascade_texture_size: f32,
    world_from_light: Mat4,
    light_from_camera: Mat4,
) -> Cascade {
    let mut min = Vec3A::splat(f32::MAX);
    let mut max = Vec3A::splat(f32::MIN);
    for corner_camera_view in frustum_corners {
        let corner_light_view = light_from_camera.transform_point3a(corner_camera_view);
        min = min.min(corner_light_view);
        max = max.max(corner_light_view);
    }

    // NOTE: Use the larger of the frustum slice far plane diagonal and body diagonal lengths as this
    //       will be the maximum possible projection size. Use the ceiling to get an integer which is
    //       very important for floating point stability later. It is also important that these are
    //       calculated using the original camera space corner positions for floating point precision
    //       as even though the lengths using corner_light_view above should be the same, precision can
    //       introduce small but significant differences.
    // NOTE: The size remains the same unless the view frustum or cascade configuration is modified.
    let body_diagonal = (frustum_corners[0] - frustum_corners[6]).length_squared();
    let far_plane_diagonal = (frustum_corners[4] - frustum_corners[6]).length_squared();
    let cascade_diameter = body_diagonal.max(far_plane_diagonal).sqrt().ceil();
    cascade_over(min, max, cascade_diameter, cascade_texture_size, world_from_light)
}

/// mythics-engine patch: taken out of [`calculate_cascade`], for a map that is laid
/// over a field of the world and not over what a camera sees.
fn cascade_over(
    min: Vec3A,
    max: Vec3A,
    cascade_diameter: f32,
    cascade_texture_size: f32,
    world_from_light: Mat4,
) -> Cascade {
    // NOTE: If we ensure that cascade_texture_size is a power of 2, then as we made cascade_diameter an
    //       integer, cascade_texel_size is then an integer multiple of a power of 2 and can be
    //       exactly represented in a floating point value.
    let cascade_texel_size = cascade_diameter / cascade_texture_size;
    // NOTE: For shadow stability it is very important that the near_plane_center is at integer
    //       multiples of the texel size to be exactly representable in a floating point value.
    let near_plane_center = Vec3A::new(
        (0.5 * (min.x + max.x) / cascade_texel_size).floor() * cascade_texel_size,
        (0.5 * (min.y + max.y) / cascade_texel_size).floor() * cascade_texel_size,
        // NOTE: max.z is the near plane for right-handed y-up
        max.z,
    );

    // It is critical for `cascade_from_world` to be stable. So rather than forming `world_from_cascade`
    // and inverting it, which risks instability due to numerical precision, we directly form
    // `cascade_from_world` as the reference material suggests.
    let world_from_light_transpose = world_from_light.transpose();
    let cascade_from_world = Mat4::from_cols(
        world_from_light_transpose.x_axis,
        world_from_light_transpose.y_axis,
        world_from_light_transpose.z_axis,
        (-near_plane_center).extend(1.0),
    );
    let world_from_cascade = Mat4::from_cols(
        world_from_light.x_axis,
        world_from_light.y_axis,
        world_from_light.z_axis,
        world_from_light * near_plane_center.extend(1.0),
    );

    // Right-handed orthographic projection, centered at `near_plane_center`.
    // NOTE: This is different from the reference material, as we use reverse Z.
    let r = (max.z - min.z).recip();
    let clip_from_cascade = Mat4::from_cols(
        Vec4::new(2.0 / cascade_diameter, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / cascade_diameter, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 1.0),
    );

    let clip_from_world = clip_from_cascade * cascade_from_world;
    Cascade {
        world_from_cascade,
        clip_from_cascade,
        clip_from_world,
        texel_size: cascade_texel_size,
    }
}

// mythics-engine patch: a sun's shadow map that is kept
#[cfg(test)]
mod kept_tests {
    use super::*;

    fn turned(degrees: f32) -> Quat {
        Quat::from_rotation_x(-1.0) * Quat::from_rotation_y(degrees.to_radians())
    }

    #[test]
    fn a_map_is_drawn_again_only_where_it_would_look_otherwise() {
        let mut kept = KeptShadowMap::over(Vec3::ZERO, Vec3::new(45.0, 10.0, 70.0));
        let mut drawings = |kept: &mut KeptShadowMap, from: f32, to: f32, light: &dyn Fn(f32) -> f32, viewer: Vec3, casters| {
            let frames = ((to - from) * 60.0) as u32;
            (0..frames).filter(|frame| {
                let now = from + *frame as f32 / 60.0;
                kept.is_due(turned(light(now)), viewer, now, casters)
            }).count()
        };
        // Nothing changes: once at first, and once more after the refresh.
        assert_eq!(drawings(&mut kept, 0.0, 9.0, &|_| 0.0, Vec3::ZERO, 100), 1);
        // A caster comes: a few times while it settles, then not again.
        assert!((8..=14).contains(&drawings(&mut kept, 9.0, 13.0, &|_| 0.0, Vec3::ZERO, 101)));
        assert_eq!(drawings(&mut kept, 13.0, 20.0, &|_| 0.0, Vec3::ZERO, 101), 0);
        // A quarter of a circle in ten seconds: no more than some sixteen a second.
        let fast = drawings(&mut kept, 20.0, 30.0, &|now| (now - 20.0) * 9.0, Vec3::ZERO, 101);
        assert!((100..=170).contains(&fast), "{fast}");
        // The light is somewhere else at once: at once.
        assert!(kept.is_due(turned(180.0), Vec3::ZERO, 30.0, 101));
        assert!(!kept.is_due(turned(180.0), Vec3::ZERO, 30.02, 101));
        assert!(kept.is_due(turned(180.0), Vec3::X * 20.0, 30.04, 101));
    }

    #[test]
    fn a_kept_map_holds_the_whole_field_whatever_the_light() {
        let kept = KeptShadowMap::over(Vec3::new(3.0, 5.0, -2.0), Vec3::new(45.0, 10.0, 70.0));
        for degrees in [0.0, 30.0, 77.0, 145.0, 290.0] {
            let cascade = kept.cascade(turned(degrees), 2048.0);
            for corner in 0..8 {
                let side = Vec3::new(((corner & 1) * 2 - 1) as f32, ((corner >> 1 & 1) * 2 - 1) as f32, ((corner >> 2) * 2 - 1) as f32);
                let at = cascade.clip_from_world.project_point3(kept.middle + kept.half * side);
                assert!(at.x.abs() < 1.01 && at.y.abs() < 1.01 && (-0.01..=1.01).contains(&at.z), "{degrees}: {at}");
            }
            assert!(cascade.texel_size < 0.1);
        }
    }
}
