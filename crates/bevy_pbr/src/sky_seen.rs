//! mythics-engine patch: how much of the sky each place sees.
//!
//! The light of the sky (a view's environment map and the ambient light) falls on every surface
//! alike, in a gateway as on the open field. Ambient occlusion on screen darkens corners a hand's
//! width deep and costs a small graphics chip more than it has. This is the large part of it,
//! worked out beforehand (`mythics_sky_seen`): a small volume that says for each place what share
//! of the sky a surface sees by the way it looks. A pixel reads it once.

use bevy_app::{App, Plugin};
use bevy_asset::Handle;
use bevy_ecs::{reflect::ReflectResource, resource::Resource};
use bevy_image::Image;
use bevy_math::{Vec3, Vec4};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    RenderApp,
};

/// The volume every view's surfaces are read against; without an `image` all of the sky is seen
/// everywhere.
///
/// The image is a 3D texture of `Rgba8Unorm`: `rgb` the way that sees more, as `0.5 + 0.5 way`,
/// and `a` the share a surface sees whichever way it looks. Its first texel's middle is at `low`
/// and its last one's at `high`.
#[derive(Clone, Debug, Default, Reflect, Resource)]
#[reflect(Resource, Default, Clone)]
pub struct SkySeen {
    pub image: Option<Handle<Image>>,
    pub low: Vec3,
    pub high: Vec3,
    /// What is left of the light where nothing of the sky is seen: what the ground and the walls
    /// about it send on.
    pub least: f32,
    /// The share of what the sun or the moon sheds that the ground and the walls it is on send
    /// back into the shade of a place that sees the whole sky.
    pub sent_back: f32,
}

impl SkySeen {
    /// Where a place's texel is: `(at - low) * scale`, from 0 to 1 over the texture, `low` with
    /// the least share in its fourth and `scale` with what is sent back in its fourth, which is
    /// more than none where there is a volume.
    pub(crate) fn placed(&self, texels: Option<Vec3>) -> [Vec4; 2] {
        let Some(texels) = texels else {
            return [Vec4::ZERO, Vec4::ZERO];
        };
        // The middles of the first and the last texel are half a texel inside of the edge.
        let apart = (self.high - self.low) / (texels - 1.0).max(Vec3::ONE);
        let edge = self.low - apart * 0.5;
        [edge.extend(self.least), (apart * texels).recip().extend(self.sent_back.max(1e-6))]
    }
}

impl ExtractResource<RenderApp> for SkySeen {
    type Source = Self;

    fn extract_resource(source: &Self) -> Self {
        source.clone()
    }
}

/// Carries [`SkySeen`] to the render world.
pub struct SkySeenPlugin;

impl Plugin for SkySeenPlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<SkySeen>()
            .init_resource::<SkySeen>()
            .add_plugins(ExtractResourcePlugin::<SkySeen>::default());
    }
}
