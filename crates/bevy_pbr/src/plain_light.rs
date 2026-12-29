//! mythics-engine patch: the light of a surface worked out the short way.
//!
//! Bevy has one way to light a surface, the physically based one, for a
//! workstation and for a chip that shares its memory with the processor
//! alike. On the second it is most of the frame.

use bevy_app::{App, Plugin};
use bevy_ecs::{component::Component, query::QueryItem, reflect::ReflectComponent};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    sync_component::SyncComponent,
    RenderApp,
};

/// Carries [`PlainLight`] to the render world.
pub struct PlainLightPlugin;

/// On a camera: every surface is lit as if it were matte, by its colour and
/// its shape alone.
///
/// The sun, its shadow, the lamps, the light of the sky, lightmaps, glow and
/// fog are as they are without it. What is left out is what a surface
/// mirrors (a grey share stands for it, so that nothing darkens), and the
/// normal, roughness, metal and occlusion textures are not read. A surface
/// seen through (glass) is lit in full.
///
/// `shader_def`: `PLAIN_LIGHT`. A material whose look is its mirroring
/// (water) takes that out of its fragment shader as it is specialized.
#[derive(Clone, Copy, Component, Debug, Default, Reflect)]
#[reflect(Component, Default, Clone)]
pub struct PlainLight;

impl SyncComponent<RenderApp> for PlainLight {
    type Target = Self;
}

impl ExtractComponent<RenderApp> for PlainLight {
    type QueryData = &'static PlainLight;
    type QueryFilter = ();
    type Out = Self;

    fn extract_component(plain: QueryItem<'_, '_, Self::QueryData>) -> Option<Self::Out> {
        Some(*plain)
    }
}

impl Plugin for PlainLightPlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<PlainLight>()
            .add_plugins(ExtractComponentPlugin::<PlainLight>::default());
    }
}
