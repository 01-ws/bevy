use super::{prepare::SolariLightingResources, SolariLighting};
use bevy_camera::Camera;
use bevy_ecs::{
    query::QueryState,
    system::{Commands, Local, ResMut},
};
use bevy_pbr::deferred::SkipDeferredLighting;
use bevy_render::{sync_world::RenderEntity, MainWorld};

// bevy-render-targets patch: the query over the main world is kept from one frame to the
// next. `World::query` built a new one every frame, matching every archetype of the main
// world again, whether or not any camera has `SolariLighting`.
pub fn extract_solari_lighting(
    mut main_world: ResMut<MainWorld>,
    mut commands: Commands,
    mut cameras_3d: Local<
        Option<
            QueryState<(
                RenderEntity,
                &'static Camera,
                Option<&'static mut SolariLighting>,
            )>,
        >,
    >,
) {
    let cameras_3d = cameras_3d.get_or_insert_with(|| main_world.query());

    for (entity, camera, solari_lighting) in cameras_3d.iter_mut(&mut main_world) {
        let mut entity_commands = commands
            .get_entity(entity)
            .expect("Camera entity wasn't synced.");
        if let Some(mut solari_lighting) = solari_lighting
            && camera.is_active
        {
            entity_commands.insert((solari_lighting.clone(), SkipDeferredLighting));
            solari_lighting.reset = false;
        } else {
            entity_commands.remove::<(
                SolariLighting,
                SolariLightingResources,
                SkipDeferredLighting,
            )>();
        }
    }
}
