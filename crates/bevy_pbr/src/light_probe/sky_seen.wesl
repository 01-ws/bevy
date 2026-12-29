// mythics-engine patch: how much of the sky each place sees (sky_seen.rs).

import package::render::mesh_view_bindings::{light_probes, lights, sky_seen_volume, sky_seen_sampler};

/// The share of the sky's light that reaches a surface at `P` that looks to
/// `N`: 1 on the open field, and where there is no volume.
fn sky_seen(P: vec3<f32>, N: vec3<f32>) -> f32 {
    if (light_probes.sky_seen_scale.w == 0.0) {
        return 1.0;
    }
    // Read a step off the surface, so that what is inside of it has no say.
    let at = (P + N * 0.45 - light_probes.sky_seen_edge.xyz) * light_probes.sky_seen_scale.xyz;
    let read = textureSampleLevel(sky_seen_volume, sky_seen_sampler, saturate(at), 0.0);
    let share = saturate(read.a + dot(read.rgb * 2.0 - 1.0, N));
    // Beyond the volume all of it is seen, over the last twentieth of the way.
    let within = min(at, 1.0 - at);
    let inside = saturate(min(within.x, min(within.y * 4.0, within.z)) * 20.0);
    return mix(1.0, mix(light_probes.sky_seen_edge.w, 1.0, share), inside);
}

/// What the sunlit ground and walls send back into the shade, over pi, for a
/// surface that looks to `N` and sees `seen` of the sky: where much of it is
/// seen the sun is on much of what is about, and where none is, on nothing.
/// It is worked out of the lights as they are now, so it goes with the hour,
/// the moon, a cloud and a flash. Nothing where there is no volume.
fn sent_back_light(N: vec3<f32>, seen: f32) -> vec3<f32> {
    let share = light_probes.sky_seen_scale.w;
    if (share == 0.0) {
        return vec3(0.0);
    }
    var falls = vec3(0.0);
    for (var i: u32 = 0u; i < lights.n_directional_lights; i = i + 1u) {
        // A low sun is on the walls where a high one is on the ground.
        let up = lights.directional_lights[i].direction_to_light.y;
        falls += lights.directional_lights[i].color.rgb * smoothstep(-0.05, 0.1, up) * mix(0.55, 1.0, saturate(up));
    }
    // It comes from below and from the side, and least from above.
    // What it falls on has colours of its own, many together: half of the
    // sun's tint is lost on them, and snow in the shade of a low sun stays snow.
    let grey = dot(falls, vec3(0.2126, 0.7152, 0.0722));
    return mix(falls, vec3(grey), 0.5) * share * seen * (0.75 - 0.25 * N.y) / 3.14159265;
}
