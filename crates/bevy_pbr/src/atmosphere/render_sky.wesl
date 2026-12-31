import package::atmosphere::{
    bindings::{atmosphere, view, settings},
    bruneton_functions::sample_transmittance_lut_segment,
    functions::{
        sample_transmittance_lut,
        sample_sky_view_lut, direction_world_to_atmosphere,
        uv_to_ray_direction, uv_to_ndc, sample_aerial_view_lut,
        sample_sun_radiance, ndc_to_camera_dist, raymarch_atmosphere, 
        get_view_position, max_atmosphere_distance
    },
};

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@if(DUAL_SOURCE_BLENDING)
enable dual_source_blending;

@if(MULTISAMPLED)
@group(0) @binding(13) var depth_texture: texture_depth_multisampled_2d;
@else
@group(0) @binding(13) var depth_texture: texture_depth_2d;

struct RenderSkyOutput {
    @if(DUAL_SOURCE_BLENDING)
    @location(0) @blend_src(0) inscattering: vec4<f32>,
    @if(DUAL_SOURCE_BLENDING)
    @location(0) @blend_src(1) transmittance: vec4<f32>,
    @else
    @location(0) inscattering: vec4<f32>,
}

// How far over the horizon the lowest ray looks, as the sine of its angle: a fifth of a degree.
const JUST_OVER_THE_HORIZON: f32 = 0.0035;

struct Air {
    inscattering: vec3<f32>,
    transmittance: vec3<f32>,
}

// What a ray that meets nothing shows: the sky, and the sun's disc through the air. The sun's
// radiance is handed in, taken where the control flow is uniform (it reads a derivative).
//
// Under the horizon that would be the bare ground of the planet, one flat colour up to a hard
// line. A scene ends somewhere before it, so what is seen there is the haze of the horizon.
fn air_of_sky(uv: vec2<f32>, ray_toward: vec3<f32>, sun_radiance: vec3<f32>) -> Air {
    let world_pos = get_view_position();
    let r = length(world_pos);
    let up = normalize(world_pos);
    let ground = min(atmosphere.inner_radius / r, 1.0);
    let lowest = JUST_OVER_THE_HORIZON - sqrt(max(1.0 - ground * ground, 0.0));
    var ray_dir_ws = ray_toward;
    var mu = dot(ray_dir_ws, up);
    if mu < lowest {
        let level = ray_dir_ws - up * mu;
        // Straight down there is no way it leans; any will do.
        let along = select(vec3(1.0, 0.0, 0.0), level, dot(level, level) > 1e-8);
        ray_dir_ws = normalize(normalize(along) * sqrt(1.0 - lowest * lowest) + up * lowest);
        mu = lowest;
    }
    let ray_dir_as = direction_world_to_atmosphere(ray_dir_ws);
    var transmittance = sample_transmittance_lut(r, mu);
    var inscattering = sample_sky_view_lut(r, ray_dir_as);
    if settings.rendering_method == 1u {
        let t_max = max_atmosphere_distance(r, mu);
        let result = raymarch_atmosphere(world_pos, ray_dir_ws, t_max, settings.sky_max_samples, uv, true);
        inscattering = result.inscattering;
        transmittance = result.transmittance;
    }
    inscattering += sun_radiance * transmittance;
    return Air(inscattering, transmittance);
}

// What the air does before a thing at this depth.
fn air_before_thing(uv: vec2<f32>, ray_dir_ws: vec3<f32>, depth: f32) -> Air {
    let world_pos = get_view_position();
    let r = length(world_pos);
    let up = normalize(world_pos);
    let mu = dot(ray_dir_ws, up);
    let t = ndc_to_camera_dist(vec3(uv_to_ndc(uv), depth));
    var inscattering = sample_aerial_view_lut(uv, t);
    var transmittance = sample_transmittance_lut_segment(r, mu, t);
    if settings.rendering_method == 1u {
        let result = raymarch_atmosphere(world_pos, ray_dir_ws, t, settings.sky_max_samples, uv, false);
        inscattering = result.inscattering;
        transmittance = result.transmittance;
    }
    return Air(inscattering, transmittance);
}

fn sky_output(air: Air) -> RenderSkyOutput {
    // exposure compensation
    let inscattering = air.inscattering * view.exposure;

    @if(DUAL_SOURCE_BLENDING)
    return RenderSkyOutput(vec4(inscattering, 0.0), vec4(air.transmittance, 1.0));
    @if(!DUAL_SOURCE_BLENDING)
    let mean_transmittance = (air.transmittance.r + air.transmittance.g + air.transmittance.b) / 3.0;
    @if(!DUAL_SOURCE_BLENDING)
    return RenderSkyOutput(vec4(inscattering, mean_transmittance));
}

fn sky_or_thing(uv: vec2<f32>, depth: f32) -> RenderSkyOutput {
    let ray_dir_ws = uv_to_ray_direction(uv);
    let sun_radiance = sample_sun_radiance(ray_dir_ws);
    var air: Air;
    if depth == 0.0 {
        air = air_of_sky(uv, ray_dir_ws, sun_radiance);
    } else {
        air = air_before_thing(uv, ray_dir_ws, depth);
    }
    return sky_output(air);
}

// A view that is not multisampled: as upstream.
@if(!MULTISAMPLED)
@fragment
fn main(in: FullscreenVertexOutput) -> RenderSkyOutput {
    let depth = textureLoad(depth_texture, vec2<i32>(in.position.xy), 0);
    return sky_or_thing(in.uv, depth);
}

// mythics-engine patch: on a multisampled view each sample is given what its own depth
// asks for. Upstream reads the first sample for the whole pixel: where that one is sky the
// sky is drawn over the samples that hold a thing, and where it is a thing the samples that are
// sky get only the air before that thing, so an edge against the sky is not anti-aliased and
// has a dark or a bright fringe.
//
// Drawn once a sample, each with its own depth: right, and the shader runs for every sample of
// every pixel. Kept for a run measured both ways (`SKY_ONCE_A_PIXEL`).
@if(EVERY_SAMPLE)
@fragment
fn main(
    @builtin(sample_index) sample_index: u32,
    in: FullscreenVertexOutput
) -> RenderSkyOutput {
    let depth = textureLoad(depth_texture, vec2<i32>(in.position.xy), i32(sample_index));
    return sky_or_thing(in.uv, depth);
}

// mythics-engine patch: the same picture with the shader run once a pixel, in two draws
// of one pass that has the view's depth as a read-only attachment. This one is tested
// greater-or-equal at depth 0, which only the samples that are sky pass (0 is the far plane,
// and what a sample holds where nothing was drawn).
@if(SKY_SAMPLES)
@fragment
fn main(in: FullscreenVertexOutput) -> RenderSkyOutput {
    let ray_dir_ws = uv_to_ray_direction(in.uv);
    let sun_radiance = sample_sun_radiance(ray_dir_ws);
    return sky_output(air_of_sky(in.uv, ray_dir_ws, sun_radiance));
}

// mythics-engine patch: and this one is tested less at depth 0, which the samples that
// hold a thing pass. They are all given one value: the air before the thing where their depths
// are within a fiftieth of each other (one surface, and far finer than the table read), else
// the mean of what each of them asks for. The light the air adds is then the same after the
// resolve as when each sample is shaded alone; what the air takes away is taken by the mean
// over the pixel's things, not thing by thing.
@if(THING_SAMPLES)
@fragment
fn main(in: FullscreenVertexOutput) -> RenderSkyOutput {
    let texel = vec2<i32>(in.position.xy);
    let ray_dir_ws = uv_to_ray_direction(in.uv);
    let samples = i32(textureNumSamples(depth_texture));
    // Reverse depth: the greatest is the nearest.
    var nearest = 0.0;
    var farthest = 2.0;
    var sum = 0.0;
    var things = 0.0;
    for (var i = 0; i < samples; i++) {
        let depth = textureLoad(depth_texture, texel, i);
        if depth > 0.0 {
            nearest = max(nearest, depth);
            farthest = min(farthest, depth);
            sum += depth;
            things += 1.0;
        }
    }
    if things == 0.0 {
        discard;
    }
    var air: Air;
    if nearest - farthest <= 0.02 * nearest {
        air = air_before_thing(in.uv, ray_dir_ws, sum / things);
    } else {
        var inscattering = vec3(0.0);
        var transmittance = vec3(0.0);
        for (var i = 0; i < samples; i++) {
            let depth = textureLoad(depth_texture, texel, i);
            if depth > 0.0 {
                let one = air_before_thing(in.uv, ray_dir_ws, depth);
                inscattering += one.inscattering;
                transmittance += one.transmittance;
            }
        }
        air = Air(inscattering / things, transmittance / things);
    }
    return sky_output(air);
}
