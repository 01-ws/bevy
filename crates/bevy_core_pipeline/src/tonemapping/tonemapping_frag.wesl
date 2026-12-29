import bevy_render::{
    view::View,
    maths::powsafe,
};
import package::{
    fullscreen_vertex_shader::FullscreenVertexOutput,
    tonemapping::{tone_mapping, screen_space_dither},
};

@group(0) @binding(0) var<uniform> view: View;

@group(0) @binding(1) var hdr_texture: texture_2d<f32>;
@group(0) @binding(2) var hdr_sampler: sampler;
@group(0) @binding(3) var dt_lut_texture: texture_3d<f32>;
@group(0) @binding(4) var dt_lut_sampler: sampler;

// mythics-engine patch: the picture is finished in one pass. What
// `effect_stack/vignette.wesl` does before the tone curve, done here on its way into it.
@if(VIGNETTE_WITH_THE_TONE)
struct VignetteSettings {
    intensity: f32,
    radius: f32,
    smoothness: f32,
    roundness: f32,
    center: vec2<f32>,
    edge_compensation: f32,
    unused: u32,
    color: vec4<f32>
}

@if(VIGNETTE_WITH_THE_TONE)
@group(0) @binding(5) var<uniform> vignette_settings: VignetteSettings;

@if(VIGNETTE_WITH_THE_TONE)
fn vignette(uv: vec2<f32>, color: vec3<f32>) -> vec3<f32> {
    let resolution = vec2<f32>(textureDimensions(hdr_texture).xy);
    let screen_aspect = resolution.x / resolution.y;
    let aspect_ratio = resolution / min(resolution.x, resolution.y);
    let offset = (vignette_settings.center - 0.5) * vec2<f32>(1.0, resolution.y / resolution.x);
    var scale_vec = aspect_ratio * vec2<f32>(1.0, 1.0 / vignette_settings.roundness);
    if (screen_aspect >= 1.0) {
        scale_vec.x *= mix(1.0, 1.0 / screen_aspect, vignette_settings.edge_compensation);
    } else {
        scale_vec.y *= mix(1.0, screen_aspect, vignette_settings.edge_compensation);
    }
    let dist = length((uv - 0.5 - offset) * scale_vec) * (1.0 / vignette_settings.radius);
    let factor = pow(clamp(1.0 - dist * dist, 0.0, 1.0), vignette_settings.smoothness);
    return mix(color, vignette_settings.color.rgb, (1.0 - factor) * vignette_settings.intensity);
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    var hdr_color = textureSample(hdr_texture, hdr_sampler, in.uv);
@if(VIGNETTE_WITH_THE_TONE)
    hdr_color = vec4<f32>(vignette(in.uv, hdr_color.rgb), 1.0);

    var output_rgb = tone_mapping(hdr_color, view.color_grading).rgb;

@if(DEBAND_DITHER) {
    output_rgb = powsafe(output_rgb.rgb, 1.0 / 2.2);
    output_rgb = output_rgb + screen_space_dither(in.position.xy);
    // This conversion back to linear space is required because our output texture format is
    // SRGB; the GPU will assume our output is linear and will apply an SRGB conversion.
    output_rgb = powsafe(output_rgb.rgb, 2.2);
}

    return vec4<f32>(output_rgb, hdr_color.a);
}
