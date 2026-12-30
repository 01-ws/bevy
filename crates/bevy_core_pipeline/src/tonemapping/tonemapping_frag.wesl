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

// mythics-engine patch: the picture is enlarged on its way to the window. The view was drawn
// smaller than the window, and each pixel shown is made here of the twelve drawn around it.
//
// The kernel is that of EASU, in FSR 1 (`ffx_fsr1.h`, FidelityFX FSR 1.0, MIT licence, Copyright
// (c) 2021 Advanced Micro Devices, Inc.): it finds the edge the pixel is on, and is long along
// it and narrow across. What is not as there: a pixel whose four nearest look alike is taken
// between them, in two readings; for another the outer eight are read in green alone, for the
// edge and for how sharp it is, and the colour is that of the four nearest. Seven readings of
// four then, where EASU and the sharpening after it are seventeen of one and two pictures more.

// As an eye has it, near enough: what is as bright as lamps are does not drown the rest.
@if(UPSCALED_WITH_THE_TONE)
fn seen(light: vec4<f32>) -> vec4<f32> {
    let c = max(light, vec4(0.0));
    return sqrt(c / (1.0 + c));
}

@if(UPSCALED_WITH_THE_TONE)
fn least_of(v: vec4<f32>) -> f32 {
    return min(min(v.x, v.y), min(v.z, v.w));
}

@if(UPSCALED_WITH_THE_TONE)
fn most_of(v: vec4<f32>) -> f32 {
    return max(max(v.x, v.y), max(v.z, v.w));
}

// The slope over one of the four nearest, `c`, from `a` and `b` on its two sides, and how much of an
// edge it is: none where it turns back.
@if(UPSCALED_WITH_THE_TONE)
fn slope(a: vec4<f32>, c: vec4<f32>, b: vec4<f32>) -> array<vec4<f32>, 2> {
    let whole = b - a;
    let steepest = max(max(abs(b - c), abs(c - a)), vec4(1e-5));
    let edge = clamp(abs(whole) / steepest, vec4(0.0), vec4(1.0));
    return array(whole, edge * edge);
}

// The kernel's weight for four pixels at `x`, `y` from the one shown.
@if(UPSCALED_WITH_THE_TONE)
fn weights(x: vec4<f32>, y: vec4<f32>, along: vec2<f32>, size: vec2<f32>, lobe: f32) -> vec4<f32> {
    let u = (x * along.x + y * along.y) * size.x;
    let v = (y * along.x - x * along.y) * size.y;
    let d = min(u * u + v * v, vec4(1.0 / lobe));
    let wave = 0.4 * d - 1.0;
    let window = lobe * d - 1.0;
    return (25.0 / 16.0 * wave * wave - 9.0 / 16.0) * window * window;
}

// Under so much between the four nearest there is no edge to be seen.
@if(UPSCALED_WITH_THE_TONE)
const ALIKE: f32 = 0.02;

@if(UPSCALED_WITH_THE_TONE)
fn enlarged(uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(hdr_texture).xy);
    let at = uv * size - 0.5;
    let base = floor(at);
    let part = at - base;
    //      b c
    //    e f g h
    //    i j k l
    //      n o
    // Four at a time, in the order they are read in: j k g f.
    let middle = (base + 1.0) / size;
    let green = textureGather(1, hdr_texture, hdr_sampler, middle);
    let near = seen(green);
    let least = least_of(near);
    let most = most_of(near);
    if most - least < ALIKE {
        return textureSampleLevel(hdr_texture, hdr_sampler, uv, 0.0).rgb;
    }
    let red = textureGather(0, hdr_texture, hdr_sampler, middle);
    let blue = textureGather(2, hdr_texture, hdr_sampler, middle);
    let above = textureGather(1, hdr_texture, hdr_sampler, (base + vec2(1.0, -1.0)) / size);
    let left = textureGather(1, hdr_texture, hdr_sampler, (base + vec2(-1.0, 1.0)) / size);
    let right = textureGather(1, hdr_texture, hdr_sampler, (base + vec2(3.0, 1.0)) / size);
    let below = textureGather(1, hdr_texture, hdr_sampler, (base + vec2(1.0, 3.0)) / size);
    // b c e i, and h l n o.
    let one = seen(vec4(above.x, above.y, left.z, left.y));
    let two = seen(vec4(right.w, right.x, below.w, below.z));

    // The edge, at each of the four nearest, by how near each is.
    let share = vec4((1.0 - part.x) * part.y, part.x * part.y, part.x * (1.0 - part.y), (1.0 - part.x) * (1.0 - part.y));
    let across = slope(vec4(one.w, near.x, near.w, one.z), near, vec4(near.y, two.y, two.x, near.z));
    let down = slope(vec4(near.w, near.z, one.y, one.x), near, vec4(two.z, two.w, near.y, near.x));
    var along = vec2(dot(across[0], share), dot(down[0], share));
    let steep = dot(along, along);
    along = select(along * inverseSqrt(max(steep, 1e-10)), vec2(1.0, 0.0), steep < 1.0 / 32768.0);
    var edge = 0.5 * dot(across[1] + down[1], share);
    edge *= edge;
    let stretch = 1.0 / max(abs(along.x), abs(along.y));
    let long = vec2(1.0 + (stretch - 1.0) * edge, 1.0 - 0.5 * edge);
    let lobe = 0.5 - 0.29 * edge;

    let w_near = weights(vec4(0.0, 1.0, 1.0, 0.0) - part.x, vec4(1.0, 1.0, 0.0, 0.0) - part.y, along, long, lobe);
    let w_one = weights(vec4(0.0, 1.0, -1.0, -1.0) - part.x, vec4(-1.0, -1.0, 0.0, 1.0) - part.y, along, long, lobe);
    let w_two = weights(vec4(2.0, 2.0, 0.0, 1.0) - part.x, vec4(0.0, 1.0, 2.0, 2.0) - part.y, along, long, lobe);
    let whole = dot(w_near + w_one + w_two, vec4(1.0));
    let sharp = clamp((dot(w_near, near) + dot(w_one, one) + dot(w_two, two)) / whole, least, most);

    // The colour, by the same weights; one very bright pixel does not take the edge for itself.
    let of_each = max(w_near, vec4(1e-4)) / (1.0 + max(red, max(green, blue)));
    let color = vec3(dot(red, of_each), dot(green, of_each), dot(blue, of_each)) / dot(of_each, vec4(1.0));
    // And as bright as the edge has it, within what is around.
    let now = seen(vec4(color, 0.0)).rgb;
    let low = seen(vec4(least_of(red), least_of(green), least_of(blue), 0.0)).rgb;
    let high = seen(vec4(most_of(red), most_of(green), most_of(blue), 0.0)).rgb;
    let made = clamp(now + (sharp - now.g), low, high);
    let light = made * made;
    return light / max(1.0 - light, vec3(1e-5));
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
@if(UPSCALED_WITH_THE_TONE)
    var hdr_color = vec4<f32>(enlarged(in.uv), 1.0);
@if(!UPSCALED_WITH_THE_TONE)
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
