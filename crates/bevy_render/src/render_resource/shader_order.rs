//! mythics-engine patch: a shader's text in one order.
//!
//! The WESL compiler assembles a shader's modules in the order of hash maps
//! seeded anew in every run, so the same shader is the same declarations in
//! another order each time the application starts. A GPU driver keeps what
//! it compiled by the shader's bytes: no start ever found a pipeline of the
//! start before, in the driver's own cache or in one the application keeps.
//!
//! WGSL gives the order of a module's declarations no meaning, so they are
//! put in one: its directives first, as they stood, then every declaration
//! by its text. Comments are left out: they belong to no declaration, and
//! the text is the compiler's to read.

/// `source` with its module-scope declarations in an order that depends on
/// nothing but the text itself. A text this cannot take apart with
/// certainty is given back as it was.
pub(crate) fn in_one_order(source: String) -> String {
    // `MYTHICS_SHADER_ORDER=off` passes every shader as it came: for telling
    // whether a fault is this ordering's.
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("MYTHICS_SHADER_ORDER").is_some_and(|value| value == "off")) {
        return source;
    }
    let Some(bare) = without_comments(&source) else {
        return source;
    };
    match declarations(&bare) {
        Some((directives, mut declarations)) => {
            declarations.sort_unstable();
            let mut ordered = String::with_capacity(source.len());
            for part in directives.iter().chain(&declarations) {
                ordered.push_str(part);
                ordered.push_str("\n\n");
            }
            ordered
        }
        None => source,
    }
}

/// `source` with a space where each comment was. `None` where a block
/// comment does not end.
fn without_comments(source: &str) -> Option<String> {
    let bytes = source.as_bytes();
    let mut bare = String::with_capacity(source.len());
    let (mut at, mut kept_from) = (0usize, 0usize);
    while at < bytes.len() {
        if bytes[at] != b'/' {
            at += 1;
            continue;
        }
        let comment = at;
        match bytes.get(at + 1) {
            Some(b'/') => {
                while at < bytes.len() && bytes[at] != b'\n' {
                    at += 1;
                }
            }
            Some(b'*') => {
                // Block comments nest.
                let mut open = 1;
                at += 2;
                while open > 0 {
                    match (bytes.get(at)?, bytes.get(at + 1)) {
                        (b'/', Some(b'*')) => {
                            open += 1;
                            at += 2;
                        }
                        (b'*', Some(b'/')) => {
                            open -= 1;
                            at += 2;
                        }
                        _ => at += 1,
                    }
                }
            }
            _ => {
                at += 1;
                continue;
            }
        }
        // Comment marks are ASCII: both ends are on character boundaries.
        bare.push_str(&source[kept_from..comment]);
        bare.push(' ');
        kept_from = at;
    }
    bare.push_str(&source[kept_from..]);
    Some(bare)
}

/// The directives and the declarations of a module's scope (of a text with
/// no comments in it), each without the space around it. `None` where the
/// braces do not balance or something is not a declaration this knows.
fn declarations(source: &str) -> Option<(Vec<&str>, Vec<&str>)> {
    let bytes = source.as_bytes();
    let (mut directives, mut found) = (Vec::new(), Vec::new());
    let (mut depth, mut start, mut at) = (0usize, 0usize, 0usize);
    while at < bytes.len() {
        match bytes[at] {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    let part = source[start..=at].trim();
                    // A struct or a function ends here. Anything else with
                    // braces at this depth is not known to this reading.
                    let body = after_attributes(part);
                    if !(starts_with_word(body, "fn") || starts_with_word(body, "struct")) {
                        return None;
                    }
                    found.push(part);
                    start = at + 1;
                }
            }
            b';' if depth == 0 => {
                let part = source[start..=at].trim();
                let body = after_attributes(part);
                if part == ";" {
                    // An empty statement, as after a struct's brace.
                } else if ["enable", "requires", "diagnostic"].iter().any(|word| starts_with_word(body, word))
                    && !part.starts_with('@')
                {
                    // Directives come before every declaration, and stay so.
                    if !found.is_empty() {
                        return None;
                    }
                    directives.push(part);
                } else {
                    found.push(part);
                }
                start = at + 1;
            }
            _ => {}
        }
        at += 1;
    }
    (depth == 0 && source[start..].trim().is_empty()).then_some((directives, found))
}

/// `part` after the attributes it begins with (`@group(0) @binding(1)`),
/// which may hold parentheses and no braces.
fn after_attributes(part: &str) -> &str {
    let mut rest = part.trim_start();
    while let Some(attribute) = rest.strip_prefix('@') {
        let name_end = attribute
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(attribute.len());
        rest = attribute[name_end..].trim_start();
        if rest.starts_with('(') {
            let mut open = 0usize;
            let mut end = rest.len();
            for (index, c) in rest.char_indices() {
                match c {
                    '(' => open += 1,
                    ')' => {
                        open -= 1;
                        if open == 0 {
                            end = index + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            rest = rest[end..].trim_start();
        }
    }
    rest
}

fn starts_with_word(text: &str, word: &str) -> bool {
    text.strip_prefix(word)
        .is_some_and(|rest| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: &str = "enable f16;
// A comment with a brace { in it.
struct Light { colour: vec3<f32>, /* and } one /* nested */ here */ range: f32 };
@group(0) @binding(0) var<uniform> light: Light;
const HALF = ONE / 2.0;
const ONE = 1.0;
@fragment
fn fragment(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    for (var i = 0; i < 2; i++) { if (i == 1) { break; } }
    return vec4(light.colour * HALF, 1.0);
}
fn helper() -> f32 { return ONE; }
";

    const THE_SAME_IN_ANOTHER_ORDER: &str = "enable f16;
fn helper() -> f32 { return ONE; }
const ONE = 1.0;
@fragment
fn fragment(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    for (var i = 0; i < 2; i++) { if (i == 1) { break; } }
    return vec4(light.colour * HALF, 1.0);
}
// A comment with a brace { in it.
struct Light { colour: vec3<f32>, /* and } one /* nested */ here */ range: f32 };

@group(0) @binding(0) var<uniform> light: Light;
const HALF = ONE / 2.0;
";

    #[test]
    fn the_same_declarations_in_two_orders_are_one_text() {
        let one = in_one_order(ONE.to_owned());
        assert_eq!(one, in_one_order(THE_SAME_IN_ANOTHER_ORDER.to_owned()));
        // Nothing is lost but the comments, the directive leads, and it is
        // the same again.
        assert!(one.starts_with("enable f16;\n\n"));
        assert!(!one.contains("comment") && !one.contains("nested"));
        assert!(one.contains("struct Light { colour: vec3<f32>,   range: f32 }"));
        for part in ["struct Light", "var<uniform> light: Light;", "const HALF", "const ONE", "fn fragment", "fn helper"] {
            assert_eq!(one.matches(part).count(), 1, "{part}");
        }
        assert_eq!(one, in_one_order(one.clone()));
    }

    #[test]
    fn a_text_that_cannot_be_taken_apart_is_left_as_it_was() {
        for text in [
            "fn open() {",
            "fn shut() { } }",
            "/* a comment that does not end",
            "const A = 1;\nenable f16;",
            "something { with: braces }",
            "const A = 1; const B",
        ] {
            assert_eq!(in_one_order(text.to_owned()), text, "{text}");
        }
    }
}
