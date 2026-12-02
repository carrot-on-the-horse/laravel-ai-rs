//! PHP's `DecodesStructuredOutput`: decode a model's structured output, tolerating
//! markdown code fences and the small JSON mistakes models make.

use serde_json::{Map, Value};

/// Decode a structured output payload into an object or list, or an empty object when it
/// holds neither.
pub fn decode_structured_output(text: Option<&str>) -> Value {
    let trimmed = text.unwrap_or_default().trim();
    if trimmed.is_empty() {
        return empty();
    }
    let fenced = extract_json_code_fence(trimmed);
    decode_array(trimmed)
        .or_else(|| decode_array(fenced.as_deref().unwrap_or_default()))
        .or_else(|| decode_array(&escape_quotes_in_object_keys(fenced.as_deref().unwrap_or(trimmed))))
        .or_else(|| decode_unpaired_fence(trimmed))
        .unwrap_or_else(empty)
}

fn empty() -> Value {
    Value::Object(Map::new())
}

/// PHP's `json_decode($text, true)` when it yields an array.
fn decode_array(text: &str) -> Option<Value> {
    serde_json::from_str::<Value>(text).ok().filter(|v| v.is_object() || v.is_array())
}

/// Decode a payload whose code fence lost some of its backticks, as a whole or up to its first
/// or last stray run.
fn decode_unpaired_fence(text: &str) -> Option<Value> {
    let mut unfenced = text.trim_start_matches('`');
    if unfenced.len() != text.len() && unfenced.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("json")) {
        unfenced = &unfenced[4..];
    }
    let before_first = unfenced.find("``").map_or(unfenced, |i| &unfenced[..i]);
    let before_last = unfenced.rfind("``").map_or(unfenced, |i| &unfenced[..i]);
    let mut candidates = vec![unfenced];
    for candidate in [before_first, before_last] {
        if !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    }
    candidates.into_iter().find_map(decode_array)
}

/// The contents of the first markdown code fence, if the payload has one
/// (PHP's `/```(?:json)?\s*(.*?)\s*```/si`).
fn extract_json_code_fence(text: &str) -> Option<String> {
    let start = text.find("```")? + 3;
    let mut rest = &text[start..];
    if rest.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("json")) {
        rest = &rest[4..];
    }
    let end = rest.find("```")?;
    Some(rest[..end].trim().to_string())
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C')
}

/// Escape unescaped double quotes in object keys, where only a quote followed by a colon
/// closes the key.
fn escape_quotes_in_object_keys(json: &str) -> String {
    let mut result = String::new();
    let mut containers: Vec<char> = Vec::new();
    let mut offset = 0;

    while let Some(quote) = json[offset..].find('"') {
        let structure = &json[offset..offset + quote];
        for c in structure.chars() {
            match c {
                '{' | '[' => containers.push(c),
                '}' | ']' => {
                    containers.pop();
                }
                _ => {}
            }
        }
        let is_key = containers.last() == Some(&'{') && structure.trim_end_matches(is_space).ends_with(['{', ',']);
        let start = offset + quote;
        let Some((contents, length)) = (if is_key { match_key(&json[start..]) } else { match_value(&json[start..]) }) else {
            break;
        };
        let contents = if is_key { escape_bare_quotes(contents) } else { contents.to_string() };
        result.push_str(structure);
        result.push('"');
        result.push_str(&contents);
        result.push('"');
        offset = start + length;
    }

    result.push_str(&json[offset..]);
    result
}

/// `"((?:\\.|[^\\])*?)"(?=\s*:)`: the shortest quoted run whose closing quote precedes a colon.
fn match_key(s: &str) -> Option<(&str, usize)> {
    let mut chars = s.char_indices().skip(1).peekable();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                chars.next()?;
            }
            '"' if s[i + 1..].trim_start_matches(is_space).starts_with(':') => return Some((&s[1..i], i + 1)),
            _ => {}
        }
    }
    None
}

/// `"((?:\\.|[^"\\])*)"`: a quoted string up to its first unescaped quote.
fn match_value(s: &str) -> Option<(&str, usize)> {
    let mut chars = s.char_indices().skip(1);
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                chars.next()?;
            }
            '"' => return Some((&s[1..i], i + 1)),
            _ => {}
        }
    }
    None
}

fn escape_bare_quotes(contents: &str) -> String {
    let mut out = String::with_capacity(contents.len());
    let mut chars = contents.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                out.push(c);
                if let Some(next) = chars.next() {
                    out.push(next);
                }
            }
            '"' => out.push_str("\\\""),
            _ => out.push(c),
        }
    }
    out
}
