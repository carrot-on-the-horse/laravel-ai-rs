//! Helpers that reproduce PHP behaviour the ported tests depend on.

use serde_json::Value;

/// `json_encode($value, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE)`.
pub fn json_encode(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// A random UUIDv7-like identifier, used for invocation ids.
pub fn uuid() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let millis = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let random: u64 = rand_u64() ^ count.rotate_left(17);
    format!(
        "{:08x}-{:04x}-7{:03x}-{:04x}-{:012x}",
        (millis >> 16) as u32,
        (millis & 0xffff) as u16,
        (random >> 52) & 0xfff,
        0x8000 | ((random >> 36) & 0x3fff),
        random & 0xffff_ffff_ffff
    )
}

pub(crate) fn rand_u64() -> u64 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0));
    hasher.finish()
}

/// Laravel's `Str::words($value, $words)`: the first words, with `...` when truncated.
pub fn words(value: &str, limit: usize) -> String {
    let mut seen = 0;
    let mut in_word = false;
    for (index, ch) in value.char_indices() {
        if ch.is_whitespace() {
            in_word = false;
        } else if !in_word {
            in_word = true;
            seen += 1;
            if seen > limit {
                return format!("{}...", value[..index].trim_end());
            }
        }
    }
    value.to_string()
}

/// PHP's `Storable` trait: a random 40-character name with the extension.
pub(crate) fn random_storage_name(extension: &str) -> String {
    let mut name: String = uuid().chars().filter(char::is_ascii_alphanumeric).collect();
    name.push_str(&uuid().chars().filter(char::is_ascii_alphanumeric).collect::<String>());
    name.truncate(40);
    format!("{name}{extension}")
}

/// PHP's `Storable::storeAs()`: store bytes as `path/name`, or at `path` when `name` is `None`.
pub(crate) async fn store_as(path: &str, name: Option<&str>, disk: Option<&str>, contents: Vec<u8>) -> Result<String, crate::Error> {
    use crate::Error;
    let (path, name) = match name {
        Some(name) => (path, name),
        None => ("", path),
    };
    let path = format!("{path}/{name}").trim_matches('/').to_string();
    let disk = match disk {
        Some(disk) => laravel::storage::disk(disk),
        None => laravel::storage::default_disk(),
    }
    .map_err(|e| Error::Runtime(e.to_string()))?;
    disk.put(&path, contents).await.map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(path)
}

/// PHP's `array_replace_recursive()`: objects merge by key and arrays by index, recursively.
pub(crate) fn replace_recursive(base: &mut Value, replacement: Value) {
    match (base, replacement) {
        (Value::Object(base), Value::Object(replacement)) => {
            for (key, value) in replacement {
                match base.get_mut(&key) {
                    Some(existing) => replace_recursive(existing, value),
                    None => {
                        base.insert(key, value);
                    }
                }
            }
        }
        (Value::Array(base), Value::Array(replacement)) => {
            for (index, value) in replacement.into_iter().enumerate() {
                match base.get_mut(index) {
                    Some(existing) => replace_recursive(existing, value),
                    None => base.push(value),
                }
            }
        }
        (base, replacement) => *base = replacement,
    }
}

/// PHP's `Sleep::for()`: waits, or only records the wait once `testing::Sleep::fake()` ran.
pub(crate) async fn sleep(duration: std::time::Duration) {
    if !crate::manager::AiManager::current().record_sleep(duration) {
        laravel::task::sleep(duration).await;
    }
}

tokio::task_local! {
    /// PHP's `ParentInvocation`: the run and tool call an agent is being prompted from. It lives
    /// only for the tool call's future, so it never leaks into queued work or later prompts.
    static PARENT_INVOCATION: (String, Option<String>);
}

/// Run `future` as the tool call `tool_invocation_id` of run `invocation_id`.
pub(crate) async fn within_parent_invocation<F: std::future::Future>(invocation_id: String, tool_invocation_id: Option<String>, future: F) -> F::Output {
    PARENT_INVOCATION.scope((invocation_id, tool_invocation_id), future).await
}

/// The `(invocation_id, tool_invocation_id)` an agent is being prompted from, if any.
pub fn parent_invocation() -> (Option<String>, Option<String>) {
    PARENT_INVOCATION
        .try_with(|(invocation, tool)| (Some(invocation.clone()), tool.clone()))
        .unwrap_or((None, None))
}

/// A version 7 UUID that sorts after every earlier one from this process, even within the same
/// millisecond (PHP's `Str::uuid7()`, which conversation rows are ordered by).
pub fn ordered_uuid() -> String {
    use std::sync::Mutex;
    use std::time::{SystemTime, UNIX_EPOCH};
    static LAST: Mutex<(u64, u128)> = Mutex::new((0, 0));
    const RANDOM_BITS: u32 = 74;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (millis, random) = if now > last.0 {
        // Leave headroom above the starting point so same-millisecond increments don't overflow.
        (now, ((u128::from(rand_u64()) << 64 | u128::from(rand_u64())) & ((1 << RANDOM_BITS) - 1)) >> 1)
    } else if last.1 + 1 < (1 << RANDOM_BITS) {
        (last.0, last.1 + 1)
    } else {
        (last.0 + 1, 0)
    };
    *last = (millis, random);
    let rand_a = (random >> 62) as u16 & 0xfff;
    let rand_b = random as u64 & ((1 << 62) - 1);
    format!(
        "{:08x}-{:04x}-7{:03x}-{:04x}-{:012x}",
        (millis >> 16) as u32,
        (millis & 0xffff) as u16,
        rand_a,
        0x8000 | (rand_b >> 48) as u16,
        rand_b & 0xffff_ffff_ffff
    )
}

/// PHP's `Str::limit($value, $limit)`, and with `preserve_words` its `preserveWords: true`.
pub(crate) fn str_limit(value: &str, limit: usize, preserve_words: bool) -> String {
    if value.chars().count() <= limit {
        return value.to_string();
    }
    let cut: String = value.chars().take(limit).collect();
    let trimmed = cut.trim_end();
    if !preserve_words {
        return format!("{trimmed}...");
    }
    if value.chars().nth(limit) == Some(' ') {
        return format!("{trimmed}...");
    }
    // Drop the partial last word, as PHP's `preg_replace("/(.*)\s.*/", '$1', ...)` does.
    match trimmed.rfind(char::is_whitespace) {
        Some(index) => format!("{}...", &trimmed[..index]),
        None => format!("{trimmed}..."),
    }
}
