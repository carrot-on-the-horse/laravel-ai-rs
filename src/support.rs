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
