//! Options a value carries per provider (PHP's `HasProviderOptions` on files and provider tools).

use std::fmt;
use std::sync::Arc;

use serde_json::{Map, Value};

use crate::providers::Provider;

/// A closure from a provider's driver name to its options.
pub type ResolveOptions = dyn Fn(&str) -> Map<String, Value> + Send + Sync;

/// Options keyed by provider: a fixed map, or a closure given the provider's driver name
/// (PHP's `withProviderOptions(array|Closure)` and `withHeaders(array|Closure)`).
#[derive(Clone, Default)]
pub enum ProviderScoped {
    #[default]
    None,
    Fixed(Map<String, Value>),
    Resolved(Arc<ResolveOptions>),
}

impl ProviderScoped {
    pub fn fixed(options: Value) -> Self {
        ProviderScoped::Fixed(object(options))
    }

    pub fn using(resolve: impl Fn(&str) -> Value + Send + Sync + 'static) -> Self {
        ProviderScoped::Resolved(Arc::new(move |provider| object(resolve(provider))))
    }

    pub fn resolve(&self, provider: &str) -> Map<String, Value> {
        match self {
            ProviderScoped::None => Map::new(),
            ProviderScoped::Fixed(map) => map.clone(),
            ProviderScoped::Resolved(resolve) => resolve(provider),
        }
    }
}

impl fmt::Debug for ProviderScoped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProviderScoped::None => f.write_str("None"),
            ProviderScoped::Fixed(map) => f.debug_tuple("Fixed").field(map).finish(),
            ProviderScoped::Resolved(_) => f.write_str("Resolved(..)"),
        }
    }
}

pub(crate) fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

/// Options or headers for a request, fixed or resolved for each provider tried (PHP's
/// `ResolvesProviderOptions`).
pub(crate) type ResolveForProvider = dyn Fn(&Provider) -> Option<Value> + Send + Sync;

#[derive(Clone, Default)]
pub(crate) enum ForProvider {
    #[default]
    None,
    Fixed(Map<String, Value>),
    Resolved(Arc<ResolveForProvider>),
}

impl ForProvider {
    /// PHP's `queuedProviderOptions()`: the options given as a value; a closure can't be queued.
    pub(crate) fn queueable(&self) -> Map<String, Value> {
        match self {
            ForProvider::Fixed(map) => map.clone(),
            _ => Map::new(),
        }
    }

    pub(crate) fn resolve(&self, provider: &Provider) -> Map<String, Value> {
        match self {
            ForProvider::None => Map::new(),
            ForProvider::Fixed(map) => map.clone(),
            ForProvider::Resolved(resolve) => match resolve(provider) {
                Some(Value::Object(map)) => map,
                _ => Map::new(),
            },
        }
    }
}
