//! Tools the provider runs itself (PHP's `Laravel\Ai\Providers\Tools`). An agent lists them in
//! `tools()` beside its own tools; gateways map them to the provider's built-in tool entries.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::Error;
use crate::provider_options::ProviderScoped;
use crate::tool::{Tool, ToolError, ToolRequest};

/// A provider tool, as a gateway sees it.
#[derive(Debug, Clone, Copy)]
pub enum ProviderTool<'a> {
    WebSearch(&'a WebSearch),
    WebFetch(&'a WebFetch),
    CodeExecution(&'a CodeExecution),
    FileSearch(&'a FileSearch),
    ToolSearch(&'a ToolSearch),
}

impl ProviderTool<'_> {
    pub fn provider_options(&self, provider: &str) -> serde_json::Map<String, Value> {
        match self {
            ProviderTool::WebSearch(tool) => tool.options.resolve(provider),
            ProviderTool::WebFetch(tool) => tool.options.resolve(provider),
            ProviderTool::CodeExecution(tool) => tool.options.resolve(provider),
            ProviderTool::FileSearch(tool) => tool.options.resolve(provider),
            ProviderTool::ToolSearch(tool) => tool.options.resolve(provider),
        }
    }

    /// PHP's `class_basename($tool)`.
    pub fn name(&self) -> &'static str {
        match self {
            ProviderTool::WebSearch(_) => "WebSearch",
            ProviderTool::WebFetch(_) => "WebFetch",
            ProviderTool::CodeExecution(_) => "CodeExecution",
            ProviderTool::FileSearch(_) => "FileSearch",
            ProviderTool::ToolSearch(_) => "ToolSearch",
        }
    }
}

macro_rules! provider_tool {
    ($ty:ident) => {
        impl $ty {
            /// Options merged into this tool's entry for a provider.
            pub fn with_provider_options(mut self, options: Value) -> Self {
                self.options = ProviderScoped::fixed(options);
                self
            }

            /// Provider options resolved per provider; the closure gets the provider's driver name.
            pub fn with_provider_options_using(mut self, resolve: impl Fn(&str) -> Value + Send + Sync + 'static) -> Self {
                self.options = ProviderScoped::using(resolve);
                self
            }
        }

        #[async_trait::async_trait]
        impl Tool for $ty {
            fn name(&self) -> String {
                stringify!($ty).into()
            }

            fn description(&self) -> String {
                String::new()
            }

            fn provider_tool(&self) -> Option<ProviderTool<'_>> {
                Some(ProviderTool::$ty(self))
            }

            async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
                Err(ToolError::new(concat!("The ", stringify!($ty), " tool is run by the provider.")))
            }
        }
    };
}

/// The provider's web search.
#[derive(Debug, Clone, Default)]
pub struct WebSearch {
    pub max_searches: Option<u32>,
    pub allowed_domains: Vec<String>,
    pub city: Option<String>,
    pub region: Option<String>,
    pub country: Option<String>,
    options: ProviderScoped,
}

impl WebSearch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn max(mut self, max: u32) -> Self {
        self.max_searches = Some(max);
        self
    }

    pub fn allow<S: Into<String>>(mut self, domains: impl IntoIterator<Item = S>) -> Self {
        self.allowed_domains = domains.into_iter().map(Into::into).collect();
        self
    }

    pub fn location(mut self, city: Option<&str>, region: Option<&str>, country: Option<&str>) -> Self {
        self.city = city.map(str::to_string);
        self.region = region.map(str::to_string);
        self.country = country.map(str::to_string);
        self
    }

    pub fn has_location(&self) -> bool {
        self.city.is_some() || self.region.is_some() || self.country.is_some()
    }
}

provider_tool!(WebSearch);

/// The provider's URL fetching.
#[derive(Debug, Clone, Default)]
pub struct WebFetch {
    pub max_fetches: Option<u32>,
    pub allowed_domains: Vec<String>,
    options: ProviderScoped,
}

impl WebFetch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn max(mut self, max: u32) -> Self {
        self.max_fetches = Some(max);
        self
    }

    pub fn allow<S: Into<String>>(mut self, domains: impl IntoIterator<Item = S>) -> Self {
        self.allowed_domains = domains.into_iter().map(Into::into).collect();
        self
    }
}

provider_tool!(WebFetch);

/// The provider's code execution sandbox.
#[derive(Debug, Clone, Default)]
pub struct CodeExecution {
    options: ProviderScoped,
}

impl CodeExecution {
    pub fn new() -> Self {
        Self::default()
    }
}

provider_tool!(CodeExecution);

/// Search over the provider's vector stores.
#[derive(Debug, Clone, Default)]
pub struct FileSearch {
    pub stores: Vec<String>,
    /// `{type, key, value}` filters, combined with `and`.
    pub filters: Vec<Value>,
    options: ProviderScoped,
}

impl FileSearch {
    pub fn new<S: Into<String>>(stores: impl IntoIterator<Item = S>) -> Self {
        Self { stores: stores.into_iter().map(Into::into).collect(), ..Self::default() }
    }

    /// PHP's array `where`: each key must equal its value.
    pub fn r#where<K: Into<String>>(mut self, conditions: impl IntoIterator<Item = (K, Value)>) -> Self {
        self.filters =
            conditions.into_iter().map(|(key, value)| json!({"type": "eq", "key": key.into(), "value": value})).collect();
        self
    }

    /// PHP's closure `where`: build the filters with a [`FileSearchQuery`].
    pub fn filter(mut self, build: impl FnOnce(FileSearchQuery) -> FileSearchQuery) -> Self {
        self.filters = build(FileSearchQuery::default()).filters;
        self
    }

    pub fn ids(&self) -> &[String] {
        &self.stores
    }
}

/// PHP's `FileSearchQuery`: metadata conditions a file search applies, combined with `and`.
#[derive(Debug, Clone, Default)]
pub struct FileSearchQuery {
    filters: Vec<Value>,
}

impl FileSearchQuery {
    fn push(mut self, kind: &str, key: impl Into<String>, value: Value) -> Self {
        self.filters.push(json!({"type": kind, "key": key.into(), "value": value}));
        self
    }

    pub fn r#where(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.push("eq", key, value.into())
    }

    pub fn where_not(self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.push("ne", key, value.into())
    }

    pub fn where_in<V: Into<Value>>(self, key: impl Into<String>, values: impl IntoIterator<Item = V>) -> Self {
        self.push("in", key, Value::Array(values.into_iter().map(Into::into).collect()))
    }

    pub fn where_not_in<V: Into<Value>>(self, key: impl Into<String>, values: impl IntoIterator<Item = V>) -> Self {
        self.push("nin", key, Value::Array(values.into_iter().map(Into::into).collect()))
    }

    pub fn to_array(&self) -> &[Value] {
        &self.filters
    }
}

provider_tool!(FileSearch);

/// Lets the model search a set of tools whose definitions load only when it needs them.
#[derive(Clone, Default)]
pub struct ToolSearch {
    pub tools: Vec<Arc<dyn Tool>>,
    pub strategy: Option<String>,
    options: ProviderScoped,
}

impl std::fmt::Debug for ToolSearch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<String> = self.tools.iter().map(|t| t.name()).collect();
        f.debug_struct("ToolSearch").field("tools", &names).field("strategy", &self.strategy).finish()
    }
}

impl ToolSearch {
    pub fn new(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        Self { tools: tools.into_iter().collect(), ..Self::default() }
    }

    /// The search strategy: `regex` or `bm25`.
    pub fn strategy(mut self, strategy: &str) -> Result<Self, Error> {
        if !matches!(strategy, "regex" | "bm25") {
            return Err(Error::invalid(format!("Invalid tool search strategy [{strategy}]. Supported strategies: regex, bm25.")));
        }
        self.strategy = Some(strategy.into());
        Ok(self)
    }

    pub fn with_tools(&self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        Self { tools: tools.into_iter().collect(), strategy: self.strategy.clone(), options: self.options.clone() }
    }

    /// PHP's `ToolSearch::budget()`: nested tools count individually.
    pub fn budget(tools: &[Arc<dyn Tool>]) -> usize {
        tools
            .iter()
            .map(|tool| match tool.provider_tool() {
                Some(ProviderTool::ToolSearch(search)) => search.tools.len(),
                _ => 1,
            })
            .sum()
    }
}

provider_tool!(ToolSearch);

/// Find a function tool by name, looking inside tool searches (PHP's `InvokesTools::findTool`).
pub fn find_tool<'a>(name: &str, tools: &'a [Arc<dyn Tool>]) -> Option<&'a Arc<dyn Tool>> {
    for tool in tools {
        match tool.provider_tool() {
            Some(ProviderTool::ToolSearch(search)) => {
                if let Some(found) = find_tool(name, &search.tools) {
                    return Some(found);
                }
            }
            Some(_) => {}
            None if tool.name() == name => return Some(tool),
            None => {}
        }
    }
    None
}
