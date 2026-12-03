//! Ported from tests/Unit/Gateway/OpenAi/ToolSearchMappingTest.php and
//! tests/Unit/Gateway/Anthropic/ToolSearchMappingTest.php, which share this file name. Each PHP
//! file is a module here, since the two use some of the same test names.
//!
//! PHP's `MapsTools::mapTools()` is each gateway's public `map_tools()`, given a provider with
//! that gateway's driver.

mod common;

use std::sync::Arc;

use common::tools::{DeferredTool, NonStrictTool};
use laravel_ai_rs::Tool;
use laravel_ai_rs::providers::Provider;
use serde_json::{Value, json};

fn provider(driver: &str, gateway: Arc<dyn laravel_ai_rs::gateway::TextGateway>) -> Provider {
    Provider::new(json!({"name": driver, "driver": driver}).as_object().cloned().unwrap(), gateway)
}

fn first_where<'a>(mapped: &'a [Value], key: &str, value: Value) -> Option<&'a Value> {
    mapped.iter().find(|tool| tool.get(key) == Some(&value))
}

fn is_deferred(tool: &Value) -> bool {
    tool.get("defer_loading").is_some()
}

mod openai {
    use super::*;
    use laravel_ai_rs::Error;
    use laravel_ai_rs::gateway::openai::{OpenAiGateway, map_tools};
    use laravel_ai_rs::provider_tools::{ToolSearch, WebFetch};

    fn map(tools: Vec<Arc<dyn Tool>>, stateless: bool) -> Result<Vec<Value>, Error> {
        map_tools(&tools, &provider("openai", Arc::new(OpenAiGateway::new())), stateless)
    }

    #[test]
    fn emits_the_tool_search_entry_and_defers_the_tools_nested_in_the_toolsearch_tool() {
        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(ToolSearch::new([Arc::new(DeferredTool) as Arc<dyn Tool>]))], false).unwrap();

        let search = first_where(&mapped, "type", json!("tool_search"));
        let deferred = first_where(&mapped, "defer_loading", json!(true)).unwrap();
        let non_deferred = mapped.iter().filter(|tool| tool["type"] == "function" && !is_deferred(tool)).count();

        assert_eq!(search, Some(&json!({"type": "tool_search"})));
        assert!(deferred["description"].as_str().unwrap().contains("deferred"));
        assert_eq!(non_deferred, 1);
    }

    #[test]
    fn throws_for_a_provider_tool_openai_cannot_map_instead_of_emitting_an_empty_entry() {
        match map(vec![Arc::new(WebFetch::default())], false) {
            Err(Error::Runtime(message)) => assert!(message.contains("does not support the [WebFetch] tool"), "{message}"),
            other => panic!("expected a RuntimeException, got {other:?}"),
        }
    }

    #[test]
    fn throws_when_response_storage_is_disabled_because_hosted_search_requires_stored_responses() {
        match map(vec![Arc::new(NonStrictTool), Arc::new(ToolSearch::new([Arc::new(DeferredTool) as Arc<dyn Tool>]))], true) {
            Err(Error::Logic(message)) => assert!(message.contains("store=false"), "{message}"),
            other => panic!("expected a LogicException, got {other:?}"),
        }
    }

    #[test]
    fn forwards_provider_options_onto_the_tool_search_entry() {
        let search = ToolSearch::new([Arc::new(DeferredTool) as Arc<dyn Tool>]).with_provider_options(json!({"foo": "bar"}));

        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(search)], false).unwrap();

        assert_eq!(first_where(&mapped, "type", json!("tool_search")), Some(&json!({"type": "tool_search", "foo": "bar"})));
    }

    #[test]
    fn skips_an_empty_toolsearch_tool_without_emitting_a_tool_search_entry() {
        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(ToolSearch::default())], false).unwrap();

        assert_eq!(mapped.len(), 1);
        assert!(first_where(&mapped, "type", json!("tool_search")).is_none());
    }

    #[test]
    fn does_not_emit_a_tool_search_entry_when_no_toolsearch_tool_is_present() {
        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(DeferredTool)], false).unwrap();

        assert_eq!(mapped.len(), 2);
        assert!(first_where(&mapped, "type", json!("tool_search")).is_none());
        assert!(!mapped.iter().any(is_deferred));
    }
}

mod anthropic {
    use super::*;
    use laravel_ai_rs::gateway::anthropic::{AnthropicGateway, map_tools};
    use laravel_ai_rs::provider_tools::{ToolSearch, WebSearch};

    const REGEX: &str = "tool_search_tool_regex_20251119";

    fn map(tools: Vec<Arc<dyn Tool>>) -> Vec<Value> {
        map_tools(&tools, &provider("anthropic", Arc::new(AnthropicGateway::new()))).unwrap()
    }

    fn search(tools: usize) -> ToolSearch {
        ToolSearch::new((0..tools).map(|_| Arc::new(DeferredTool) as Arc<dyn Tool>))
    }

    #[test]
    fn emits_the_regex_tool_search_entry_and_defers_the_tools_nested_in_the_toolsearch_tool() {
        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(search(1))]);

        let entry = first_where(&mapped, "type", json!(REGEX)).unwrap();
        assert_eq!(entry, &json!({"type": REGEX, "name": "tool_search_tool_regex"}));
        assert!(!is_deferred(entry));

        let deferred = first_where(&mapped, "defer_loading", json!(true)).unwrap();
        let non_deferred = mapped.iter().filter(|tool| tool.get("input_schema").is_some() && !is_deferred(tool)).count();

        assert!(deferred["description"].as_str().unwrap().contains("deferred"));
        assert_eq!(non_deferred, 1);
    }

    #[test]
    fn emits_the_bm25_tool_search_entry_when_that_strategy_is_passed_as_a_parameter() {
        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(search(1).strategy("bm25").unwrap())]);

        assert_eq!(
            first_where(&mapped, "type", json!("tool_search_tool_bm25_20251119")),
            Some(&json!({"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}))
        );
    }

    #[test]
    fn does_not_leak_the_strategy_parameter_onto_the_tool_search_entry() {
        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(search(1).strategy("regex").unwrap())]);

        assert!(first_where(&mapped, "type", json!(REGEX)).unwrap().get("strategy").is_none());
    }

    #[test]
    fn forwards_provider_options_onto_the_tool_search_entry() {
        let search = search(1).with_provider_options(json!({"cache_control": {"type": "ephemeral"}}));

        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(search)]);

        assert_eq!(
            first_where(&mapped, "type", json!(REGEX)),
            Some(&json!({"type": REGEX, "name": "tool_search_tool_regex", "cache_control": {"type": "ephemeral"}}))
        );
    }

    #[test]
    fn does_not_emit_a_tool_search_entry_when_no_toolsearch_tool_is_present() {
        let mapped = map(vec![Arc::new(NonStrictTool)]);

        assert_eq!(mapped.len(), 1);
        assert!(!mapped.iter().any(is_deferred));
    }

    #[test]
    fn maps_a_toolsearch_whose_only_tools_are_deferred_since_the_search_entry_itself_is_the_non_deferred_tool() {
        let mapped = map(vec![Arc::new(search(2))]);

        assert!(first_where(&mapped, "type", json!(REGEX)).is_some());
        assert_eq!(mapped.iter().filter(|tool| tool["defer_loading"] == true).count(), 2);
    }

    #[test]
    fn maps_a_toolsearch_alongside_a_server_tool() {
        let mapped = map(vec![Arc::new(WebSearch::default()), Arc::new(search(1))]);

        assert!(first_where(&mapped, "type", json!(REGEX)).is_some());
        assert!(first_where(&mapped, "type", json!("web_search_20250305")).is_some());
    }

    #[test]
    fn skips_an_empty_toolsearch_tool_without_emitting_a_search_entry() {
        let mapped = map(vec![Arc::new(NonStrictTool), Arc::new(ToolSearch::default())]);

        assert_eq!(mapped.len(), 1);
        assert!(!mapped.iter().any(|tool| tool["type"].as_str().is_some_and(|t| t.starts_with("tool_search"))));
    }
}
