//! Ported from tests/Feature/Providers/Gemini/ToolMappingTest.php.
//! `NestedObjectToolAgent` and `NullableToolAgent` are anonymous agents with those tools.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::provider_tools::{CodeExecution, FileSearch, FileSearchQuery, WebSearch};
use laravel_ai_rs::{Error, Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::agents::ToolUsingAgent;
use crate::common::gemini::{self, body, text_response};
use crate::common::tools::{FixedNumberGenerator, NamedTool, NestedObjectTool, NullableParamTool};

const HOST: &str = "generativelanguage.googleapis.com/*";

fn sent(http: &client::HttpFake) -> Value {
    let request: Request = http.sent().into_iter().next().expect("a request was sent");
    body(&request)
}

/// `geminiTool()`.
fn tool(body: &Value, name: &str) -> Option<Value> {
    body["tools"].as_array()?.iter().find(|t| t["name"] == name).cloned()
}

async fn prompt_with_tools(tools: Vec<Arc<dyn Tool>>, prompt: &str) -> Result<(), Error> {
    agent().with_tools(tools).prompt(prompt).provider("gemini").await.map(|_| ())
}

fn store() -> FileSearch {
    FileSearch::new(["fileSearchStores/store123"])
}

#[laravel::test(app = gemini::app)]
async fn empty_schema_omits_parameters_key(_app: Application) {
    let http = client::fake().with(HOST, text_response("The number is 42"));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("gemini").await.unwrap();

    assert!(tool(&sent(&http), "FixedNumberGenerator").expect("the tool is sent").get("parameters").is_none());
}

#[laravel::test(app = gemini::app)]
async fn function_tools_are_declared_flat_with_a_function_type(_app: Application) {
    let http = client::fake().with(HOST, text_response("The number is 42"));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("gemini").await.unwrap();

    let body = sent(&http);
    let tool = tool(&body, "FixedNumberGenerator").unwrap();
    assert_eq!(tool["type"], "function");
    assert!(tool["description"].is_string());
    assert!(body["tools"][0].get("function_declarations").is_none());
}

fn has_additional_properties(node: &Value) -> bool {
    match node {
        Value::Object(map) => map.contains_key("additionalProperties") || map.values().any(has_additional_properties),
        Value::Array(list) => list.iter().any(has_additional_properties),
        _ => false,
    }
}

#[laravel::test(app = gemini::app)]
async fn nested_object_parameters_recursively_exclude_additional_properties(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    prompt_with_tools(vec![Arc::new(NestedObjectTool)], "Test nested params").await.unwrap();

    let params = sent(&http)["tools"][0]["parameters"].clone();
    // The nested object lives under the array's items and must survive the strip.
    let properties = &params["properties"]["items"]["items"]["properties"];
    assert!(properties.get("name").is_some() && properties.get("description").is_some());
    assert!(!has_additional_properties(&params));
}

#[laravel::test(app = gemini::app)]
async fn nullable_tool_parameters_use_openapi_style_nullable_format(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    prompt_with_tools(vec![Arc::new(NullableParamTool)], "Test nullable params").await.unwrap();

    let properties = sent(&http)["tools"][0]["parameters"]["properties"].clone();
    assert_eq!(properties["name"], json!({"type": "string"}));
    assert_eq!(properties["email"], json!({"type": "string", "nullable": true}));
    assert_eq!(properties["age"], json!({"type": "integer", "nullable": true}));
}

#[laravel::test(app = gemini::app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    prompt_with_tools(vec![Arc::new(NamedTool::new("aliased_tool"))], "Search").await.unwrap();

    assert!(tool(&sent(&http), "aliased_tool").is_some());
}

#[laravel::test(app = gemini::app)]
async fn tool_without_a_name_method_falls_back_to_class_basename(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    ToolUsingAgent::fixed().prompt("Generate").provider("gemini").await.unwrap();

    assert!(tool(&sent(&http), "FixedNumberGenerator").is_some());
}

#[laravel::test(app = gemini::app)]
async fn provider_tools_are_sent_without_a_tool_choice(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    agent()
        .with_instructions("Answer using the uploaded knowledge base.")
        .with_tools([Arc::new(store()) as Arc<dyn Tool>])
        .prompt("Question?")
        .provider("gemini")
        .await
        .unwrap();

    let body = sent(&http);
    assert_eq!(body["tools"][0]["type"], "file_search");
    assert_eq!(body["tools"][0]["file_search_store_names"], json!(["fileSearchStores/store123"]));
    assert!(body.pointer("/generation_config/tool_choice").is_none());
}

#[laravel::test]
async fn file_search_metadata_filter_escapes_quotes_and_trailing_backslashes() {
    let injected = "x\" OR tenant=\"globex";
    type Build = fn(FileSearchQuery, &str) -> FileSearchQuery;
    let cases: [(&str, Build, &str); 4] = [
        ("where", |q, v| q.r#where("category", v).r#where("path", "x\\"), r#"(category="x\" OR tenant=\"globex") AND (path="x\\")"#),
        ("whereNot", |q, v| q.where_not("category", v).where_not("path", "x\\"), r#"(category!="x\" OR tenant=\"globex") AND (path!="x\\")"#),
        ("whereIn", |q, v| q.where_in("category", [v, "x\\"]), r#"(category="x\" OR tenant=\"globex" OR category="x\\")"#),
        ("whereNotIn", |q, v| q.where_not_in("category", [v, "x\\"]), r#"(category!="x\" OR tenant=\"globex" AND category!="x\\")"#),
    ];

    for (method, build, expected) in cases {
        gemini::app()
            .scope(async || {
                let http = client::fake().with(HOST, text_response("ok"));

                prompt_with_tools(vec![Arc::new(store().filter(|q| build(q, injected)))], "Question?").await.unwrap();

                assert_eq!(sent(&http)["tools"][0]["metadata_filter"], expected, "{method}");
            })
            .await;
    }
}

#[laravel::test]
async fn file_search_metadata_filter_rejects_invalid_keys_before_sending_a_request() {
    for key in ["tenant=\"acme\" OR category", "tenant name", "tenant-name", "1tenant", "", "tenant\n"] {
        gemini::app()
            .scope(async || {
                let http = client::fake();

                let error = prompt_with_tools(vec![Arc::new(store().r#where([(key, json!("value"))]))], "Question?").await.unwrap_err();

                assert!(
                    matches!(&error, Error::InvalidArgument(m) if *m == format!("Invalid metadata filter key [{key}].")),
                    "{key:?}: {error:?}"
                );
                http.assert_sent_count(0);
            })
            .await;
    }
}

#[laravel::test(app = gemini::app)]
async fn file_search_metadata_filter_groups_ordinary_conditions_and_preserves_numeric_values(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    let search = store().filter(|q| {
        q.r#where("tenant", "acme")
            .where_in("category", ["guide", "reference"])
            .where_not("_status", "draft")
            .r#where("version.number", 2.5)
            .where_in("year", [json!(2024), json!("2025")])
            .where_not("revision", 0)
    });
    prompt_with_tools(vec![Arc::new(search)], "Question?").await.unwrap();

    assert_eq!(
        sent(&http)["tools"][0]["metadata_filter"],
        r#"(tenant="acme") AND (category="guide" OR category="reference") AND (_status!="draft") AND (version.number=2.5) AND (year=2024 OR year=2025) AND (revision!=0)"#
    );
}

#[laravel::test(app = gemini::app)]
async fn file_search_metadata_filter_supports_where_not_in(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    let search = store().filter(|q| {
        q.r#where("tenant", "acme").where_not_in("category", ["draft", "internal"]).where_not_in("year", [json!(2023), json!("2024")])
    });
    prompt_with_tools(vec![Arc::new(search)], "Question?").await.unwrap();

    assert_eq!(
        sent(&http)["tools"][0]["metadata_filter"],
        r#"(tenant="acme") AND (category!="draft" AND category!="internal") AND (year!=2023 AND year!=2024)"#
    );
}

#[laravel::test(app = gemini::app)]
async fn mixed_function_and_provider_tools_are_sent_side_by_side(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    agent()
        .with_instructions("Generate a number, optionally searching the web.")
        .with_tools([Arc::new(FixedNumberGenerator::default()) as Arc<dyn Tool>, Arc::new(WebSearch::new())])
        .prompt("Generate")
        .provider("gemini")
        .await
        .unwrap();

    let body = sent(&http);
    let types: Vec<&str> = body["tools"].as_array().unwrap().iter().map(|t| t["type"].as_str().unwrap()).collect();
    assert_eq!(types, ["function", "google_search"]);
    assert!(body.pointer("/generation_config/tool_choice").is_none());
}

#[laravel::test(app = gemini::app)]
async fn code_execution_tool_sends_a_code_execution_definition(_app: Application) {
    let http = client::fake().with(HOST, text_response("ok"));

    prompt_with_tools(vec![Arc::new(CodeExecution::default())], "Run some code").await.unwrap();

    assert_eq!(sent(&http)["tools"], json!([{"type": "code_execution"}]));
}
