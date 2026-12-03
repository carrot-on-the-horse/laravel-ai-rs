//! Ported from tests/Feature/FileProviderOptionsTest.php.
//!
//! Not ported: serializing a closure, which Rust closures cannot be.

mod common;

use laravel::testing::prelude::*;
use laravel_ai_rs::files::Document;
use serde_json::{Map, Value, json};

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

#[laravel::test(app = common::create)]
async fn array_provider_options_resolve_for_the_given_provider(_app: Application) {
    let document = Document::from_string("Hello", None).with_provider_options(json!({"purpose": "fine-tune"}));

    assert_eq!(document.provider_options("openai"), object(json!({"purpose": "fine-tune"})));
}

#[laravel::test(app = common::create)]
async fn closure_provider_options_resolve_per_provider(_app: Application) {
    let document = Document::from_string("Hello", None).with_provider_options_using(|provider| match provider {
        "openai" => json!({"purpose": "assistants"}),
        _ => json!({}),
    });

    assert_eq!(document.provider_options("openai"), object(json!({"purpose": "assistants"})));
    assert_eq!(document.provider_options("anthropic"), Map::new());
}

#[laravel::test(app = common::create)]
async fn headers_resolve_separately_from_provider_options(_app: Application) {
    let document = Document::from_string("Hello", None)
        .with_headers_using(|provider| json!({"X-Provider": provider}))
        .with_provider_options(json!({"purpose": "fine-tune"}));

    assert_eq!(document.provider_options("openai"), object(json!({"purpose": "fine-tune"})));
    assert_eq!(document.headers("openai"), object(json!({"X-Provider": "openai"})));
}
