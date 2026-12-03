//! Ported from tests/Feature/Providers/OpenAiCompatible/ClassificationTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::classification::{Classification, Question};
use laravel_ai_rs::files::Image;
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::helpers::{self, body};

const PROVIDER: &str = "openai-compatible";

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn settings() -> Value {
    json!({
        "driver": "openai-compatible",
        "url": "http://localhost:1234/v1/",
        "key": "test-key",
        "models": {"classification": {"default": "local-classifier"}},
    })
}

fn app() -> Application {
    helpers::app_with(settings())
}

fn null_key_app() -> Application {
    let mut settings = settings();
    settings["key"] = Value::Null;
    helpers::app_with(settings)
}

fn no_models_app() -> Application {
    let mut settings = settings();
    settings["models"] = json!([]);
    helpers::app_with(settings)
}

#[laravel::test(app = app)]
async fn classification_posts_to_the_decisions_endpoint_of_the_configured_url(_app: Application) {
    let http = client::fake().with(
        "*",
        client::response().json(json!({
            "answers": [{"type": "predicate", "name": "is_urgent", "probability": 0.92}],
            "usage": {"input_tokens": 12, "output_tokens": 0},
        })),
    );

    let response = Classification::of("I was charged twice.")
        .question("is_urgent", Question::boolean("Is this urgent?"))
        .provider(PROVIDER)
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.url() == "http://localhost:1234/v1/decisions"
            && request.header("Authorization") == Some("Bearer test-key")
            && body(request)
                == json!({
                    "model": "local-classifier",
                    "input": "I was charged twice.",
                    "questions": [{"type": "predicate", "name": "is_urgent", "instructions": "Is this urgent?"}],
                })
    });
    assert_eq!(response.boolean("is_urgent").unwrap().probability, 0.92);
    assert_eq!(response.usage.input_tokens, 12);
    assert_eq!(response.meta.model.as_deref(), Some("local-classifier"));
}

#[laravel::test(app = null_key_app)]
async fn classification_omits_the_authorization_header_when_no_key_is_configured(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"answers": []})));

    Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).provider(PROVIDER).classify().await.unwrap();

    http.assert_sent(|request| request.header("Authorization").is_none());
}

#[laravel::test(app = app)]
async fn classification_sends_image_attachments_inline(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"answers": []})));

    Classification::of("Inspect this.")
        .attachments([Image::from_base64(base64("bytes"), Some("image/png"))])
        .question("damaged", Question::boolean("Damaged?"))
        .provider(PROVIDER)
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        body(request)["input"][0]["content"][1] == json!({"type": "input_image", "image_url": format!("data:image/png;base64,{}", base64("bytes"))})
    });
}

#[laravel::test(app = no_models_app)]
async fn classification_throws_when_no_default_model_is_configured_and_none_is_passed(_app: Application) {
    let http = client::fake();

    let error = Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).provider(PROVIDER).classify().await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message.contains("requires a default classification model")), "{error:?}");
    http.assert_nothing_sent();
}
