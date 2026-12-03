//! Ported from tests/Feature/Providers/OpenAi/ClassificationTest.php.
//!
//! PHP builds some image attachments as fake uploads with a client mime type; here they are
//! base64 images with the same content and mime type. Rejected attachments are named by their
//! short class name (`ProviderImage`), as elsewhere in the Rust port.
//!
//! Skipped: "attachments fail loudly instead of failing over to a provider that cannot classify
//! them". It registers a driver whose provider classifies text but not attachments; `Ai::extend()`
//! in Rust supplies only a text gateway, and capabilities follow the driver name.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::classification::{Classification, Question};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::Image;
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::common::openai::{self, body};

const BLUE_JPG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/blue.jpg");
const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

fn photos_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("photos", LocalDisk::new(std::env::temp_dir().join("ai-photos")));
            config.section_mut::<AiConfig>().provider_mut("openai").insert("key".into(), "test-key".into());
        })
        .create()
}

fn preview_model_app() -> Application {
    openai::app_with(|settings| {
        settings.insert("models".into(), json!({"classification": {"default": "gpt-6-luna-preview"}}));
    })
}

/// `fakeOpenAiDecisionsResponse()`.
fn decisions_response() -> Value {
    json!({
        "model": "gpt-6-luna",
        "answers": [
            {"type": "predicate", "name": "is_urgent", "probability": 0.92},
            {
                "type": "choice",
                "name": "department",
                "choice": "billing",
                "probabilities": [{"value": "billing", "probability": 0.95}, {"value": "shipping", "probability": 0.05}],
                "confidence": 0.93,
            },
            {
                "type": "score",
                "name": "severity",
                "score": 1.1,
                "probabilities": [
                    {"value": 0, "label": "Cosmetic", "probability": 0.1},
                    {"value": 1, "label": "Workaround available", "probability": 0.7},
                    {"value": 2, "label": "Fully blocked", "probability": 0.2},
                ],
                "confidence": 0.55,
            },
            {"type": "refusal", "name": "refused"},
        ],
        "usage": {"input_tokens": 120, "output_tokens": 0},
    })
}

fn fake() -> HttpFake {
    client::fake().with("*", client::response().json(decisions_response()))
}

fn image_part(mime: &str, bytes: &[u8]) -> Value {
    json!({"type": "input_image", "image_url": format!("data:{mime};base64,{}", STANDARD.encode(bytes))})
}

#[laravel::test(app = openai::app)]
async fn classification_posts_questions_to_the_decisions_endpoint_in_the_openai_wire_format(_app: Application) {
    let http = fake();

    Classification::of("I was charged twice for my order.")
        .questions([
            ("is_urgent", Question::boolean_with("Is this urgent?", json!({"true": "Money was lost.", "false": "A question only."})).unwrap()),
            ("department", Question::choice("Which department?", json!({"billing": "Payments and refunds.", "shipping": null})).unwrap()),
            (
                "severity",
                Question::score(
                    json!({"ask": "How severe?"}),
                    json!(["Cosmetic", {"label": "Workaround available", "description": "Usable with extra steps."}, {"impact": "total"}]),
                )
                .unwrap(),
            ),
        ])
        .provider("openai")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.url() == "https://api.openai.com/v1/decisions"
            && request.header("Authorization") == Some("Bearer test-key")
            && body(request)
                == json!({
                    "model": "gpt-6-luna",
                    "input": "I was charged twice for my order.",
                    "questions": [
                        {"type": "predicate", "name": "is_urgent", "instructions": "Is this urgent?\n\nTrue: Money was lost.\n\nFalse: A question only."},
                        {
                            "type": "choice",
                            "name": "department",
                            "instructions": "Which department?",
                            "choices": [{"value": "billing", "description": "Payments and refunds."}, {"value": "shipping"}],
                        },
                        {
                            "type": "score",
                            "name": "severity",
                            "instructions": "{\"ask\":\"How severe?\"}",
                            "levels": [
                                {"label": "Cosmetic"},
                                {"label": "Workaround available", "description": "Usable with extra steps."},
                                {"label": "{\"impact\":\"total\"}"},
                            ],
                        },
                    ],
                })
    });
}

#[laravel::test(app = openai::app)]
async fn boolean_criteria_given_as_arrays_are_sent_as_json_text(_app: Application) {
    let http = fake();

    Classification::of("I was charged twice for my order.")
        .question(
            "is_urgent",
            Question::boolean_with("Is this urgent?", json!({"true": ["Money was lost.", "The customer is blocked."], "false": "A question only."})).unwrap(),
        )
        .provider("openai")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        body(request)["questions"][0]["instructions"] == "Is this urgent?\n\nTrue: [\"Money was lost.\",\"The customer is blocked.\"]\n\nFalse: A question only."
    });
}

#[laravel::test(app = openai::app)]
async fn the_raw_decisions_response_is_exposed_on_the_classification_response(_app: Application) {
    let _http = fake();

    let response = Classification::of("text").question("is_urgent", Question::boolean("Is this urgent?")).provider("openai").classify().await.unwrap();

    assert_eq!(response.raw.expect("the raw response is kept").json()["model"], "gpt-6-luna");
}

#[laravel::test(app = openai::app)]
async fn structured_state_is_sent_as_json_text(_app: Application) {
    let http = fake();

    Classification::of(json!({"subject": "Refund", "body": "Charged twice"}))
        .question("is_urgent", Question::boolean("Is this urgent?"))
        .provider("openai")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| body(request)["input"] == r#"{"subject":"Refund","body":"Charged twice"}"#);
}

#[laravel::test(app = openai::app)]
async fn image_attachments_are_sent_inline_with_the_state_as_a_user_message(_app: Application) {
    let http = fake();
    let jpeg = std::fs::read(BLUE_JPG).unwrap();
    let png = std::fs::read(RED_PNG).unwrap();

    Classification::of("Inspect the product in this photo.")
        .attachments([
            Image::from_base64(STANDARD.encode("base64-bytes"), Some("image/jpeg")).with_provider_options(json!({"custom": "value"})),
            Image::from_path(BLUE_JPG),
            Image::from_base64(STANDARD.encode("upload-bytes"), Some("image/webp")).named("upload.webp"),
            Image::from_base64(STANDARD.encode(&png), None),
        ])
        .question("visible_damage", Question::boolean("Does the product have visible damage?"))
        .provider("openai")
        .classify()
        .await
        .unwrap();

    let mut first = json!({"custom": "value"});
    first.as_object_mut().unwrap().extend(image_part("image/jpeg", b"base64-bytes").as_object().unwrap().clone());
    http.assert_sent(|request| {
        body(request)["input"]
            == json!([{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Inspect the product in this photo."},
                    first,
                    image_part("image/jpeg", &jpeg),
                    image_part("image/webp", b"upload-bytes"),
                    image_part("image/png", &png),
                ],
            }])
    });
}

#[laravel::test(app = photos_app)]
async fn remote_and_stored_images_are_downloaded_and_sent_inline_after_their_name_labels(_app: Application) {
    let http = client::fake()
        .with("example.com/*", client::response().header("Content-Type", "image/gif").body("remote-bytes"))
        .with("*", client::response().json(decisions_response()));
    laravel::storage::fake("photos").unwrap().put("product.png", "stored-bytes").await.unwrap();

    Classification::of("Inspect this.")
        .attachment_named("front", Image::from_url("https://example.com/product.gif"))
        .attachment_named("back", Image::from_storage("product.png", Some("photos")))
        .question("visible_damage", Question::boolean("Damaged?"))
        .provider("openai")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.url() == "https://api.openai.com/v1/decisions"
            && body(request)["input"][0]["content"].as_array().map(|content| content[1..].to_vec())
                == Some(vec![
                    json!({"type": "input_text", "text": "front:"}),
                    image_part("image/gif", b"remote-bytes"),
                    json!({"type": "input_text", "text": "back:"}),
                    image_part("image/png", b"stored-bytes"),
                ])
    });
}

#[laravel::test(app = openai::app)]
async fn attachments_that_are_not_supported_images_are_rejected_before_any_request(_app: Application) {
    let cases = [
        (Image::from_id("file_123"), "OpenAI decisions only accept images with inline content; [ProviderImage] given."),
        (Image::from_base64(STANDARD.encode("pdf-bytes"), Some("application/pdf")).named("invoice.pdf"), "[application/pdf] given."),
        (Image::from_base64(STANDARD.encode("heic-bytes"), Some("image/heic")).named("photo.heic"), "[image/heic] given."),
        (Image::from_path(RED_PNG).with_mime_type("image/heic"), "[image/heic] given."),
        (Image::from_url("https://example.com/product.png"), "[text/html] given."),
    ];

    for (attachment, message) in cases {
        let http = client::fake().with("example.com/*", client::response().header("Content-Type", "text/html").body("<html></html>"));

        let error = Classification::of("Inspect this.")
            .attachments([attachment])
            .question("visible_damage", Question::boolean("Damaged?"))
            .provider("openai")
            .classify()
            .await
            .unwrap_err();

        assert!(matches!(&error, Error::InvalidArgument(m) if m.ends_with(message)), "{message}: {error:?}");
        http.assert_not_sent(|request| request.url().contains("api.openai.com"));
    }
}

#[laravel::test(app = openai::app)]
async fn decisions_answers_are_matched_to_questions_by_name(_app: Application) {
    let _http = fake();

    let response = Classification::of("text")
        .questions([
            ("is_urgent", Question::boolean("Urgent?")),
            ("department", Question::choice("Department?", json!({"billing": null, "shipping": null})).unwrap()),
            ("severity", Question::score("Severity?", json!(["Cosmetic issue", "Has workaround", "Blocked"])).unwrap()),
            ("refused", Question::boolean("Refused?")),
        ])
        .provider("openai")
        .classify()
        .await
        .unwrap();

    assert_eq!(response.len(), 3);
    assert_eq!(response.boolean("is_urgent").unwrap().probability, 0.92);
    let department = response.choice("department").unwrap();
    assert_eq!(department.choice, "billing");
    assert_eq!(department.probabilities.iter().map(|(k, v)| (k.as_str(), *v)).collect::<Vec<_>>(), [("billing", 0.95), ("shipping", 0.05)]);
    assert_eq!(department.confidence, Some(0.93));
    let severity = response.score("severity").unwrap();
    assert_eq!(severity.score, 1.1);
    assert_eq!(severity.probabilities.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>(), [(0, 0.1), (1, 0.7), (2, 0.2)]);
    assert_eq!(severity.label(), Some(&json!("Has workaround")));
    assert_eq!(severity.confidence, Some(0.55));
    assert!(response.answer("refused").is_err());
    assert_eq!(response.usage.input_tokens, 120);
    assert_eq!(response.meta.provider.as_deref(), Some("openai"));
    assert_eq!(response.meta.model.as_deref(), Some("gpt-6-luna"));
}

#[laravel::test(app = preview_model_app)]
async fn classification_uses_the_configured_classification_model(_app: Application) {
    let http = fake();

    Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).provider("openai").classify().await.unwrap();

    http.assert_sent(|request| body(request)["model"] == "gpt-6-luna-preview");
}
