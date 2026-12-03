//! Ported from tests/Feature/Providers/OpenRouter/ClassificationTest.php.
//!
//! PHP builds some image attachments as fake uploads with a client mime type; here they are
//! base64 images with the same content and mime type. PHP's `withProviderOptions()` closure
//! receives a `Lab`; the Rust one receives the provider's driver name. Rejected attachments are
//! named by their short class name (`ProviderImage`), as elsewhere in the Rust port.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::classification::{Classification, Question};
use laravel_ai_rs::files::Image;
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::helpers::{self, body};

const BLUE_JPG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/blue.jpg");

/// `fakeDecisionsResponse()`.
fn decisions_response() -> Value {
    json!({
        "id": "dec_123",
        "model": "typesafe/jev-1.13",
        "provider": "TypeSafe",
        "answers": {
            "is_urgent": {"type": "noul", "noul": 0.96},
            "department": {
                "type": "choice",
                "choice": "payments",
                "probabilities": {"account": 0.0, "frontend": 0.16, "payments": 0.84},
                "confidence": 0.75,
            },
            "urgency": {
                "type": "score",
                "score": 1.99,
                "probabilities": {"0": 0.0, "1": 0.01, "2": 0.99},
                "legend": {"0": "Next release", "1": "This week", "2": "Blocking revenue"},
                "confidence": 0.99,
            },
        },
        "usage": {"input_tokens": 312, "output_tokens": 48, "cost": 0.000013},
    })
}

fn fake() -> HttpFake {
    client::fake().with("*", client::response().json(decisions_response()))
}

fn levels() -> Value {
    json!(["Next release", "This week", "Blocking revenue"])
}

fn local_url_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), "http://localhost:8080/api/v1".into());
    })
}

#[laravel::test(app = helpers::app)]
async fn classification_posts_to_the_decisions_endpoint_in_the_system_one_wire_format(_app: Application) {
    let http = fake();

    Classification::of("Stripe connect keeps failing, losing sales, help ASAP")
        .questions([
            ("is_urgent", Question::boolean("Does this message convey urgency?")),
            (
                "department",
                Question::choice(
                    "Which team should own this ticket?",
                    json!({"account": "Login, permissions, or profile issues.", "frontend": "Rendering or layout issues.", "payments": null}),
                )
                .unwrap(),
            ),
            ("urgency", Question::score("How urgent is this ticket?", levels()).unwrap()),
        ])
        .provider("openrouter")
        .model("typesafe/jev-1.13")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        request.url() == "https://openrouter.ai/api/alpha/decisions"
            && request.header("Authorization") == Some("Bearer test-key")
            && body["model"] == "typesafe/jev-1.13"
            && body["state"] == "Stripe connect keeps failing, losing sales, help ASAP"
            && body["questions"]
                == json!({
                    "is_urgent": {"type": "noul", "instructions": "Does this message convey urgency?"},
                    "department": {
                        "type": "choice",
                        "instructions": "Which team should own this ticket?",
                        "criteria": {"account": "Login, permissions, or profile issues.", "frontend": "Rendering or layout issues.", "payments": null},
                    },
                    "urgency": {"type": "score", "instructions": "How urgent is this ticket?", "criteria": ["Next release", "This week", "Blocking revenue"]},
                })
    });
}

#[laravel::test(app = helpers::app)]
async fn decisions_response_is_parsed_into_typed_answers(_app: Application) {
    let _http = fake();

    let response = Classification::of("text")
        .questions([
            ("is_urgent", Question::boolean("Urgent?")),
            ("department", Question::choice("Team?", json!({"account": null, "frontend": null, "payments": null})).unwrap()),
            ("urgency", Question::score("How urgent?", levels()).unwrap()),
        ])
        .provider("openrouter")
        .classify()
        .await
        .unwrap();

    assert_eq!(response.len(), 3);
    assert_eq!(response.boolean("is_urgent").unwrap().probability, 0.96);
    let department = response.choice("department").unwrap();
    assert_eq!(department.choice, "payments");
    assert_eq!(department.probability_of("frontend"), 0.16);
    let urgency = response.score("urgency").unwrap();
    assert_eq!(urgency.score, 1.99);
    assert_eq!(urgency.level(), 2);
    assert_eq!(urgency.label(), Some(&json!("Blocking revenue")));
    assert_eq!(response.usage.input_tokens, 312);
    assert_eq!(response.meta.provider.as_deref(), Some("openrouter"));
    assert_eq!(response.meta.model.as_deref(), Some("typesafe/jev-1.13"));
}

#[laravel::test(app = helpers::app)]
async fn the_raw_decisions_response_is_exposed_on_the_classification_response(_app: Application) {
    let _http = fake();

    let response = Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).provider("openrouter").classify().await.unwrap();

    assert_eq!(response.raw.as_ref().unwrap().json()["usage"]["cost"], 0.000013);
}

#[laravel::test(app = helpers::app)]
async fn classification_uses_the_default_decisions_model_when_none_is_specified(_app: Application) {
    let http = fake();

    Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).provider("openrouter").classify().await.unwrap();

    http.assert_sent(|request| body(request)["model"] == "~typesafe/jev-latest");
}

#[laravel::test(app = local_url_app)]
async fn decisions_requests_use_the_configured_base_url(_app: Application) {
    let http = fake();

    Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).provider("openrouter").classify().await.unwrap();

    http.assert_sent(|request| request.url() == "http://localhost:8080/api/alpha/decisions");
}

#[laravel::test(app = helpers::app)]
async fn answers_without_the_optional_distribution_fields_fall_back_to_the_questions_asked(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "model": "typesafe/jev-1.13",
            "answers": {
                "department": {"type": "choice", "choice": "payments"},
                "urgency": {"type": "score", "score": 2.0},
            },
            "usage": {"input_tokens": 10, "output_tokens": 2},
        })),
    );

    let response = Classification::of("text")
        .questions([
            ("department", Question::choice("Team?", json!({"account": null, "payments": null})).unwrap()),
            ("urgency", Question::score("How urgent?", levels()).unwrap()),
        ])
        .provider("openrouter")
        .classify()
        .await
        .unwrap();

    let department = response.choice("department").unwrap();
    assert!(department.probabilities.is_empty());
    assert_eq!(department.probability_of("payments"), 0.0);
    assert_eq!(department.confidence, None);
    let urgency = response.score("urgency").unwrap();
    assert!(urgency.probabilities.is_empty());
    assert_eq!(urgency.legend.values().cloned().collect::<Vec<_>>(), levels().as_array().unwrap().clone());
    assert_eq!(urgency.label(), Some(&json!("Blocking revenue")));
    assert_eq!(urgency.normalized(), 1.0);
}

fn image_part(mime: &str, bytes: &[u8]) -> Value {
    json!({"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{}", STANDARD.encode(bytes))}})
}

#[laravel::test(app = helpers::app)]
async fn image_attachments_are_appended_to_the_state_as_data_url_image_parts_labelled_by_name(_app: Application) {
    let http = fake();
    let jpeg = std::fs::read(BLUE_JPG).unwrap();

    Classification::of("A product photo uploaded by a customer.")
        .attachment_named(
            "front",
            Image::from_path(BLUE_JPG).with_provider_options_using(|provider| if provider == "openrouter" { json!({"custom": "value"}) } else { Value::Null }),
        )
        .attachment_named("back", Image::from_base64(STANDARD.encode("upload-bytes"), Some("image/png")).named("back.png"))
        .question("damaged", Question::boolean("Is the product damaged?"))
        .provider("openrouter")
        .classify()
        .await
        .unwrap();

    let mut front = image_part("image/jpeg", &jpeg);
    front["custom"] = "value".into();
    http.assert_sent(|request| {
        request.url() == "https://openrouter.ai/api/alpha/decisions"
            && request.header("TypeSafe-Danger-Zone-Images").is_none()
            && body(request)["state"]
                == json!(["A product photo uploaded by a customer.", "front:", front, "back:", image_part("image/png", b"upload-bytes")])
    });
}

#[laravel::test(app = helpers::app)]
async fn image_parts_follow_the_items_of_a_list_state_and_the_object_of_a_structured_state(_app: Application) {
    for (state, expected) in [
        (json!(["first message", "second message"]), json!(["first message", "second message"])),
        (json!({"subject": "Broken lamp"}), json!([{"subject": "Broken lamp"}])),
    ] {
        let http = fake();

        Classification::of(state)
            .attachments([Image::from_base64(STANDARD.encode("photo"), Some("image/png"))])
            .question("damaged", Question::boolean("Damaged?"))
            .provider("openrouter")
            .classify()
            .await
            .unwrap();

        let mut expected = expected.as_array().unwrap().clone();
        expected.push(image_part("image/png", b"photo"));
        http.assert_sent(|request| body(request)["state"] == Value::Array(expected.clone()));
    }
}

#[laravel::test(app = helpers::app)]
async fn webp_images_are_sent_as_webp_data_urls(_app: Application) {
    let http = fake();

    Classification::of("Inspect this.")
        .attachments([Image::from_base64(STANDARD.encode("webp-bytes"), Some("image/webp")).named("photo.webp")])
        .question("damaged", Question::boolean("Damaged?"))
        .provider("openrouter")
        .model("cloudflare/clef-flash")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| body(request)["state"] == json!(["Inspect this.", image_part("image/webp", b"webp-bytes")]));
}

#[laravel::test(app = helpers::app)]
async fn attachments_that_are_not_inline_jpeg_png_or_webp_images_are_rejected_before_any_request(_app: Application) {
    for (attachment, message) in [
        (Image::from_id("file_123"), "OpenRouter decisions only accept images with inline content; [ProviderImage] given."),
        (
            Image::from_base64(STANDARD.encode("gif-bytes"), Some("image/gif")).named("photo.gif"),
            "OpenRouter decisions only accept JPEG, PNG, or WebP images; [image/gif] given.",
        ),
    ] {
        let http = client::fake();

        let error = Classification::of("Inspect this.")
            .attachments([attachment])
            .question("damaged", Question::boolean("Damaged?"))
            .provider("openrouter")
            .classify()
            .await
            .unwrap_err();

        assert!(matches!(&error, Error::InvalidArgument(m) if m == message), "{error:?}");
        assert!(http.sent().is_empty());
    }
}
