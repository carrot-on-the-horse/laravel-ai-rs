//! Ported from tests/Feature/Providers/Gemini/ClassificationTest.php.
//!
//! PHP builds the HEIC and SVG attachments as fake uploads; here they are base64 images with
//! the same bytes and mime types.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::classification::{Classification, PendingClassification, Question};
use laravel_ai_rs::files::Image;
use laravel_ai_rs::Error;
use serde_json::{Map, Value, json};

use crate::common::gemini::{self, body};

const BLUE_JPG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/blue.jpg");

fn app() -> Application {
    app_with(|_| {})
}

fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
        configure(settings);
    })
}

fn base64(bytes: impl AsRef<[u8]>) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeGeminiDecisionsResponse()`.
fn decisions_json() -> Value {
    json!({
        "answers": {
            "is_urgent": {"type": "noul", "noul": 0.96, "confidence": 0.96},
            "department": {
                "type": "choice",
                "choice": "payments",
                "probabilities": {"account": 0.0, "frontend": 0.16, "payments": 0.84},
                "confidence": 0.84,
            },
            "urgency": {
                "type": "score",
                "score": 1.99,
                "probabilities": {"0": 0.0, "1": 0.01, "2": 0.99},
                "legend": {"0": "Next release", "1": "This week", "2": "{\"label\":\"Blocking revenue\"}"},
                "confidence": 0.99,
            },
        },
        "usage": {"total_input_tokens": 312, "total_cached_tokens": 256, "total_output_tokens": 3, "total_tokens": 315},
    })
}

fn decisions_response() -> FakeResponse {
    client::response().json(decisions_json())
}

fn urgent(state: &str) -> PendingClassification {
    Classification::of(state).question("is_urgent", Question::boolean("Urgent?"))
}

async fn sent(pending: PendingClassification) -> Request {
    let http = client::fake().with("*", decisions_response());
    pending.provider("gemini").classify().await.unwrap();
    http.sent().remove(0)
}

#[laravel::test(app = app)]
async fn classification_posts_to_the_gemini_decisions_endpoint(_app: Application) {
    let request = sent(
        Classification::of("Stripe connect keeps failing, losing sales, help ASAP")
            .questions([
                (
                    "is_urgent",
                    Question::boolean_with("Does this message convey urgency?", json!({"true": "The customer is blocked.", "false": {"note": "Anything else."}}))
                        .unwrap(),
                ),
                (
                    "department",
                    Question::choice(
                        "Which team should own this ticket?",
                        json!({"account": "Login, permissions, or profile issues.", "frontend": {"scope": "Rendering"}, "payments": null}),
                    )
                    .unwrap(),
                ),
                ("urgency", Question::score("How urgent is this ticket?", json!(["Next release", "This week", {"label": "Blocking revenue"}])).unwrap()),
            ])
            .model("gemini-decision-1"),
    )
    .await;

    let data = body(&request);
    assert_eq!(request.url(), "https://generativelanguage.googleapis.com/v1beta/decisions");
    assert_eq!(request.header("x-goog-api-key"), Some("test-key"));
    assert_eq!(data["model"], "gemini-decision-1");
    assert_eq!(data["input"], "Stripe connect keeps failing, losing sales, help ASAP");
    assert!(data.get("state").is_none());
    assert_eq!(
        data["questions"],
        json!({
            "is_urgent": {
                "type": "noul",
                "instructions": "Does this message convey urgency?",
                "criteria": {"true_description": "The customer is blocked.", "false_description": "{\"note\":\"Anything else.\"}"},
            },
            "department": {
                "type": "choice",
                "instructions": "Which team should own this ticket?",
                "criteria": {"account": "Login, permissions, or profile issues.", "frontend": "{\"scope\":\"Rendering\"}", "payments": null},
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this ticket?",
                "criteria": ["Next release", "This week", "{\"label\":\"Blocking revenue\"}"],
            },
        })
    );
}

#[laravel::test(app = app)]
async fn boolean_questions_without_criteria_or_with_one_case_send_only_what_was_given(_app: Application) {
    let request = sent(Classification::of("text").questions([
        ("plain", Question::boolean("Urgent?")),
        ("one_case", Question::boolean_with("Urgent?", json!({"true": "Blocked."})).unwrap()),
    ]))
    .await;

    assert_eq!(
        body(&request)["questions"],
        json!({
            "plain": {"type": "noul", "instructions": "Urgent?"},
            "one_case": {"type": "noul", "instructions": "Urgent?", "criteria": {"true_description": "Blocked."}},
        })
    );
}

#[laravel::test(app = app)]
async fn structured_state_is_sent_as_json_text(_app: Application) {
    let request = sent(
        Classification::of(json!({"subject": "Broken lamp", "body": "It arrived cracked."})).question("is_urgent", Question::boolean(json!({"rule": "Urgent?"}))),
    )
    .await;

    let data = body(&request);
    assert_eq!(data["input"], r#"{"subject":"Broken lamp","body":"It arrived cracked."}"#);
    assert_eq!(data["questions"]["is_urgent"]["instructions"], r#"{"rule":"Urgent?"}"#);
}

#[laravel::test(app = app)]
async fn decisions_response_is_parsed_into_typed_answers(_app: Application) {
    let _http = client::fake().with("*", decisions_response());

    let response = Classification::of("text")
        .questions([
            ("is_urgent", Question::boolean("Urgent?")),
            ("department", Question::choice("Team?", json!({"account": null, "frontend": null, "payments": null})).unwrap()),
            ("urgency", Question::score("How urgent?", json!(["Next release", "This week", {"label": "Blocking revenue"}])).unwrap()),
        ])
        .provider("gemini")
        .classify()
        .await
        .unwrap();

    assert_eq!(response.len(), 3);
    assert_eq!(response.boolean("is_urgent").unwrap().probability, 0.96);
    let department = response.choice("department").unwrap();
    assert_eq!(department.choice, "payments");
    assert_eq!(department.probability_of("frontend"), 0.16);
    assert_eq!(department.confidence, Some(0.84));
    let urgency = response.score("urgency").unwrap();
    assert_eq!(urgency.score, 1.99);
    assert_eq!(urgency.level(), 2);
    assert_eq!(urgency.label(), Some(&json!({"label": "Blocking revenue"})));
    assert_eq!(response.usage.input_tokens, 312);
    assert_eq!(response.usage.cache_read_input_tokens, Some(256));
    assert_eq!(response.usage.output_tokens, 3);
    assert_eq!(response.meta.provider.as_deref(), Some("gemini"));
    assert_eq!(response.meta.model.as_deref(), Some("gemini-decision-1"));
}

#[laravel::test(app = app)]
async fn answers_of_unknown_types_are_skipped(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "answers": {
                "is_urgent": {"type": "noul", "noul": 0.2},
                "future": {"type": "ranking", "ranking": ["a", "b"]},
            },
            "usage": {"total_input_tokens": 10, "total_output_tokens": 1},
        })),
    );

    let response = urgent("text").provider("gemini").classify().await.unwrap();

    assert_eq!(response.len(), 1);
    assert_eq!(response.boolean("is_urgent").unwrap().probability, 0.2);
}

#[laravel::test(app = app)]
async fn the_raw_decisions_response_is_exposed_on_the_classification_response(_app: Application) {
    let _http = client::fake().with("*", decisions_response());

    let response = urgent("text").provider("gemini").classify().await.unwrap();

    assert_eq!(response.raw.unwrap().json()["usage"]["total_tokens"], 315);
}

#[laravel::test(app = app)]
async fn classification_uses_the_default_decisions_model_when_none_is_specified(_app: Application) {
    assert_eq!(body(&sent(urgent("text")).await)["model"], "gemini-decision-1");
}

fn configured_model_app() -> Application {
    app_with(|settings| {
        settings.insert("models".into(), json!({"classification": {"default": "gemini-decision-2"}}));
    })
}

#[laravel::test(app = configured_model_app)]
async fn the_default_decisions_model_can_be_configured(_app: Application) {
    assert_eq!(body(&sent(urgent("text")).await)["model"], "gemini-decision-2");
}

fn local_url_app() -> Application {
    app_with(|settings| {
        settings.insert("url".into(), "http://localhost:8080/v1beta/".into());
    })
}

#[laravel::test(app = local_url_app)]
async fn decisions_requests_use_the_configured_base_url(_app: Application) {
    assert_eq!(sent(urgent("text")).await.url(), "http://localhost:8080/v1beta/decisions");
}

#[laravel::test(app = app)]
async fn image_attachments_are_sent_as_inline_image_blocks_labelled_by_name(_app: Application) {
    let jpeg = std::fs::read(BLUE_JPG).unwrap();

    let request = sent(
        Classification::of("A product photo uploaded by a customer.")
            .attachment_named(
                "front",
                Image::from_path(BLUE_JPG).with_provider_options_using(|provider| if provider == "gemini" { json!({"resolution": "high"}) } else { Value::Null }),
            )
            .attachment_named("back", Image::from_base64(base64("upload-bytes"), Some("image/heic")).named("back.heic"))
            .question("damaged", Question::boolean("Is the product damaged?")),
    )
    .await;

    assert_eq!(
        body(&request)["input"],
        json!([
            {"type": "text", "text": "A product photo uploaded by a customer."},
            {"type": "text", "text": "front:"},
            {"resolution": "high", "type": "image", "data": base64(&jpeg), "mime_type": "image/jpeg"},
            {"type": "text", "text": "back:"},
            {"type": "image", "data": base64("upload-bytes"), "mime_type": "image/heic"},
        ])
    );
}

#[laravel::test(app = app)]
async fn uploaded_gemini_files_are_sent_as_image_blocks_by_uri(_app: Application) {
    let request = sent(
        Classification::of("A product photo uploaded by a customer.")
            .attachments([Image::from_id("files/abc123")])
            .question("damaged", Question::boolean("Is the product damaged?")),
    )
    .await;

    assert_eq!(
        body(&request)["input"],
        json!([
            {"type": "text", "text": "A product photo uploaded by a customer."},
            {"type": "image", "uri": "files/abc123"},
        ])
    );
}

#[laravel::test(app = app)]
async fn images_in_unsupported_formats_are_rejected_before_any_request(_app: Application) {
    let http = client::fake();

    let error = Classification::of("Inspect this.")
        .attachments([Image::from_base64(base64("<svg/>"), Some("image/svg+xml")).named("photo.svg")])
        .question("damaged", Question::boolean("Damaged?"))
        .provider("gemini")
        .classify()
        .await
        .unwrap_err();

    assert!(
        matches!(&error, Error::InvalidArgument(message) if message == "Gemini decisions only accept JPEG, PNG, GIF, WebP, HEIC, HEIF, BMP, or TIFF images; [image/svg+xml] given."),
        "{error:?}"
    );
    http.assert_nothing_sent();
}

#[laravel::test(app = app)]
async fn a_rejected_decisions_request_throws_a_request_exception(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().status(400).json(json!({"error": {"code": 400, "message": "Invalid value at questions", "status": "INVALID_ARGUMENT"}})),
    );

    let error = urgent("text").provider("gemini").classify().await.unwrap_err();

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn an_overloaded_decisions_endpoint_raises_a_failover_exception(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().status(503).json(json!({"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}})),
    );

    let error = urgent("text").provider("gemini").classify().await.unwrap_err();

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}
