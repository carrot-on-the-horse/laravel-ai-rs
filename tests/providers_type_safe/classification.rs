//! Ported from tests/Feature/Providers/TypeSafe/ClassificationTest.php.
//!
//! PHP builds some image attachments as fake uploads with a client mime type; here they are
//! base64 images with the same content and mime type. PHP's `withProviderOptions()` closure
//! receives a `Lab`; the Rust one receives the provider's driver name. Rejected attachments are
//! named by their short class name (`ProviderImage`), as elsewhere in the Rust port. PHP's
//! `RequestException` is an error carrying the provider's response.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::client::{self, HttpFake, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::classification::{Answer, Classification, ClassificationResponse, PendingClassification, Question};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::{File, Image};
use laravel_ai_rs::Error;
use serde_json::{Map, Value, json};

const BLUE_JPG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/blue.jpg");
const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    crate::common::configure()
        .with_config(move |config, _| {
            config.section_mut::<Filesystems>().add_disk("photos", LocalDisk::new(std::env::temp_dir().join("ai-photos")));
            let settings = config.section_mut::<AiConfig>().provider_mut("typesafe");
            settings.insert("key".into(), "test-key".into());
            configure(settings);
        })
        .create()
}

/// The app with a TypeSafe key (the file's `beforeEach`).
fn app() -> Application {
    app_with(|_| {})
}

fn local_url_app() -> Application {
    app_with(|settings| {
        settings.insert("url".into(), "http://localhost:8080/v1/".into());
    })
}

fn body(request: &Request) -> Value {
    request.json().unwrap_or_default()
}

/// `triageQuestions()`.
fn triage_questions() -> Vec<(&'static str, Question)> {
    vec![
        ("is_urgent", Question::boolean("Does this message convey urgency?")),
        (
            "department",
            Question::choice(
                "Which team should handle this?",
                json!({"billing": "Payments, invoicing, refunds", "technical": "Bugs, outages, integrations", "sales": null}),
            )
            .unwrap(),
        ),
        ("frustration", Question::score("How frustrated is the customer?", json!(["Calm, stating facts", "Frustrated but civil", "Very angry"])).unwrap()),
    ]
}

/// `fakeTypeSafeResponse()`.
fn typesafe_response() -> Value {
    json!({
        "model": "jev-1.13.0",
        "answers": {
            "is_urgent": {"type": "noul", "noul": 0.92},
            "department": {
                "type": "choice",
                "choice": "technical",
                "probabilities": {"billing": 0.08, "technical": 0.85, "sales": 0.07},
                "confidence": 0.82,
            },
            "frustration": {
                "type": "score",
                "score": 1.6,
                "legend": {"0": "Calm, stating facts", "1": "Frustrated but civil", "2": "Very angry"},
                "probabilities": {"2": 0.65, "0": 0.05, "1": 0.3},
                "confidence": 0.78,
            },
        },
        "usage": {"input_tokens": 312, "output_tokens": 48},
    })
}

fn fake() -> HttpFake {
    client::fake().with("*", client::response().json(typesafe_response()))
}

fn urgent(state: impl Into<Value>) -> PendingClassification {
    Classification::of(state).question("is_urgent", Question::boolean("Urgent?")).provider("typesafe")
}

fn png(content: &str) -> File {
    Image::from_base64(STANDARD.encode(content), Some("image/png"))
}

fn asset(format: &str, bytes: &[u8]) -> Value {
    json!({"type": "image", "format": format, "data_base64": STANDARD.encode(bytes)})
}

/// The asset references in the order they were sent.
fn references(body: &Value) -> Vec<String> {
    body["assets"].as_object().map(|assets| assets.keys().cloned().collect()).unwrap_or_default()
}

#[laravel::test(app = app)]
async fn classification_request_maps_questions_to_the_system_one_wire_format(_app: Application) {
    let http = fake();

    Classification::of("Stripe connect keeps failing, losing sales, help ASAP")
        .questions(triage_questions())
        .provider("typesafe")
        .model("jev-latest")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        request.url() == "https://api.typesafe.ai/v1/systemone"
            && request.header("Authorization") == Some("Bearer test-key")
            && body["model"] == "jev-latest"
            && body["state"] == "Stripe connect keeps failing, losing sales, help ASAP"
            && body["questions"]
                == json!({
                    "is_urgent": {"type": "noul", "instructions": "Does this message convey urgency?"},
                    "department": {
                        "type": "choice",
                        "instructions": "Which team should handle this?",
                        "criteria": {"billing": "Payments, invoicing, refunds", "technical": "Bugs, outages, integrations", "sales": null},
                    },
                    "frustration": {
                        "type": "score",
                        "instructions": "How frustrated is the customer?",
                        "criteria": ["Calm, stating facts", "Frustrated but civil", "Very angry"],
                    },
                })
    });
}

#[laravel::test(app = app)]
async fn boolean_criteria_are_sent_when_given(_app: Application) {
    let http = fake();

    Classification::of("Build finished")
        .question(
            "passed",
            Question::boolean_with("Did the build succeed?", json!({"true": "exit code 0", "false": "any non-zero exit code"})).unwrap(),
        )
        .provider("typesafe")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        body(request)["questions"]["passed"]
            == json!({
                "type": "noul",
                "instructions": "Did the build succeed?",
                "criteria": {"true": "exit code 0", "false": "any non-zero exit code"},
            })
    });
}

#[laravel::test(app = app)]
async fn structured_state_is_sent_as_an_object(_app: Application) {
    let http = fake();

    urgent(json!({"subject": "Help", "messages": ["first", "second"]})).classify().await.unwrap();

    http.assert_sent(|request| body(request)["state"] == json!({"subject": "Help", "messages": ["first", "second"]}));
}

#[laravel::test(app = app)]
async fn classification_response_is_parsed_into_typed_answers(_app: Application) {
    let _http = fake();

    let response: ClassificationResponse =
        Classification::of("text").questions(triage_questions()).provider("typesafe").model("jev-latest").classify().await.unwrap();

    assert_eq!(response.len(), 3);
    let is_urgent = response.boolean("is_urgent").unwrap();
    assert_eq!(is_urgent.probability, 0.92);
    assert!(is_urgent.is_true(0.5));
    assert!(!is_urgent.is_true(0.95));
    let department = response.choice("department").unwrap();
    assert_eq!(department.choice, "technical");
    assert_eq!(department.probability_of("billing"), 0.08);
    assert_eq!(department.confidence, Some(0.82));
    let frustration = response.score("frustration").unwrap();
    assert_eq!(frustration.score, 1.6);
    assert_eq!(frustration.level(), 2);
    assert_eq!(frustration.probabilities.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>(), [(0, 0.05), (1, 0.3), (2, 0.65)]);
    assert_eq!(frustration.label(), Some(&json!("Very angry")));
    assert_eq!(frustration.normalized(), 0.8);
    assert_eq!(response.usage.input_tokens, 312);
    assert_eq!(response.usage.output_tokens, 48);
    assert_eq!(response.meta.provider.as_deref(), Some("typesafe"));
    assert_eq!(response.meta.model.as_deref(), Some("jev-1.13.0"));
}

#[laravel::test(app = app)]
async fn unknown_answer_types_are_skipped(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "model": "jev-latest",
            "answers": {
                "is_urgent": {"type": "noul", "noul": 0.5},
                "future": {"type": "ranking", "ranking": []},
            },
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })),
    );

    let response = urgent("text").classify().await.unwrap();

    assert_eq!(response.iter().map(|(key, _)| key.as_str()).collect::<Vec<_>>(), ["is_urgent"]);
    assert!(matches!(response.answer("is_urgent").unwrap(), Answer::Boolean(_)));
}

#[laravel::test(app = app)]
async fn classification_uses_default_model_when_none_specified(_app: Application) {
    let http = fake();

    urgent("text").classify().await.unwrap();

    http.assert_sent(|request| body(request)["model"] == "jev-latest");
}

#[laravel::test(app = local_url_app)]
async fn classification_requests_use_the_configured_base_url(_app: Application) {
    let http = fake();

    urgent("text").classify().await.unwrap();

    http.assert_sent(|request| request.url() == "http://localhost:8080/v1/systemone");
}

#[laravel::test(app = app)]
async fn the_routed_checkpoint_is_reported_as_the_answering_model(_app: Application) {
    let mut data = typesafe_response();
    data["model"] = "laya-rl-agent".into();
    data["routing"] = json!({"model": "english", "reason": "English Latin text"});
    let _http = client::fake().with("*", client::response().json(data));

    let response = urgent("text").classify().await.unwrap();

    assert_eq!(response.meta.model.as_deref(), Some("english"));
}

#[laravel::test(app = app)]
async fn provider_options_may_not_override_the_core_classification_payload(_app: Application) {
    let http = fake();

    urgent("text").with_provider_options(json!({"model": "hijacked", "state": "hijacked", "beam_width": 4})).model("jev-latest").classify().await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["model"] == "jev-latest" && body["state"] == "text" && body["beam_width"] == 4
    });
}

#[laravel::test(app = app)]
async fn classification_throws_when_the_api_returns_an_error(_app: Application) {
    let _http = client::fake().with("*", client::response().status(401).json(json!({"detail": {"error_type": "authentication_error"}})));

    let error = urgent("text").classify().await.unwrap_err();

    assert_eq!(error.response().map(|response| response.status().as_u16()), Some(401), "{error:?}");
}

#[laravel::test(app = app)]
async fn classification_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let _http = client::fake().with("api.typesafe.ai/*", client::response().status(429).json(json!({"detail": "rate limit exceeded"})));

    let error = urgent("text").classify().await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn classification_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    for status in [529, 503] {
        let _http = client::fake().with("api.typesafe.ai/*", client::response().status(status).json(json!({"detail": "overloaded"})));

        let error = urgent("text").classify().await.unwrap_err();

        assert!(matches!(error, Error::ProviderOverloaded(_)), "{status}: {error:?}");
    }
}

#[laravel::test(app = app)]
async fn image_attachments_are_sent_as_referenced_assets_with_the_images_header(_app: Application) {
    let http = fake();
    let jpeg = std::fs::read(BLUE_JPG).unwrap();
    let red = std::fs::read(RED_PNG).unwrap();

    Classification::of("Inspect this.")
        .attachments([
            Image::from_base64(STANDARD.encode("base64-bytes"), Some("image/jpeg")).with_provider_options(json!({"custom": "value"})),
            Image::from_path(BLUE_JPG),
            Image::from_base64(STANDARD.encode("upload-bytes"), Some("image/png")).named("upload.png"),
            Image::from_base64(STANDARD.encode(&red), None),
        ])
        .question("visible_damage", Question::boolean("Is the product in the photos damaged?"))
        .provider("typesafe")
        .classify()
        .await
        .unwrap();

    let mut first = asset("jpg", b"base64-bytes");
    first.as_object_mut().unwrap().shift_insert(0, "custom".into(), "value".into());
    http.assert_sent(|request| {
        let body = body(request);
        let mut state = vec![json!("Inspect this.")];
        state.extend(references(&body).into_iter().map(Value::String));
        request.header("TypeSafe-Danger-Zone-Images") == Some("true")
            && body["state"] == Value::Array(state)
            && body["assets"].as_object().unwrap().values().cloned().collect::<Vec<_>>()
                == [first.clone(), asset("jpg", &jpeg), asset("png", b"upload-bytes"), asset("png", &red)]
    });
}

#[laravel::test(app = app)]
async fn remote_and_stored_images_are_downloaded_and_labelled_in_the_state_by_attachment_name(_app: Application) {
    let http = client::fake()
        .with("example.com/*", client::response().header("Content-Type", "image/jpeg").body("remote-bytes"))
        .with("*", client::response().json(typesafe_response()));
    laravel::storage::fake("photos").unwrap().put("product.png", "stored-bytes").await.unwrap();

    Classification::of("Inspect this.")
        .attachment_named("front", Image::from_url("https://example.com/product.jpg"))
        .attachment_named("back", Image::from_storage("product.png", Some("photos")))
        .question("visible_damage", Question::boolean("Is the product in `front` or `back` damaged?"))
        .provider("typesafe")
        .classify()
        .await
        .unwrap();

    http.assert_sent(|request| {
        if request.url() != "https://api.typesafe.ai/v1/systemone" {
            return false;
        }
        let body = body(request);
        let [front, back] = references(&body).try_into().unwrap();
        body["assets"][&front] == asset("jpg", b"remote-bytes")
            && body["assets"][&back] == asset("png", b"stored-bytes")
            && body["state"] == json!(["Inspect this.", format!("front: {front}"), format!("back: {back}")])
    });
}

#[laravel::test(app = app)]
async fn image_references_follow_the_shape_of_the_state(_app: Application) {
    type Expected = fn(&[String]) -> Value;
    type Case<'a> = (Value, Vec<(Option<&'a str>, File)>, Expected);
    let cases: [Case; 3] = [
        // Unnamed images under images in a structured state.
        (json!({"subject": "Broken lamp"}), vec![(None, png("a"))], |r| json!({"subject": "Broken lamp", "images": [r[0]]})),
        // Named and unnamed images in a structured state.
        (json!({"subject": "Broken lamp"}), vec![(Some("front"), png("a")), (None, png("b"))], |r| {
            json!({"subject": "Broken lamp", "front": r[0], "images": [r[1]]})
        }),
        // Named and unnamed images in a list state.
        (json!(["first", "second"]), vec![(Some("front"), png("a")), (None, png("b"))], |r| json!(["first", "second", format!("front: {}", r[0]), r[1]])),
    ];

    for (state, attachments, expected) in cases {
        let http = fake();
        let mut pending = Classification::of(state);
        for (name, attachment) in attachments {
            pending = match name {
                Some(name) => pending.attachment_named(name, attachment),
                None => pending.attachments([attachment]),
            };
        }

        pending.question("visible_damage", Question::boolean("Damaged?")).provider("typesafe").classify().await.unwrap();

        http.assert_sent(|request| {
            let body = body(request);
            body["state"] == expected(&references(&body))
        });
    }
}

#[laravel::test(app = app)]
async fn requests_without_attachments_do_not_send_assets_or_the_images_header(_app: Application) {
    let http = fake();

    urgent("text").classify().await.unwrap();

    http.assert_sent(|request| request.header("TypeSafe-Danger-Zone-Images").is_none() && body(request).get("assets").is_none());
}

#[laravel::test(app = app)]
async fn images_that_need_a_key_the_structured_state_already_uses_are_rejected_before_any_request(_app: Application) {
    for (state, name, key) in [(json!({"photo": "caption"}), Some("photo"), "photo"), (json!({"images": "none attached"}), None, "images")] {
        let http = client::fake();
        let pending = Classification::of(state);
        let pending = match name {
            Some(name) => pending.attachment_named(name, png("photo")),
            None => pending.attachments([png("photo")]),
        };

        let error = pending.question("damaged", Question::boolean("Damaged?")).provider("typesafe").classify().await.unwrap_err();

        let expected =
            format!("TypeSafe adds images to a structured state under their attachment names, or [images] when unnamed; [{key}] already in the state.");
        assert!(matches!(&error, Error::InvalidArgument(message) if *message == expected), "{error:?}");
        http.assert_nothing_sent();
    }
}

#[laravel::test(app = app)]
async fn attachments_that_are_not_supported_images_are_rejected_before_any_request(_app: Application) {
    let cases = [
        (Image::from_id("file_123"), "TypeSafe decisions only accept images with inline content; [ProviderImage] given."),
        (Image::from_base64(STANDARD.encode("pdf-bytes"), Some("application/pdf")).named("invoice.pdf"), "[application/pdf] given."),
        (
            Image::from_base64(STANDARD.encode("webp-bytes"), Some("image/webp")).named("photo.webp"),
            "TypeSafe decisions only accept JPEG or PNG images; [image/webp] given.",
        ),
        (Image::from_path(RED_PNG).with_mime_type("image/gif"), "[image/gif] given."),
        (Image::from_url("https://example.com/product.png"), "[text/html] given."),
    ];

    for (attachment, message) in cases {
        let http = client::fake().with("example.com/*", client::response().header("Content-Type", "text/html").body("<html></html>"));

        let error = Classification::of("Inspect this.")
            .attachments([attachment])
            .question("visible_damage", Question::boolean("Damaged?"))
            .provider("typesafe")
            .classify()
            .await
            .unwrap_err();

        assert!(matches!(&error, Error::InvalidArgument(m) if m.ends_with(message)), "{message}: {error:?}");
        http.assert_not_sent(|request| request.url().contains("api.typesafe.ai"));
    }
}
