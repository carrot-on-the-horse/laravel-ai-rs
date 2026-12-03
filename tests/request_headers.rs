//! Port of tests/Feature/RequestHeadersTest.php.
//!
//! A pending Rust request isn't serialized, so "extra headers resolved from a closure survive
//! serialization" checks the header the closure resolves for the provider it is sent to.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::Document;
use laravel_ai_rs::{Audio, Embeddings, Image, Reranking, Transcription};
use serde_json::{Value, json};

fn app() -> Application {
    app_with(|_| {})
}

fn app_with(configure: impl Fn(&mut AiConfig) + 'static) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.provider_mut("cohere").insert("key".into(), "test-key".into());
            ai.provider_mut("openai").insert("key".into(), "test-key".into());
            configure(ai);
        })
        .create()
}

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
        "usage": {"prompt_tokens": 1},
    }))
}

fn body(request: &Request) -> Value {
    serde_json::from_slice(request.body()).unwrap_or_default()
}

fn has_tenant(request: &Request, value: &str) -> bool {
    request.has_header("X-Tenant", value)
}

#[laravel::test(app = app)]
async fn extra_headers_are_sent_with_embeddings_requests_and_never_in_the_body(_app: Application) {
    let http = client::fake().with("api.openai.com/*", embeddings_response());

    Embeddings::of(["Hello"])
        .with_headers(json!({"X-Tenant": "acme"}))
        .with_provider_options(json!({"user": "acme"}))
        .provider("openai")
        .model("text-embedding-3-small")
        .generate()
        .await
        .unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        has_tenant(request, "acme") && body.get("X-Tenant").is_none() && body["user"] == "acme"
    });
}

#[laravel::test(app = app)]
async fn extra_headers_are_sent_with_transcription_requests(_app: Application) {
    let http = client::fake().with("api.openai.com/*", client::response().json(json!({"text": "Hello"})));

    Transcription::from_base64(STANDARD.encode("fake-audio"), Some("audio/mp3"))
        .with_headers(json!({"X-Tenant": "acme"}))
        .provider("openai")
        .model("gpt-4o-transcribe")
        .generate()
        .await
        .unwrap();

    http.assert_sent(|request| has_tenant(request, "acme") && request.data().get("X-Tenant").is_none());
}

#[laravel::test(app = app)]
async fn extra_headers_resolved_from_a_closure_survive_serialization(_app: Application) {
    let http = client::fake().with("api.openai.com/*", embeddings_response());

    let pending = Embeddings::of(["Hello"]).with_headers_using(|provider| Some(json!({"X-Tenant": format!("{}-acme", provider.driver())})));
    pending.provider("openai").model("text-embedding-3-small").generate().await.unwrap();

    http.assert_sent(|request| has_tenant(request, "openai-acme"));
}

#[laravel::test(app = app)]
async fn extra_headers_do_not_participate_in_the_embeddings_cache_key(_app: Application) {
    let http = client::fake().with("api.openai.com/*", embeddings_response());

    for tenant in ["acme", "globex"] {
        Embeddings::of(["Hello"])
            .cache(Some(3600), None)
            .with_headers(json!({"X-Tenant": tenant}))
            .provider("openai")
            .model("text-embedding-3-small")
            .generate()
            .await
            .unwrap();
    }

    assert_eq!(http.sent().len(), 1);
}

fn configured_headers_app() -> Application {
    app_with(|ai| {
        ai.provider_mut("openai").insert("headers".into(), json!({"X-Tenant": "from-config"}));
    })
}

#[laravel::test(app = configured_headers_app)]
async fn extra_headers_replace_configured_headers_regardless_of_casing(_app: Application) {
    let http = client::fake().with("api.openai.com/*", embeddings_response());

    Embeddings::of(["Hello"])
        .with_headers(json!({"x-tenant": "from-request"}))
        .provider("openai")
        .model("text-embedding-3-small")
        .generate()
        .await
        .unwrap();

    http.assert_sent(|request| {
        let values: Vec<&str> = request.headers().get_all("X-Tenant").iter().filter_map(|v| v.to_str().ok()).collect();
        values == ["from-request"]
    });
}

#[laravel::test(app = app)]
async fn extra_headers_are_sent_with_image_requests(_app: Application) {
    let http = client::fake().with("api.openai.com/*", client::response().json(json!({"data": [{"b64_json": STANDARD.encode("fake-image")}]})));

    Image::of("A red apple").with_headers(json!({"X-Tenant": "acme"})).provider("openai").model("dall-e-3").generate().await.unwrap();

    http.assert_sent(|request| has_tenant(request, "acme") && body(request).get("X-Tenant").is_none());
}

#[laravel::test(app = app)]
async fn extra_headers_are_sent_with_audio_requests(_app: Application) {
    let http = client::fake().with("api.openai.com/*", client::response().body("fake-audio-bytes"));

    Audio::of("Hello world").with_headers(json!({"X-Tenant": "acme"})).provider("openai").model("gpt-4o-mini-tts").generate().await.unwrap();

    http.assert_sent(|request| has_tenant(request, "acme") && body(request).get("X-Tenant").is_none());
}

#[laravel::test(app = app)]
async fn extra_headers_are_sent_with_reranking_requests(_app: Application) {
    let http = client::fake().with("api.cohere.com/*", client::response().json(json!({"results": [{"index": 0, "relevance_score": 0.95}]})));

    Reranking::of(["Laravel is a PHP framework"])
        .with_headers(json!({"X-Tenant": "acme"}))
        .provider("cohere")
        .model("rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    http.assert_sent(|request| has_tenant(request, "acme") && body(request).get("X-Tenant").is_none());
}

#[laravel::test(app = app)]
async fn extra_headers_are_sent_with_file_uploads(_app: Application) {
    let http = client::fake().with("api.openai.com/*", client::response().json(json!({"id": "file-abc123"})));

    Document::from_string("Hello, World!", Some("text/plain"))
        .named("hello.txt")
        .with_headers(json!({"X-Tenant": "acme"}))
        .put()
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| has_tenant(request, "acme") && request.data().get("X-Tenant").is_none());
}

#[laravel::test(app = app)]
async fn file_upload_provider_options_are_resolved_once(_app: Application) {
    let _http = client::fake().with("api.openai.com/*", client::response().json(json!({"id": "file-abc123"})));
    let resolutions = Arc::new(AtomicUsize::new(0));
    let counter = resolutions.clone();

    Document::from_string("Hello, World!", Some("text/plain"))
        .with_headers_using(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
            json!({"X-Tenant": "acme"})
        })
        .put()
        .provider("openai")
        .await
        .unwrap();

    assert_eq!(resolutions.load(Ordering::SeqCst), 1);
}
