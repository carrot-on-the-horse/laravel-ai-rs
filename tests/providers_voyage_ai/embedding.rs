//! Ported from tests/Feature/Providers/VoyageAi/EmbeddingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::{EmbeddingInput, EmbeddingsResponse, PendingEmbeddingsGeneration};
use laravel_ai_rs::files::{Image, Video};
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

use crate::app;

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "model": "voyage-4",
        "usage": {"total_tokens": 10},
    }))
}

fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn png() -> EmbeddingInput {
    Image::from_base64(base64("image-bytes"), Some("image/png")).into()
}

fn mp4() -> EmbeddingInput {
    Video::from_base64(base64("video-bytes"), Some("video/mp4")).into()
}

fn of(inputs: Vec<EmbeddingInput>) -> PendingEmbeddingsGeneration {
    Embeddings::of(inputs).provider("voyageai")
}

/// Sends the embeddings request against the default fake and returns it with the response.
async fn sent(pending: PendingEmbeddingsGeneration) -> (client::Request, EmbeddingsResponse) {
    let http = client::fake().with("*", embeddings_response());
    let response = pending.generate().await.unwrap();
    (http.sent()[0].clone(), response)
}

fn invalid(error: &Error, needle: &str) -> bool {
    matches!(error, Error::InvalidArgument(message) if message.contains(needle))
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_model_input_and_output_dimension(_app: Application) {
    let (request, _) = sent(of(vec!["Hello world".into()]).dimensions(1024).model("voyage-4")).await;

    let data = body(&request);
    assert_eq!(data["model"], "voyage-4");
    assert_eq!(data["input"], json!(["Hello world"]));
    assert_eq!(data["output_dimension"], 1024);
    assert_eq!(request.url(), "https://api.voyageai.com/v1/embeddings");
}

#[laravel::test(app = app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let (_, response) = sent(of(vec!["Hello world".into()]).model("voyage-4")).await;

    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3]]);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some("voyageai"));
    assert_eq!(response.meta.model.as_deref(), Some("voyage-4"));
}

#[laravel::test(app = app)]
async fn embeddings_request_sends_bearer_token(_app: Application) {
    let (request, _) = sent(of(vec!["Hello".into()]).model("voyage-4")).await;

    assert!(request.has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn multiple_inputs_return_multiple_embeddings(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "object": "list",
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
            "model": "voyage-4",
            "usage": {"total_tokens": 20},
        })),
    );

    let response = of(vec!["Hello".into(), "World".into()]).model("voyage-4").generate().await.unwrap();

    assert_eq!(response.len(), 2);
    assert_eq!(response.embeddings[1], [0.4, 0.5, 0.6]);
}

#[laravel::test(app = app)]
async fn embeddings_default_to_1024_dimensions_when_none_specified(_app: Application) {
    let (request, _) = sent(of(vec!["Hello".into()]).model("voyage-4")).await;

    assert_eq!(body(&request)["output_dimension"], 1024);
}

#[laravel::test(app = app)]
async fn image_embeddings_use_the_multimodal_endpoint(_app: Application) {
    let (request, response) = sent(of(vec![png()]).dimensions(1024).model("voyage-multimodal-3")).await;

    let data = body(&request);
    assert_eq!(request.url(), "https://api.voyageai.com/v1/multimodalembeddings");
    assert_eq!(data["inputs"][0]["content"][0]["type"], "image_base64");
    assert_eq!(data["inputs"][0]["content"][0]["image_base64"], format!("data:image/png;base64,{}", base64("image-bytes")));
    assert!(data.get("output_dimension").is_none());
    assert_eq!(response.len(), 1);
}

#[laravel::test(app = app)]
async fn text_only_inputs_use_the_multimodal_endpoint_for_multimodal_models(_app: Application) {
    let (request, _) = sent(of(vec!["red sneakers".into()]).dimensions(1024).model("voyage-multimodal-3.5")).await;

    let data = body(&request);
    assert_eq!(request.url(), "https://api.voyageai.com/v1/multimodalembeddings");
    assert_eq!(data["inputs"][0]["content"][0]["type"], "text");
    assert_eq!(data["inputs"][0]["content"][0]["text"], "red sneakers");
}

#[laravel::test(app = app)]
async fn unsupported_dimensions_are_rejected_for_voyage_multimodal_3(_app: Application) {
    let error = of(vec![png()]).dimensions(512).model("voyage-multimodal-3").generate().await.unwrap_err();

    assert!(invalid(&error, "only supports 1024 dimension embeddings"), "{error:?}");
}

#[laravel::test(app = app)]
async fn multimodal_embeddings_send_output_dimension_for_models_that_support_it(_app: Application) {
    let (request, _) = sent(of(vec![png()]).dimensions(512).model("voyage-multimodal-3.5")).await;

    assert_eq!(body(&request)["output_dimension"], 512);
}

#[laravel::test(app = app)]
async fn multimodal_embeddings_forward_provider_options(_app: Application) {
    let (request, _) = sent(
        of(vec![png()])
            .with_provider_options(json!({"input_type": "query", "model": "hijacked"}))
            .dimensions(1024)
            .model("voyage-multimodal-3.5"),
    )
    .await;

    let data = body(&request);
    assert_eq!(data["input_type"], "query");
    assert_eq!(data["model"], "voyage-multimodal-3.5");
}

#[laravel::test(app = app)]
async fn image_embeddings_require_a_multimodal_model(_app: Application) {
    let error = of(vec![png()]).generate().await.unwrap_err();

    assert!(invalid(&error, "voyage-multimodal-3.5"), "{error:?}");
}

#[laravel::test(app = app)]
async fn video_embeddings_require_the_latest_multimodal_model(_app: Application) {
    let error = of(vec![mp4()]).model("voyage-multimodal-3").generate().await.unwrap_err();

    assert!(invalid(&error, "voyage-multimodal-3.5"), "{error:?}");
}

#[laravel::test(app = app)]
async fn base64_video_embeddings_use_the_multimodal_endpoint(_app: Application) {
    let (request, response) = sent(of(vec![mp4()]).dimensions(1024).model("voyage-multimodal-3.5")).await;

    let data = body(&request);
    assert_eq!(request.url(), "https://api.voyageai.com/v1/multimodalembeddings");
    assert_eq!(data["model"], "voyage-multimodal-3.5");
    assert_eq!(data["inputs"][0]["content"][0]["type"], "video_base64");
    assert_eq!(data["inputs"][0]["content"][0]["video_base64"], format!("data:video/mp4;base64,{}", base64("video-bytes")));
    assert_eq!(response.len(), 1);
}

#[laravel::test(app = app)]
async fn remote_video_embeddings_preserve_video_urls(_app: Application) {
    let (request, _) =
        sent(of(vec![Video::from_url("https://example.com/demo.mp4").into()]).dimensions(1024).model("voyage-multimodal-3.5")).await;

    let data = body(&request);
    assert_eq!(data["inputs"][0]["content"][0]["type"], "video_url");
    assert_eq!(data["inputs"][0]["content"][0]["video_url"], "https://example.com/demo.mp4");
}

#[laravel::test(app = app)]
async fn multimodal_embeddings_reject_mixed_url_and_base64_media_sources(_app: Application) {
    let http = client::fake().prevent_stray_requests();

    let error = of(vec![Image::from_url("https://example.com/avatar.png").into(), mp4()])
        .dimensions(1024)
        .model("voyage-multimodal-3.5")
        .generate()
        .await
        .unwrap_err();

    assert!(invalid(&error, "either URL media or base64 media exclusively"), "{error:?}");
    assert!(http.sent().is_empty());
}

#[laravel::test(app = app)]
async fn multimodal_embeddings_allow_mixed_media_types_with_the_same_source_type(_app: Application) {
    let (request, _) = sent(
        of(vec![Image::from_url("https://example.com/avatar.png").into(), Video::from_url("https://example.com/demo.mp4").into()])
            .dimensions(1024)
            .model("voyage-multimodal-3.5"),
    )
    .await;

    let data = body(&request);
    assert_eq!(data["inputs"][0]["content"][0]["type"], "image_url");
    assert_eq!(data["inputs"][1]["content"][0]["type"], "video_url");
}

#[laravel::test(app = app)]
async fn multimodal_embeddings_allow_text_mixed_with_media_inputs(_app: Application) {
    let (request, response) = sent(
        of(vec![
            "Hello world".into(),
            Image::from_url("https://example.com/avatar.png").into(),
            Video::from_url("https://example.com/demo.mp4").into(),
        ])
        .dimensions(1024)
        .model("voyage-multimodal-3.5"),
    )
    .await;

    let data = body(&request);
    assert_eq!(request.url(), "https://api.voyageai.com/v1/multimodalembeddings");
    assert_eq!(data["inputs"][0]["content"][0]["type"], "text");
    assert_eq!(data["inputs"][0]["content"][0]["text"], "Hello world");
    assert_eq!(data["inputs"][1]["content"][0]["type"], "image_url");
    assert_eq!(data["inputs"][2]["content"][0]["type"], "video_url");
    assert_eq!(response.len(), 1);
}

async fn embeddings_error(status: u16, detail: &str) -> Error {
    let _http = client::fake().with("api.voyageai.com/*", client::response().json(json!({"detail": detail})).status(status));
    of(vec!["Hello".into()]).model("voyage-4").generate().await.unwrap_err()
}

#[laravel::test(app = app)]
async fn embeddings_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = embeddings_error(429, "Rate limit exceeded").await;
    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = embeddings_error(503, "Service unavailable").await;
    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_http_error_response_throws_request_exception(_app: Application) {
    let error = embeddings_error(400, "Invalid model").await;
    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_provider_options_in_the_request_body(_app: Application) {
    let (request, _) =
        sent(of(vec!["Hello".into()]).with_provider_options(json!({"input_type": "query", "truncation": true})).model("voyage-4")).await;

    let data = body(&request);
    assert_eq!(data["input_type"], "query");
    assert_eq!(data["truncation"], true);
}
