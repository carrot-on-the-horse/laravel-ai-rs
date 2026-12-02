//! Ported from tests/Feature/Providers/Gemini/EmbeddingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::{EmbeddingInput, EmbeddingsResponse};
use laravel_ai_rs::files::{Audio, Document, Image, Video};
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

use crate::common::gemini::{self, body};

const HOST: &str = "generativelanguage.googleapis.com/*";

fn app() -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
    })
}

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeGeminiEmbeddingsResponse()`.
fn embeddings_response() -> FakeResponse {
    batch_response(json!([[0.1, 0.2, 0.3]]), 10)
}

/// `fakeGeminiBatchEmbeddingsResponse()`.
fn batch_response(embeddings: Value, tokens: u64) -> FakeResponse {
    let embeddings: Vec<Value> = embeddings.as_array().unwrap().iter().map(|values| json!({"values": values})).collect();
    client::response().json(json!({"embeddings": embeddings, "usageMetadata": {"promptTokenCount": tokens}}))
}

async fn embed(inputs: Vec<EmbeddingInput>, model: &str) -> Result<EmbeddingsResponse, Error> {
    Embeddings::of(inputs).provider("gemini").model(model).generate().await
}

/// Embeds the inputs with `gemini-embedding-2` and returns the one request sent.
async fn sent_for(inputs: Vec<EmbeddingInput>) -> client::Request {
    let http = client::fake().with(HOST, batch_response(json!([[0.1, 0.2, 0.3]]), 10));
    embed(inputs, "gemini-embedding-2").await.unwrap();
    let sent = http.sent();
    assert_eq!(sent.len(), 1);
    sent[0].clone()
}

#[laravel::test(app = app)]
async fn embeddings_request_posts_to_batch_embed_contents_endpoint(_app: Application) {
    let http = client::fake().with(HOST, embeddings_response());

    embed(vec!["Hello world".into()], "gemini-embedding-001").await.unwrap();

    assert!(http.sent()[0].url().contains("models/gemini-embedding-001:batchEmbedContents"));
}

#[laravel::test(app = app)]
async fn embeddings_request_wraps_each_input_in_a_request_object(_app: Application) {
    let http = client::fake().with(HOST, embeddings_response());

    embed(vec!["Hello world".into()], "gemini-embedding-001").await.unwrap();

    let first = body(&http.sent()[0])["requests"][0].clone();
    assert_eq!(first["model"], "models/gemini-embedding-001");
    assert_eq!(first["content"]["parts"][0]["text"], "Hello world");
    assert_eq!(first["outputDimensionality"], 3072);
}

#[laravel::test(app = app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(HOST, embeddings_response());

    let response = embed(vec!["Hello world".into()], "gemini-embedding-001").await.unwrap();

    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3]]);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some("gemini"));
    assert_eq!(response.meta.model.as_deref(), Some("gemini-embedding-001"));
}

#[laravel::test(app = app)]
async fn multiple_inputs_are_sent_as_separate_requests_in_the_batch(_app: Application) {
    let http = client::fake().with(HOST, batch_response(json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]), 20));

    let response = embed(vec!["Hello".into(), "World".into()], "gemini-embedding-001").await.unwrap();

    let data = body(&http.sent()[0]);
    assert_eq!(data["requests"].as_array().unwrap().len(), 2);
    assert_eq!(data["requests"][0]["content"]["parts"][0]["text"], "Hello");
    assert_eq!(data["requests"][1]["content"]["parts"][0]["text"], "World");
    assert_eq!(response.len(), 2);
}

#[laravel::test(app = app)]
async fn gemini_embedding_2_inputs_are_sent_in_a_single_batch_request(_app: Application) {
    let http = client::fake().with(HOST, batch_response(json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]), 30));

    let response = embed(vec!["Hello".into(), "World".into()], "gemini-embedding-2").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 1);
    assert!(sent[0].url().contains("models/gemini-embedding-2:batchEmbedContents"));
    let data = body(&sent[0]);
    assert_eq!(data["requests"][0]["content"]["parts"][0]["text"], "Hello");
    assert_eq!(data["requests"][1]["content"]["parts"][0]["text"], "World");
    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6]]);
    assert_eq!(response.usage.input_tokens, 30);
}

#[laravel::test(app = app)]
async fn explicit_dimensions_are_sent_as_output_dimensionality(_app: Application) {
    let http = client::fake().with(HOST, embeddings_response());

    Embeddings::of(["Hello world"]).dimensions(768).provider("gemini").model("gemini-embedding-001").generate().await.unwrap();

    assert_eq!(body(&http.sent()[0])["requests"][0]["outputDimensionality"], 768);
}

#[laravel::test(app = app)]
async fn multimodal_embeddings_require_an_embedding_2_model(_app: Application) {
    let error = embed(vec![Image::from_base64(base64("image-bytes"), Some("image/png")).into()], "gemini-embedding-001").await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("gemini-embedding-2")), "{error:?}");
}

#[laravel::test(app = app)]
async fn base64_image_embeddings_are_sent_as_inline_data(_app: Application) {
    let request = sent_for(vec![Image::from_base64(base64("image-bytes"), Some("image/png")).into()]).await;

    assert!(request.url().contains("models/gemini-embedding-2:batchEmbedContents"));
    let part = &body(&request)["requests"][0]["content"]["parts"][0];
    assert_eq!(part["inlineData"]["mimeType"], "image/png");
    assert_eq!(part["inlineData"]["data"], base64("image-bytes"));
}

#[laravel::test(app = app)]
async fn text_mixed_with_media_inputs_is_sent_in_a_single_batch_request(_app: Application) {
    let request = sent_for(vec!["Hello world".into(), Image::from_base64(base64("image-bytes"), Some("image/png")).into()]).await;

    assert!(request.url().contains("models/gemini-embedding-2:batchEmbedContents"));
    let data = body(&request);
    assert_eq!(data["requests"][0]["content"]["parts"][0]["text"], "Hello world");
    assert_eq!(data["requests"][1]["content"]["parts"][0]["inlineData"]["data"], base64("image-bytes"));
}

#[laravel::test(app = app)]
async fn base64_audio_embeddings_are_sent_as_inline_data(_app: Application) {
    let request = sent_for(vec![Audio::from_base64(base64("audio-bytes"), Some("audio/mpeg")).into()]).await;

    let part = &body(&request)["requests"][0]["content"]["parts"][0];
    assert_eq!(part["inlineData"]["mimeType"], "audio/mpeg");
    assert_eq!(part["inlineData"]["data"], base64("audio-bytes"));
}

#[laravel::test(app = app)]
async fn base64_document_embeddings_are_sent_as_inline_data(_app: Application) {
    let request = sent_for(vec![Document::from_base64(base64("document-bytes"), Some("application/pdf")).into()]).await;

    let part = &body(&request)["requests"][0]["content"]["parts"][0];
    assert_eq!(part["inlineData"]["mimeType"], "application/pdf");
    assert_eq!(part["inlineData"]["data"], base64("document-bytes"));
}

#[laravel::test(app = app)]
async fn local_file_embeddings_are_sent_as_inline_data(_app: Application) {
    let path = std::env::temp_dir().join(format!("gemini-embedding-test-{}", laravel_ai_rs::support::uuid()));
    std::fs::write(&path, "image-bytes").unwrap();

    let request = sent_for(vec![Image::from_path(&path).with_mime_type("image/png").into()]).await;
    let _ = std::fs::remove_file(&path);

    assert_eq!(body(&request)["requests"][0]["content"]["parts"][0]["inlineData"]["data"], base64("image-bytes"));
}

#[laravel::test(app = app)]
async fn provider_file_embeddings_are_sent_as_file_data(_app: Application) {
    let request = sent_for(vec![Image::from_id("files/file_123").into()]).await;

    assert!(request.url().contains("models/gemini-embedding-2:batchEmbedContents"));
    assert_eq!(body(&request)["requests"][0]["content"]["parts"][0]["fileData"]["fileUri"], "files/file_123");
}

#[laravel::test(app = app)]
async fn multimodal_embeddings_accept_canonical_model_names(_app: Application) {
    let http = client::fake().with(HOST, batch_response(json!([[0.1, 0.2, 0.3]]), 10));

    embed(vec![Image::from_base64(base64("image-bytes"), Some("image/png")).into()], "models/gemini-embedding-2").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent[0].method(), "POST");
    assert!(sent[0].url().contains("models/gemini-embedding-2:batchEmbedContents"));
    assert!(!sent[0].url().contains("models/models/"));
}

#[laravel::test(app = app)]
async fn multimodal_embeddings_still_accept_preview_model(_app: Application) {
    let http = client::fake().with(HOST, batch_response(json!([[0.1, 0.2, 0.3]]), 10));

    embed(vec![Image::from_base64(base64("image-bytes"), Some("image/png")).into()], "gemini-embedding-2-preview").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent[0].method(), "POST");
    assert!(sent[0].url().contains("models/gemini-embedding-2-preview:batchEmbedContents"));
}

#[laravel::test(app = app)]
async fn remote_video_embeddings_preserve_file_uris(_app: Application) {
    let request = sent_for(vec![Video::from_url("https://www.youtube.com/watch?v=demo").into()]).await;

    assert_eq!(request.method(), "POST");
    assert_eq!(body(&request)["requests"][0]["content"]["parts"][0]["fileData"]["fileUri"], "https://www.youtube.com/watch?v=demo");
}

#[laravel::test(app = app)]
async fn missing_embeddings_key_in_response_returns_empty_array(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"usageMetadata": {"promptTokenCount": 5}})));

    let response = embed(vec!["Hello".into()], "gemini-embedding-001").await.unwrap();

    assert!(response.embeddings.is_empty());
}

#[laravel::test(app = app)]
async fn missing_usage_metadata_in_response_returns_zero_tokens(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"embeddings": [{"values": [0.1, 0.2, 0.3]}]})));

    let response = embed(vec!["Hello".into()], "gemini-embedding-001").await.unwrap();

    assert_eq!(response.usage.input_tokens, 0);
}

async fn embed_with_error(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));
    embed(vec!["Hello".into()], "gemini-embedding-001").await.unwrap_err()
}

#[laravel::test(app = app)]
async fn rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = embed_with_error(json!({"error": {"message": "Rate limit exceeded"}}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = embed_with_error(
        json!({"error": {"code": 503, "message": "The model is overloaded. Please try again later.", "status": "UNAVAILABLE"}}),
        503,
    )
    .await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn http_error_response_throws_request_exception(_app: Application) {
    let error = embed_with_error(json!({"error": {"message": "Unauthorized"}}), 401).await;

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn request_sends_x_goog_api_key_header(_app: Application) {
    let http = client::fake().with(HOST, embeddings_response());

    embed(vec!["Hello".into()], "gemini-embedding-001").await.unwrap();

    assert_eq!(http.sent()[0].header("x-goog-api-key"), Some("test-key"));
}

#[laravel::test(app = app)]
async fn embeddings_request_merges_provider_options_into_each_per_input_request(_app: Application) {
    let http = client::fake().with(HOST, embeddings_response());

    Embeddings::of(["Hello", "World"])
        .with_provider_options(json!({"taskType": "RETRIEVAL_QUERY", "title": "doc"}))
        .provider("gemini")
        .model("gemini-embedding-001")
        .generate()
        .await
        .unwrap();

    let data = body(&http.sent()[0]);
    assert!(data.get("taskType").is_none() && data.get("title").is_none());
    let requests = data["requests"].as_array().unwrap();
    assert_eq!(requests.len(), 2);
    for request in requests {
        assert_eq!(request["taskType"], "RETRIEVAL_QUERY");
        assert_eq!(request["title"], "doc");
        assert!(request.get("model").is_some() && request.get("content").is_some() && request.get("outputDimensionality").is_some());
    }
}

#[laravel::test(app = app)]
async fn gemini_provider_options_cannot_override_framework_controlled_per_request_keys(_app: Application) {
    let http = client::fake().with(HOST, embeddings_response());

    Embeddings::of(["Hello"])
        .with_provider_options(json!({
            "model": "hijacked",
            "content": ["hijacked"],
            "outputDimensionality": 1,
            "output_dimensionality": 1,
        }))
        .provider("gemini")
        .model("gemini-embedding-001")
        .generate()
        .await
        .unwrap();

    let request = body(&http.sent()[0])["requests"][0].clone();
    assert_eq!(request["model"], "models/gemini-embedding-001");
    assert_eq!(request["content"], json!({"parts": [{"text": "Hello"}]}));
    assert_eq!(request["outputDimensionality"], 3072);
    assert!(request.get("output_dimensionality").is_none());
}
