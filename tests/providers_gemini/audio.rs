//! Ported from tests/Feature/Providers/Gemini/AudioTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::audio::{Audio, AudioResponse, PendingAudioGeneration};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::common::gemini::{self, body};

const HOST: &str = "generativelanguage.googleapis.com/*";
const MODEL: &str = "gemini-3.1-flash-tts-preview";

fn app() -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
    })
}

/// `fakeGeminiAudioResponse()`.
fn audio_response(pcm: &[u8], usage: Option<Value>, extra: Value) -> FakeResponse {
    use base64::Engine;
    let mut block = json!({"type": "audio", "data": base64::engine::general_purpose::STANDARD.encode(pcm), "mime_type": "audio/pcm"});
    if let (Some(block), Value::Object(extra)) = (block.as_object_mut(), extra) {
        block.extend(extra);
    }
    let mut data = json!({"id": "int_audio", "status": "completed", "steps": [{"type": "model_output", "content": [block]}]});
    if let Some(usage) = usage {
        data["usage"] = usage;
    }
    client::response().json(data)
}

fn default_response() -> FakeResponse {
    audio_response(b"\x00\x00", None, json!({}))
}

async fn generate(pending: PendingAudioGeneration) -> Result<AudioResponse, Error> {
    pending.provider("gemini").model(MODEL).generate().await
}

async fn sent_body(pending: PendingAudioGeneration) -> Value {
    let http = client::fake().with(HOST, default_response());
    generate(pending).await.unwrap();
    body(&http.sent()[0])
}

#[laravel::test(app = app)]
async fn audio_request_includes_model_prompt_text_and_voice_name(_app: Application) {
    let http = client::fake().with(HOST, default_response());

    generate(Audio::of("Hello world").voice("Kore")).await.unwrap();

    let sent = http.sent();
    assert!(sent[0].url().ends_with("/interactions"));
    let data = body(&sent[0]);
    assert_eq!(data["model"], MODEL);
    assert_eq!(data["input"], "Hello world");
    assert_eq!(data["response_format"], json!({"type": "audio"}));
    assert_eq!(data["store"], false);
    assert_eq!(data["generation_config"]["speech_config"], json!([{"voice": "Kore"}]));
}

#[laravel::test(app = app)]
async fn audio_request_resolves_default_voice_aliases(_app: Application) {
    let http = client::fake().with(HOST, default_response());

    generate(Audio::of("Hello world")).await.unwrap();
    generate(Audio::of("Hello world").male()).await.unwrap();

    let voices: Vec<Value> = http.sent().iter().map(|r| body(r)["generation_config"]["speech_config"][0]["voice"].clone()).collect();
    assert!(voices.contains(&json!("Kore")));
    assert!(voices.contains(&json!("Puck")));
}

#[laravel::test(app = app)]
async fn audio_instructions_are_prepended_to_the_prompt_instead_of_sent_in_speech_config(_app: Application) {
    let data = sent_body(Audio::of("Have a wonderful day!").voice("Kore").instructions("Say cheerfully:")).await;

    assert_eq!(data["input"], "Say cheerfully:\n\nHave a wonderful day!");
    assert!(data["generation_config"]["speech_config"][0].get("instructions").is_none());
}

#[laravel::test(app = app)]
async fn audio_response_is_wrapped_as_wav_with_correct_meta(_app: Application) {
    let _http = client::fake().with(HOST, audio_response(b"\x01\x00\x02\x00", None, json!({})));

    let response = generate(Audio::of("Hello world").voice("Kore")).await.unwrap();

    let content = response.content();
    assert_eq!(response.mime_type(), Some("audio/wav"));
    assert_eq!(&content[0..4], b"RIFF");
    assert_eq!(&content[8..12], b"WAVE");
    assert_eq!(response.meta.provider.as_deref(), Some("gemini"));
    assert_eq!(response.meta.model.as_deref(), Some(MODEL));
}

#[laravel::test(app = app)]
async fn audio_response_honours_the_sample_rate_and_channels_gemini_reports(_app: Application) {
    let _http = client::fake().with(HOST, audio_response(b"\x01\x00\x02\x00", None, json!({"sample_rate": 48000, "channels": 2})));

    let header = generate(Audio::of("Hello world")).await.unwrap().content();

    assert_eq!(u32::from_le_bytes(header[24..28].try_into().unwrap()), 48000);
    assert_eq!(u16::from_le_bytes(header[22..24].try_into().unwrap()), 2);
}

#[laravel::test(app = app)]
async fn audio_request_passes_custom_voice_name_through_unchanged(_app: Application) {
    let data = sent_body(Audio::of("Hello world").voice("my-custom-voice")).await;

    assert_eq!(data["generation_config"]["speech_config"][0]["voice"], "my-custom-voice");
}

#[laravel::test(app = app)]
async fn audio_uses_default_model_when_none_specified(_app: Application) {
    let http = client::fake().with(HOST, default_response());

    Audio::of("Hello world").voice("Kore").provider("gemini").generate().await.unwrap();

    assert_eq!(body(&http.sent()[0])["model"], "gemini-3.8-flash-lite-tts");
}

#[laravel::test(app = app)]
async fn nested_generation_config_provider_options_are_merged_beneath_the_core_config(_app: Application) {
    let data = sent_body(Audio::of("Hello world").voice("Kore").with_provider_options(json!({"generation_config": {
        "temperature": 0.1,
        "speech_config": [{"language_code": "en-US"}],
    }})))
    .await;

    assert_eq!(data["generation_config"]["temperature"], 0.1);
    assert_eq!(data["generation_config"]["speech_config"][0]["language_code"], "en-US");
    assert_eq!(data["generation_config"]["speech_config"][0]["voice"], "Kore");
}

#[laravel::test(app = app)]
async fn audio_response_reports_the_usage_returned_by_gemini(_app: Application) {
    let usage = json!({"total_input_tokens": 9, "total_output_tokens": 480, "total_tokens": 489});
    let _http = client::fake().with(HOST, audio_response(b"\x00\x00", Some(usage), json!({})));

    let response = generate(Audio::of("Hello world")).await.unwrap();

    assert_eq!(response.usage.input_tokens, 9);
    assert_eq!(response.usage.output_tokens, 480);
}

#[laravel::test(app = app)]
async fn audio_response_defaults_to_zero_usage_when_gemini_omits_the_usage(_app: Application) {
    let _http = client::fake().with(HOST, default_response());

    let response = generate(Audio::of("Hello world")).await.unwrap();

    assert_eq!(response.usage.total_tokens(), 0);
}

#[laravel::test(app = app)]
async fn a_response_without_an_audio_block_fails_loudly(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(json!({
            "id": "int_audio",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "No audio."}]}],
        })),
    );

    match generate(Audio::of("Hello world")).await {
        Err(Error::Runtime(message)) => assert_eq!(message, "No audio data received from Gemini API."),
        other => panic!("expected a runtime error, got {other:?}"),
    }
}
