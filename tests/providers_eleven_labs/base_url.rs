//! Ported from tests/Feature/Providers/ElevenLabs/BaseUrlTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Audio;
use laravel_ai_rs::transcription::Transcription;
use serde_json::json;

use crate::{app_with, base64};

fn local_app() -> Application {
    app_with(|settings| {
        settings.insert("url".into(), "http://localhost:8080/v1".into());
    })
}

fn default_app() -> Application {
    app_with(|settings| {
        settings.remove("url");
    })
}

#[laravel::test(app = local_app)]
async fn elevenlabs_audio_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", client::response().body("fake-audio-bytes"));

    Audio::of("Hello").provider("eleven").model("eleven_multilingual_v2").generate().await.unwrap();

    assert!(http.sent()[0].url().starts_with("http://localhost:8080/v1/text-to-speech/"));
}

#[laravel::test(app = local_app)]
async fn elevenlabs_transcription_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"text": "Hello world"})));

    Transcription::from_base64(base64("fake-audio"), Some("audio/mp3")).provider("eleven").model("scribe_v2").generate().await.unwrap();

    assert_eq!(http.sent()[0].url(), "http://localhost:8080/v1/speech-to-text");
}

#[laravel::test(app = default_app)]
async fn elevenlabs_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", client::response().body("fake-audio-bytes"));

    Audio::of("Hello").provider("eleven").model("eleven_multilingual_v2").generate().await.unwrap();

    assert!(http.sent()[0].url().starts_with("https://api.elevenlabs.io/v1/text-to-speech/"));
}
