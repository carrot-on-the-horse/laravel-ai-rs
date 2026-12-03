//! Ported from tests/Integration/AudioTest.php.
//!
//! Each test generates one short sentence of speech, so they stay cheap.

use crate::live::{self, DIARIZATION_PROVIDERS, TRANSCRIPTION_PROVIDERS, TTS_PROVIDERS};
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::events::{AudioGenerated, GeneratingAudio};
use laravel_ai_rs::files;
use laravel_ai_rs::{Audio, Transcription};

const SPEECH: &str = "Hello there! How are you today?";

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn audio_can_be_generated(_app: Application) {
    for case in live::providers(TTS_PROVIDERS) {
        case.announce();
        let events = event::fake();

        let response = Audio::of(SPEECH).provider(case.provider).generate().await.unwrap();

        assert_eq!(response.meta.provider.as_deref(), Some(case.provider));
        assert!(!response.audio.is_empty());
        assert!(response.mime_type().is_some());
        events.assert_dispatched_where::<GeneratingAudio>(|event| event.prompt.timeout == 30);
        events.assert_dispatched_where::<AudioGenerated>(|event| event.prompt.timeout == 30);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn transcription_can_be_generated_from_local_path(_app: Application) {
    for case in live::providers(TRANSCRIPTION_PROVIDERS) {
        case.announce();

        let transcription = Transcription::of(files::Audio::from_path(live::fixture("audio.mp3"))).provider(case.provider).await.unwrap();

        assert!(transcription.to_string().to_lowercase().contains("how are you today"), "{transcription}");
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn audio_can_be_transcribed_after_generation(_app: Application) {
    for case in live::providers(TTS_PROVIDERS) {
        case.announce();
        let audio = Audio::of(SPEECH).provider(case.provider).generate().await.unwrap();

        let transcription = Transcription::from_base64(audio.audio.clone(), audio.mime_type()).provider(case.provider).await.unwrap();

        assert!(transcription.to_string().to_lowercase().contains("how are you today"), "{transcription}");
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn transcription_can_be_diarized(_app: Application) {
    for case in live::providers(DIARIZATION_PROVIDERS) {
        case.announce();
        let audio = Audio::of(SPEECH).provider(case.provider).generate().await.unwrap();

        let transcription = Transcription::from_base64(audio.audio.clone(), audio.mime_type()).diarize().provider(case.provider).await.unwrap();

        assert!(transcription.to_string().to_lowercase().contains("how are you today"), "{transcription}");
        assert!(!transcription.segments.is_empty());
    }
}
