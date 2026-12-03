//! Ported from tests/Unit/Gateway/OpenAi/AudioFilenameTest.php.
//!
//! PHP reflects into the OpenAI gateway's protected `audioFilename()`; it is
//! `transcription::audio_filename()` here, given the audio's mime type as the gateway does.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel_ai_rs::files::{Audio, File};
use laravel_ai_rs::transcription::audio_filename;

fn audio(mime: Option<&str>) -> File {
    Audio::from_base64(STANDARD.encode("fake"), mime)
}

fn call_audio_filename(audio: &File) -> String {
    audio_filename(audio, audio.declared_mime_type())
}

#[test]
fn webm_audio_gets_webm_extension() {
    assert_eq!(call_audio_filename(&audio(Some("audio/webm"))), "audio.webm");
}

#[test]
fn ogg_audio_gets_ogg_extension() {
    assert_eq!(call_audio_filename(&audio(Some("audio/ogg"))), "audio.ogg");
}

#[test]
fn wav_audio_gets_wav_extension() {
    assert_eq!(call_audio_filename(&audio(Some("audio/wav"))), "audio.wav");
}

#[test]
fn m4a_audio_gets_m4a_extension() {
    assert_eq!(call_audio_filename(&audio(Some("audio/m4a"))), "audio.m4a");
}

#[test]
fn flac_audio_gets_flac_extension() {
    assert_eq!(call_audio_filename(&audio(Some("audio/flac"))), "audio.flac");
}

#[test]
fn mp3_audio_gets_mp3_extension() {
    assert_eq!(call_audio_filename(&audio(Some("audio/mpeg"))), "audio.mp3");
}

#[test]
fn unknown_mime_defaults_to_mp3() {
    assert_eq!(call_audio_filename(&audio(Some("audio/unknown"))), "audio.mp3");
}

#[test]
fn null_mime_defaults_to_mp3() {
    assert_eq!(call_audio_filename(&audio(None)), "audio.mp3");
}

#[test]
fn custom_name_via_as_method_is_respected() {
    assert_eq!(call_audio_filename(&audio(Some("audio/webm")).named("my-recording.webm")), "my-recording.webm");
}
