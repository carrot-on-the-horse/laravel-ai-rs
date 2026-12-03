//! Ported from tests/Integration/ImageTest.php.
//!
//! Image generation costs more than the other calls, so these tests also need
//! `AI_LIVE_EXPENSIVE=1`. Each generates one image at the provider's default size.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;

use crate::live::{self, IMAGE_PROVIDERS};
use laravel::testing::prelude::*;
use laravel_ai_rs::files;
use laravel_ai_rs::image::ImageResponse;
use laravel_ai_rs::Image;

const PROMPT: &str = "Donut sitting on a kitchen counter.";

fn assert_image(response: &ImageResponse, provider: &str) {
    assert_eq!(response.meta.provider.as_deref(), Some(provider));
    assert!(!response.is_empty());
    assert!(STANDARD.decode(&response.first_image().unwrap().image).is_ok());
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1 and AI_LIVE_EXPENSIVE=1"]
async fn images_can_be_generated(_app: Application) {
    if !live::expensive() {
        return;
    }
    for case in live::cases(IMAGE_PROVIDERS) {
        case.announce();

        let response = Image::of(PROMPT).provider(case.provider).model(case.model).generate().await.unwrap();

        assert_image(&response, case.provider);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1 and AI_LIVE_EXPENSIVE=1"]
async fn images_can_be_generated_with_square_size(_app: Application) {
    if !live::expensive() {
        return;
    }
    for case in live::cases(IMAGE_PROVIDERS) {
        case.announce();

        let response = Image::of(PROMPT).square().provider(case.provider).model(case.model).generate().await.unwrap();

        assert_image(&response, case.provider);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1 and AI_LIVE_EXPENSIVE=1"]
async fn openrouter_images_can_be_edited_from_a_reference_at_a_landscape_size_and_quality(_app: Application) {
    if !live::expensive() {
        return;
    }
    let dataset = [
        ("gemini", "openrouter", "google/gemini-3.1-flash-image"),
        ("gpt-image", "openrouter", "openai/gpt-image-1-mini"),
        ("flux", "openrouter", "black-forest-labs/flux-3-image"),
        ("seedream", "openrouter", "bytedance-seed/seedream-4.5"),
        ("grok", "openrouter", "x-ai/grok-imagine-image-2.0"),
    ];
    for case in live::cases(&dataset) {
        case.announce();

        let response = Image::of("Turn this into a watercolor painting.")
            .attachments([files::Image::from_path(live::fixture("images/red.png"))])
            .landscape()
            .quality("low")
            .provider(case.provider)
            .model(case.model)
            .generate()
            .await
            .unwrap();

        assert!(!response.is_empty());
    }
}
