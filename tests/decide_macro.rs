//! Ported from tests/Feature/DecideMacroTest.php.
//!
//! PHP's `Str::of($text)->decide()` and `Str::decide($text, ...)` macros are both
//! `decide(text, question)` here, with the named arguments as builder methods.
//!
//! Skipped: none.

mod common;

use laravel::testing::prelude::*;
use laravel_ai_rs::Lab;
use laravel_ai_rs::classification::{BooleanAnswer, Classification, ClassificationPrompt, FakeClassificationResponse, Question};
use laravel_ai_rs::decide::decide;
use serde_json::json;

#[laravel::test(app = common::create)]
async fn decision_can_be_made_from_stringable_macro(_app: Application) {
    Classification::fake(FakeClassificationResponse::using(|prompt| {
        FakeClassificationResponse::answers([("decision", BooleanAnswer::new(if prompt.contains("FREE MONEY") { 0.95 } else { 0.05 }))])
    }));

    assert!(decide("FREE MONEY NOW", "Is this spam?").await.unwrap());
    assert!(!decide("Lunch at noon?", "Is this spam?").await.unwrap());

    Classification::assert_classified(|prompt: &ClassificationPrompt| prompt.asks("decision") && prompt.contains("FREE MONEY"));
}

#[laravel::test(app = common::create)]
async fn decision_honors_the_given_threshold(_app: Application) {
    Classification::fake(vec![FakeClassificationResponse::answers([("decision", BooleanAnswer::new(0.7))])]);

    assert!(!decide("Maybe spam.", "Is this spam?").threshold(0.9).await.unwrap());
}

#[laravel::test(app = common::create)]
async fn decision_macro_passes_through_criteria_and_options(_app: Application) {
    Classification::fake(());

    decide("Some text.", "Is this spam?")
        .criteria([("true", "Unsolicited bulk mail.")])
        .provider(Lab::TypeSafe)
        .model("custom-model")
        .timeout(45)
        .await
        .unwrap();

    Classification::assert_classified(|prompt: &ClassificationPrompt| {
        prompt.contains("Some text.")
            && prompt.model == "custom-model"
            && prompt.timeout == 45
            && matches!(&prompt.questions["decision"], Question::Boolean { criteria: Some(criteria), .. }
                if serde_json::Value::Object(criteria.clone()) == json!({"true": "Unsolicited bulk mail."}))
    });
}
