//! Ported from tests/Feature/ClassificationFakeTest.php.
//!
//! Not ported: questions without string keys (the Rust types rule them out), and the
//! text-only classifier test, which registers a custom provider driver; there is no
//! driver registration in the Rust port yet.

mod common;

use laravel::testing::prelude::*;
use laravel_ai_rs::classification::{BooleanAnswer, ChoiceAnswer, Classification, FakeClassificationResponse, Question};
use laravel_ai_rs::files::Image;
use laravel_ai_rs::{Error, Lab};
use serde_json::json;

fn invalid(result: Result<impl std::fmt::Debug, Error>) -> String {
    match result {
        Err(Error::InvalidArgument(message)) => message,
        other => panic!("expected an invalid argument error, got {other:?}"),
    }
}

#[laravel::test(app = common::create)]
async fn classify_rejects_blank_state(_app: Application) {
    Classification::fake(());

    let result = Classification::of("  ").question("is_urgent", Question::boolean("Urgent?")).classify().await;

    assert_eq!(invalid(result), "A non-blank state is required to classify.");
}

#[laravel::test(app = common::create)]
async fn classify_rejects_missing_questions(_app: Application) {
    Classification::fake(());

    assert_eq!(invalid(Classification::of("text").classify().await), "At least one question is required to classify.");
}

#[laravel::test(app = common::create)]
async fn choice_requires_at_least_two_options(_app: Application) {
    assert_eq!(invalid(Question::choice("Team?", json!({"billing": null}))), "A choice question requires at least two options.");
}

#[laravel::test(app = common::create)]
async fn boolean_criteria_may_only_describe_true_and_false(_app: Application) {
    assert_eq!(
        invalid(Question::boolean_with("Did the build succeed?", json!({"maybe": "unclear"}))),
        r#"Boolean criteria may only describe the "true" and "false" cases."#
    );
}

#[laravel::test(app = common::create)]
async fn score_requires_a_list_of_at_least_two_levels(_app: Application) {
    assert_eq!(
        invalid(Question::score("How mad?", json!({"low": "Calm", "high": "Angry"}))),
        "A score question requires a list of at least two levels."
    );
}

#[laravel::test(app = common::create)]
async fn fake_generates_shape_valid_answers_for_every_question(_app: Application) {
    Classification::fake(());

    let response = Classification::of("text")
        .questions([
            ("is_urgent", Question::boolean("Urgent?")),
            ("department", Question::choice("Team?", json!({"billing": null, "technical": null})).unwrap()),
            ("frustration", Question::score("How mad?", json!(["Calm", "Annoyed", "Angry"])).unwrap()),
        ])
        .classify()
        .await
        .unwrap();

    let probability = response.boolean("is_urgent").unwrap().probability;
    assert!((0.0..=1.0).contains(&probability));
    let department = response.choice("department").unwrap();
    assert!(["billing", "technical"].contains(&department.choice.as_str()));
    assert_eq!(department.probabilities.keys().collect::<Vec<_>>(), ["billing", "technical"]);
    assert!((department.probabilities.values().sum::<f64>() - 1.0).abs() < 0.01);
    let frustration = response.score("frustration").unwrap();
    assert!((0.0..=2.0).contains(&frustration.score));
    assert_eq!(frustration.legend.values().cloned().collect::<Vec<_>>(), [json!("Calm"), json!("Annoyed"), json!("Angry")]);
    assert_eq!(response.meta.provider.as_deref(), Some("typesafe"));
}

#[laravel::test(app = common::create)]
async fn fake_answers_may_be_overridden_per_question(_app: Application) {
    Classification::fake(vec![FakeClassificationResponse::answers([(
        "department",
        ChoiceAnswer::new("billing", [("billing", 0.9), ("technical", 0.1)], Some(0.9)),
    )])]);

    let response = Classification::of("text")
        .questions([
            ("is_urgent", Question::boolean("Urgent?")),
            ("department", Question::choice("Team?", json!({"billing": null, "technical": null})).unwrap()),
        ])
        .classify()
        .await
        .unwrap();

    assert_eq!(response.choice("department").unwrap().choice, "billing");
    assert!(response.boolean("is_urgent").is_ok());
}

#[laravel::test(app = common::create)]
async fn can_fake_classification_with_closure(_app: Application) {
    Classification::fake(FakeClassificationResponse::using(|prompt| {
        FakeClassificationResponse::answers([("is_urgent", BooleanAnswer::new(if prompt.contains("ASAP") { 1.0 } else { 0.0 }))])
    }));

    let urgent = Classification::of("Fix this ASAP").question("is_urgent", Question::boolean("Urgent?")).classify().await.unwrap();
    let calm = Classification::of("No rush").question("is_urgent", Question::boolean("Urgent?")).classify().await.unwrap();

    assert!(urgent.boolean("is_urgent").unwrap().is_true(0.5));
    assert!(!calm.boolean("is_urgent").unwrap().is_true(0.5));
}

#[laravel::test(app = common::create)]
async fn can_assert_classified(_app: Application) {
    Classification::fake(());

    Classification::of(json!({"body": "Laravel is great"}))
        .question("is_urgent", Question::boolean("Urgent?"))
        .timeout(45)
        .provider(Lab::TypeSafe)
        .classify()
        .await
        .unwrap();

    Classification::assert_classified(|prompt| prompt.contains("Laravel") && prompt.asks("is_urgent") && prompt.count() == 1 && prompt.timeout == 45);

    Classification::assert_not_classified(|prompt| prompt.asks("department"));
}

#[laravel::test(app = common::create)]
async fn fake_records_the_attachments_a_classification_was_given(_app: Application) {
    Classification::fake(());

    use base64::Engine;
    let image = Image::from_base64(base64::engine::general_purpose::STANDARD.encode("photo"), Some("image/png"));

    Classification::of("Inspect this.")
        .attachments([image.clone()])
        .question("damaged", Question::boolean("Damaged?"))
        .provider(Lab::OpenAI)
        .classify()
        .await
        .unwrap();

    Classification::assert_classified(|prompt| prompt.attachments == [(None, image.clone())]);
}

#[laravel::test(app = common::create)]
async fn can_assert_nothing_classified(_app: Application) {
    Classification::fake(());

    Classification::assert_nothing_classified();
}

#[laravel::test(app = common::create)]
async fn can_prevent_stray_classifications(_app: Application) {
    Classification::fake(()).prevent_stray_classifications();

    let result = Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).classify().await;

    assert!(matches!(result, Err(Error::Runtime(_))));
}

#[laravel::test(app = common::create)]
async fn missing_answer_throws(_app: Application) {
    Classification::fake(());

    let response = Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).classify().await.unwrap();

    assert_eq!(invalid(response.answer("nope")), "No answer was returned for question [nope].");
}

#[laravel::test(app = common::create)]
async fn non_classification_providers_throw(_app: Application) {
    Classification::fake(());

    let error = Classification::of("text").question("is_urgent", Question::boolean("Urgent?")).provider("anthropic").classify().await.unwrap_err();

    assert!(matches!(&error, Error::Logic(message) if message.contains("does not support classification")), "{error:?}");
}
