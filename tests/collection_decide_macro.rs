//! Ported from tests/Feature/CollectionDecideMacroTest.php.
//!
//! Rust has no collection macros. PHP's `collect($items)->decide($question, $text, ...)` is
//! `choose(items).decide(question, text)`, with `by`/`describe` as `by`, `by_field`,
//! `describe`, `describe_field` and `describe_fields`, and the other named arguments as builder
//! methods on the pending choice. A string-keyed collection of strings is
//! `choose_described([(name, description)])`. Items are named by themselves when they serialize
//! to a string, so strings and enum unit variants need no `by` (a serde `rename_all` plays the
//! role of a PHP backed enum's value). PHP's `Stringable` items are `String`s.
//!
//! "a string keyed collection is treated as items once a resolver is given": a Rust list has no
//! keys to keep, so the test passes the collection's values with a `by` closure.
//!
//! Skipped: none.

mod common;

use laravel::testing::prelude::*;
use laravel_ai_rs::classification::{ChoiceAnswer, Classification, ClassificationPrompt, FakeClassificationResponse, Question};
use laravel_ai_rs::decide::{choose, choose_described};
use laravel_ai_rs::{Error, Lab};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
enum CollectionDecidePriority {
    Low,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum CollectionDecideChannel {
    Email,
    Phone,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
enum CollectionDecideLevel {
    Minor = 1,
    Major = 2,
}

/// `collectionDecideAnswer()`.
fn answer<const N: usize>(choice: &str, probabilities: [(&str, f64); N]) -> FakeClassificationResponse {
    let max = probabilities.iter().map(|(_, p)| *p).fold(f64::MIN, f64::max);
    FakeClassificationResponse::answers([("decision", ChoiceAnswer::new(choice, probabilities, Some(max)))])
}

fn options(prompt: &ClassificationPrompt) -> Value {
    match &prompt.questions["decision"] {
        Question::Choice { options, .. } => Value::Object(options.clone()),
        other => panic!("expected a choice question, got {other:?}"),
    }
}

fn invalid<T: std::fmt::Debug>(result: Result<T, Error>) -> String {
    match result {
        Err(Error::InvalidArgument(message)) => message,
        other => panic!("expected an invalid argument error, got {other:?}"),
    }
}

#[laravel::test(app = common::create)]
async fn a_list_of_strings_decides_between_its_values(_app: Application) {
    Classification::fake(vec![answer("refunds", [("refunds", 0.9), ("marketing", 0.05), ("sales", 0.05)])]);

    let department = choose(["refunds", "marketing", "sales"])
        .decide("Which department should this be routed to?", "I want my money back.")
        .await
        .unwrap();

    assert_eq!(department, Some("refunds"));

    Classification::assert_classified(|prompt: &ClassificationPrompt| {
        prompt.contains("I want my money back.")
            && matches!(&prompt.questions["decision"], Question::Choice { instructions, .. } if instructions == "Which department should this be routed to?")
            && options(prompt) == json!({"refunds": null, "marketing": null, "sales": null})
    });
}

#[laravel::test(app = common::create)]
async fn a_string_keyed_collection_of_strings_uses_its_values_as_descriptions_and_returns_the_key(_app: Application) {
    Classification::fake(vec![answer("sales", [("refunds", 0.2), ("sales", 0.8)])]);

    let department = choose_described([("refunds", "Customer wants money back"), ("sales", "Pricing, quotes, upgrades")])
        .decide("Where should this go?", "Can I get a quote?")
        .await
        .unwrap();

    assert_eq!(department.as_deref(), Some("sales"));

    Classification::assert_classified(|prompt: &ClassificationPrompt| {
        options(prompt) == json!({"refunds": "Customer wants money back", "sales": "Pricing, quotes, upgrades"})
    });
}

#[laravel::test(app = common::create)]
async fn a_string_keyed_collection_is_treated_as_items_once_a_resolver_is_given(_app: Application) {
    Classification::fake(vec![answer("SALES", [("REFUNDS", 0.1), ("SALES", 0.9)])]);

    let department = choose(["refunds", "sales"])
        .by(|item| item.to_uppercase())
        .decide("Where should this go?", "Can I get a quote?")
        .await
        .unwrap();

    assert_eq!(department, Some("sales"));

    Classification::assert_classified(|prompt: &ClassificationPrompt| options(prompt) == json!({"REFUNDS": null, "SALES": null}));
}

#[laravel::test(app = common::create)]
async fn stringable_names_are_cast_to_strings(_app: Application) {
    Classification::fake(vec![answer("sales", [("refunds", 0.1), ("sales", 0.9)])]);

    let sales = String::from("sales");

    let chosen = choose([String::from("refunds"), sales.clone()]).decide("Where should this go?", "Can I get a quote?").await.unwrap();

    assert_eq!(chosen, Some(sales));
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct Department {
    name: &'static str,
    description: &'static str,
}

#[laravel::test(app = common::create)]
async fn items_are_labeled_by_a_field_and_described_by_a_field(_app: Application) {
    Classification::fake(vec![answer("Billing", [("Support", 0.3), ("Billing", 0.7)])]);

    let support = Department { name: "Support", description: "Technical problems" };
    let billing = Department { name: "Billing", description: "Invoices and payments" };

    let department = choose([support, billing.clone()])
        .by_field("name")
        .describe_field("description")
        .decide("Which department should handle this?", "My invoice is wrong.")
        .await
        .unwrap();

    assert_eq!(department, Some(billing));

    Classification::assert_classified(|prompt: &ClassificationPrompt| {
        options(prompt) == json!({"Support": "Technical problems", "Billing": "Invoices and payments"})
    });
}

#[laravel::test(app = common::create)]
async fn items_may_be_labeled_and_described_by_closures_or_described_by_several_fields(_app: Application) {
    Classification::fake(vec![
        answer("support", [("support", 0.6), ("billing", 0.4)]),
        answer("billing", [("support", 0.4), ("billing", 0.6)]),
    ]);

    let departments = vec![
        json!({"slug": "support", "description": "Technical problems", "topics": "bugs, outages"}),
        json!({"slug": "billing", "description": "Invoices and payments", "topics": "refunds, invoices"}),
    ];

    let department = choose(departments.clone())
        .by(|department| department["slug"].as_str().unwrap().to_string())
        .describe(|department| format!("{} Topics: {}.", department["description"].as_str().unwrap(), department["topics"].as_str().unwrap()))
        .decide("Which department should handle this?", "The site is down.")
        .await
        .unwrap()
        .unwrap();

    assert_eq!(department["slug"], "support");

    let department = choose(departments)
        .by_field("slug")
        .describe_fields(["description", "topics"])
        .decide("Which department?", "Refund please.")
        .await
        .unwrap()
        .unwrap();

    assert_eq!(department["slug"], "billing");

    Classification::assert_classified(|prompt: &ClassificationPrompt| options(prompt)["support"] == "Technical problems Topics: bugs, outages.");

    Classification::assert_classified(|prompt: &ClassificationPrompt| {
        options(prompt)["billing"] == json!({"description": "Invoices and payments", "topics": "refunds, invoices"})
    });
}

#[laravel::test(app = common::create)]
async fn enum_cases_are_labeled_automatically_and_the_case_is_returned(_app: Application) {
    Classification::fake(vec![
        answer("High", [("Low", 0.1), ("High", 0.9)]),
        answer("phone", [("email", 0.2), ("phone", 0.8)]),
        answer("Major", [("Minor", 0.3), ("Major", 0.7)]),
    ]);

    use CollectionDecideChannel::*;
    use CollectionDecideLevel::*;
    use CollectionDecidePriority::*;

    assert_eq!(choose([Low, High]).decide("How urgent is this?", "Production is down!").await.unwrap(), Some(High));
    assert_eq!(choose([Email, Phone]).decide("How should we reply?", "Call me back.").await.unwrap(), Some(Phone));
    assert_eq!(choose([Minor, Major]).decide("How severe is this?", "Data loss.").await.unwrap(), Some(Major));
}

#[laravel::test(app = common::create)]
async fn null_is_returned_when_the_chosen_option_falls_below_the_threshold(_app: Application) {
    Classification::fake(vec![
        answer("sales", [("refunds", 0.45), ("sales", 0.55)]),
        answer("sales", [("refunds", 0.45), ("sales", 0.55)]),
    ]);

    let departments = ["refunds", "sales"];

    assert_eq!(choose(departments).decide("Where should this go?", "Hmm.").threshold(0.6).await.unwrap(), None);
    assert_eq!(choose(departments).decide("Where should this go?", "Hmm.").threshold(0.5).await.unwrap(), Some("sales"));
}

#[laravel::test(app = common::create)]
async fn the_text_may_be_structured(_app: Application) {
    Classification::fake(vec![answer("sales", [("refunds", 0.1), ("sales", 0.9)])]);

    choose(["refunds", "sales"])
        .decide("Where should this go?", json!({"subject": "Upgrade", "body": "Need more seats."}))
        .await
        .unwrap();

    Classification::assert_classified(|prompt: &ClassificationPrompt| prompt.contains("Need more seats."));
}

#[laravel::test(app = common::create)]
async fn the_macro_passes_through_provider_options(_app: Application) {
    Classification::fake(());

    choose(["refunds", "sales"])
        .decide("Where should this go?", "Some text.")
        .provider(Lab::TypeSafe)
        .model("custom-model")
        .timeout(45)
        .await
        .unwrap();

    Classification::assert_classified(|prompt: &ClassificationPrompt| prompt.model == "custom-model" && prompt.timeout == 45);
}

#[laravel::test(app = common::create)]
async fn items_without_a_resolvable_name_require_a_by_field_or_closure(_app: Application) {
    Classification::fake(());

    let result = choose([json!({"name": "Support"}), json!({"name": "Billing"})]).decide("Which?", "Text.").await;

    assert!(invalid(result).contains("Unable to determine an option name"));
}

#[laravel::test(app = common::create)]
async fn items_resolving_to_the_same_name_are_rejected(_app: Application) {
    Classification::fake(());

    let result = choose([json!({"name": "Support"}), json!({"name": "Support"})]).by_field("name").decide("Which?", "Text.").await;

    assert_eq!(invalid(result), "Multiple items resolve to the option name [Support].");
}

#[laravel::test(app = common::create)]
async fn at_least_two_items_are_required(_app: Application) {
    Classification::fake(());

    let result = choose(["refunds"]).decide("Which?", "Text.").await;

    assert!(invalid(result).contains("at least two options"));
}
