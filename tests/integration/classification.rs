//! Ported from tests/Integration/ClassificationTest.php.

use crate::live::{self, CLASSIFICATION_PROVIDERS};
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::Classification;
use laravel_ai_rs::classification::Question;
use laravel_ai_rs::events::{Classified, Classifying};
use laravel_ai_rs::files::Image;
use serde_json::json;

fn image(file: &str) -> laravel_ai_rs::files::File {
    Image::from_path(live::fixture(&format!("images/{file}")))
}

fn colors() -> serde_json::Value {
    json!({"red": null, "green": null, "blue": null})
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn states_can_be_classified(_app: Application) {
    for case in live::providers(CLASSIFICATION_PROVIDERS) {
        case.announce();
        let events = event::fake();

        let response = Classification::of(
            "I've been trying to connect my Stripe account for 3 days and it keeps failing. I'm losing sales. Please help ASAP.",
        )
        .questions([
            ("is_urgent", Question::boolean("Does this message convey urgency?")),
            (
                "department",
                Question::choice(
                    "Which team should handle this?",
                    json!({
                        "billing": "Payments, invoicing, refunds",
                        "technical": "Bugs, outages, integrations",
                        "sales": "Pricing, plans, upgrades",
                    }),
                )
                .unwrap(),
            ),
            (
                "frustration",
                Question::score("How frustrated is the customer?", json!(["Calm, stating facts", "Frustrated but civil", "Very angry"])).unwrap(),
            ),
        ])
        .provider(case.provider)
        .classify()
        .await
        .unwrap();

        let department = response.choice("department").unwrap();
        assert!(response.boolean("is_urgent").unwrap().is_true(0.5));
        assert_eq!(department.choice, "technical");
        assert_eq!((department.probabilities.values().sum::<f64>() * 10.0).round() / 10.0, 1.0);
        assert!(response.score("frustration").unwrap().score > 0.5);
        assert!(response.usage.input_tokens > 0);
        assert_eq!(response.meta.provider.as_deref(), Some(case.provider));
        events.assert_dispatched::<Classifying>();
        events.assert_dispatched::<Classified>();
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn boolean_criteria_may_be_given_as_arrays(_app: Application) {
    for case in live::providers(CLASSIFICATION_PROVIDERS) {
        for (state, urgent) in [
            ("I was charged twice for my order and now I cannot check out at all.", true),
            ("Out of curiosity, do you offer gift wrapping?", false),
        ] {
            case.announce();
            let criteria = json!({
                "true": ["Money was lost.", "The customer is blocked."],
                "false": ["A question only.", "Nothing is broken."],
            });

            let response = Classification::of(state)
                .question("is_urgent", Question::boolean_with("Is this urgent?", criteria).unwrap())
                .provider(case.provider)
                .classify()
                .await
                .unwrap();

            assert_eq!(response.boolean("is_urgent").unwrap().is_true(0.5), urgent, "{state}");
        }
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn images_can_be_classified_alongside_the_state(_app: Application) {
    for case in live::providers(CLASSIFICATION_PROVIDERS) {
        for (file, color) in [("red.png", "red"), ("blue.jpg", "blue")] {
            case.announce();

            let response = Classification::of("A product photo uploaded by a customer.")
                .attachments([image(file)])
                .questions([
                    ("is_red", Question::boolean("Is the background of the image red?")),
                    ("color", Question::choice("What color is the background of the image?", colors()).unwrap()),
                ])
                .provider(case.provider)
                .classify()
                .await
                .unwrap();

            assert_eq!(response.boolean("is_red").unwrap().is_true(0.5), color == "red", "{file}");
            assert_eq!(response.choice("color").unwrap().choice, color, "{file}");
        }
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn named_images_can_be_referred_to_by_name(_app: Application) {
    for case in live::providers(CLASSIFICATION_PROVIDERS) {
        case.announce();

        let response = Classification::of("Two product photos uploaded by a customer.")
            .attachment_named("front", image("red.png"))
            .attachment_named("back", image("blue.jpg"))
            .questions([
                ("front_color", Question::choice("What color is the background of `front`?", colors()).unwrap()),
                ("back_color", Question::choice("What color is the background of `back`?", colors()).unwrap()),
            ])
            .provider(case.provider)
            .classify()
            .await
            .unwrap();

        assert_eq!(response.choice("front_color").unwrap().choice, "red");
        assert_eq!(response.choice("back_color").unwrap().choice, "blue");
    }
}
