//! Ported from tests/Integration/RerankingTest.php.
//!
//! Rust has no collection macros, so `rerank_items` does what PHP's `Collection::rerank()`
//! macro does: turn each item into a document (a field, several fields as JSON, or a closure),
//! rerank them, and return the items in the order of the results.

use crate::live::{self, RERANKING_PROVIDERS};
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::Reranking;
use laravel_ai_rs::events::{Reranked, Reranking as RerankingEvent};
use serde_json::{Map, Value, json};

/// PHP's `Collection::rerank()` macro.
async fn rerank_items(items: &[Value], by: impl Fn(&Value) -> String, query: &str, limit: usize, provider: &str) -> Vec<Value> {
    let documents: Vec<String> = items.iter().map(by).collect();
    let response = Reranking::of(documents).limit(limit).provider(provider).rerank(query).await.unwrap();
    response.results.iter().map(|result| items[result.index].clone()).collect()
}

/// PHP's array `$by`: the named fields as a JSON object.
fn fields<'a>(names: &'a [&'a str]) -> impl Fn(&Value) -> String + 'a {
    move |item| Value::Object(names.iter().map(|name| (name.to_string(), item[*name].clone())).collect::<Map<_, _>>()).to_string()
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn documents_can_be_reranked(_app: Application) {
    for case in live::providers(RERANKING_PROVIDERS) {
        case.announce();
        let events = event::fake();

        let response = Reranking::of([
            "Python is a high-level, general-purpose programming language.",
            "Laravel is a PHP web application framework with expressive, elegant syntax.",
            "React is a JavaScript library for building user interfaces.",
        ])
        .provider(case.provider)
        .rerank("What is Laravel?")
        .await
        .unwrap();

        assert_eq!(response.len(), 3);
        assert_eq!(response.meta.provider.as_deref(), Some(case.provider));
        assert!(response.first().unwrap().document.contains("Laravel"));
        events.assert_dispatched::<RerankingEvent>();
        events.assert_dispatched::<Reranked>();
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn documents_can_be_reranked_with_limit(_app: Application) {
    for case in live::providers(RERANKING_PROVIDERS) {
        case.announce();

        let response = Reranking::of([
            "Django is a Python web framework.",
            "Rails is a Ruby web framework.",
            "Laravel is a PHP web application framework.",
            "Express is a Node.js web framework.",
            "Spring is a Java web framework.",
        ])
        .limit(2)
        .provider(case.provider)
        .rerank("PHP frameworks")
        .await
        .unwrap();

        assert_eq!(response.len(), 2);
        assert!(response.results[0].score > response.results[1].score);
        assert!(response.results[0].document.contains("Laravel"));
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn collections_can_be_reranked_using_string_field(_app: Application) {
    for case in live::providers(RERANKING_PROVIDERS) {
        case.announce();
        let items = [
            json!({"id": 1, "content": "Django is a Python web framework."}),
            json!({"id": 2, "content": "Laravel is a PHP web application framework."}),
            json!({"id": 3, "content": "React is a JavaScript library."}),
        ];

        let reranked = rerank_items(&items, |item| live::text(&item["content"]), "PHP frameworks", 2, case.provider).await;

        assert_eq!(reranked.len(), 2);
        assert_eq!(reranked[0]["id"], 2);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn collections_can_be_reranked_using_array_fields(_app: Application) {
    for case in live::providers(RERANKING_PROVIDERS) {
        case.announce();
        let items = [
            json!({"id": 1, "title": "Django Guide", "body": "Learn Python web development."}),
            json!({"id": 2, "title": "Laravel Guide", "body": "Learn PHP web development."}),
            json!({"id": 3, "title": "React Guide", "body": "Learn JavaScript UI development."}),
        ];

        let reranked = rerank_items(&items, fields(&["title", "body"]), "PHP frameworks", 2, case.provider).await;

        assert_eq!(reranked.len(), 2);
        assert_eq!(reranked[0]["id"], 2);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn collections_can_be_reranked_using_closure(_app: Application) {
    for case in live::providers(RERANKING_PROVIDERS) {
        case.announce();
        let items = [
            json!({"id": 1, "title": "Django", "body": "Python web framework."}),
            json!({"id": 2, "title": "Laravel", "body": "PHP web framework."}),
            json!({"id": 3, "title": "React", "body": "JavaScript library."}),
        ];

        let reranked =
            rerank_items(&items, |item| format!("{}: {}", live::text(&item["title"]), live::text(&item["body"])), "PHP frameworks", 2, case.provider).await;

        assert_eq!(reranked.len(), 2);
        assert_eq!(reranked[0]["id"], 2);
    }
}
