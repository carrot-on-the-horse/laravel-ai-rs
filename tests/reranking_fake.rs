//! Ported from tests/Feature/RerankingFakeTest.php.
//!
//! Not ported: the queued reranking cases, which come with the queue port; the `Collection`
//! macro (Rust has no collection macros); and the non-string document case, which the
//! `Into<String>` bound rules out.

mod common;

use laravel::testing::prelude::*;
use laravel_ai_rs::reranking::{FakeRerankingResponse, PendingReranking, RankedDocument};
use laravel_ai_rs::{Error, Lab, Reranking};

async fn invalid(pending: PendingReranking) -> String {
    Reranking::fake(());
    match pending.rerank("What is Laravel?").await {
        Err(Error::InvalidArgument(message)) => message,
        other => panic!("expected an invalid argument error, got {:?}", other.map(|r| r.results)),
    }
}

#[laravel::test(app = common::create)]
async fn rerank_rejects_empty_document_list(_app: Application) {
    assert_eq!(invalid(Reranking::of(Vec::<String>::new())).await, "At least one document is required to rerank.");
}

#[laravel::test(app = common::create)]
async fn rerank_rejects_empty_collection_of_documents(_app: Application) {
    assert_eq!(invalid(Reranking::of(std::iter::empty::<&str>())).await, "At least one document is required to rerank.");
}

#[laravel::test(app = common::create)]
async fn rerank_rejects_blank_document_strings(_app: Application) {
    assert_eq!(invalid(Reranking::of([""])).await, "Each document to rerank must be a non-blank string (index 0).");
}

#[laravel::test(app = common::create)]
async fn rerank_rejects_whitespace_only_document_strings(_app: Application) {
    assert_eq!(invalid(Reranking::of([" \t\n"])).await, "Each document to rerank must be a non-blank string (index 0).");
}

#[laravel::test(app = common::create)]
async fn can_fake_reranking(_app: Application) {
    Reranking::fake(());

    let response = Reranking::of(["Laravel is a PHP framework", "Python is a programming language", "React is a JavaScript library"])
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(response.len(), 3);
    assert!(response.first().is_some());
}

#[laravel::test(app = common::create)]
async fn can_fake_reranking_with_limit(_app: Application) {
    Reranking::fake(());

    let response = Reranking::of([
        "Laravel is a PHP framework",
        "Python is a programming language",
        "React is a JavaScript library",
        "Vue is a JavaScript framework",
        "Ruby is a programming language",
    ])
    .limit(3)
    .rerank("What is Laravel?")
    .await
    .unwrap();

    assert_eq!(response.len(), 3);
}

#[laravel::test(app = common::create)]
async fn can_fake_reranking_with_custom_response(_app: Application) {
    Reranking::fake(vec![vec![RankedDocument::new(0, "First doc", 0.95), RankedDocument::new(1, "Second doc", 0.75)]]);

    let response = Reranking::of(["First doc", "Second doc"]).rerank("query").await.unwrap();

    assert_eq!(response.len(), 2);
    assert_eq!(response.first().unwrap().score, 0.95);
    assert_eq!(response.first().unwrap().document, "First doc");
}

#[laravel::test(app = common::create)]
async fn can_fake_reranking_with_closure(_app: Application) {
    Reranking::fake(FakeRerankingResponse::using(|prompt| {
        prompt.documents.iter().enumerate().map(|(index, doc)| RankedDocument::new(index, doc.clone(), 1.0 - index as f64 * 0.1)).collect::<Vec<_>>()
    }));

    let response = Reranking::of(["Doc A", "Doc B", "Doc C"]).rerank("test query").await.unwrap();

    assert_eq!(response.len(), 3);
    assert_eq!(response.first().unwrap().score, 1.0);
    assert_eq!(response.first().unwrap().document, "Doc A");
}

#[laravel::test(app = common::create)]
async fn can_assert_reranked(_app: Application) {
    Reranking::fake(());

    Reranking::of(["Laravel is great", "PHP is cool"]).rerank("Laravel").await.unwrap();

    Reranking::assert_reranked(|prompt| prompt.contains("Laravel"));
    Reranking::assert_reranked(|prompt| prompt.documents_contain("Laravel is great"));
}

#[laravel::test(app = common::create)]
async fn can_assert_not_reranked(_app: Application) {
    Reranking::fake(());

    Reranking::of(["Laravel is great"]).rerank("Laravel").await.unwrap();

    Reranking::assert_not_reranked(|prompt| prompt.contains("Python"));
    Reranking::assert_not_reranked(|prompt| prompt.documents_contain("Python is great"));
}

#[laravel::test(app = common::create)]
async fn can_assert_nothing_reranked(_app: Application) {
    Reranking::fake(());

    Reranking::assert_nothing_reranked();
}

#[laravel::test(app = common::create)]
async fn can_prevent_stray_rerankings(_app: Application) {
    Reranking::fake(()).prevent_stray_rerankings();

    let error = Reranking::of(["Doc 1", "Doc 2"]).rerank("query").await.unwrap_err();

    assert!(matches!(error, Error::Runtime(_)), "{error:?}");
}

#[laravel::test(app = common::create)]
async fn fake_reranking_shuffles_documents(_app: Application) {
    Reranking::fake(());
    let documents = ["Doc A", "Doc B", "Doc C", "Doc D", "Doc E"];

    let response = Reranking::of(documents).rerank("query").await.unwrap();

    assert_eq!(response.len(), 5);
    for result in &response {
        assert!(documents.contains(&result.document.as_str()));
        assert_eq!(result.document, documents[result.index]);
    }
}

#[laravel::test(app = common::create)]
async fn can_iterate_over_response(_app: Application) {
    Reranking::fake(());

    let response = Reranking::of(["Doc A", "Doc B"]).rerank("query").await.unwrap();

    let documents: Vec<String> = response.into_iter().map(|r| r.document).collect();
    assert_eq!(documents.len(), 2);
}

#[laravel::test(app = common::create)]
async fn can_get_documents_in_reranked_order(_app: Application) {
    Reranking::fake(vec![vec![RankedDocument::new(1, "Second", 0.9), RankedDocument::new(0, "First", 0.5)]]);

    let response = Reranking::of(["First", "Second"]).rerank("query").await.unwrap();

    assert_eq!(response.documents(), ["Second", "First"]);
}

#[laravel::test(app = common::create)]
async fn rerank_accepts_ai_provider_enum(_app: Application) {
    Reranking::fake(());

    Reranking::of(["Laravel is great", "PHP is cool"]).provider(Lab::Cohere).rerank("Laravel").await.unwrap();

    Reranking::assert_reranked(|prompt| prompt.contains("Laravel") && prompt.provider.name() == "cohere");
}

#[laravel::test(app = common::create)]
async fn prompt_records_limit(_app: Application) {
    Reranking::fake(());

    Reranking::of(["Doc A", "Doc B", "Doc C"]).limit(2).rerank("query").await.unwrap();

    Reranking::assert_reranked(|prompt| prompt.limit == Some(2) && prompt.count() == 3);
}

#[laravel::test(app = common::create)]
async fn prompt_records_timeout(_app: Application) {
    Reranking::fake(());

    Reranking::of(["Doc A"]).timeout(45).rerank("query").await.unwrap();

    Reranking::assert_reranked(|prompt| prompt.timeout == 45);
}
