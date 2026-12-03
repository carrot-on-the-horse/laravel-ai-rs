//! Ported from tests/Feature/ProviderResourceIdTest.php.
//!
//! Each dataset is a loop over its cases. The OpenAI and Anthropic cases are left out: the Rust
//! port has no OpenAI or Anthropic file gateway and no OpenAI store gateway yet, so those
//! providers refuse file and store operations. The dot segment case runs on Azure instead of
//! OpenAI for the same reason.
//!
//! The HTTP fake answers every request with an empty 200, as PHP's `Http::fake()` does; a
//! gateway that can't parse that answer may fail, so the tests check the request that was sent,
//! not the result.

mod common;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::files::Files;
use laravel_ai_rs::{Error, Stores};

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            for provider in ["openai", "anthropic", "openrouter", "gemini", "azure"] {
                ai.provider_mut(provider).insert("key".into(), "test-key".into());
            }
            ai.provider_mut("azure").insert("url".into(), "https://test-resource.openai.azure.com".into());
        })
        .create()
}

const UNSAFE_IDS: [(&str, &str); 5] = [
    ("../../vector_stores/victim", "..%2F..%2Fvector_stores%2Fvictim"),
    ("abc/def", "abc%2Fdef"),
    ("abc?force=true", "abc%3Fforce%3Dtrue"),
    ("abc#x", "abc%23x"),
    ("abc%2F..", "abc%252F.."),
];

fn fake() -> client::HttpFake {
    client::fake().with("*", client::response().body(""))
}

fn assert_deleted(http: &client::HttpFake, url: &str) {
    let sent: Vec<String> = http.sent().iter().map(|r| format!("{} {}", r.method(), r.url())).collect();
    assert!(sent.iter().any(|request| request == &format!("DELETE {url}")), "expected DELETE {url}, sent {sent:?}");
}

#[laravel::test(app = app)]
async fn file_ids_are_sent_as_a_single_path_segment(_app: Application) {
    let providers = [
        ("azure", "https://test-resource.openai.azure.com/openai/v1/files/"),
        ("openrouter", "https://openrouter.ai/api/v1/files/"),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/files/"),
    ];
    let http = fake();

    for (provider, prefix) in providers {
        for (id, encoded) in UNSAFE_IDS {
            let _ = Files::delete(id).provider(provider).await;

            assert_deleted(&http, &format!("{prefix}{encoded}"));
        }
    }
}

#[laravel::test(app = app)]
async fn store_ids_are_sent_as_a_single_path_segment(_app: Application) {
    let providers = [
        ("azure", "https://test-resource.openai.azure.com/openai/v1/vector_stores/", ""),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/fileSearchStores/", "?force=true"),
    ];
    let http = fake();

    for (provider, prefix, suffix) in providers {
        for (id, encoded) in UNSAFE_IDS {
            let _ = Stores::delete(id).provider(provider).await;

            assert_deleted(&http, &format!("{prefix}{encoded}{suffix}"));
        }
    }
}

#[laravel::test(app = app)]
async fn store_document_ids_are_sent_as_a_single_path_segment(_app: Application) {
    let providers = [
        ("azure", "https://test-resource.openai.azure.com/openai/v1/vector_stores/store123/files/", ""),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/fileSearchStores/store123/documents/", "?force=true"),
    ];
    let http = fake();

    for (provider, prefix, suffix) in providers {
        let instance = AiManager::current().text_provider(provider).unwrap();
        for (id, encoded) in UNSAFE_IDS {
            let _ = instance.store_gateway().unwrap().remove_file(&instance, "store123", id).await;

            assert_deleted(&http, &format!("{prefix}{encoded}{suffix}"));
        }
    }
}

#[laravel::test(app = app)]
async fn gemini_resource_ids_cannot_name_a_different_resource_through_their_prefix(_app: Application) {
    let cases = [
        ("file", "files/../fileSearchStores/victim", "files/..%2FfileSearchStores%2Fvictim"),
        ("store", "fileSearchStores/victim/documents/doc456", "fileSearchStores/victim%2Fdocuments%2Fdoc456?force=true"),
        ("document", "fileSearchStores/victim", "fileSearchStores/store123/documents/fileSearchStores%2Fvictim?force=true"),
        (
            "document",
            "fileSearchStores/other/documents/doc456",
            "fileSearchStores/store123/documents/fileSearchStores%2Fother%2Fdocuments%2Fdoc456?force=true",
        ),
    ];
    let http = fake();
    let gemini = AiManager::current().text_provider("gemini").unwrap();

    for (operation, id, url) in cases {
        match operation {
            "file" => {
                let _ = Files::delete(id).provider("gemini").await;
            }
            "store" => {
                let _ = Stores::delete(id).provider("gemini").await;
            }
            _ => {
                let _ = gemini.store_gateway().unwrap().remove_file(&gemini, "store123", id).await;
            }
        }

        assert_deleted(&http, &format!("https://generativelanguage.googleapis.com/v1beta/{url}"));
    }
}

#[laravel::test(app = app)]
async fn dot_segment_ids_are_rejected_before_a_request_is_sent(_app: Application) {
    let http = fake();

    for id in ["", ".", ".."] {
        let result = Files::delete(id).provider("azure").await;

        assert!(matches!(result, Err(Error::InvalidArgument(_))), "{id:?}: {result:?}");
    }
    assert!(http.sent().is_empty());
}
