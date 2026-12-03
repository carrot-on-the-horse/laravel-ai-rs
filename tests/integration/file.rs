//! Ported from tests/Integration/FileTest.php.
//!
//! The local disk is faked, so "can store files from storage paths" writes nothing to the
//! repository. PHP's expected `RuntimeException` and `RequestException` are any error here.

use crate::live::{self, FILE_PROVIDERS};
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::events::{FileDeleted, FileStored, StoringFile};
use laravel_ai_rs::files::{Document, Files};

async fn delete(id: &str, provider: &str) {
    Files::delete(id).provider(provider).await.unwrap();
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_store_files(_app: Application) {
    for case in live::providers(FILE_PROVIDERS) {
        case.announce();
        let events = event::fake();

        let response = Document::from_string("Hello, World!", Some("text/plain")).put().name("hello.txt").provider(case.provider).await.unwrap();

        assert!(!response.id.is_empty());
        events.assert_dispatched::<StoringFile>();
        events.assert_dispatched::<FileStored>();

        delete(&response.id, case.provider).await;

        events.assert_dispatched::<FileDeleted>();
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_store_files_from_local_paths(_app: Application) {
    for case in live::providers(FILE_PROVIDERS) {
        case.announce();

        let response = Document::from_path(live::fixture("document.txt")).put().name("document.txt").provider(case.provider).await.unwrap();

        assert!(!response.id.is_empty());
        delete(&response.id, case.provider).await;
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_store_files_from_storage_paths(_app: Application) {
    for case in live::providers(FILE_PROVIDERS) {
        case.announce();
        let disk = laravel::storage::fake("local").unwrap();
        disk.put("document.txt", "Hello, World!").await.unwrap();

        let response = Document::from_storage("document.txt", Some("local")).put().provider(case.provider).await.unwrap();

        assert!(!response.id.is_empty());
        delete(&response.id, case.provider).await;
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_store_files_from_remote_paths(_app: Application) {
    for case in live::providers(FILE_PROVIDERS) {
        case.announce();

        let stored = Document::from_url("https://raw.githubusercontent.com/laravel/laravel/refs/heads/12.x/README.md")
            .put()
            .provider(case.provider)
            .await
            .unwrap();

        assert!(!stored.id.is_empty());

        let response = Files::get(&stored.id).provider(case.provider).await.unwrap();

        assert!(matches!(response.mime.as_deref(), Some("text/plain" | "text/markdown") | None), "{:?}", response.mime);
        delete(&response.id, case.provider).await;
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn exception_is_thrown_if_stored_file_does_not_exist(_app: Application) {
    for case in live::providers(FILE_PROVIDERS) {
        case.announce();
        let _disk = laravel::storage::fake("local").unwrap();

        let result = Document::from_storage("missing-document.pdf", Some("local")).put().provider(case.provider).await;

        assert!(result.is_err(), "{result:?}");
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_get_files(_app: Application) {
    for case in live::providers(FILE_PROVIDERS) {
        case.announce();
        let stored = Document::from_string("Hello, World!", Some("text/plain")).put().name("hello.txt").provider(case.provider).await.unwrap();

        let response = Files::get(&stored.id).provider(case.provider).await.unwrap();

        // Not every provider returns the MIME type when fetching a file.
        assert_eq!(response.id, stored.id);
        assert!(matches!(response.mime.as_deref(), Some("text/plain") | None), "{:?}", response.mime);
        delete(&response.id, case.provider).await;
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_delete_files(_app: Application) {
    for case in live::providers(FILE_PROVIDERS) {
        case.announce();
        let stored = Document::from_string("Hello, World!", Some("text/plain")).put().name("hello.txt").provider(case.provider).await.unwrap();

        delete(&stored.id, case.provider).await;

        let result = Files::get(&stored.id).provider(case.provider).await;
        assert!(result.is_err(), "{result:?}");
    }
}
