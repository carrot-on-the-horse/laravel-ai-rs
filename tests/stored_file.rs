//! Ported from tests/Feature/Files/StoredFileTest.php.
//!
//! PHP's `StoredDocument` and `StoredAudio` are documents and audio made `from_storage`; a
//! stored file's mime type comes from its disk, through `resolve_mime_type()`.

mod common;

use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Audio, Document};

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("files", LocalDisk::new(std::env::temp_dir().join("ai-stored-file")));
        })
        .create()
}

#[laravel::test(app = app)]
async fn mime_type_is_null_when_the_disk_cannot_detect_it(_app: Application) {
    laravel::storage::fake("files").unwrap();

    for file in [Document::from_storage("missing.bin", Some("files")), Audio::from_storage("missing.bin", Some("files"))] {
        assert_eq!(file.resolve_mime_type().await, None);
    }
}
