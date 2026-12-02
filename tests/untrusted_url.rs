//! Ported from tests/Feature/Files/UntrustedUrlTest.php.
//!
//! PHP reads the pinned addresses and the size checks off Guzzle's options; here the pins come
//! from `untrusted_url::pins()` and the size checks from the faked response's headers and body.
//! Tests that swap the process-wide resolver hold `RESOLVER` so they don't race each other.

mod common;

use std::sync::Arc;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::Image;
use laravel_ai_rs::files::untrusted_url::{self, resolve_using};
use tokio::sync::Mutex;

static RESOLVER: Mutex<()> = Mutex::const_new(());

fn public_resolver() {
    resolve_using(Some(Arc::new(|_: &str| vec!["93.184.216.34".to_string()])));
}

fn app() -> Application {
    common::create()
}

fn app_with(configure: impl FnOnce(&mut AiConfig) + 'static) -> Application {
    common::configure().with_config(move |config, _| configure(config.section_mut::<AiConfig>())).create()
}

fn small_limit_app() -> Application {
    app_with(|config| config.remote_files.max_size = 1)
}

async fn content(url: &str) -> Result<Vec<u8>, Error> {
    Image::from_url(url).content().await
}

fn assert_invalid(result: Result<Vec<u8>, Error>, message: &str) {
    match result {
        Err(Error::InvalidArgument(m)) => assert!(m.contains(message), "{m}"),
        other => panic!("expected an invalid argument error, got {other:?}"),
    }
}

#[laravel::test(app = app)]
async fn a_remote_file_pointing_at_a_blocked_address_is_never_fetched(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let cases = [
        ("metadata endpoint", "http://169.254.169.254/latest/meta-data/"),
        ("loopback", "http://127.0.0.1:8000/secret"),
        ("private range", "http://10.0.0.5/admin"),
        ("cgnat range", "http://100.64.1.1/"),
        ("localhost", "http://localhost/"),
        ("local suffix", "http://printer.local/"),
        ("trailing dot", "http://localhost./"),
        ("ipv6 loopback", "http://[::1]/"),
        ("ipv4 mapped ipv6", "http://[::ffff:10.0.0.1]/"),
        ("nat64 embedded ipv4", "http://[64:ff9b::a00:1]/"),
        ("local-use nat64", "http://[64:ff9b:1::a00:1]/"),
        ("unique local ipv6", "http://[fd00::1]/"),
        ("unsupported scheme", "ftp://example.com/file"),
    ];
    let http = client::fake();

    for (name, url) in cases {
        assert!(matches!(content(url).await, Err(Error::InvalidArgument(_))), "{name}");
    }

    http.assert_sent_count(0);
}

#[laravel::test(app = app)]
async fn a_hostname_resolving_to_a_private_address_is_blocked(_app: Application) {
    let _guard = RESOLVER.lock().await;
    resolve_using(Some(Arc::new(|_: &str| vec!["93.184.216.34".to_string(), "169.254.169.254".to_string()])));
    let http = client::fake();

    let result = content("https://rebinding.example.com/photo.png").await;
    public_resolver();

    assert!(matches!(result, Err(Error::InvalidArgument(_))));
    http.assert_sent_count(0);
}

#[laravel::test(app = app)]
async fn the_connection_is_pinned_to_the_validated_addresses(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();

    for (url, pin) in [
        ("https://example.com/photo.png", "example.com:443:93.184.216.34"),
        ("https://example.com./photo.png", "example.com.:443:93.184.216.34"),
    ] {
        assert_eq!(untrusted_url::pins(url, &[]).unwrap(), [pin], "{url}");
    }
}

#[laravel::test(app = app)]
async fn a_public_ip_literal_is_fetched_without_pinning(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let _http = client::fake().with("*", client::response().body("bytes"));

    for url in ["http://93.184.216.34/photo.png", "http://[64:ff9b::808:808]/photo.png"] {
        assert_eq!(content(url).await.unwrap(), b"bytes", "{url}");
        assert!(untrusted_url::pins(url, &[]).unwrap().is_empty(), "{url}");
    }
}

fn minio_app() -> Application {
    app_with(|config| config.remote_files.allowed_hosts = vec!["minio".into()])
}

#[laravel::test(app = minio_app)]
async fn an_allowed_host_skips_the_private_address_check(_app: Application) {
    let _guard = RESOLVER.lock().await;
    resolve_using(Some(Arc::new(|_: &str| vec!["172.18.0.2".to_string()])));
    let _http = client::fake().with("minio:9000/*", client::response().body("bytes"));

    let result = content("http://minio:9000/bucket/photo.png").await;
    public_resolver();

    assert_eq!(result.unwrap(), b"bytes");
}

#[laravel::test(app = app)]
async fn a_redirect_to_a_blocked_address_is_not_followed(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let http = client::fake()
        .with("example.com/*", client::response().status(302).header("Location", "http://169.254.169.254/latest/meta-data/"));

    assert!(matches!(content("https://example.com/photo.png").await, Err(Error::InvalidArgument(_))));
    http.assert_sent_count(1);
}

#[laravel::test(app = app)]
async fn a_redirect_to_a_public_address_is_followed(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let http = client::fake()
        .with("example.com/photo.png", client::response().status(301).header("Location", "/moved/photo.png"))
        .with("example.com/moved/*", client::response().body("bytes"));

    assert_eq!(content("https://example.com/photo.png").await.unwrap(), b"bytes");
    http.assert_sent_count(2);
}

#[laravel::test(app = app)]
async fn too_many_redirects_throws(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let http = client::fake().with("example.com/*", client::response().status(302).header("Location", "https://example.com/again"));

    assert_invalid(content("https://example.com/photo.png").await, "redirected too many times");
    http.assert_sent_count(6);
}

#[laravel::test(app = small_limit_app)]
async fn a_body_larger_than_the_size_limit_is_rejected(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let _http = client::fake().with("*", client::response().body("a".repeat(1025)));

    assert_invalid(content("https://example.com/photo.png").await, "exceeds the maximum size of 1 kilobytes");
}

#[laravel::test(app = small_limit_app)]
async fn a_declared_length_larger_than_the_size_limit_is_rejected_before_the_body_is_read(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let _http = client::fake().with("*", client::response().header("Content-Length", "1025").body("bytes"));

    assert_invalid(content("https://example.com/photo.png").await, "exceeds the maximum size of 1 kilobytes");
}

#[laravel::test(app = app)]
async fn the_size_limit_defaults_to_100_megabytes(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let _http = client::fake().with("*", client::response().header("Content-Length", &(100 * 1024 * 1024 + 1).to_string()).body("bytes"));

    assert_invalid(content("https://example.com/photo.png").await, "exceeds the maximum size of 102400 kilobytes");
}

#[laravel::test(app = small_limit_app)]
async fn a_body_within_the_size_limit_is_fetched(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let _http = client::fake().with("*", client::response().header("Content-Length", "1024").body("a".repeat(1024)));

    assert_eq!(content("https://example.com/photo.png").await.unwrap(), "a".repeat(1024).as_bytes());
}

#[laravel::test(app = app)]
async fn a_transport_failure_unrelated_to_the_size_limit_is_rethrown(_app: Application) {
    let _guard = RESOLVER.lock().await;
    public_resolver();
    let _http = client::fake().with("*", client::failed_connection());

    assert!(matches!(content("https://example.com/photo.png").await, Err(Error::Request(_))));
}
