//! Ported from tests/Feature/Gateway/Concerns/CreatesClientTest.php.
//!
//! PHP reads the pending request's header options; the Rust client keeps its headers private,
//! so the test sends the request to the HTTP fake and reads the headers it was sent with.

mod common;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::concerns::create_client;
use serde_json::json;

#[laravel::test(app = common::create)]
async fn configured_headers_override_defaults_case_insensitively(_app: Application) {
    let http = client::fake().with("*", client::response().body(""));
    let configured = json!({
        "authorization": "Bearer proxy-token",
        "X-Session-Affinity": "discarded",
        "x-session-affinity": "abc-123",
    });

    let request = create_client(
        "https://example.com",
        &[("Authorization", "Bearer provider-key".into()), ("Content-Type", "application/json".into())],
        configured.as_object(),
        None,
    );
    request.get("/").await.unwrap();

    let sent = http.sent();
    let headers = sent[0].headers();
    let values = |name: &str| -> Vec<&str> { headers.get_all(name).iter().map(|v| v.to_str().unwrap()).collect() };
    assert_eq!(values("Authorization"), ["Bearer proxy-token"]);
    assert_eq!(values("Content-Type"), ["application/json"]);
    assert_eq!(values("X-Session-Affinity"), ["abc-123"]);
}
