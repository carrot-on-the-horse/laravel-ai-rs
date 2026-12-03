//! Ported from tests/Feature/NativeStreamResponseTest.php.
//!
//! PHP's `toResponse(request())` is `IntoResponse::into_response()`.

mod common;

use common::agents::AssistantAgent;
use laravel::http::IntoResponse;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

#[laravel::test(app = common::create)]
async fn a_streamed_response_is_sent_with_headers_that_stop_a_proxy_buffering_it(_app: Application) {
    AssistantAgent::fake(["Hello world"]);

    let response = AssistantAgent.stream("Hi").await.unwrap().into_response();

    let header = |name: &str| response.headers().get(name).map(|v| v.to_str().unwrap().to_string()).unwrap_or_default();
    assert!(header("content-type").contains("text/event-stream"));
    assert!(header("cache-control").contains("no-transform"));
    assert!(header("cache-control").contains("no-cache"));
    assert_eq!(header("x-accel-buffering"), "no");
}
