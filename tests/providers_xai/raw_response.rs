//! Ported from tests/Feature/Providers/Xai/RawResponseTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::AssistantAgent;
use crate::helpers::{self, fake_text_response};

#[laravel::test(app = helpers::app)]
async fn xai_text_responses_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with("*", fake_text_response("Hello there"));

    let response = AssistantAgent.prompt("Hi").provider("xai").await.unwrap();

    let raw = response.raw.as_ref().expect("the raw response is kept");
    assert_eq!(raw.json()["id"], "resp_123");
}
