//! Ported from tests/Feature/Providers/DeepSeek/RawResponseTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::AssistantAgent;
use crate::helpers::{self, HOST, fake_response};

#[laravel::test(app = helpers::app)]
async fn deepseek_text_responses_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with(HOST, fake_response("Hello there"));

    let response = AssistantAgent.prompt("Hi").provider("deepseek").await.unwrap();

    assert_eq!(response.raw.as_ref().expect("the raw response is kept").json()["id"], "chatcmpl-deepseek-123");
}
