//! Ported from tests/Feature/Providers/OpenAi/RawResponseTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::AssistantAgent;
use crate::common::openai::{self, fake_response};

#[laravel::test(app = openai::app)]
async fn openai_text_responses_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with("api.openai.com/*", fake_response("Hello there"));

    let response = AssistantAgent.prompt("Hi").provider("openai").await.unwrap();

    let raw = response.raw.as_ref().expect("the raw response is kept");
    assert_eq!(raw.json()["id"], "resp_123");
}
