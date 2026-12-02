//! Ported from tests/Feature/Providers/Gemini/RawResponseTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::AssistantAgent;
use crate::common::gemini::{self, text_response};

#[laravel::test(app = gemini::app)]
async fn gemini_text_responses_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with("generativelanguage.googleapis.com/*", text_response("Hello there"));

    let response = AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    assert_eq!(response.raw.as_ref().expect("the raw response is kept").json()["steps"][0]["content"][0]["text"], "Hello there");
}
