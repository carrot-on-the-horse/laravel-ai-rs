//! Ported from tests/Feature/Providers/Ollama/RawResponseTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::AssistantAgent;
use crate::{app, text_response};

#[laravel::test(app = app)]
async fn ollama_text_responses_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with("*", text_response("Hello there"));

    let response = AssistantAgent.prompt("Hi").provider("ollama").await.unwrap();

    assert_eq!(response.raw.as_ref().unwrap().json()["model"], "llama3.1:8b");
}
