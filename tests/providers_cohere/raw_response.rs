//! Ported from tests/Feature/Providers/Cohere/RawResponseTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::AssistantAgent;
use crate::{text, text_app as app};

#[laravel::test(app = app)]
async fn cohere_text_responses_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with("*", text("Hello there"));

    let response = AssistantAgent.prompt("Hi").provider("cohere").await.unwrap();

    assert_eq!(response.raw.as_ref().unwrap().json()["id"], "08067b1d-d35b-427c-a287-d913f35bd6ca");
}
