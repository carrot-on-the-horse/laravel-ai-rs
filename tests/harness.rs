mod common;

use laravel::http::client;
use laravel::testing::prelude::*;
use serde_json::json;

#[laravel::test(app = common::create)]
async fn provider_requests_can_be_faked(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        json!({ "output": [{ "type": "message", "content": [{ "type": "output_text", "text": "Hi" }] }] }),
    );

    let response = client::post("https://api.openai.com/v1/responses")
        .json(json!({ "model": "gpt", "input": "Hello" }))
        .await
        .unwrap();

    assert_eq!(response.json::<serde_json::Value>().unwrap()["output"][0]["content"][0]["text"], "Hi");
    http.assert_sent_count(1);
}
