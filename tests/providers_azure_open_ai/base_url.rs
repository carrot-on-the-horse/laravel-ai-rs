//! Ported from tests/Feature/Providers/AzureOpenAi/BaseUrlTest.php.

use laravel::http::Method;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};

use crate::helpers::{self, PROVIDER, fake_azure_response};

#[laravel::test(app = helpers::app)]
async fn azure_text_requests_use_the_v1_responses_endpoint(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello from Azure"));

    let response = agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    assert_eq!(response.text, "Hello from Azure");
    http.assert_sent(|request| {
        *request.method() == Method::POST
            && request.url().split('?').next() == Some("https://my-resource.cognitiveservices.azure.com/openai/v1/responses")
    });
}

#[laravel::test(app = helpers::app)]
async fn azure_requests_do_not_include_api_version_query_parameter(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| !request.url().contains("api-version"));
}

#[laravel::test(app = helpers::app)]
async fn azure_requests_use_api_key_header_not_bearer_token(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| request.header("api-key") == Some("test-key") && request.header("Authorization") != Some("Bearer test-key"));
}
