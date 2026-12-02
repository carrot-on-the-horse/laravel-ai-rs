//! PHP's `ParsesServerSentEvents`: decode the JSON `data:` lines of an SSE body.

use laravel::http::client::StreamedResponse;
use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::Value;

use crate::Error;

/// The JSON data of each event, stopping at `[DONE]` and skipping data that is not JSON.
pub(crate) fn json_events(response: StreamedResponse) -> BoxStream<'static, Result<Value, Error>> {
    try_stream! {
        let mut events = response.events();
        while let Some(event) = events.try_next().await.map_err(Error::Request)? {
            let data = event.data().trim().to_string();
            if data == "[DONE]" {
                break;
            }
            if let Ok(value) = serde_json::from_str::<Value>(&data)
                && !value.is_null() {
                    yield value;
                }
        }
    }
    .boxed()
}
