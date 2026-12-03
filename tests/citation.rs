//! Ported from tests/Unit/Streaming/CitationTest.php.
//!
//! PHP's `Citation::combine()` is `events::combine_citations()`.

use laravel_ai_rs::responses::data::UrlCitation;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::{self, Citation, TextDelta, combine_citations};

fn citation(url: &str, title: Option<&str>) -> StreamEvent {
    Citation { id: events::event_id(), invocation_id: None, message_id: "message-1".into(), citation: UrlCitation::new(url, title), timestamp: events::now() }
        .into()
}

fn text_delta(delta: &str) -> StreamEvent {
    TextDelta { id: events::event_id(), invocation_id: None, message_id: "message-1".into(), delta: delta.into(), timestamp: events::now() }.into()
}

#[test]
fn combine_collects_the_sources_a_run_cited() {
    let citations = combine_citations(&[
        citation("https://laravel.com/docs", Some("Laravel Documentation")),
        citation("https://laravel.com/docs/mcp", Some("Laravel MCP")),
    ]);

    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0].url, "https://laravel.com/docs");
    assert_eq!(citations[0].title.as_deref(), Some("Laravel Documentation"));
}

#[test]
fn combine_keeps_every_mention_the_way_a_generated_response_does() {
    let citations = combine_citations(&[
        citation("https://laravel.com/docs", Some("Laravel Documentation")),
        citation("https://laravel.com/docs/mcp", Some("Laravel MCP")),
        citation("https://laravel.com/docs", Some("Laravel Documentation")),
    ]);

    let urls: Vec<&str> = citations.iter().map(|c| c.url.as_str()).collect();
    assert_eq!(urls, ["https://laravel.com/docs", "https://laravel.com/docs/mcp", "https://laravel.com/docs"]);
}

#[test]
fn combine_ignores_events_that_are_not_citations() {
    let citations = combine_citations(&[text_delta("Laravel MCP ships a server."), citation("https://laravel.com/docs/mcp", None)]);

    assert_eq!(citations.len(), 1);
}

#[test]
fn combine_returns_nothing_when_the_run_cited_nothing() {
    assert!(combine_citations(&[text_delta("It is 12°C.")]).is_empty());
}
