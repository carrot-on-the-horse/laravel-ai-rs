//! Ported from tests/Unit/Responses/Data/UrlCitationTest.php.

use laravel_ai_rs::responses::data::UrlCitation;

#[test]
fn url_citation_stores_url_and_title() {
    let citation = UrlCitation::new("https://example.com", Some("Example"));

    assert_eq!(citation.url, "https://example.com");
    assert_eq!(citation.title.as_deref(), Some("Example"));
    assert_eq!(citation.start_index, None);
    assert_eq!(citation.end_index, None);
}

#[test]
fn url_citation_stores_span_indices_when_provided() {
    let citation = UrlCitation { start_index: Some(12), end_index: Some(45), ..UrlCitation::new("https://example.com", Some("Example")) };

    assert_eq!(citation.start_index, Some(12));
    assert_eq!(citation.end_index, Some(45));
}

#[test]
fn url_citation_to_array_returns_all_fields() {
    let citation = UrlCitation { start_index: Some(0), end_index: Some(7), ..UrlCitation::new("https://laravel.com", Some("Laravel")) };

    assert_eq!(serde_json::to_string(&citation).unwrap(), r#"{"url":"https://laravel.com","title":"Laravel","start_index":0,"end_index":7}"#);
}

#[test]
fn url_citation_json_serialize_returns_to_array() {
    assert_eq!(
        serde_json::to_string(&UrlCitation::new("https://google.com", None)).unwrap(),
        r#"{"url":"https://google.com","title":null,"start_index":null,"end_index":null}"#
    );
}
