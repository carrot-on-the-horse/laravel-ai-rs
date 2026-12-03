//! Ported from tests/Unit/Gateway/Concerns/ParsesServerSentEventsTest.php.
//!
//! Skipped: "reads stream byte by byte to prevent event batching" and "yields each event before
//! reading next event's data". Both inject a fake PSR-7 stream into PHP's
//! `parseServerSentEvents()` and watch how it is read. The SDK has no SSE parser of its own:
//! gateways read the events the HTTP client's `StreamedResponse` already parsed, which yields
//! them as they arrive, and offers no stream to inject or reads to observe.
