# Laravel AI → Laravel for Rust: test-first port

Source: [laravel/ai](https://github.com/laravel/ai) (PHP, ~530 source files).
Target: a Laravel for Rust package (`laravel-rust` 0.1.x, Rust 1.99+), installed in an app with
`providers.add(AiServiceProvider)`.

## How "test first" works here

1. `tools/spec.py extract <laravel-ai checkout>` lists every PHP Pest test in `spec/php-tests.tsv`
   (3,210 tests) with the Rust file and fn name that will cover it.
2. Each phase ports a slice of PHP tests to Rust **first** (same names, same fixtures, same request
   payloads), they fail, then the code is written until they pass.
3. `tools/spec.py status` reports covered / total per area, so progress is measurable against the PHP suite.

Provider tests in PHP use `Http::fake()`; the port uses `laravel::http::client` everywhere so the
framework's `client::fake()` (JSON, sequences, SSE streams, request assertions) plays the same role.
`tests/harness.rs` proves this works inside a package.

## Inventory (PHP tests)

| Area | Tests | Notes |
| --- | ---: | --- |
| Unit (schema, gateway, streaming, tools, files, responses) | 534 | Pure logic, ports first |
| Feature: fakes (`Agent::fake`, embeddings, image, audio, transcription, reranking, files, stores) | ~300 | Defines the public API apps test against |
| Feature: agent runtime (tools, middleware, events, failover, approvals, conversations, broadcasting, Vercel/UI stream protocols) | ~600 | |
| Providers (HTTP-faked request/response mapping) | 1,690 | 19 providers: OpenAI 233, Gemini 240, Anthropic 181, OpenRouter 180, Mistral 103, AzureOpenAI 98, Xai 88, Groq 84, Cohere 81, Ollama 78, OpenAI-compatible 71, DeepSeek 63, Bedrock 45, VoyageAI 38, ElevenLabs 34, OpenResponses 29, Jina 27, LaravelCloud 16 |
| Integration (live API keys) | 70 | Ported last, run only with keys |

## Phases

0. **Scaffold** (done): crate, test harness, spec manifest.
1. **Core types + fakes**: schema/JSON-schema builder, messages, responses, usage, tool definitions,
   `Ai` facade fakes and assertions. Unit tests + `*FakeTest` feature tests.
2. **Agent runtime**: prompt → gateway → tool loop, structured output, middleware, events,
   provider options, failover, streaming events.
3. **Providers**, in the order your app needs them (default: OpenAI, Anthropic, Gemini, then the rest).
4. **App integration**: conversation memory (DB migrations), queued prompts, broadcasting,
   Vercel/UI-message stream responses, tool approvals.
5. **Later / optional**: `make:agent` stubs, MCP tools (needs a Rust Laravel MCP), Bedrock (AWS SDK),
   live integration suite.

## Open questions

- Which providers and features does your app use? That reorders phases 2 to 4.
- Where should the repo live (GitHub org/name)? Nothing is pushed until you say.
- Crate name: `laravel-ai` is taken on crates.io by a community port (rivervo, 0.1.0 published
  2026-12-02, 3 providers, ~5 tests). Working name here: `laravel-ai-rs`.
