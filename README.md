# laravel-ai-rs

A Rust port of the [Laravel AI SDK](https://github.com/laravel/ai) for
[Laravel for Rust](https://github.com/laravel/rust-framework) (`laravel-rust` 0.1.x, Rust 1.99+).

It was ported test-first: the PHP package's Pest suite is the specification, and each PHP test has a
Rust test with the same name. `python3 tools/spec.py status` shows how many are covered (3,116 of
3,210; the rest are documented skips for PHP-only behaviour).

## What's included

- **Agents**: instructions, tools, structured output, middleware, events, failover across
  providers, streaming, sub-agents as tools, skills, ad-hoc message history.
- **Conversation memory** in the database (migrations included), titles, failed-turn recording.
- **Tool approvals**: a run pauses on a gated tool call and resumes from the caller's decisions.
- **Queued and broadcast prompts**, and stream responses in the Vercel AI SDK data protocol and AG-UI.
- **Embeddings, images, audio, transcription, reranking, classification, files and vector stores.**
- **Tools**: filesystem tools and MCP tools.
- **Fakes** for every operation (`Agent::fake`, `Embeddings::fake`, ...) with assertions, so your
  app's tests never call a provider.
- **20 provider drivers**: OpenAI, Anthropic, Gemini, Azure OpenAI, Bedrock, Mistral, Groq, xAI,
  DeepSeek, Cohere, Ollama, OpenRouter, OpenAI-compatible, Open Responses, Laravel Cloud, VoyageAI,
  Jina, ElevenLabs, TypeSafe.

## Install

```toml
[dependencies]
laravel-ai-rs = { git = "https://github.com/carrot-on-the-horse/laravel-ai-rs" }
# or pick the database driver used for conversation memory:
# laravel-ai-rs = { git = "...", default-features = false, features = ["database-sqlite"] }
```

Register the service provider and set the provider keys you use (`OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, ...; the same variables as PHP's `config/ai.php`):

```rust
providers.add(laravel_ai_rs::AiServiceProvider);
```

## Usage

```rust
use laravel_ai_rs::{Agent, Promptable};

struct SupportAgent;

impl Agent for SupportAgent {
    fn instructions(&self) -> String {
        "You answer customer questions concisely.".into()
    }
}

let response = SupportAgent.prompt("Where is my order?").provider("anthropic").await?;
println!("{}", response.text);
```

In tests:

```rust
SupportAgent::fake(["It ships tomorrow."]);
let response = SupportAgent.prompt("Where is my order?").await?;
assert_eq!(response.text, "It ships tomorrow.");
```

PHP attributes such as `#[MaxSteps]` or `#[Provider]` become `Agent` trait methods. The test files
under `tests/` (one per PHP test file) are the most complete examples of each feature.

## Differences from the PHP package

- A queued agent must be `Serialize + Deserialize`; `then` / `catch` callbacks run only in the
  process that queued the prompt.
- A broadcast to several channels is sent as one message per channel.
- Retries don't wait out a provider's `Retry-After` delay.
- Collection and string macros (`decide`, `rerank`, `summarize`) are plain functions and builders.
- There are no `make:agent` console commands yet.

## Tests

```sh
cargo test                        # everything, fully faked
python3 tools/spec.py status      # PHP tests covered
```

Live tests against real providers are opt-in; see [docs/live-tests.md](docs/live-tests.md).
How the port was planned and tracked is in [docs/porting.md](docs/porting.md).

## License

MIT, like the original package. See [LICENSE.md](LICENSE.md).
