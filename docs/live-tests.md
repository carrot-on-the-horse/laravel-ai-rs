# Live tests

`tests/integration/` holds the PHP package's `tests/Integration` suite: tests that call the real
providers. Every one is `#[ignore]` and also returns early unless `AI_LIVE=1`, so a plain
`cargo test` never touches the network.

## Running them

```sh
AI_LIVE=1 cargo test --test integration -- --ignored --test-threads=1
```

Pick one file or test by name:

```sh
AI_LIVE=1 cargo test --test integration agent:: -- --ignored --test-threads=1
AI_LIVE=1 cargo test --test integration reranking::documents_can_be_reranked -- --ignored --test-threads=1 --nocapture
```

Each PHP dataset row runs in turn inside one Rust test, for every provider that is configured;
`--nocapture` shows which row is running and why a test skipped.

## Variables

| Variable | Purpose |
| --- | --- |
| `AI_LIVE` | `1` runs the live tests. Anything else skips them. |
| `AI_LIVE_GATEWAY_URL` | A Cloudflare AI Gateway, such as `https://gateway.ai.cloudflare.com/v1/<account>/<gateway>`. Providers Cloudflare proxies are called through it. |
| `CF_AIG_TOKEN` | Optional. Sent as `cf-aig-authorization: Bearer <token>` on requests through the gateway. |
| `AI_LIVE_BYOK` | `1` runs gateway providers that have no key here, for keys stored in Cloudflare. |
| `AI_LIVE_PROVIDERS` | Optional comma-separated list, such as `openai,groq`, to run only those providers. |
| `AI_LIVE_EXPENSIVE` | `1` also runs the costlier tests: image generation and the max-effort approval resume. |
| `AI_LIVE_<NAME>_URL` | A provider's base URL, overriding its gateway path. Needed for `azure` and `open-responses`, and for any provider called directly at a non-default URL. |
| `AI_LIVE_<NAME>_MODEL` | Replaces the text model the PHP datasets name for that provider. |

`<NAME>` is the provider's name in capitals with `-` as `_`, such as `OPENAI` or `OPEN_RESPONSES`.

A provider runs when its key is set, or when it goes through the gateway and `AI_LIVE_BYOK=1`.
With stored keys the provider's own key header goes out empty (`Authorization: Bearer ` for the
OpenAI-style APIs) and the gateway is expected to supply the key; if it rejects the request, set
the key variable instead.

### Providers

| Provider | Key | Gateway path | Used by |
| --- | --- | --- | --- |
| `anthropic` | `ANTHROPIC_API_KEY` | `anthropic/v1` | agents, files, tool search, code execution, approvals |
| `azure` | `AZURE_OPENAI_API_KEY` | none: set `AI_LIVE_AZURE_URL` (and `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` if not the defaults) | agents, files, stores, tool search |
| `cohere` | `COHERE_API_KEY` | `cohere/v2` | agents, reasoning, reranking |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek` | agents, reasoning |
| `gemini` | `GEMINI_API_KEY` | `google-ai-studio/v1beta` | agents, audio, files, stores, classification, images |
| `groq` | `GROQ_API_KEY` | `groq` | agents, provider enum, fake isolation |
| `laravel-cloud` | `LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY` | none (direct) | agents, reasoning |
| `mistral` | `MISTRAL_API_KEY` | `mistral/v1` | agents, reasoning |
| `ollama` | `OLLAMA_API_KEY` | none: `AI_LIVE_OLLAMA_URL` or `http://localhost:11434` | agents, reasoning |
| `openai` | `OPENAI_API_KEY` | `openai` | everything OpenAI offers |
| `open-responses` | `OPEN_RESPONSES_API_KEY` | none: set `AI_LIVE_OPEN_RESPONSES_URL` | agents, reasoning |
| `openrouter` | `OPENROUTER_API_KEY` | `openrouter/v1` | agents, audio, files, classification, images, reranking |
| `typesafe` | `TYPESAFE_API_KEY` | none (direct) | classification |
| `voyageai` | `VOYAGEAI_API_KEY` | none (direct) | embeddings, reranking |
| `xai` | `XAI_API_KEY` | `grok/v1` | agents, code execution, images |

The "openai-compatible" agent tests call Gemini's OpenAI-compatible endpoint at Gemini's URL
plus `/openai`, with `GEMINI_API_KEY`.

## Cost

The prompts ask for one-word or one-sentence replies, and each test makes one or two calls per
provider. The models are the PHP datasets' choices. The stores hold two small text files. The
MCP test needs `npx`, and downloads `@modelcontextprotocol/server-everything` on first use.
