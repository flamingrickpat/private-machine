# Configure models

The chat model drives dialogue and cognition. The embedding model finds related
memories. Keep the embedding model and dimensions consistent for an existing home.

## Gamma requirements

Use **Qwen4** with 128K context per slot, image input, selectable reasoning,
tool calls and structured output. Four concurrent slots are preferred.
The local default serves `qwen` on `http://127.0.0.1:8080/v1`.

Use **PPLX Embed v2 Context 0.6B** with a 32K input window, text and image
embeddings and 1,024 dimensions. The local model ID is
`pplx-embed-v2-context-0.6b` on `http://127.0.0.1:8081/v1`.
See [the author's recommended settings](author-setup.md) for the actual
Windows launchers and a check for degenerate embeddings.

## Configure the endpoints

1. Copy `config.yaml.example` to `config.yaml`.
2. Set `base_url`, `model`, and `api_key` for both chat presets and embeddings.
3. Set `embedding.dimensions` to the vector size returned by the endpoint.
4. Use `--config` to select another file.

Keep keys and literal MCP headers in the ignored local YAML. Use an empty key
for a local endpoint without authentication.

| Setting | Effect |
| --- | --- |
| `context_window` | Supplies a serving limit when the endpoint cannot report it. |
| `override_context` | Caps the serving limit. |
| `context_input_fraction` | Leaves room for framing and output. |
| `optimizer` | Sets separate chat limits for [ghost studies](subsystems/timeline.md). |
| `inference_io.completion_cache` | Allows completion replay. Simulations request fresh completions. |
| `minecraft` | Selects the body endpoint, timeouts, and lease directory. |
| `tool_call.mcp_servers` | Lists the MCP servers the companion can discover. |

The terminal and console use `config.yaml` in the working directory by default.
Pass `--config PATH` to choose another file. Copy `config.yaml.example` for a new
installation. The two other examples serve different purposes.

- `config_simulation.yaml.example` contains scenario and installation settings for the numbered launchers. Copy it to `config_simulation.yaml`.
- `config.yaml.simulation_example` preserves the [author's model settings](author-setup.md#the-15-minute-run), including absolute paths from that run.

Relative cache, log, lease, and startup script paths start at the YAML file.

## Optimizer limits

The optimizer generates candidate decisions with the companion's normal model, sampler and context budget. It can spend longer on proposal and review work through these settings. OpenRouter uses Qwen for the latter jobs by default, with explicit model overrides in [personal optimization](subsystems/timeline.md#personal-optimization). Credentials, endpoints and the embedding service come from the supplied model configuration.

```yaml
optimizer:
  override_context: 262144
  completion_token_limit: 65536
  require_reasoning: true
  reasoning_effort: null
  max_concurrent_requests: null
```

These are the defaults when the section is absent. Set `optimizer: null` to use the normal chat limits. A null slot count inherits each endpoint's limit. The portable Qwen example reserves two optimizer slots with a 131,072-token context cap and a 32,768-token completion limit. Configure the local server to provide the desired context per slot before starting a study. The override caps the available window and cannot enlarge the server's allocation.

The completion allowance includes reasoning and the final answer. A null reasoning effort leaves the choice to the provider. The local example uses `high` for studies independently of the companion's usual effort. With the larger defaults above, at most 196,608 tokens remain for input before framing and correction reserves. The input fraction can limit this further. A provider with a smaller output ceiling needs a lower completion setting.

## Move an existing setup

Move the credential named by `api_key_env` into `api_key`. Remove
`api_key_env` and replace each `${NAME}` MCP header with its literal value.
Move embedding overrides into `embedding` and the body URL into `minecraft.mcp_url`.
Set cache and log options under `inference_io`.

Never relabel vectors from another model. A matching dimension alone does
not make two embedding spaces compatible. Use a fresh home from the
[synthetic canon](workflows/jesse-quickstart.md) for a clean comparison.
Keep an existing personal home backed up before changing its encoder.

- [Configuration loader][pm.llm.config.load_config]
- [HTTP requests and replay][pm.llm.http_client.JsonClient]
- [Embedding service][pm.memory.embeddings.EmbeddingService]
- [Prompt logs](subsystems/prompt-log.md)
