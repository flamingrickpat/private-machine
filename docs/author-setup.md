# Author's recommended settings

This is the local Windows setup I used for the 15-minute Spamuel and Jesse
Minecraft run on 16 December 2026. **Qwen4 ran on the 5090. PPLX v2 ran on
the 3090.** Both APIs listened on loopback. For a first chat, start those
servers and follow [Chat with Spamuel](workflows/jesse-quickstart.md).

## Machine and files

| Component | My installation |
| --- | --- |
| Host | Windows 11 Home build 26300, Ryzen 9 5950X, 128 GiB RAM |
| NVIDIA | Driver 616.56, CUDA Toolkit 13.4 under `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4` |
| GPU 0 | GeForce RTX 5090, 32 GiB |
| GPU 1 | GeForce RTX 3090, 24 GiB |
| PM | `C:\source\pm\private-machine`, uv 0.11.21, Python 3.12.13, `uv.lock` |
| Chat runtime | [Basalt v0.7.2 Windows x64](https://github.com/jesdga95/basalt/releases/tag/v0.7.2), helper Python 3.14.5 |
| Chat weights | `Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt` |
| Embedding runtime | `perplexity_embeddings.py`, Python 3.14.9, CUDA, BF16 |
| Embedding weights | `perplexity-ai/pplx-embed-v2-context-0.6b`, revision `91073e9a1fa6f797033647ee7acc6ff27aad77fb`, `model-00001-of-00001.safetensors` and `contextual_head.safetensors` |

The GGUFs also on disk were `pplx-embed-v2-context-0.6b-F16.gguf` and
`pplx-embed-v2-context-0.6b-Q8_0.gguf`. Both were idle during this run.

## Rebuild on Windows

Install Git, uv, the NVIDIA driver and CUDA. Run `nvidia-smi` to check GPU
order before starting either server. The two PowerShell launchers, the CUDA
embedding server and both Python package lists are in
`examples/author-setup/` in this checkout. Weights and executables are external.

On a clean machine, put the Basalt executable and its distribution files under
`C:\source\basalt-qwen4\basalt-v0.7.2-windows-x64\`. Check that the executable
is in `bin\basalt.exe`. The current PM checkout requires Python 3.13 or newer.
uv installs `polycog-cognition` from PyPI alongside PM.
From the PM checkout, prepare the three environments.

```powershell
uv sync --locked
$bundle = Resolve-Path .\examples\author-setup
$ai = 'C:\source\ai'
$helper = 'C:\source\basalt\.venv'
$encoder = Join-Path $env:LOCALAPPDATA 'pplx-embed-v2-cuda'
New-Item -ItemType Directory -Force $ai | Out-Null
Copy-Item "$bundle\*.ps1","$bundle\perplexity_embeddings.py" -Destination $ai
uv venv --python 3.14.5 $helper
uv pip install --python "$helper\Scripts\python.exe" -r "$bundle\requirements-basalt.txt"
uv venv --python 3.14.9 $encoder
uv pip install --python "$encoder\Scripts\python.exe" --index https://download.pytorch.org/whl/cu130 -r "$bundle\requirements-pplx.txt"
if (-not (Test-Path config.yaml)) { Copy-Item config.yaml.example config.yaml }
```

Place the `.basalt` file beside the scripts in `C:\source\ai`. On first
launch the embedding server loads the pinned checkpoint and its model code
from Hugging Face with `trust_remote_code=True`. It uses Torch 2.13.0+cu130,
Torchvision 0.28.0+cu130, Transformers 5.15.0, triton-windows 3.9.0.post30
and fla-core 0.6.1. Leave both terminals running.

**Terminal one** runs chat.

```powershell
& C:\source\ai\start_qwen4_basalt.ps1
```

**Terminal two** runs embeddings. The script selects physical GPU 1 by UUID.
The Python process sees that GPU as device 0.

```powershell
& C:\source\ai\start_emb_perplexity.ps1
```

## Chat and sampler

The launcher's defaults reproduce my server command line. The four active
slots handle concurrent generations. The 16 conversation cache entries
let the server reuse long prefixes between calls.

| Setting | Value |
| --- | --- |
| Endpoint and model | `http://127.0.0.1:8080/v1`, `qwen` |
| Context and slots | `--max-context 131072 --max-running 4 --fit-max-tokens` |
| Memory | `--gpu 0 --kv int8 --no-kv-pool --vram-reserve-mib 1536` |
| Prefill and offload | `--prefill 4096 --ple-io ram --expert-cache 10240` |
| Drafting and multimodal | `--drafter dflash2 --vision dynamic --reasoning-effort low` |
| Sampling | `--temperature 0.7 --top-p 0.95 --top-k 20 --min-p 0 --repetition-penalty 1` |
| Prefix cache | 16,384 MiB, 16 entries, minimum 16,384 tokens, `value` eviction |

These are server defaults. PM can specify sampling and reasoning per call.
Both chat presets cap ordinary work at 98,000 tokens, use an input fraction
of 0.85 and allow 8,192 completion tokens. `require_reasoning: false` lets a
role disable thinking. The endpoint still needs to support reasoning.
PM allows ten validation attempts and can disable thinking after four attempts.

## Embeddings and first checks

`http://127.0.0.1:8081/v1/embeddings` serves `pplx-embed-v2-context-0.6b`.
It accepts 32,768 tokens per input and returns 1,024 dimensions. PM allows
eight concurrent requests. The server batches up to 32 text rows with a
padded batch target of 8,192 tokens. A longer document runs by itself.
For images it accepts inline `image_url` data URLs in the document content.
It pools each input separately, applies the checkpoint's signed int8 transform
and normalizes each vector to unit length.

In a third PowerShell window, from the PM checkout, run these checks.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/models
Invoke-RestMethod http://127.0.0.1:8081/v1/models
.\.venv\Scripts\python.exe dev/tools/embedding_probe.py --config config.yaml --images
```

Check the model IDs and wait for `PASS`. On this setup the five-sentence
probe gave 0.555 mean similarity for unrelated sentences and 0.832 for the
paraphrase. Identical vectors for every input can make a whole run useless.
The image check requires different embeddings for two color swatches. Also
verify chat vision by opening a prompt and its provider request for an image in the
[memory debugger](workflows/inspect-spamuel.md).

## The 15-minute run

`config.yaml.simulation_example` is a byte-for-byte copy of the archived attempt's
`model-config.yaml` from `skills-1216-jesse-spamuel-minecraft`. Its SHA-256 is
`826e3bdac9ec2fef461ff24c7a8ca0d4df365f179fd53759a3c9c0ed642f1d88`.
The config contains my absolute log and cache paths. Use `config.yaml.example`
on another PC. Both point to the local servers with empty API keys, profiling
and prompt logging enabled, and completion caching off. The archive's separate
262,144/65,536 optimizer limits were unused. The portable example keeps
optimization within the 128K server window.

For the closest repeat, follow [Minecraft setup](workflows/simulation-minecraft-server.md)
and [the solo scenario](workflows/simulation-jesse-spamuel-minecraft.md).
In `config_simulation.yaml` keep your server and MCP installation paths and set
these fields.

```yaml
model_config_path: config.yaml
base_checkpoint: null
time_multiplier: 5
open_ended_minecraft: true
```

- Start from the synthetic canon with no adopted recipes. Jesse texts from
  her phone. Spamuel is the sole player, `spamuel_solo`. The world used
  seed `8860404904505513277`, Fabric 1.19.4 and Agentic Babymode 0.7.0
  with sleepiness and nutrition disabled and regeneration enabled.
- The simulation supplies a fresh Minecraft MCP URL at launch. This explains
  `minecraft: null` in the saved config. The test bound the game and MCP to
  loopback. The standard launcher can expose them to the LAN.
- The test requested **high** reasoning for input triage alone. This was
  a run-local change to `GenerationSettings` in
  `workflows/input_triage/compiler.py`. To repeat it in a separate checkout,
  add `reasoning_effort="high"` alongside `enable_thinking=True` there before
  launch. All other calls retained their normal settings.
- Time 15 real minutes from the running state, excluding server startup.
  The original supervisor stopped the run and its world. The standard
  open-ended scenario has no 15-minute deadline. Stop it yourself and
  wait for shutdown.

The capture used PM `89ad32df39c0200250547161d6634bec9963a9aa`,
pm-coder 0.11.0 (`d930c751`), pm-workflows 0.8.0 (`7aca38d2`) and
pm-minecraft `4019f3e`. For ordinary play, use the current `uv.lock`.
The lock advanced after this run. Sampling, scheduling and a fresh world's
events can give a different conversation even with the same setup.
