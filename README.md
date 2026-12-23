# llamaR

R interface to [llama.cpp](https://github.com/ggml-org/llama.cpp) for running local inference of large language models (LLMs) directly from R.

The package supports GPU acceleration via Vulkan, and automatically falls back to CPU when no GPU is available.

## Key Features

- Load and unload models in GGUF format (`llama_load_model`, `llama_free_model`)
- Create and free contexts (`llama_new_context`, `llama_free_context`)
- [Configure the KV cache](#kv-cache-precision) to reduce memory use and check retrieval accuracy on long prompts
- Tokenization, detokenization and text generation (`llama_tokenize`, `llama_detokenize`, `llama_generate`)
- Streaming (token-by-token) generation (`llama_gen_begin`, `llama_gen_next`, `llama_gen_end`)
- OpenAI-compatible HTTP server for local models (`llama_serve_openai`) — connect OpenCode, ellmer, the `openai` SDK, etc.
- Anthropic Messages API server (`llama_serve_anthropic`) with tool use — run Claude Code against a local model via `ANTHROPIC_BASE_URL`.
- ellmer `Chat` objects backed by local models (`chat_llamar`) — use the ellmer/ragnar toolchain against local inference
- Tool-aware chat layer (`llama_chat_build`, `llama_chat_parse`) — apply a model's template with tool definitions and parse tool calls back out, with lazy-grammar constraining
- Multimodal (vision) inference (`llama_mtmd_load`, `llama_image_load`, `llama_image_eval`) — vision/OCR models via an mmproj projector
- Embedding extraction: single (`llama_embeddings`), batch (`llama_embed_batch`), ragnar-compatible (`embed_llamar`)
- Context and per-sequence state snapshots (`llama_state_get_data`, `llama_state_seq_get_data`) — checkpoint a conversation, or cache a shared prefix and restore it instead of recomputing it
- Hugging Face integration: download and cache models (`llama_hf_download`, `llama_load_model_hf`, etc.)
- Encoder-decoder model support (T5, BART) via `llama_encode`
- Device selection, layer splitting and tensor parallelism across GPUs (`llama_load_model`)
- NUMA optimization (`llama_numa_init`)

## GPU and CPU Support

The package uses [ggmlR](https://github.com/Zabis13/ggmlR) as the low-level backend.
If ggmlR was built with Vulkan support enabled, llamaR automatically uses the GPU for computation.
On systems without a GPU, all code runs on CPU with no additional configuration required.

### How Vulkan linking works

Vulkan support is compiled entirely within ggmlR — llamaR does not compile any Vulkan code itself.
However, since llamaR links against `libggml.a` (from ggmlR) using `--whole-archive`, the Vulkan
symbols (e.g. `vkCmdCopyBuffer`, `vkGetInstanceProcAddr`) need to be resolved at link time.

The llamaR `configure` script handles this automatically:
- **Linux**: checks `pkg-config --exists vulkan` and adds `-lvulkan` to the linker flags
- **Windows**: checks for the `VULKAN_SDK` environment variable and adds `-lvulkan-1`

If Vulkan is not found on the system, the build proceeds without it — the Vulkan backend
in `libggml.a` will simply remain unused, and inference runs on CPU only.

## Performance

Measured on an AMD Ryzen 5 5600 and an AMD RX 9070 with a limit of 50 generated
tokens per run. Speeds are averages over three runs.

| Model | CPU (8 threads, tokens/s) | GPU (Vulkan, tokens/s) | Speedup |
|---|---:|---:|---:|
| Ministral-3-3B-Instruct-2512-Q8_0 | 8.5 | 108.0 | 12.7x |
| Llama-3-8B-Instruct-Q8_0 | 3.5 | 74.1 | 21.11x |
| Qwen3.5-9B-UD-Q6_K_XL | 3.1 | 51.8 | 16.85x |

### GPU decode throughput compared with llama.cpp

On the AMD Radeon RX 9070 (Vulkan), llamaR decoded Qwen3-14B-Q8_0 at
**37.86 tokens/s**, 0.79% below the llama.cpp mean in this benchmark.

| Engine | ggml version | Mean ± SD (tokens/s) |
|---|---|---:|
| llama.cpp 1.2.0-dev (`llama-bench`) | 1.3.0 | 38.16 ± 1.08 |
| llamaR 0.2.7 | 0.27.0 | 37.86 ± 0.88 |

After warm-up, each engine ran two 30-token decode tests (`tg30`) with all
layers on the GPU, flash attention enabled and six CPU threads. The timings
exclude prompt processing and sampling. To repeat the comparison, set `BENCH`
in `inst/scripts/benchmark_vs_llamacpp.R` to your local `llama-bench` executable.

```bash
Rscript inst/scripts/benchmark_vs_llamacpp.R /path/to/Qwen3-14B-Q8_0.gguf
```

### Multi-GPU: single-GPU vs split vs data-parallel

These Vulkan benchmarks compare single-GPU inference, splitting a model across GPUs
and running independent replicas. On Vulkan, `split_mode = "row"` falls back to
layer splitting. The tables show the requested mode. They predate the
[`"tensor"` mode](#backend-and-device-selection) introduced in llamaR 0.2.7.

The first table reports median decode throughput over three runs of 128 tokens
with Qwen2.5-1.5B-Instruct Q4_K_M on two 4-GPU hosts.

- **P100** — 4× Tesla P100-SXM2-16GB
- **V100** — 4× Tesla V100-32GB, 2× Xeon E5-2698 v4, 256 GB RAM

| Strategy | GPUs | `split_mode` | Decode t/s (P100) | Decode t/s (V100) | Notes |
|---|---|---|---:|---:|---|
| Baseline | 1 | `none` | **419.7** | **516.9** | model fits in one card — fastest |
| Pipeline (PP) | 2 | `layer` | 150.4 | 221.5 | layers spread across 2 GPUs |
| Layer split | 2 | `row` | 150.4 | 223.2 | Vulkan fallback |
| Pipeline (PP) | 4 | `layer` | 133.3 | 176.3 | more hops → slower |
| Layer split | 4 | `row` | 130.0 | 176.6 | Vulkan fallback |
| **2 GPUs per replica** | 4 | `row` + 2 replicas | **306** | **446** | two concurrent replicas on {0,1} and {2,3} |
| **DP=4** | 4 | 4 replicas | **975** | **1300** | four single-GPU replicas, run concurrently |

Same model on an **8× Tesla V100-32GB** host (2× Xeon E5-2698 v4, 256 GB RAM), showing the pattern holds as GPU count doubles:

| Strategy | GPUs | `split_mode` | Decode t/s | Notes |
|---|---|---|---:|---|
| Baseline | 1 | `none` | **684.9** | model fits in one card — fastest |
| Pipeline (PP) | 2 | `layer` | 229.7 | layers spread across 2 GPUs |
| Layer split | 2 | `row` | 231.3 | Vulkan fallback |
| Pipeline (PP) | 4 | `layer` | 187.5 | more hops → slower |
| Layer split | 4 | `row` | 191.0 | Vulkan fallback |
| Pipeline (PP) | 8 | `layer` | 142.8 | 8-way split — slowest single-context |
| Layer split | 8 | `row` | 137.1 | Vulkan fallback |
| **2 GPUs per replica** | 8 | `row` + 4 replicas | **897** | four concurrent replicas |
| **DP=8** | 8 | 8 replicas | **2290** | eight single-GPU replicas, run concurrently |

Data parallelism (DP) means running **independent processes**, each with its own model/context on its own GPU(s); throughput is the sum of the concurrent replicas' t/s. Reproduce with `inst/examples/bench_pp_tp_dp.sh <model.gguf>`.

If the model fits on one GPU, independent single-GPU replicas gave the highest
aggregate throughput in these runs. For larger models, start with the default
`split_mode = "layer"`. On Vulkan, transfers between GPUs go through host
memory, so benchmark `"tensor"` on your hardware before choosing a split.

## Installation

### Dependencies

Requires [ggmlR](https://github.com/Zabis13/ggmlR) >= 0.5.4:

```r
# Install ggmlR first
remotes::install_github("Zabis13/ggmlR")

# Then llamaR
remotes::install_github("Zabis13/llamaR")
```

### System Requirements

- R >= 4.1.0
- C++17 compiler
- GNU make

### Full Linux setup (Ubuntu) — install and run Claude Code

End-to-end instructions: R, the Vulkan toolchain, ggmlR/llamaR, Claude Code, a
model, and the Anthropic server. Tested on Ubuntu 22.04 (Jammy) and 24.04
(Noble).

**1. R and the Vulkan runtime:**

```bash
sudo apt install -y r-base
sudo apt install vulkan-tools libvulkan-dev
```

**2. The `glslc` shader compiler** (needed to build ggmlR's Vulkan backend):

```bash
# Ubuntu 24.04 (Noble)
sudo add-apt-repository universe
sudo apt update
sudo apt install glslc
```

```bash
# Ubuntu 22.04 (Jammy) — install the LunarG Vulkan SDK instead
wget -qO- https://packages.lunarg.com/lunarg-signing-key-pub.asc | \
  sudo tee /etc/apt/trusted.gpg.d/lunarg.asc

sudo wget -qO /etc/apt/sources.list.d/lunarg-vulkan-jammy.list \
  https://packages.lunarg.com/vulkan/lunarg-vulkan-jammy.list

sudo apt update
sudo apt install -y vulkan-sdk
```

Verify the GPU is visible to Vulkan:

```bash
vulkaninfo --summary
```

**3. ggmlR** (the tensor backend, built with SIMD):

```bash
sudo Rscript -e 'install.packages("ggmlR", configure.args = "--with-simd")'

Rscript -e 'library(ggmlR)
ggml_vulkan_status()'
```

**4. llamaR** (plus `drogonR` for the HTTP servers):

```bash
sudo Rscript -e 'install.packages("llamaR")'
sudo Rscript -e 'install.packages("drogonR")'
```

Or install the development version from GitHub:

```bash
sudo apt install -y libcurl4-openssl-dev libssl-dev libgit2-dev
sudo Rscript -e 'install.packages("remotes")'
sudo Rscript -e 'remotes::install_github("Zabis13/llamaR")'
sudo Rscript -e 'install.packages("drogonR")'
```

**5. Claude Code:**

```bash
sudo apt install npm
npm install -g @anthropic-ai/claude-code
```

**6. Download a model** from Hugging Face:

```bash
pip install -U "huggingface_hub[cli]"
mkdir -p ~/llm_models

hf download unsloth/Qwen3.5-9B-GGUF \
  Qwen3.5-9B-UD-Q6_K_XL.gguf \
  --local-dir ~/llm_models
```

```
✓ Downloaded
  path: /home/user/llm_models/Qwen3.5-9B-UD-Q6_K_XL.gguf
```

**7. Start the llamaR Anthropic server and run Claude Code.** Start the server:

```bash
Rscript -e "llamaR::llama_serve_anthropic('/home/user/llm_models/Qwen3.5-9B-UD-Q6_K_XL.gguf', port=11435L)"
```

Then, in another shell, point Claude Code at it and launch. Rather than typing
the model name — which silently goes stale the moment you serve a different
GGUF — read it back from the server's `/v1/models` endpoint:

```bash
unset ANTHROPIC_API_KEY
export ANTHROPIC_BASE_URL=http://127.0.0.1:11435
export ANTHROPIC_AUTH_TOKEN=sk-local
export CLAUDE_CODE_SKIP_PREFLIGHT_CHECK=1

# Ask the server which model it actually loaded (sed, so no jq dependency).
MODEL=$(curl -sS --fail --max-time 5 "$ANTHROPIC_BASE_URL/v1/models" \
        | sed -n 's/.*"id":"\([^"]*\)".*/\1/p' | head -n1)

# Guard: with an empty ANTHROPIC_MODEL, Claude Code quietly falls back to the
# billed cloud model instead of your local server.
if [ -z "$MODEL" ]; then
  echo "Server $ANTHROPIC_BASE_URL is not up yet (a large GGUF takes minutes to load)." >&2
else
  export ANTHROPIC_MODEL="$MODEL"
  # Used for cheap side-tasks (session titles); the server holds one model only.
  export ANTHROPIC_SMALL_FAST_MODEL="$MODEL"
  echo "Model from server: $MODEL"
  claude
fi
```

Claude Code never queries the server for the model name on its own — it sends
whatever `ANTHROPIC_MODEL` holds, and the banner shows that value. The server
ignores the incoming `model` field and always answers with the GGUF it loaded,
so the substitution above exists to keep the *client's* view honest.

Or use the bundled launcher, which starts the server, waits for it, and runs
Claude Code in one step:

```bash
SCRIPT=$(Rscript -e "cat(system.file('examples/claude_code_launcher.sh', package='llamaR'))")

N_CTX=32000 N_GPU_LAYERS=-1 \
  bash "$SCRIPT" \
  /home/user/llm_models/Qwen3.5-9B-UD-Q6_K_XL.gguf 11435
```

The launcher defaults to 32,000 tokens. Calling `llama_serve_anthropic()`
directly defaults to 32,768. `N_GPU_LAYERS=-1` requests all layers on
the GPU. Before loading weights, the server checks available VRAM and
reports any shortfall. If memory is tight, reduce the context size (e.g.
`N_CTX=16384`) or offload fewer layers (e.g. `N_GPU_LAYERS=20`).

The launcher defaults to `CTK=q8_0 CTV=q8_0 FA=auto`. To restore the
F16 [KV cache](#kv-cache-precision), set both types explicitly.

```bash
CTK=f16 CTV=f16 bash "$SCRIPT" /path/to/model.gguf
```

The launcher stops its own server process group when Claude Code exits,
you press Ctrl-C, or the terminal sends a hangup signal.

> **Multi-GPU note:** on a host with several GPUs the model is split across all
> of them by default (`split_mode = "layer"`), which can hang on the Vulkan
> backend. If the model fits in a single card's VRAM, pin it to one GPU with
> `SPLIT_MODE=none` (launcher) or `split_mode = "none"`
> (`llama_serve_anthropic()`).

## Quick Start

```r
library(llamaR)

# Load model
model <- llama_load_model("path/to/model.gguf")

# Create context
ctx <- llama_new_context(model, n_ctx = 2048L, n_threads = 8L)

# Generate text
result <- llama_generate(ctx, "Once upon a time", max_new_tokens = 100L)
cat(result)

# Free resources (optional, GC handles this automatically)
llama_free_context(ctx)
llama_free_model(model)
```

### KV cache precision

In llamaR 0.2.8, `llama_new_context()` and `llama_serve_anthropic()` let you
choose the precision of cached attention keys and values independently.
The GGUF model weights stay unchanged.

| R argument | R default | Claude Code variable | Launcher default | Choices |
|---|---|---|---|---|
| `type_k` | `"f16"` | `CTK` | `q8_0` | `"f16"`, `"q8_0"`, `"q4_0"` |
| `type_v` | `"f16"` | `CTV` | `q8_0` | `"f16"`, `"q8_0"`, `"q4_0"` |
| `flash_attn` | `"auto"` | `FA` | `auto` | `"auto"`, `"on"`, `"off"` |

Quantized values require Flash Attention. Use `flash_attn = "on"` on a
supported backend. Tensor parallelism requires F16 for both keys and values.
With `SPLIT_MODE=tensor` or `FA=off`, the launcher defaults both types to F16.
The Anthropic server uses the text model's cache settings in its VRAM estimate.
The separate vision context keeps its defaults.

```r
model <- llama_load_model("path/to/model.gguf")
ctx <- llama_new_context(model, n_ctx = 32000L, type_k = "q8_0",
                         type_v = "q8_0", flash_attn = "on")
llama_context_flash_attn(ctx)$enabled
llama_free_context(ctx)
llama_free_model(model)
```

When creating consecutive contexts on one Linux GPU, you can call
`llama_free_context(ctx, wait_vram = TRUE)` to wait for the driver to
reclaim memory. It checks DRM counters every 50 ms for up to 5 seconds,
allowing a 32 MiB gap from the original free VRAM. A timeout or unavailable
counters trigger a warning. The default call returns immediately.

#### Long-context retrieval check

In a Vulkan (RADV) test, Q8_0 saved 1.37 GiB of KV memory on
`Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf`. Both prompts requested
the same 60 keys from different numbers of records. Each run used a
32,000-token context, Flash Attention
and temperature zero.

| K / V | KV buffer (MiB) | 11,188 input tokens | 21,988 input tokens |
|---|---:|---:|---:|
| F16 / F16 | 3,000.00 | 60/60 | 59/60 |
| Q8_0 / Q8_0 | 1,593.75 | 41/60 | 11/60 |
| F16 / Q8_0 | 2,296.88 | 60/60 | 11/60 |
| Q8_0 / F16 | 2,296.88 | 60/60 | 11/60 |

In a control with the same 21,988 input tokens and `n_ctx = 24576`, F16
scored 59/60 at `n_ubatch = 256` and 11/60 at 512, 128, 64 and 32.
F16 at 32 and Q8_0 at 256 produced identical token sequences. An early
error can change the rest of a generated answer, so these scores alone
cannot isolate the effect of KV quantization.

To repeat the original check on a GPU from the
repository root with llamaR installed, set `MODEL` to the GGUF path.

```bash
MODEL=/path/to/Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf
for rows in 900 1800; do
  KV_SHARED=1 KV_QUALITY=sample KV_MIXED=1 KV_SAMPLE_ROWS="$rows" \
    Rscript inst/examples/check_kv_cache.R "$MODEL"
done
```

The script prints a summary and saves the prompt, token IDs, replies and
per-key CSV files under `~/.local/state/llamaR/`.

## Vignettes

Two guides walk through the package in depth:

- **Getting Started** — loading models, generation, chat templates,
  tokenization, and embeddings.
- **Chat and Agents** — `chat_llamar()`, the OpenAI and Anthropic servers
  (OpenCode / ellmer / Claude Code), tool calling, and retrieval-augmented
  chat with ragnar.

```r
browseVignettes("llamaR")
vignette("getting-started", package = "llamaR")
vignette("chat-and-agents", package = "llamaR")
```

## Downloading Models from Hugging Face

Download GGUF models directly from Hugging Face with automatic caching:

```r
library(llamaR)

# List available GGUF files in a repository
files <- llama_hf_list("TheBloke/Llama-2-7B-GGUF")
print(files)

# Download a specific quantization
path <- llama_hf_download("TheBloke/Llama-2-7B-GGUF", pattern = "*q4_k_m*")

# Or download and load in one step
model <- llama_load_model_hf("TheBloke/Llama-2-7B-GGUF",
                              pattern = "*q4_k_m*",
                              n_gpu_layers = -1L)

# Manage cache
llama_hf_cache_info()
llama_hf_cache_clear()
```

For private repositories, set the `HF_TOKEN` environment variable or pass `token` directly.

## Usage

### Loading Models

```r
# CPU only
model <- llama_load_model("model.gguf")

# With GPU acceleration (all layers)
model <- llama_load_model("model.gguf", n_gpu_layers = -1L)

# Partial GPU offload (first 20 layers)
model <- llama_load_model("model.gguf", n_gpu_layers = 20L)

# Explicit device selection (see llama_backend_devices())
model <- llama_load_model("model.gguf", n_gpu_layers = -1L, devices = "Vulkan0")

# Check GPU availability
if (llama_supports_gpu()) {
  message("GPU available")
}
```

### Model Information

```r
info <- llama_model_info(model)
cat("Model:", info$desc, "\n")
cat("Layers:", info$n_layer, "\n")
cat("Context:", info$n_ctx_train, "\n")
cat("Embedding size:", info$n_embd, "\n")

# Architecture details
cat("RoPE:", info$rope_type, "\n")
cat("SWA window:", info$n_swa, "\n")   # 0 = full-context attention
cat("Hybrid:", info$is_hybrid, "\n")   # attention + recurrent layers

# Sampling parameters the model author recommends, when the GGUF records them
str(llama_model_sampling_meta(model))
```

Vocabulary details:

```r
llama_vocab_get_add_bos(model)      # does the tokenizer prepend BOS?
llama_vocab_get_attr(model, 1L)     # e.g. "control"
llama_vocab_fim_pad(model)          # fill-in-the-middle padding token, or NA
```

### Text Generation

```r
ctx <- llama_new_context(model, n_ctx = 4096L)

# Basic generation
result <- llama_generate(ctx, "The meaning of life is")

# Greedy decoding (deterministic)
result <- llama_generate(ctx, "2 + 2 =", temp = 0)

# Creative output
result <- llama_generate(ctx,
  prompt = "Write a haiku about R:",
  max_new_tokens = 50L,
  temp = 1.0,
  top_p = 0.95,
  top_k = 40L
)
```

### Chat Models

```r
model <- llama_load_model("llama-3.2-instruct.gguf", n_gpu_layers = -1L)
ctx <- llama_new_context(model)

# Get template from model
tmpl <- llama_chat_template(model)

# Build conversation
messages <- list(
  list(role = "system", content = "You are a helpful assistant."),
  list(role = "user", content = "What is R?")
)

# Apply template
prompt <- llama_chat_apply_template(messages, template = tmpl)

# Generate response
response <- llama_generate(ctx, prompt, max_new_tokens = 200L)
cat(response)
```

### Streaming Generation

Pull tokens one at a time instead of waiting for the full result — useful for
live output or feeding a stream. Concatenating every chunk reproduces the
`llama_generate()` result for the same seed.

```r
st <- llama_gen_begin(ctx, "Once upon a time", max_new_tokens = 100L)
repeat {
  chunk <- llama_gen_next(st)   # next piece of text, or NULL when done
  if (is.null(chunk)) break
  cat(chunk)
}
cat(llama_gen_end(st))          # flush any held-back trailing bytes
```

### OpenAI-Compatible Server

Serve a local model over an OpenAI-compatible HTTP API so any OpenAI client can
talk to it. Requires the optional `drogonR` package
(`install.packages("drogonR")`).

```r
# Blocks, serving GET /v1/models and POST /v1/chat/completions
# (both blocking and stream = true). Default port 11434.
llama_serve_openai("model.gguf", port = 11434L)
```

Point any OpenAI client at `http://127.0.0.1:11434/v1`, e.g.:

```bash
curl http://127.0.0.1:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"model","messages":[{"role":"user","content":"Hello"}]}'
```

A runnable example lives at `inst/examples/serve_openai.R`:

```bash
# Just serve:  args are <model.gguf> [port] [n_ctx]
Rscript inst/examples/serve_openai.R model.gguf 11434 16384

# Or self-test both endpoints end-to-end (needs callr + curl):
Rscript inst/examples/serve_openai.R model.gguf --selftest
```

To connect [OpenCode](https://opencode.ai), add an OpenAI-compatible provider in
`opencode.json` (see the one in this repo) pointing `baseURL` at
`http://127.0.0.1:11434/v1`, with the model id matching what `/v1/models`
reports.

### Serving an Anthropic API for Claude Code

`llama_serve_anthropic()` exposes an Anthropic Messages API-compatible endpoint
(`POST /v1/messages`, blocking and streaming, with tool use), so
[Claude Code](https://claude.com/claude-code) can run against a local model.
Also requires the optional `drogonR` package.

```r
# Blocks, serving POST /v1/messages and GET /v1/models. Default port 11435.
# Use a tool-calling-capable model (Qwen, Llama-3.x, Mistral/Mixtral, …).
llama_serve_anthropic("Qwen3.5-9B-UD-Q6_K_XL.gguf", port = 11435L)
```

For hybrid *thinking* models (Qwen3.5, etc.) the server keeps `enable_thinking =
FALSE` by default: otherwise the model can spend its whole token budget inside a
`<think>` block and never reach the answer, leaving Claude Code with an empty
reply. Set `enable_thinking = TRUE` (and raise `max_tokens`) if you want the
reasoning trace.

Then point Claude Code at it with environment variables and launch as usual:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:11435 \
ANTHROPIC_API_KEY=sk-local \
claude
```

`ANTHROPIC_API_KEY` only needs to be non-empty (the server does not check it).
The server validates tool grammars before streaming and returns HTTP 400
if validation fails. It parses model output into `tool_use` blocks and
stops generation if the model gets stuck in a loop.

Run the curl smoke test for blocking responses, tool use and streaming.

```bash
bash inst/examples/serve_anthropic_test.sh model.gguf 11435
```

#### Vision (images) with a second model

Give the server a vision model and its projector to handle images that Claude
Code sends (e.g. screenshots). The server then runs a *caption-then-reason*
pipeline: the vision model (e.g. Qwen2-VL) describes each image — focused on the
user's question — and that description is handed to the main text model, which
reasons over it and answers as usual (with tools and streaming). The user sees
only the text model's reply; set `vision_debug = TRUE` to log captions.

```r
llama_serve_anthropic(
  "Qwen3.5-9B-UD-Q6_K_XL.gguf", port = 11435L,
  vision_model_path = "Qwen2-VL-2B-Instruct-Q8_0.gguf",
  mmproj_path       = "mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf",
  vision_n_ctx      = 8192L)        # small vision context keeps both in VRAM
```

Both models stay loaded; image requests use the vision model for the caption,
everything else stays on the text model. Without `vision_model_path` the server
is text-only and image blocks are dropped. The launcher enables vision when
both files exist. Set `VISION_MODEL` and `MMPROJ` to override the default paths.
`inst/examples/serve_anthropic_vision.R` shows the raw request format plus a
`--selftest` that sends a base64 image over curl (no Claude Code needed).

### Chatting via ellmer

`chat_llamar()` returns an [ellmer](https://ellmer.tidyverse.org/) `Chat`
object backed by a local model, so the whole ellmer / ragnar toolchain works
against local inference. Requires the optional `ellmer` package (and `callr`
when spawning a server).

```r
# Spawn a server for this model and chat with it; the background process is
# tied to the returned object (stop it with chat_llamar_stop(), or let GC).
chat <- chat_llamar(model_path = "model.gguf")
chat$chat("Why is the sky blue?")
chat_llamar_stop(chat)

# Or connect to a server you already started with llama_serve_openai():
chat <- chat_llamar(base_url = "http://127.0.0.1:11434/v1")
chat$chat("Hello!")
```

It wraps `ellmer::chat_vllm()`, talking to the server's
`/v1/chat/completions` endpoint.

### Tokenization

```r
# Text -> tokens
tokens <- llama_tokenize(ctx, "Hello, world!")

# Tokens -> text
text <- llama_detokenize(ctx, tokens)
```

### Embeddings

```r
# Single text embedding
emb1 <- llama_embeddings(ctx, "machine learning")
emb2 <- llama_embeddings(ctx, "artificial intelligence")

# Cosine similarity
similarity <- sum(emb1 * emb2) / (sqrt(sum(emb1^2)) * sqrt(sum(emb2^2)))
cat("Similarity:", similarity, "\n")

# Batch embeddings (matrix output)
ctx <- llama_new_context(model, n_ctx = 512L, embedding = TRUE)
mat <- llama_embed_batch(ctx, c("hello world", "foo bar", "test"))
# mat is a 3 x n_embd matrix
```

### ragnar Integration

Use `embed_llamar()` as an embedding provider for [ragnar](https://ragnar.tidyverse.org/):

```r
library(ragnar)

# Create store with local embedding model
store <- ragnar_store_create(
  "my_store",
  embed = embed_llamar(
    model = "nomic-embed-text-v1.5.Q8_0.gguf",
    n_gpu_layers = -1,
    embedding = TRUE
  )
)

# Insert and retrieve documents as usual
ragnar_store_insert(store, documents)
ragnar_retrieve(store, "search query")
```

### Backend and Device Selection

```r
# List available devices
llama_backend_devices()
#>         name           description  type
#> 1 CPU        CPU (threads: 16)      cpu
#> 2 Vulkan0    NVIDIA GeForce RTX 4090 gpu

# Load model on specific device
model <- llama_load_model("model.gguf", n_gpu_layers = -1, devices = "Vulkan0")

# CPU-only (even if GPU is available)
model <- llama_load_model("model.gguf", devices = "cpu")

# Split layers across two GPUs (default strategy)
model <- llama_load_model("model.gguf", n_gpu_layers = -1,
                          devices = c("Vulkan0", "Vulkan1"))
```

For tensor parallelism, use `split_mode = "tensor"` with a supported model
such as Llama. The selected GPUs share the weights and compute each layer
together. This mode requires flash attention and an unquantized KV cache.

```r
model <- llama_load_model("llama.gguf", devices = c("Vulkan0", "Vulkan1"),
                          split_mode = "tensor")
ctx <- llama_new_context(model, n_ctx = 4096L, flash_attn = "auto")
```

### LoRA Adapters

```r
model <- llama_load_model("base-model.gguf")
ctx <- llama_new_context(model)

# Load and apply adapter
lora <- llama_lora_load(model, "fine-tuned.gguf")
llama_lora_apply(ctx, lora, scale = 1.0)

# Generate with LoRA
result <- llama_generate(ctx, "prompt")

# Remove all LoRA adapters
llama_lora_clear(ctx)

# Read the adapter's metadata
llama_lora_meta(lora)
llama_lora_meta_val(lora, "general.name")
```

### Control Vectors

A control vector steers generation by adding a direction to the residual stream
over a range of layers. Unlike a LoRA it needs no adapter file.

```r
n_embd <- llama_model_info(model)$n_embd

# One direction per layer, laid end to end, for layers 10..20
vec <- rnorm(n_embd * (20 - 10 + 1)) * 0.1
llama_apply_control_vector(ctx, vec, n_embd, il_start = 10L, il_end = 20L)

llama_apply_control_vector(ctx, NULL, n_embd, 10L, 20L)   # clear it again
```

### Saving and Restoring State

```r
# Snapshot the whole context in memory, then rewind to it
snapshot <- llama_state_get_data(ctx)
llama_generate(ctx, "somewhere else", max_new_tokens = 32L)
llama_state_set_data(ctx, snapshot)

# Or work one sequence at a time: cache a long shared prefix once and
# restore it into another sequence rather than decoding it again
ctx <- llama_new_context(model, n_seq_max = 4L)
prefix <- llama_state_seq_get_data(ctx, seq_id = 0L)
llama_state_seq_set_data(ctx, prefix, seq_id = 1L)

# The same state, on disk — the tokens travel with it
toks <- llama_tokenize(ctx, "A long shared prefix")
llama_state_seq_save_file(ctx, "prefix.bin", seq_id = 0L, tokens = toks)
res <- llama_state_seq_load_file(ctx, "prefix.bin", seq_id = 0L)
identical(res$tokens, toks)
```

### Verbosity Control

```r
# Levels: 0 = silent, 1 = errors only, 2 = normal, 3 = verbose
llama_set_verbosity(0)  # Suppress all output
llama_set_verbosity(3)  # Debug mode
```

## Supported Models

Supports all llama.cpp compatible architectures (128, upstream `master`),
including:

- LLaMA 1/2/3
- Mistral / Mixtral
- Qwen / Qwen2 / Qwen3 / **Qwen3.5** (`qwen35` / `qwen35moe`)
- Gemma / Gemma 2 / Gemma 3
- Phi-2 / Phi-3 / Phi-4
- DeepSeek
- Command-R
- Vision/OCR models (via the `mtmd` projector)
- and many more

Models must be in GGUF format. Convert models using llama.cpp tools.

## License

MIT

## Author

Yuri Baramykov

## Links

- [GitHub](https://github.com/Zabis13/llamaR)
- [Bug Reports](https://github.com/Zabis13/llamaR/issues)
- [ggmlR](https://github.com/Zabis13/ggmlR) - tensor operations dependency
- [llama.cpp](https://github.com/ggml-org/llama.cpp) - inference backend
