# G(x) AI

G(x) AI is a small local AI server in Zig (CLI + web) with zero external dependencies.

It uses compact binary `.model` files (sparse `gx_ai-qa-v5` for QA retrieval, `GXLMv2` `f32` for the optional transformer LM).

## Build

```sh
zig build -Doptimize=ReleaseFast
```

## Quick Start

```sh
# Create .env, data/<name>.json, and models/
./zig-out/bin/gx_ai init my_bot

# Train compact QA model (.json, .jsonl, .txt, or .csv supported)
./zig-out/bin/gx_ai train-qa --data data --out asset/gx_ai-local.model

# Run server (CLI + web UI)
./zig-out/bin/gx_ai serve --host 127.0.0.1 --port 8080 --qa-model asset/gx_ai-local.model
```

If `--qa-model` is not given, `serve` tries `asset/gx_ai-local.model` by default. If the file is missing, it trains in memory.

## Commands

- `gx_ai init [name]` — create `.env`, sample `data/<name>.json`, and `models/`
- `gx_ai train-qa [--data <file-or-dir>] [--base <model.model>] [--out <model.model>] [--log <path>]` — train QA model from `.json`, `.jsonl`, `.txt`, or `.csv`; `--base` merges an existing QA bundle for incremental updates (new data wins on conflicts). Writes `<out>.manifest.json`.
- `gx_ai serve [--host IP] [--port PORT] [--qa-model PATH] [--data DIR] [--docs DIR] [--lm-model PATH] [--lm-tok PATH] [--lm-octal] [--lm-float] [--lm-trinary] [--lm-mixed] [--trinary-text] [--history PATH] [--log <path>]` — start HTTP server & web chat UI
- `gx_ai train-lm [options]` — train/run the scratch transformer LM (supports `--corpus`, `--bpe`, `--byte`, `--vocab`, `--steps`, `--accum`, `--threads`, `--schedule`, `--warmup`, `--save`, `--load`, `--tok`, `--log`, `--compact`, `--mixed-compact`, `--octal`, `--octal-train`, `--float`, `--trinary`, `--trinary-train`, `--binary`, `--binary-train`, `--mixed`, `--mixed-train`, `--save-every`, `--val`, `--eval-every`, `--eval-batches`, `--prompt`, `--gen`, `--temp`, `--context`, `--embed`, `--heads`, `--layers`, `--mlp`, `--lr`, `--grad-clip`, `--no-kv-cache`, `--export-ternary`, `--budget-mb`)
  - New models default to BPE tokenization (`--byte` forces raw 256-byte tokens), learning rate `0.003`, and gradient accumulation `8`.
  - Resuming without `--lr` continues from the checkpoint's saved learning rate (no warmup restart or LR jump); `--lr` explicitly resets it.
  - `--val <path>` prints deterministic held-out loss before training, every `--eval-every` steps, and at the end.
- `gx_ai rlm [options]` — train/run the constant-state recurrent LM prototype (supports `--corpus`, `--save`/`--out`, `--load`, `--prompt`, `--steps`, `--gen`, `--temp`, `--embed`, `--hidden`, `--layers`, `--lr`, `--log`)
- `gx_ai merge --qa <qa.model> --lm <lm.model> [--tok <tok.bin>] --out <combined.model> [--log <path>]` — merge QA, LM, and optional BPE tokenizer into one bundle
- `gx_ai qa-merge --out <merged.model> [--log <path>] <chunk1.model> <chunk2.model> ...` — merge QA model chunks into one QA model (facts and classifier rows are combined; duplicate questions are kept once)
- `gx_ai eval [--qa-model PATH] [--set PATH] [--verbose] [--json] [--min-qa PCT] [--min-fallback PCT] [--log <path>]` — run the golden QA eval set (`eval/golden.json` by default) and report QA accuracy, safe-fallback rate, and regressions. Default model: `asset/gx_ai-local.model`. `--min-qa` / `--min-fallback` make the command exit with code 1 when a rate is below the given percent.
- `gx_ai bench [--qa-model PATH] [--set PATH] [--lm-model PATH] [--lm-tokens N] [--serve-requests N] [--runs N] [--baseline PATH] [--save-baseline] [--max-regression PCT] [--json] [--log <path>]` — run the opt-in benchmark for QA answer latency, LM tokens per second, and serve request latency; each metric is measured `--runs` times (default 5) and the median is reported and compared with the saved baseline JSON (default `bench/baseline.json`). Use `--save-baseline` to create or update the baseline. A slowdown or speed drop beyond `--max-regression` (default 25%) exits with code 1. This command is separate from `zig build test`.
- `gx_ai doctor [--qa-model PATH] [--data PATH] [--docs PATH] [--lm-model PATH] [--host IP] [--port N] [--history PATH] [--log <path>]` — read-only setup check (model/data/docs presence, model load, path writability, non-local bind without `GX_API_TOKEN`, port availability).
- All commands that log to the terminal prefix each line with the UTC date and time (`YYYY-MM-DD HH:MM:SS`). `--log <path>` appends the same lines to a file; it rotates at 10 MB and keeps one backup at `<path>.1` (for example `gx.log.1`).
- `gx_ai version` / `gx_ai upgrade` — print version (from `build.zig.zon`) or upgrade

### LM flags (quick reference)

- `--corpus <path>` / `--val <path>` — training / validation text data
- `--vocab <n>` — BPE vocabulary size (token count)
- `--context <n>` — context window (max tokens seen at once)
- `--embed <n>` — embedding/hidden size (must be divisible by `--heads`)
- `--heads <n>` — attention heads
- `--layers <n>` — transformer layers
- `--mlp <n>` — feed-forward hidden size (often ~4× embed)
- `--steps <n>` — training steps
- `--accum <n>` — gradient accumulation (effective larger batch)
- `--eval-every <n>` — print validation loss every N steps (needs `--val`)
- `--save-every <n>` — checkpoint every N steps
- `--save <path>` / `--load <path>` — save or resume model (`--out`, `-o`, and `--bundle` are aliases for `--save`)
- `--log <path>` — append terminal log lines to this file (rotates at 10 MB, keeps one `.1` backup)
- `--lr <x>` — learning rate (default `0.003`)
- `--grad-clip <x>` — gradient clipping norm (`0` disables)
- `--tok <path>` — save/load a separate BPE tokenizer file
- `--prompt <text>` / `--gen <n>` — generate N tokens from prompt
- `--temp <x>` — sampling temperature
- `--no-kv-cache` — disable the persistent KV cache during generation
- `--compact` / `--mixed-compact` — save inference-only or packed mixed weights
- `--export-ternary <path>` / `--budget-mb <n>` — export ternary weights or limit compact size
- `--threads <n>` — CPU threads (`0` = auto)

## `.env` Configuration

- `GX_HOST` — bind address (default `127.0.0.1`)
- `GX_PORT` — port (default `8080`)
- `GX_MODEL_PATH` — path to `.model` file
- `GX_MODEL_NAME` — display model name for `/v1/models`
- `GX_DATA_DIR` — training data file/directory
- `GX_LM_MODEL` / `GX_LM_TOK` — optional LM model and BPE tokenizer for hybrid mode
- `GX_LM_OCTAL` — run LM dense layers with 8-level octal weights (default on). Set to `0`, `false`, `no`, or `off` to disable. The server flag is `--lm-octal`.
- `GX_LM_FLOAT` — set to `1`, `true`, `yes`, or `on` to use the float LM path instead of the octal base (default off). The server flag is `--lm-float`.
- `GX_LM_TRINARY` — set to `1`, `true`, `yes`, or `on` to run LM dense layers with ternary weights and int8 activations on the vectorized row-major int8 path (default off). The server flag is `--lm-trinary`; it takes precedence over octal.
- `GX_LM_MIXED` — set to `1`, `true`, `yes`, or `on` to run LM dense layers with mixed inference (octal attention/output, trinary MLP). The server flag is `--lm-mixed`.
- `GX_TRINARY_TEXT` — set to `1`, `true`, `yes`, or `on` to add `trinary_content` beside `content`. The server flag is `--trinary-text`; `--lm-trinary` turns it on too.
- `GX_DOCS_DIR` — doc memory dir with `.txt`/`.md` files for grounded retrieval (default `docs`)
- `GX_HISTORY_PATH` — chat history file/directory (default `history/chat.json`)
- `GX_TOP_K` — retrieved facts context count (default `3`)
- `GX_API_TOKEN` — optional Bearer token required on `/v1/*` routes
- `GX_CORS_ORIGIN` — optional `Access-Control-Allow-Origin` header value
- `GX_QA_REPHRASE` — set to `0`, `false`, `no`, or `off` to skip LM rephrasing of QA matches and return the exact QA answer (default on)

## Hybrid mode

Hybrid mode uses the QA model and an optional LM together.

- Without an LM, the QA classifier picks the best stored fact and returns its exact answer. This is the fast path.
- With an LM loaded (`--lm-model` / `GX_LM_MODEL`, or a `merge` bundle), the QA classifier still picks the fact. The server then sends that fact to the LM as grounded context and returns the LM reply. Set `GX_QA_REPHRASE=0` to turn rephrasing off and get the exact QA answer instead.
- If the LM fails or returns empty text, the exact QA answer is returned.
- Rephrased LM replies are not cached. Cached repeats return the exact QA answer.
- Name/personal memory, simple arithmetic, and strong doc matches answer directly without the LM. The web chat stores remembered facts in the history dir (`profile_name.txt`, `profile_memory.txt`, `profile_topic.txt`) and injects them into LM prompts; follow-up pronoun questions are rewritten with the last conversation topic before QA/LM lookup.
- Octal base (default): `gx_ai train-lm` trains and runs the LM dense layers with 8-level octal weights (`-4..3`, per-row max/4 scale) by default. `gx_ai serve` enables octal inference for a loaded LM by default via `--lm-octal` / `GX_LM_OCTAL`. Use `--float` with `gx_ai train-lm`, or `--lm-float` / `GX_LM_FLOAT=1` with `gx_ai serve`, to use the float path instead.
- Octal-aware training: `gx_ai train-lm --corpus notes.txt --octal-train ...` trains dense weights as 8-level octal values in the forward pass with straight-through gradients, while Adam updates full-precision master weights.
- Binary and mixed modes: `--binary` / `--binary-train` use 2-level sign weights with a per-row mean-abs scale. `--mixed` / `--mixed-train` use trinary MLP weights inside octal attention and output layers.
- Trinary opt-in: `gx_ai train-lm --load <model> --trinary ...` or `gx_ai serve --lm-trinary` (or `GX_LM_TRINARY=1` in `.env`) quantizes weight rows to trits and layer input rows to int8, then runs dense layers with a vectorized row-major int8 cache. Trinary takes precedence over the default octal path.
- Trinary-aware training: `gx_ai train-lm --corpus notes.txt --trinary-train ...` trains dense weights as ternary values (per-output-row max/3 threshold) in the forward pass with straight-through gradients, while Adam updates full-precision master weights.
- Trit Text output (GXTT1): a trinary text format where each UTF-8 byte is one 6-trit balanced ternary block (`+` = +1, `0` = 0, `-` = -1, byte value = byte - 128). Use `gx_ai serve --trinary-text` (or `GX_TRINARY_TEXT=1`; `--lm-trinary` turns it on) to add `trinary_content` beside the normal `content`. The finished answer is encoded to trits, then decoded back to UTF-8 for `content`.

## Endpoints

- `GET /` — web chat page
- `GET /health` — health check (process alive)
- `GET /ready` — readiness check (model loaded, ready to serve)
- `GET /metrics` — local-only plaintext request metrics: total requests, counts by status and path, and latency totals in milliseconds. Unknown paths are counted as `other`, and the endpoint never includes headers, query strings, tokens, or file paths.
- `GET /v1/models` — OpenAI-compatible model list
- `POST /v1/chat/completions` — OpenAI-compatible chat completion. Each response includes a `debug` object: `source` (`skill`, `qa`, `doc`, `lm`, or `fallback`), `confidence` (0..1), `latency_ms`, and `tokens_per_second`. `gx_ai eval --verbose` prints the same debug fields for each case, and `gx_ai train-lm` prints a debug line after generation.
- `GET /v1/history`, `POST /v1/history/clear`, `POST /v1/history/delete-message` — chat history API
- `GET /v1/sessions`, `POST /v1/sessions/new`, `POST /v1/sessions/open`, `POST /v1/sessions/delete` — session management API

Example:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is gravity?"}]}'
```

## Test

```sh
zig build test
```

## Benchmark (opt-in)

Run the benchmark separately from tests:

```sh
# Save a baseline once
zig build bench -- --save-baseline

# Compare later runs with the saved baseline
zig build bench
```

The benchmark measures QA answer latency on the golden set, LM generation speed in tokens per second (using a small built-in deterministic LM unless `--lm-model` is given), and localhost serve request latency for `POST /v1/chat/completions`. Each metric runs `--runs` times (default 5) and the median is reported. The default baseline file is `bench/baseline.json`.

## Historical LM Benchmark (0.0.8)

Measured on gx_ai 0.0.8, Intel i5-3230M, CPU only, Zig 0.17.1, ReleaseFast, zero deps.

Model: 831,404 params (vocab 3500 BPE, embed 96, 2 layers, 4 heads, mlp 192, mixed octal/trinary).

- Training: 2,000 steps on ~778K chars of cleaned English text, ~20 min, final loss 7.28.
- Generation: 100 tokens in 7.4 s (~13.5 tok/s).
- Persistent KV cache: enabled by default for generation (`--no-kv-cache` disables it).
- Dense float training kernels are now vectorized (4-wide f64 SIMD) and token-tiled (8-token matmul tiles), with vectorized attention/layer norm, single-pass softmax backward, and raw-corpus release after tokenization. A/B on the 1.1M BPE model around steps 800-900: **~1.6x faster** per training step than the pre-SIMD build with the same loss trajectory.
