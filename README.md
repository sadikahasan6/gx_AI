# gx_ai

Small local AI server in Zig (CLI + web) with zero external dependencies.

It uses compact binary `.model` files (sparse `gx_ai-qa-v4` for QA retrieval, `GXLMv2` `f32` for the optional transformer LM).

## Build

```sh
zig build -Doptimize=ReleaseFast
```

## Quick Start

```sh
# Create .env, data/<name>.json, and models/
./zig-out/bin/gx_ai init my_bot

# Train compact QA model (.json, .jsonl, .txt, or .csv supported)
./zig-out/bin/gx_ai train --data data --out asset/gx_ai-local.model

# Run server (CLI + web UI)
./zig-out/bin/gx_ai serve --host 127.0.0.1 --port 8080 --model asset/gx_ai-local.model
```

If `--model` is not given, `serve` tries `asset/gx_ai-local.model` by default. If the file is missing, it trains in memory.

## Commands

- `gx_ai init [name]` — create `.env`, sample `data/<name>.json`, and `models/`
- `gx_ai train [--data <file-or-dir>] [--out <model.model>]` — train QA model from `.json`, `.jsonl`, `.txt`, or `.csv`
- `gx_ai serve [--host IP] [--port PORT] [--model PATH] [--data DIR] [--lm-model PATH] [--lm-tok PATH] [--history PATH]` — start HTTP server & web chat UI
- `gx_ai lm [options]` — train/run the scratch transformer LM (supports `--corpus`, `--bpe`, `--vocab`, `--steps`, `--accum`, `--threads`, `--schedule`, `--warmup`, `--save`, `--load`, `--compact`, `--save-every`)
- `gx_ai rlm [options]` — train/run the constant-state recurrent LM prototype (supports `--corpus`, `--save`, `--load`, `--prompt`, `--steps`, `--gen`, `--temp`, `--embed`, `--hidden`, `--layers`, `--lr`)
- `gx_ai merge --qa <qa.model> --lm <lm.model> [--tok <tok.bin>] --out <combined.model>` — merge QA, LM, and optional BPE tokenizer into one bundle
- `gx_ai version` / `gx_ai upgrade` — print version (from `build.zig.zon`) or upgrade

## `.env` Configuration

- `GX_HOST` — bind address (default `127.0.0.1`)
- `GX_PORT` — port (default `8080`)
- `GX_MODEL_PATH` — path to `.model` file
- `GX_MODEL_NAME` — display model name for `/v1/models`
- `GX_DATA_DIR` — training data file/directory
- `GX_LM_MODEL` / `GX_LM_TOK` — optional LM model and BPE tokenizer for hybrid mode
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
- Name memory, simple arithmetic, and strong doc matches answer directly without the LM.

## Endpoints

- `GET /` — web chat page
- `GET /health` — health check
- `GET /v1/models` — OpenAI-compatible model list
- `POST /v1/chat/completions` — OpenAI-compatible chat completion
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
