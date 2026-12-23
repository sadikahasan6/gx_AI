# gx_ai

Small local AI server in Zig (CLI + web).

It uses a **separate trained QA model file** (`.model`, binary) built from `src/facts.zig`.

## Build

```sh
zig build
```

## Train model (separate `.model` file)

```sh
./zig-out/bin/gx_ai train --out asset/gx_ai-local.model
```

## Run server (CLI + web)

```sh
./zig-out/bin/gx_ai serve --host 127.0.0.1 --port 8080 --model asset/gx_ai-local.model
```

If `--model` is not given, `serve` tries `asset/gx_ai-local.model` by default. If the file is missing, it trains in memory.

## Endpoints

- `GET /` — web chat page
- `GET /health` — health check
- `GET /v1/models` — model list
- `POST /v1/chat/completions` — OpenAI-compatible chat completion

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
