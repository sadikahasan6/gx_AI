# Sahar (example QA model)

This folder shows how the small **Sahar** QA model was trained for `gx_ai`.

`gx_ai` QA models are compact local retrieval models: training turns question/answer JSON facts into a `.model` file that can be served offline with the built-in web UI and OpenAI-compatible API.

## Files

- `sahar.json` — training facts (question/answer pairs with title/context)

## Train

Build `gx_ai`:

```sh
zig build -Doptimize=ReleaseFast
```

Train the model:

```sh
./zig-out/bin/gx_ai train-qa --data examples/sahar/sahar.json --out asset/sahar.model
```

This reads the JSON facts and writes `asset/sahar.model`.

## Run

Start the local server with the trained model:

```sh
./zig-out/bin/gx_ai serve --host 127.0.0.1 --port 8080 --qa-model asset/sahar.model
```

Then open the web UI:

- http://127.0.0.1:8080/

## Check the result

Health check:

```sh
curl http://127.0.0.1:8080/health
```

Ask a question:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Who are you?"}]}'
```

Example expected answer:

```text
I am Sahar, a small local AI assistant. I run offline on your computer.
```

You can also test in the browser chat UI and try questions like:

- `Hello`
- `Who are you?`
- `What can you do?`
- `What is gx_ai?`

## Notes

- The output `.model` file is binary and ignored by git (`*.model`).
- You can replace `sahar.json` with your own `.json`, `.jsonl`, `.txt`, or `.csv` data and train the same way.
