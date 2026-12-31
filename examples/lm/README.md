# LM training example (gx_ai)

This folder shows how to train the small scratch transformer LM in `gx_ai`.

`gx_ai train-lm` is a zero-dependency Zig language model trainer/runtime with BPE tokenization, checkpoints, validation loss, and CPU-friendly dense kernels.

## Files

- `sample_corpus.txt` — tiny demo corpus (small, so it runs quickly)

## Quick demo

Build:

```sh
zig build -Doptimize=ReleaseFast
```

Train a tiny demo model:

```sh
./zig-out/bin/gx_ai train-lm \
  --corpus examples/lm/sample_corpus.txt \
  --val examples/lm/sample_corpus.txt \
  --float \
  --vocab 512 \
  --context 64 \
  --embed 64 \
  --layers 2 \
  --heads 4 \
  --mlp 128 \
  --steps 200 \
  --accum 4 \
  --eval-every 50 \
  --save-every 50 \
  --save /tmp/gx_lm_demo.model \
  --gen 32
```

What to look for:

- `val loss` should go down over time.
- a checkpoint is saved to `/tmp/gx_lm_demo.model`.
- after training it prints a generated sample.

## Check a saved model

Load the checkpoint and generate text:

```sh
./zig-out/bin/gx_ai train-lm --load /tmp/gx_lm_demo.model --gen 64
```

Resume training from the same checkpoint:

```sh
./zig-out/bin/gx_ai train-lm \
  --load /tmp/gx_lm_demo.model \
  --corpus examples/lm/sample_corpus.txt \
  --val examples/lm/sample_corpus.txt \
  --steps 400 \
  --save /tmp/gx_lm_demo.model
```

## Larger real training run

For a real model, use a larger text corpus (for example Wikipedia/plain-text shards) and a held-out validation file:

```sh
./zig-out/bin/gx_ai train-lm \
  --corpus gx_models/data/wiki_chunks \
  --val gx_models/data/wiki_val/heldout.txt \
  --float \
  --vocab 2048 \
  --context 128 \
  --embed 128 \
  --layers 3 \
  --heads 4 \
  --mlp 512 \
  --steps 5000 \
  --lr 0.001 \
  --warmup 100 \
  --accum 8 \
  --eval-every 100 \
  --save-every 200 \
  --save gx_models/models/lm_bpe2048_float.model \
  --gen 32
```

Notes:

- New models default to **BPE** tokenization (`--byte` forces raw byte tokens).
- `--val` prints deterministic held-out loss before training, periodically, and at the end.
- Resuming without `--lr` continues from the checkpoint's saved learning rate.
- Keep validation data out of the training corpus for a clean measurement.
- Large corpora/models are not tracked in git; generated `.model` files are ignored.
