# gx_ai

A tiny neural network written from scratch in Zig 0.17.1 — no dependencies or API keys.

The example trains a `2-4-1` feed-forward network (2 inputs, 4 hidden neurons, 1 output) on the XOR problem using sigmoid activations, mean-squared-error loss, and backpropagation.

- `src/neural.zig` contains `Network`, a feed-forward network with layer sizes set at runtime and any number of hidden layers. `Network.save(io, path)` and `Network.load(allocator, io, path)` store and restore the weights in a plain text file.
- `src/trainer.zig` contains `Trainer`, `Dataset`, and `OwnedDataset`. The trainer works with any dataset and supports mini-batches via `batch_size` (default 1, one update per example). `Dataset.save(io, path)` writes the data to a binary file; `OwnedDataset.load(allocator, io, path)` reads it back with full size checks and returns a `view()` for training. The file stores a tag, row/width counts, and raw little-endian `f64` bytes.
- `src/main.zig` builds the XOR dataset and runs the training loop.

## Run it

```sh
zig build run
```

Expected output:

```text
Training a 2-4-1 network on XOR...

epoch     1  loss 0.298630
epoch  5000  loss 0.000582
epoch 10000  loss 0.000256
epoch 15000  loss 0.000163
epoch 20000  loss 0.000119
...
  0, 0 -> 0.0056  (want 0)
  0, 1 -> 0.9891  (want 1)
  1, 0 -> 0.9887  (want 1)
  1, 1 -> 0.0141  (want 0)
```

## Run the tests

```sh
zig build test
```

`src/trainer.zig` includes tests that train the network and check all four XOR outputs and all four AND outputs. Other tests check mini-batch XOR training, a network with more than one hidden layer, and saving and loading a trained network.

## Try changing it

- Change the seed in `src/main.zig` to see different initial weights.
- Adjust `learning_rate` or `epochs` in `src/main.zig` to see how training speed and accuracy change.
- Set `trainer.batch_size` in `src/main.zig` (for example `trainer.batch_size = 4;`) to update once per mini-batch instead of once per example.
- Change the layer sizes in `src/main.zig`, e.g. `&.{ 2, 8, 1 }`, to give the network more capacity. You can add more hidden layers, e.g. `&.{ 2, 8, 4, 1 }`.
- Swap the XOR inputs/targets in `src/main.zig` for another small dataset (e.g. AND or OR).
