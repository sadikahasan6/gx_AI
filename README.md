# gx_ai

A tiny neural network written from scratch in Zig 0.17.1 — no dependencies or API keys.

The example trains a `2-4-1` feed-forward network (2 inputs, 4 hidden neurons, 1 output) on the XOR problem using sigmoid activations, mean-squared-error loss, and backpropagation. It is in `src/neural.zig`; `src/main.zig` runs the training loop.

## Run it

```sh
zig build run
```

Expected output:

```text
Training a 2-4-1 network on XOR...

epoch     1  loss 0.289143
epoch  5000  loss 0.000568
...
  0, 0 -> 0.0053  (want 0)
  0, 1 -> 0.9898  (want 1)
  1, 0 -> 0.9888  (want 1)
  1, 1 -> 0.0140  (want 0)
```

## Run the tests

```sh
zig build test
```

`src/neural.zig` includes a test that trains the network and checks all four XOR outputs.

## Try changing it

- Change the seed in `src/main.zig` to see different initial weights.
- Adjust `learning_rate` or `epochs` to see how training speed and accuracy change.
- Change the hidden layer size, e.g. `gx_ai.Network(2, 8, 1)`, to give the network more capacity.
- Swap the XOR inputs/targets in `src/main.zig` for another small dataset (e.g. AND or OR).
