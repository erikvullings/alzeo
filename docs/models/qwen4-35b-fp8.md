# Qwen4 35B-A3B FP8 on TensorFold on a DGX Spark

Qwen's own FP8 of Qwen4-35B-A3B, `Qwen/Qwen4-35B-A3B-FP8`, with RadixArk's DFlash2 draft, served by TensorFold as
[MiaAI-Lab's recipe](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) builds it, with all but two of that
recipe's settings, which Alzeo changed (recipe by MiaAI-Lab): a window of 524,288 tokens for each of 16 requests at once,
the KV cache in FP8, images in, 20 a request at most (the recipe allowed 50), and Qwen's sampling for each mode,
temperature 1.0, top_p 0.95, top_k 20 with the reasoning, 0.7, 0.8 and 20 without it (the recipe set 0.6 for both).
[The TensorFold lanes](../tensorfold-lanes.md) says why.

## One command

```bash
./switch-model.sh qwen4-35b-fp8
```

The one-line install sets up its unit and its first Load prepares it (61 GB of checkpoint and draft, and the TensorFold
image). `./install.sh --with-qwen4-35b-fp8` installs it at install and proves it. A 128 GB DGX Spark only.

## Measured on our box (ASUS Ascent GX10, 128 GB)

Before the lane had a unit, on 2026-12-07, the same image with the recipe's settings, on the checkpoint as it was before
Qwen's update of its MTP weights that day, the GPU clock capped at 2,000 MHz: ready in 110 s, **54.4 tok/s** greedy on one
stream of prose, **533.9 tok/s** in all at 16 streams, an agent's turns of about 44,500 tokens read back from its prompt
cache whole, 61.2 to 68.6 GiB of the box's memory left at the lowest.

Under the lane's unit: its speed, its prefix cache, the memory it leaves and the real clients are in v1.65.0's notes
(CHANGELOG.md). The lane is in beta: its quality was not measured.

## In the repo

- [docs/tensorfold-lanes.md](../tensorfold-lanes.md), the lanes' page: the engine, the recipe, how to build the image,
  what the unit runs and every measurement
- [docs/qwen4-35b-lane.md](../qwen4-35b-lane.md), the same model in RadixArk's NVFP4 on SGLang
