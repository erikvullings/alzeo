# Cyber-Frost 35B FP8 on TensorFold on a DGX Spark

Blackfrost AI's `Cyber-Frost-35B-FP8`, a modification of Qwen4-35B-A3B, with its own DFlash2 draft and Qwen's tokenizer
and chat template of Qwen4-35B-A3B-FP8, served by TensorFold as the Qwen4 35B-A3B FP8 lane is
([MiaAI-Lab's recipe](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark), recipe by MiaAI-Lab, two settings changed by
Alzeo: temperature 1.0, its card's, and 20 images a request at most).

**A variant, never a box's default.** Its card publishes it for authorized cybersecurity research, defensive
engineering, vulnerability analysis and red and purple team work, with its refusals reduced on purpose, its release
red-line holdout waived by its operator, and asks to deploy it with application-level policy controls where strict
organizational guardrails are required: [docs/tensorfold-lanes.md](../tensorfold-lanes.md#cyber-frost-35b-fp8-what-its-card-says)
gives the card's figures.

## One command

```bash
./switch-model.sh cyber-frost-35b
```

The one-line install sets up its unit and its first Load prepares it (62 GB of checkpoint, draft and Qwen's tokenizer,
and the TensorFold image). `./install.sh --with-cyber-frost-35b` installs it at install and proves it. A 128 GB DGX
Spark only.

## Measured on our box (ASUS Ascent GX10, 128 GB)

Before the lane had a unit, on 2026-12-07, the same image with the recipe's settings at the pinned revision, the GPU clock
capped at 2,000 MHz: ready in 85 s, **73.1 tok/s** on one stream of prose, **533.7 tok/s** in all at 16 streams, an
agent's turns of about 44,500 tokens read back from its prompt cache whole, 60.5 to 68.6 GiB of the box's memory left at
the lowest.

Under the lane's unit: its speed, its prefix cache, the memory it leaves and the real clients are in v1.65.0's notes
(CHANGELOG.md). The lane is in beta: its quality was not measured.

## In the repo

- [docs/tensorfold-lanes.md](../tensorfold-lanes.md), the lanes' page: the engine, the recipe, how to build the image,
  what the unit runs and every measurement
