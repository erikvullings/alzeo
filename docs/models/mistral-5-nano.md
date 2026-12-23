# Mistral 5 Nano on a 128 GB DGX Spark

[Mistral's Nano preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) accepts
text and images. Alzeo serves it locally as `mistral-5-nano`, with streaming, tool calls
and low, high or max reasoning effort. Use image attachments for screenshots and diagrams.

## Prepare it

```bash
./lanes/prepare-lane.sh mistral-5-nano
```

This step builds the local runtime. Open **Lanes** and choose **Load** to fetch and verify
the checkpoint. For a terminal-only start that preserves your boot choice, follow
[the Nano guide](../mistral-5-nano-lane.md#load-it).

## How it works

The engine uses three speculative steps. A draft proposes tokens with a reduced vocabulary.
The target evaluates them with its full vocabulary and corrects rejected proposals.
Acceptance varies with the task and sampling settings. The [window selected at load](../mistral-5-nano-lane.md#context-and-memory)
ranges from 128K to 1M tokens and includes prompt, images, thinking and output. Up to 32 requests share one pool.

The [service template](../../systemd/qwen38-mistral-5-nano.service.template) records the runtime
settings. The model and engine have [separate licenses](../licenses.md).
