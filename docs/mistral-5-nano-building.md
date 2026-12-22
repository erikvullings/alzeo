# Mistral 5 Nano with the Alzeo GB10 Engine: how it was built

Until v1.70.0 this was the README's **Now building** section. The engine took shape there in December 2026, on one
ASUS Ascent GX10: Mistral's original weights, kernels written for GB10, and speculative decoding that the full model
verifies. The figures below are the final ones. The method, every table and the checks that missed their first
margins are on the [evidence page](mistral-5-nano-evidence.md).

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="img/nano-engine-still.svg"><img src="img/nano-engine.svg" width="720" alt="Stock and Alzeo decode rates by task, with one active stream."></picture></p>

[Decode speed · full results](mistral-5-nano-evidence.md#decode-speed)

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="img/nano-scale-still.svg"><img src="img/nano-scale.svg" width="720" alt="Aggregate output, first-token latency and pauses with 1 to 32 streams."></picture></p>

[Throughput and latency · full results](mistral-5-nano-evidence.md#aggregate-output-time-to-first-token-and-pauses)

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="img/nano-kernels-still.svg"><img src="img/nano-kernels.svg" width="720" alt="Optimizations for GB10, target comparisons and both KL studies."></picture></p>

[Kernels and numerical agreement · full results](mistral-5-nano-evidence.md#numerical-agreement)

<p align="center"><picture><source media="(prefers-reduced-motion: reduce)" srcset="img/nano-abilities-still.svg"><img src="img/nano-abilities.svg" width="720" alt="Six task scores, the initial IFEval miss and two new draws on the same instructions."></picture></p>

[Task results · full results](mistral-5-nano-evidence.md#capability-results-22-december-2026)

To run it on your own Spark: [Load Nano](mistral-5-nano-lane.md).
