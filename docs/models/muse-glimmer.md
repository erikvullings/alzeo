# Muse Glimmer 1.5 30B

Meta Models' upstream NVFP4 checkpoint with its matching DFlash-2 assistant, served through the
Muse-enabled SGLang image. Both cards declare Apache-2.0. The current Alzeo integration is
text-only. Selecting this lane opts into NVFP4; quality differences from the BF16 checkpoint have
not been measured. Text/tool smoke checks and throughput benchmarks ran on Spark-1 on 2026-12-21.
With a 1M engine window and one request slot, the median of three greedy batch medians was
58.6 tok/s, with possible interference in one batch. At eight slots, three batches of eight
roughly 8K-token prompts had a median aggregate output of 68.91 tok/s including prefill.
This is not a quality evaluation or a comparison against another lane.

- Alternative: `muse-glimmer-derisked`, Blackfrost Research's refusal-reduced fine-tune, packed into
  NVFP4 on the box for security and defense research ([details](../muse-glimmer-lane.md#the-derisked-target))
- Switch: prepare with `./lanes/prepare-lane.sh muse-glimmer`, then run `./switch-model.sh muse-glimmer`.
  This enables Muse at boot; run the printed stop/start commands or reboot to load it now.
  Alternatively use cockpit Load.
- Context: 1,048,576 tokens in the engine; OpenCode defaults to 877,000 with earlier compaction
- Benchmark details: [Spark-1 results](../BENCHMARKS.md#muse-glimmer-15-30b-nvfp4-on-spark-1-2026-12-21)
- Deployment: systemd unit enabled and started on Spark-1; reboot and switching back not tested
- Source, exact pins, and serving settings: [the lane page](../muse-glimmer-lane.md#engine-and-spark-configuration)
