# Muse Glimmer 1.5 30B NVFP4 on SGLang

This lane serves `meta-models/Muse-Glimmer-1.5-30B-NVFP4` as `muse-glimmer-1.5-30b`, with the
matching DFlash-2 assistant `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`. Both public,
ungated model cards declare Apache-2.0. The installer pins target revision
`10be8b0abc62ea899ac715f7d9ad29517b203604` (17,401,429,896 bytes) and assistant revision
`29586efd3008f8df8f0c6fd573ec283e3cd85e43` (1,870,223,840 bytes), about 19.27 GB total. The
separate refusal-reduced DERISKED checkpoint is not included.

Selecting or loading this lane opts into the NVFP4 checkpoint; it does not change the default
model merely by installing its unit. NVFP4 can change answers compared with the upstream BF16
checkpoint. Quality differences between them have not been measured, and the BF16 variant is not
offered by this lane.

## Engine and Spark configuration

SGLang's Muse Glimmer support is merged in [the Muse Glimmer support pull request](https://github.com/sgl-project/sglang/pull/59492).
The lane pins the ARM64 `lmsysorg/sglang:dev-muse-glimmer-15` image by digest
`sha256:cb274be032b4430ab38383ef7ae80b16ef3e9db783088dc5e64b0aef79ff6b7c`, built from SGLang
commit `871b8b40bbc70334b8384e1d7f8f60dcc05a7b00`. This image is the upstream Muse-enabled runtime,
not evidence of a Spark benchmark.

The official DGX Spark NVFP4 + DFlash recipe sets a 0.38 static-memory fraction, DFLASH with
16 draft tokens, and BF16 target/draft KV caches. For the 1,048,576-token window the Alzeo unit
uses a 0.54 fraction, a sliding/full pool ratio of 0.1 and a 1,064,960-token full KV pool, with
up to eight running requests. On Spark-1 on 2026-12-23, changing only the fraction to 0.38
started the same pinned runtime with eight slots, but its actual full KV pool was 628,144 tokens
and maximum input was 628,138, despite the configured 1,048,576-token context. It did not meet
the lane's 1M requirement, so it was not benchmarked and the 0.54 unit was restored. This is
not a performance comparison of the two fractions.
`--language-model-only` makes the current integration text-only, even though the model family
supports images and video.

Spark-1's live unit was tested at two, four and eight running requests. On 2026-12-22, a pair
of short requests returned correct 1-160 lists with 4.21 seconds of HTTP overlap and two running
sequences observed. A 94,449-token prompt paired with an 8,044-token prompt also returned both
lists correctly and reached two running sequences, but the short request took 99.71 seconds and
one request was observed queued. Host available memory stayed at or above 49.44 GiB during that
pair. After a restart with four slots, four short requests through the proxy each returned the
correct list and marker; all four HTTP requests overlapped for 3.90 seconds, four running sequences
were observed, and there was no sampled queue. A second four-request test paired a 94,449-token
prompt with three roughly 8K-token prompts: all answers were correct and four running sequences
were observed, but all three shorter requests took about 114 seconds and the sampled queue reached
three. Host available memory stayed at or above 51.48 GiB and 49.16 GiB respectively. These small
samples do not establish fairness or broad concurrency reliability. After an eight-slot restart,
eight short proxy requests returned correct results, but the sampled scheduler peaked at seven
running and one queued. In a separate test, one 94,449-token prompt and seven roughly 8K-token
prompts through the proxy all returned correct lists and markers; eight running sequences were
observed and the queue peaked at seven. The short requests took about 142 seconds each and host
available memory stayed at or above 47.16 GiB. These are isolated samples, not a guarantee of
latency or long-context quality. The configurations share the same 1M engine window and full KV
pool; independent near-1M contexts cannot all fit in that pool at once.

On Spark-1's earlier one-slot configuration, one direct-backend needle was retrieved in a
998,061-token prompt in 2,047.7 seconds; host available memory stayed at or above 50.2 GiB.
SGLang reported a 1,048,576-token context and 1,048,570-token maximum input. This one retrieval
does not establish general long-context quality. Other requests queued behind the probe.
The engine window is not the usable OpenCode prompt limit. With the observed pool and the
proxy's default 8% margin, the proxy's counted-prompt ceiling is 979,763 tokens. The repository's
OpenCode defaults also reserve boot headroom: context and input limits of 877,000 and an output
limit of 4,096. OpenCode 2.5.1's compaction rule puts its threshold at about 745,450 tokens;
the OpenCode 1.x rule puts it at about 872,904. These are calculated thresholds, not a promise
that a prompt exactly at either threshold will be accepted. The 998,061-token retrieval bypassed
both proxy and OpenCode. On 2026-12-22, both Spark-1 OpenCode JSON configurations were updated
to these limits with backups; OpenCode 2.5.1 recognized them in its standalone configuration.
Its existing 1,000-token compaction keep setting was left unchanged. A short OpenCode request
returned the requested text; two backend POSTs occurred during that smoke, with the second not
attributed. Compaction near the calculated threshold has not been tested.

The target weights are NVFP4; the target and draft KV caches remain BF16. SGLang's later
SM120/SM121 hybrid NVFP4 target-KV support in
[The later SGLang pull request](https://github.com/sgl-project/sglang/pull/59636) is not present in the pinned image.
Do not enable target NVFP4 KV with this image.

The installer refuses 64 GB systems and budgets 20 GiB for the checkpoints plus 60 GiB for the
image (80 GiB total, about 85.9 decimal GB). These are conservative disk-planning estimates, not
measured requirements. The runtime image and both checkpoints are pinned; the shared Hugging Face
cache is retained by lane removal.

## Install and switch

The normal installer adds the lane on demand on eligible 128 GB hardware. To install it completely
now, use `./install.sh --with-muse-glimmer`; to leave it out of an installer run, use
`./install.sh --no-muse-glimmer`. A first cockpit Load prepares the image, fetches both pinned
checkpoints and starts its unit. To switch from a terminal after an on-demand install, first run
`./lanes/prepare-lane.sh muse-glimmer`, then `./switch-model.sh muse-glimmer`. The switch enables
Muse at boot but does not stop the current lane or start Muse: run the stop/start commands it prints,
or reboot. Switch back with the target for the lane you want.

The installer accepts `MUSE_GLIMMER_TARGET=muse-glimmer` to select the pinned default explicitly;
that is the only supported target today. Unknown target names are refused, not interpreted as
arbitrary checkpoint URLs. The default pairs the target and draft revisions listed above. A future
fine-tune must be added as a separately named, pinned target with a verified compatible draft and
its own fetch, switch, client and cockpit paths; sharing the Muse name alone does not establish
tokenizer, quantization or drafter compatibility. Follow the repository's `add-model-lane` skill
to validate it and preserve the existing default. No alternative checkpoint is included here.

## Validation and benchmark status

Validated on Spark-1 on 2026-12-21: DGX Spark GB10, 128 GB unified memory, Ubuntu 24.04,
NVIDIA driver 580.178.04. The target and DFlash assistant loaded from the pinned revisions above
in the ARM64 SGLang image above; the server became ready in about 4 minutes 10 seconds. Text
generation and a parsed `get_weather` tool call passed through the Alzeo proxy on port 30001.

With the earlier 32,768-token configuration, against the systemd backend on port 30000,
`./bench/bench.sh` produced greedy batch medians of
57.9, 63.8 and 59.0 tok/s after a discarded warmup, a median of 59.0 tok/s. Three post-warmup
`./bench/bench-matrix.sh` runs measured medians of 61.1 / 44.5 / 47.3 / 41.3 / 59.7 / 31.7 /
29.0 / 30.9 tok/s for its eight standard probes. Both instruments use the checkpoint's default
`xhigh` reasoning effort. Full conditions and results are in
[BENCHMARKS.md](BENCHMARKS.md). These are throughput measurements, not quality evaluations or
same-hardware comparisons. On the later 1M one-request configuration, three `bench.sh` batches
had a median of 58.6 tok/s; possible brief interference during one batch could not be ruled out.
Image and video input are not enabled or tested.

SGLang initialized DFLASH, but its logs report fused KV materialization disabled for quantized
QKV; fused selection requires SM100 and is unavailable on this Spark's SM121. Target and draft KV
caches remain BF16.

The fork's Muse unit was enabled and started through systemd on Spark-1; text and structured tool
calls passed through the proxy. The Qwen4 unit and checkpoint revisions were retained for rollback.
Boot enablement was verified, but a reboot and a switch back to Qwen4 were not tested.
