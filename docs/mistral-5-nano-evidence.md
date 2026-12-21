# Mistral 5 Nano measurements on GB10

[Load the lane and repeat the speed test](mistral-5-nano-lane.md) · [Model card](models/mistral-5-nano.md)

## How we decide whether to ship

We fixed the criteria below on 21 December 2026 at 08:29 CET, before reading confirmation
scores. The original plan has SHA-256
`5a8d658259b1e6e4a14db3f8d62c68ccdf2442b1f32e6c6fd5e3277cf602eca8`.
This is a local record. A digest alone cannot establish its creation time.

We select each engine by median single-stream decode speed over three passes of the same
six tasks at temperature 1, using aggregate throughput to break ties. We repeat the comparison
at the shipping window and memory budget. Peak results on a single metric are separate from
the selection rule. Both runs use one Spark, a 2,000 MHz GPU clock ceiling, up to 32 sequences,
an 8,192-token prefill budget and `fp8_ds_mla` KV. Stock is
[Mistral's preview runtime](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3).
Both use [the same checkpoint and tokenizer](../lanes/mistral-5-nano.sha256).

To ship, all ten numerical checks and all eight capability checks must pass. Any unresolved
target weight change beyond stock, invalid speculation, corruption, crash or model-serving
safety regression also blocks a release. A failed gate stays in the record. A corrected build
requires fresh confirmation. The measurements cannot guarantee identical answers on future inputs.

## What counts as stock

Stock uses Mistral's preview at `16916ca8` with two hardware compatibility edits.
On SM12x the [MXFP4 expert dispatch](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py#L499-L509)
takes the existing SM90 branch, and the [sparse attention capability check](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py#L225-L230)
allows major version 12. This is a local GB10 build.
We used the arm64 [vLLM wheel](https://wheels.vllm.ai/5443de9e975463966b139b7d0432f074b3f0cfc2/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl)
with SHA-256 `580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a`.
We rebuilt `_C_stable_libtorch` and `_moe_C_stable_libtorch` from Mistral's tree for
architecture 12.0 with CUDA 13.0.3 and PyTorch 2.14.0 on both sides.

<details>
<summary>Stock launch settings and measurement order</summary>

We read the two runtime images offline. Their Python 3.12.3 environments contained the same
234 distribution names and versions. In `/opt/mistral5/vllm` we checked 7,008 stock files
and 7,024 Alzeo files against the expected sources, libraries or bytecode. The two trees
share 6,987 byte-identical files. These counts exclude `__pycache__`. The only file there,
a stock cache of `envs.py`, matched a fresh compilation at the Python code object level.

| Runtime | SHA-256 of the sorted vLLM file manifest |
| --- | --- |
| Stock | `0d283037a9fbfd55c6af12e683a505eba1b16e3114f85fd54879510e121a3ad4` |
| Alzeo | `e2733943ad61d99e42a1fa4928d57f09f87821a2d2ed13508389c6239f7e3cbc` |

Inside each image, use the following command to identify that exact tree. Rebuilding native
extensions or generating new version metadata can change the digest.

```bash
cd /opt/mistral5
find vllm -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum
```

For the full-window speed grid we tried one and two draft tokens with probabilistic
drafts and block verification. We also tried two draft tokens with
[Mistral's defaults](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/config/speculative.py#L608-L700)
of greedy drafting and standard rejection. The target samples at temperature 1 in all three.
The following example uses one probabilistic draft token. Set `num_speculative_tokens` to 2
for the second setting. Remove the two sampling method fields for the third.

```bash
vllm serve /model --served-model-name mistral-5-nano \
  --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --max-model-len 1048576 --gpu-memory-utilization 0.82 --max-num-seqs 32 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --moe-backend humming --mm-encoder-attn-backend TORCH_SDPA \
  --kv-cache-dtype fp8_ds_mla --linear-backend b12x --max-num-batched-tokens 8192 \
  --enable-prompt-tokens-details --anthropic-disabled-thinking-effort low \
  --allowed-media-domains media.invalid --prefix-match-unit 64 \
  --enable-mamba-shared-prefix-checkpoint --override-generation-config.temperature=1.0 \
  --override-generation-config.top_p=1.0 --override-generation-config.min_p=0.005 \
  --host 127.0.0.1 --port 30040
```

Here `/model` points to the pinned snapshot. Use a private, isolated machine for this
unauthenticated benchmark. The example uses loopback. We used Docker bridge networking
with the port published only on host loopback, a 110 GiB container limit and no additional
container swap. The [Alzeo lane](../systemd/qwen38-mistral-5-nano.service.template)
uses authentication. For the speed comparison we used isolated servers with the same
network path and no authentication on both sides. A fresh server first had to pass ten
functional checks including vision and tools. We then measured throughput at increasing
concurrency, followed by separate latency bursts. Compilation caches could persist across
starts. No other model served traffic during these measurements.

The grid covers the tested configurations on one machine. Other settings, other revisions,
long prompts and the overhead of real clients can change the ranking.

</details>

## What the binary preserves

We tested [this GB10 package](../images/nano-gb10/Dockerfile) on 21 December 2026.
The checkpoint already has mixed formats. We keep its precision for the target.
The draft uses a smaller, 65,536-token vocabulary and NVFP4. It proposes tokens.
The target can reject proposals and still emit any of its 262,144 tokens.

### What the loader saw

We compared the same checkpoint in separate starts of stock MTP 3 and the Alzeo package.
The first snapshot follows loading. The second follows weight preparation, before serving.
Each entry covers one registered parameter or buffer, including repeated names for the same
tensor object. A match requires the same type, shape, strides, byte count, SHA-256 of
logical bytes and first name for that object.

| Component | Entries equal after load | Entries equal after preparation | Changed layouts |
| --- | ---: | ---: | --- |
| Target including vision | 1,298 / 1,298 | 1,238 / 1,298 | 32 GDP, 28 expert W2 |
| MTP | 43 / 43 | 42 / 43 | 1 expert W2 |

We checked every difference independently on the CPU using the original checkpoint bytes.
For each W2 matrix the same four-bit codes reproduced both the stock Humming layout and
Alzeo's layout. Each GDP parameter keeps the BF16 groups that fall outside the exponent
table. We reproduced the original projection and those groups. All 61 pairs of fingerprints
matched the predicted layouts. The inverse tests below also cover auxiliary storage outside
the registered tensors. These counts overlap.

<details>
<summary>Check all 2,682 pairs with Python</summary>

Download `nano-loader.jsonl` from the release. Its rows hold the phase, component, name
and two records in stock and Alzeo order. Each record contains kind, data type, shape,
strides, size in bytes, tensor SHA-256 and alias. The file contains no weights.

```bash
python3 -I - <<'PY'
from collections import Counter
import hashlib, json, pathlib

raw = pathlib.Path("nano-loader.jsonl").read_bytes()
assert hashlib.sha256(raw).hexdigest() == "d656b77709f88044d153b17e21ce0f01966ee8ac38ce7586739a8961ac6256a1"
totals, matched, changes = Counter(), Counter(), Counter()
for phase, component, name, stock, alzeo in map(json.loads, raw.splitlines()):
    key = phase, component
    totals[key] += 1
    if stock == alzeo:
        matched[key] += 1
    else:
        part = name.split(".")[-2 if name.endswith(".weight") else -1]
        changes[component, part] += 1
for key in totals:
    print(*key, matched[key], "/", totals[key])
print(changes)
PY
```

This verifies the recorded comparison. Repeating the loader checks requires access to the
checkpoint. The draft's reduced output vocabulary and later sampling steps are separate.

</details>

### Weight layouts

During a model load, we inverted the layouts below and compared them directly to the
values supplied to each packer. This checks **lossless storage** in these layouts.
It cannot establish that a kernel computes the same floating-point result.

| Layout | Matrices | Weight values checked | Scales checked |
| --- | ---: | ---: | ---: |
| Expert W2 | 29 | 46,707,769,344 | 1,459,617,792 |
| MX16 | 94 | 1,305,477,120 | 40,796,160 |
| Slim BF16 | 32 | 1,811,939,328 | 0 |
| Paired BF16 | 90 | 287,834,112 | 0 |
| Target output head | 1 | 805,306,368 | 0 |
| **Total** | **246** | **50,918,326,272** | **1,500,413,952** |

All comparisons matched. When a pair falls outside the table, the decoder uses the original
BF16 values. We exclude duplicate representations and the temporary draft head from the total.
We also verified the binding to the target head and the draft token map. The total covers
these transformations only. It is not the model's parameter count.

### Sampling and block verification

We independently enumerated [Sun et al., Algorithm 2](https://arxiv.org/pdf/2403.10444#page=4)
with fractions. We concatenate blocks until we have four tokens, then truncate. For each of
nine target and draft pairs, four initial states and draft depths 0 to 3, the distribution
over all 256 four-token strings equaled direct sampling from the target. **144/144** finite
cases matched. This calculation tests the reference rule.

We then sampled **445,440** four-token sequences with the packaged GPU routines at
temperature 1 and min-p 0.005. For a dependent four-symbol chain starting in state 0,
we tested the full first block and the first four emitted tokens against the two exact
distributions. No outputs fell outside the expected support.

| Padded width | Symbol IDs | Draws per depth | Largest deviation, first block | Largest deviation, four tokens |
| ---: | --- | ---: | ---: | ---: |
| 32 | 0, 3, 7, 16 | 98,304 | 2.517 | 3.055 |
| 8,208 | 1, 1024, 8191, 8194 | 12,288 | 3.455 | 2.439 |
| 262,144 | 0, 65535, 131071, 262143 | 768 | 2.089 | 3.317 |

For each cell with expected probability `p`, count `c` and sample size `N`, the deviation
is `abs(c - N*p) / max(1, sqrt(N*p*(1-p)))`. The diagnostic limit was 6.5. Even the widest
test uses only four symbols. These diagnostics cannot rule out small biases or cover
every real vocabulary distribution.

<details>
<summary>Transition probabilities and boundary checks</summary>

Rows give the current symbol, columns the next symbol. Values are percentages after filtering.
The target test input replaces each zero weight with 0.00001 before applying min-p.

| State | Target | Draft |
| ---: | --- | --- |
| 0 | 41, 25, 0, 34 | 18, 47, 35, 0 |
| 1 | 0, 12, 23, 65 | 2, 0, 16, 82 |
| 2 | 29, 0, 71, 0 | 60, 22, 18, 0 |
| 3 | 0, 0, 19, 81 | 55, 45, 0, 0 |

- At temperature 0, 256 sequences across the smallest and largest widths followed the
  target's highest scoring token at every accepted step.
- The min-p routine matched stock bit for bit on 57,962,624 FP32 scores across 25 shapes.
  We included the cutoff and its two neighboring floats, checked padding, and verified
  rejection of three unsupported layouts before any write.
- With the real model, 138 requests produced 1,801 tokens at concurrency 1, 2, 3, 4, 8, 16
  and 32. We checked token restrictions, bias, token IDs, lengths and log probability
  consistency under mixed sampling settings.

</details>

## Numerical agreement

We compare both engines to one stock MTP3 run. We repeat stock and Alzeo twice each from
fresh starts. Stock versus itself measures ordinary variation at the same verification shape.
Each run replays the same prefixes and retains either four tokens per step or a repeating
1, 2, 3, 4 tokens after the first token. Forced replay checks target calculations and restoration
of state after partial acceptance. Sampling needs a separate check.

Each policy covers 80 excerpts of 512 tokens, with a 256-token prefix and 161 scored positions
per excerpt. The ten groups have eight excerpts each. Five come from
[OPUS Books](https://huggingface.co/datasets/Helsinki-NLP/opus_books/tree/1f9f6191d0e91a3c539c2595e2fe48fc1420de9b) in German, French, Spanish, Italian and English.
The others cover math, Python, general knowledge, instructions and synthetic tool messages.
The token manifest has SHA-256
`99bf00567629fcc4ee9113738520ef196621cd3e059b335e4a50d31696629fc1`.
These excerpts exclude the tuning passages. Some examples also occur in the capability tests,
so the two evaluations are not independent replications.

For each measure, average over positions, then restarts. Subtract the repeated stock value
from Alzeo's value on the same excerpt. For **each** policy the one-sided 95% upper bound
on this excess must fall strictly below the limit.

| Measure | Upper limit on the excess |
| --- | ---: |
| KL divergence from the fixed stock distribution | 0.00050 nats/token |
| Negative log probability of the actual next token | 0.003 nats/token |
| Total variation before filtering | 0.0015 |
| Total variation after applying min-p of 0.005 | 0.0015 |
| Fraction of positions with a different top choice | 0.005 |

A top-choice match compares which token ranks first on the same prefix. A disagreement can
come from a near tie. It does not measure a percentage of intelligence lost. KL and total
variation compare probability distributions across the vocabulary.

## Capability tasks

We score both engines on the same items with one attempt each. Each row has equal weight
in the overall score. This is a local protocol and may differ from the original benchmarks.

| Set | Trials | Scoring |
| --- | ---: | --- |
| [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) | 512 | Exact final number on the requested `####` line |
| [IFEval](https://huggingface.co/datasets/google/IFEval/tree/966cd89545d6b6acfd7638bc708b98261ca58e84) | 541 | [Strict pass per prompt](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval) |
| [HumanEval](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf) | 164 | One generated function, official tests in an isolated runtime |
| [MMLU](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/mmlu_eval.py) | 1,140 | First token, exact A to D choice, 20 per subject |
| [Tool Eval Bench](https://github.com/SeraphimSerapis/tool-eval-bench/tree/638fc4d16fa7b67b56cea4204f9f1ce7440bfeb1) | 109 | Hard mode, 218 possible points, simulated actions only |
| Synthetic vision | 128 | Digits, counts, colors and relative position, 32 each |

For GSM8K, IFEval and HumanEval, use high reasoning effort, temperature 1, top-p 1,
min-p 0.005 and seed 71,000 plus the zero-based trial index within each set. Limit output to
4,096 tokens including reasoning, with up to 32 simultaneous requests. Score only the final
answer. A truncated, empty or unparseable answer fails. Sample GSM8K without replacement
using Python `random.Random(70513).sample(range(300, 1319), 512)`, excluding the first 300
exploratory questions. Seed language detection at 0 for IFEval.

For MMLU use temperature 0, no examples and the original choice order. Sample 20 questions
per subject without replacement in CSV order, processing subjects alphabetically with a
single Python `random.Random(13270)`. The source CSV has SHA-256
`15b6785d49e0012602e089558a7a0dfb916baf97e9295aa25b48062f13c6afbb`.
Vision uses four balanced choices, generation seed 53,284 for the test set, temperature 0
and a 2,048-token cap. Run the tool suite sequentially, with high effort, seed 1,000,
temperature 1, top-p 1, min-p 0.005 and a fixed reference date of 21 December 2026.

The one-sided 95% lower bound for the overall Alzeo score minus stock must exceed minus
two percentage points. No individual observed score may drop by more than three points.
Vision must also reach at least 80% correct. This overall test cannot establish non-inferiority
on each individual skill.

## Check the arithmetic

[The offline verifier](../bench/check-nano.py) reads numeric summaries only. It does not need
a GPU, model access or a network connection. Use Python 3.12 and NumPy 2.5.5 to match our run.
With the digest from the results and a local copy of the evidence file, run

```bash
python3 -I bench/check-nano.py nano-evidence.json --sha256 "$EVIDENCE_SHA256"
```

The verifier reports each observed difference, its two-sided 95% interval, one-sided bounds
and the 18 statistical decisions. An exit code of 1 means at least one check failed.
The digest checks file integrity. To check inputs or inference itself, repeat those experiments.

- `target` has lists for `all` and `ragged`. Each row contains a stratum ID and four arrays,
  in stock, stock, Alzeo, Alzeo order. Each array holds the five excerpt means in table order.
- `tasks` has one list per set. Each row gives the stratum ID, stock and Alzeo scores in
  half-points, then a truncation flag for each. A full pass is 2. The tool tests also allow 1.
- In both parts, a row pairs the same example across engines. IDs count from zero following
  the sorted stratum names. Within a group we retain the original evaluation order.
  The artifact excludes prompts, model output and identifiers from clients.

We take 50,000 paired bootstrap draws with linear quantiles. The sampling unit is the excerpt
or test item. Preserve the size of every excerpt group, MMLU subject and vision category.
For numerical checks restart NumPy PCG64 at seed 128203 per policy. For task scores use
seed 281123 once in table order. The intervals condition on the observed engine starts.
