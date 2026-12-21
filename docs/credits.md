# Credits, and who builds on it

Whose work this repository packages, and who uses and cites it.

## Credits

The Mistral 5 Nano lane runs **Alzeo GB10 Engine**. We built it on
[Mistral AI’s vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
and added [custom GPU kernels and changes to speculative decoding](mistral-5-nano-evidence.md#what-the-binary-preserves).
Mistral AI provides the [original Nano preview weights](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
[Kirill Morozov contributed the initial lane integration](https://github.com/hasso5703/alzeo/pull/101).
See [how the engine is packaged](mistral-5-nano-lane.md#what-runs-locally) and the [component licenses](licenses.md).

For the Qwen3.8 lanes, we thank the [SGLang](https://github.com/sgl-project/sglang) team (day-0 Qwen3.8 support, the DSPARK and DFLASH implementations, the `lmsysorg/sglang:qwen38-27b` image), [z-lab / Inco AI](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) for the DFlash2 drafter, [maurienne-ai](https://huggingface.co/maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal) for its calibrated NVFP4 build of that draft (what the 27B lane serves since v1.9), [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark) for the quantized-lm_head fix that makes DFlash2 safe on GB10, [r0b0tlab](https://github.com/r0b0tlab/qwen38-27b-nvfp4-sm121-sglang) for the draft-block sweep, [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 + DSpark checkpoints, [DeepSeek](https://arxiv.org/abs/2607.05147) for the DSpark method, [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) for the model, [Unsloth](https://unsloth.ai/docs/models/qwen3.8) for their guides, [vLLM](https://github.com/vllm-project/vllm) for the engine of the Kolibri, Nemotron, Qwen3.8 Flash-Next FP4-Local and Ornith lanes, [eugr](https://hub.docker.com/r/eugr/spark-vllm-b12x) for the b12x vLLM image the last two serve, Aleph Alpha for [Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1) and [its serving plugin](https://github.com/Aleph-Alpha/aleph-alpha-inference), [Quantinine](https://huggingface.co/Quantinine/Kolibri-1-NVFP4A16-FP8) for its NVFP4 build, NVIDIA for Nemotron 3.5 Bolt and Super VL, their LiLiCorr drafters, b12x and the Flash-Next NVFP4 export, Ornith AI for [Ornith 1.5 122B](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4), [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) ([mia-ai.net](https://mia-ai.net)) for the recipe the two TensorFold lanes run, its image and its engine settings, [TensorFold](https://github.com/ashhart/TensorFold) for the engine it builds on, Blackfrost AI for [Cyber-Frost 35B](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8) and its DFlash2 draft, MiniMax for MiniMax-H3 and larryvrh for its Turbo LoRA, Qwen for Qwen-Image 2.1 and Qwen3-ASR, the Kokoro-82M authors, opencode, and huihui-ai, edp1096 and dealignai for the abliterated exports. Alzeo packages and tests those projects for GB10 machines and develops its own engine for Nano. The SGLang cookbook's DGX Spark cell was marked "not yet validated" at the time; consider this an independent field validation (2026-08-15). On 2026-08-21 the cookbook made DFlash2 the official recipe for this model (same algorithm, same draft block 8; its `incoai/Qwen3.8-27B-DFlash2` draft path is byte-identical to the z-lab checkpoint this repo served until v1.9), with the DGX Spark cell marked "Final Verification In Progress": this repo's validation data is submitted upstream in [SGLang issue #35860](https://github.com/sgl-project/sglang/issues/35860).

## Used and cited by others

Used and cited by others: [Kevin Welter's write-up](https://kevinwelter.com/en/blog/qwen-3-8-lokal)
of running Qwen3.8 on a DGX Spark follows this recipe,
[MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark](https://github.com/MiaAI-Lab/Qwen3.8-27B-SGLang-DGX-Spark)
builds on its published config,
[heterogeneous-gpu-pd-lab](https://github.com/Soulmate-Halo/heterogeneous-gpu-pd-lab/blob/main/results/dgx-spark-community-control.md)
takes its measurements as its DGX Spark reference, and it is listed in
[awesome-dgx-spark](https://github.com/bidual/awesome-dgx-spark).

## License

MIT, see [LICENSE](../LICENSE). Performance numbers are point-in-time measurements on one machine; your acceptance lengths (and therefore tok/s) vary with workload and language, see [BENCHMARKS.md](BENCHMARKS.md).

[Back to the documentation index](README.md)
