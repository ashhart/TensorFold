# Supported models

Which checkpoints the native release serves, on which machines, and how to manage the models on disk.
Install TensorFold first with the [quick start](../README.md#quick-start); the serve flags are in the [run guide](run-guide.md#serve-flags).

<a id="qualified-models"></a>

## Pick a model

These are the native release's serving paths. A recipe may also describe the older Python 0.6.6 engine;
use its native section and the current [changes](../CHANGELOG.md) together.
Hardware below records the documented scope, not an unmeasured minimum. Context, parallel requests, prompt caches
and drafters need memory beyond the weights. `tensorfold info REPO` reports the checkpoint's memory floor.
`tensorfold models` lists this table's chat checkpoints that fit your machine, largest first, with the memory each
needs, a quality score and a rough one-stream speed; `tensorfold models --all` adds the rest and what each needs.
Where no RAM capacity is published, inspect that floor before serving a large checkpoint.
CUDA release images include sm_80, sm_86, sm_120 and sm_121. The A100 (sm_80) has kernel-check evidence
([#846](https://github.com/ashhart/TensorFold/pull/846)), but no served checkpoint on record, so it is not model-qualified.
Nemotron and dense Qwen have NVFP4/FP8 fallback code for sm_80 to sm_89 (#901, #1470); no NVFP4/FP8 model run on sm_80 to sm_89 is recorded. The separate Qwen3.5-2B MLX 4-bit receipt on RTX A4500 ([#5271](https://github.com/ashhart/TensorFold/issues/5271)) does not qualify those formats.

Run a table command after installation. On a Linux archive installation, use the `tensorfold` command that the [quick start](quickstart.md#linux-with-an-nvidia-gpu) puts on `PATH`.
`REPO@revision` pins a pull; serve the repository name without the revision after pulling it.
Conversions are explicitly marked: their upstream weights need the linked conversion before native serving.

| Model / format | Download | Machine and memory scope | Native recipe / limits |
| --- | --- | --- | --- |
| Inkling 2 Mini Derisked, NVFP4 | `tensorfold pull Blackfrost-AI/Inkling-2-Mini-Derisked@c352150aacc7d0ca4f6e4f4994cfe39b1077daa8` | One 32 GiB M6 Mac checked at 8,192 tokens with vision enabled and one stream. | [Metal recipe](recipes/inkling-2-mini-metal.md) gives the process-local memory limit and plain decoding command. |
| dots.mocr, BF16 OCR | Use the local `dots-studio/dots.mocr` checkpoint. | Native HIP; AMD R9700 (`gfx1201`) checked, one GPU. Native CUDA; NVIDIA GB10 checked, one GPU. | [Native OCR recipe](recipes/dots-mocr-hip.md); full model-card demo matches HF tokens on HIP; on CUDA every demo token scores exact under HF's teacher-forced logits ([CUDA recipe](recipes/dots-mocr-cuda.md)). No video, MTP head, or Metal qualification. |
| Qwen3.5-2B, MLX 4-bit | `tensorfold pull mlx-community/Qwen3.5-2B-MLX-4bit@93760be4f1f69842a46bc13dbdc0f19e291392a3` | One Mac (M5 Max checked), one GB10, or one NVIDIA RTX A4500 (sm_86); no RAM minimum published. | [2B](recipes/qwen3.5-2b-native.md); [CUDA release checks](../CHANGELOG.md#110); [RTX A4500 receipt #5271](https://github.com/ashhart/TensorFold/issues/5271) by @jerrod-storm. Text only; the A4500 row in the recipe gives the exact measured scope and unqualified cases. |
| Qwen3.8-27B, MLX 4-bit | `tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit`<br>`tensorfold pull z-lab/Qwen3.8-27B-DFlash2` | One Mac (M5 Max/M3 Ultra), or one GB10; a 32 GB Mac needs `iogpu.wired_limit_mb` raised (the startup refusal names the value). | [27B](recipes/qwen3.8-27b.md). Serve drafts with the pulled DFlash2 by itself; `--drafter none` serves without it. |
| Nemotron 3.5 Lightning 30B-A3B, MLX 4-bit | `tensorfold pull TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` | One Mac (M1-M5), or one GB10; also checked on RTX 3090 / RTX PRO 6000. | [Lightning](recipes/nemotron-3.5.md). Includes MTP. |
| Lightning, mixed oQ4 / oQ6 / oQ8 | `tensorfold pull TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4`<br>`tensorfold pull TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ6`<br>`tensorfold pull TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ8` | One M3 Ultra checked. | [Width and MTP instructions](recipes/nemotron-3.5.md#run). Metal only; copy the 4-bit checkpoint's MTP head to draft. |
| Lightning, NVIDIA NVFP4 | `tensorfold pull nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` | One GB10 checked. Non-cluster fallback code exists for sm_80 to sm_89; no NVFP4/FP8 serving run is recorded on sm_80. | [Lightning](recipes/nemotron-3.5.md); [CUDA changes](../CHANGELOG.md#110). |
| Nemotron 3.5 Super VL 120B-A12B, NVFP4 | `tensorfold pull nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@82d93699acd3be9e4617c53360fe5b3f5dbeb1b3` | One or two GB10s; weights 70.8 GiB, 73.2 GiB with vision on one. | [One/two-GB10 commands](recipes/nemotron-3.5-super-vl.md). Add `--vision` for images. |
| Nemotron 3.5 Bolt 74B-A9B | [NVIDIA's checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) | Native CUDA; 24 GB checkpoint, checked on RTX PRO 6000. | [Bolt/Omni video](recipes/nemotron-omni-video.md); [release qualification](../CHANGELOG.md#110). |
| Qwen3.8 Flash Next, MLX 6-bit | `tensorfold pull TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP` | One M5 Ultra checked; RAM minimum not published. | [Metal](recipes/qwen3.8-flash-next.md), [runbook](../RUNBOOK.md#flash-next-and-paired-metal-serving). |
| Qwen3.8 Flash Next, MLX 4-bit | `tensorfold pull TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` | One GB10; a 105.5 GiB download, of which 73.3 GiB goes to the GPU, plus mapped tables and caches. Metal has a native 4-bit path too (M3 Ultra checked). | [Native CUDA](recipes/flash-next-cuda.md). NVFP4/two-local-rank and vision paths are experimental. Metal's shared-session limits are in [known issues](known-issues.md#models). |
| Agnes 3.1 Pro, mixed oQ4e | `hf download rbourgeat/Agnes-3.1-Pro-oQ4e --revision 5676ec435fa098f9e261a0c5c2e24a8c8e0cb802 --local-dir ~/models/Agnes-3.1-Pro-oQ4e` | One M5 Ultra with 256 GB checked; RAM minimum not published. | [Agnes 3.1 Pro](recipes/agnes-3.1-pro.md). Metal and text only, with an optional DFlash2 drafter. |
| GLM-5.3-Flash, MLX 4-bit | `tensorfold pull TensorFold/GLM-5.3-Flash-MLX-4bit-MTP` | Two M5 Ultras; single-Mac native serving is not qualified. | [Paired Metal runbook](../RUNBOOK.md#flash-next-and-paired-metal-serving). Do not use the Python recipe's single-Mac command. |
| GLM-5.3-Flash, EXL3/TR3 | `tensorfold pull Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` | Two CUDA ranks; the release checks the two-GB10 setup. | [Release scope](../CHANGELOG.md#110), [checkpoint](recipes/glm-5.3-flash.md#exl3). Experimental checkpoint; use [native rank options](recipes/glm-5.3-flash-cuda.md#run), not the Python installation. |
| GLM-5.3-Flash, NVFP4 | `tensorfold pull nvidia/GLM-5.3-Flash-NVFP4@423acf37583782c51c142d145aef733d72943d93` | Two GB10s at TP=2: @Bizuayeu loaded the whole checkpoint on 1.1.0 in 302.1 s and served it. | [Native CUDA](recipes/glm-5.3-flash-cuda.md); [contributed run](https://github.com/ashhart/TensorFold/issues/1040): one token hash per prompt across three runs and a passphrase found in 199,307 tokens; scored prompts and more than two ranks were not covered. |
| GLM-5.3-Flash, FP4-Local | `tensorfold pull nvidia/GLM-5.3-Flash-FP4-Local@76348ddb2be2e35e39ecfc00e75dc07703f4f3d5` | Two GB10s at TP=2, or three at TP=3 over a ring of direct links: @Bizuayeu loaded it as stored and served it at both sizes. 165.3 GiB of weights, 13% less than NVFP4's. | [Native CUDA](recipes/glm-5.3-flash-cuda.md), in 1.1.5 (#1050). NVIDIA's mixed-precision checkpoint: NVFP4 routed experts, FP8 for most of the rest. As close to BF16 as NVFP4 at its smaller size ([receipt](receipts/glm-fp4local-80517fc3/README.md)). |
| GLM-5.3-Flash, XSFP4 | `tensorfold pull Bizuayeu/GLM-5.3-Flash-XSFP4@88736f916f8939607fde8a4b881dcae749f7551d` | Two GB10s at TP=2, or three at TP=3 over a ring of direct links: @Bizuayeu served it at both sizes. 165.7 GiB of weights. | [Native CUDA](recipes/glm-5.3-flash-cuda.md), in 1.1.5 through FP4-Local's path. FP4-Local with its routed experts refitted from the BF16 weights and a smoothing folded in, on the same kernels. Closer to BF16 than FP4-Local and NVFP4 by all three measures in [its card](https://huggingface.co/Bizuayeu/GLM-5.3-Flash-XSFP4#measured). |
| GLM-5.3-Flash, Jammed XSFP4 | `tensorfold pull Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4@0a22bb46ecef3d0f5f96e41dc6011be12974fbf1` | Two GB10s at TP=2, or three at TP=3 over a ring of direct links: @Bizuayeu served it at both sizes. 160.2 GiB of weights; at TP=2 each GB10 holds [6.6 GiB less](https://huggingface.co/Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4#memory) than at block 16. | [Native CUDA](recipes/glm-5.3-flash-cuda.md), in 1.2.3 (#2041). Refitted from BF16 at block 32 with XSFP4's smoothing, each row's scales packed (`csf0_v1`, read only by this path), at XSFP4's speed. Its KL and top-1 are nearer BF16 than NVIDIA's two checkpoints', short of XSFP4's ([its card](https://huggingface.co/Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4#measured)). |
| GLM-5.3-Flash, Jammed XSFP4 NZ5 | `tensorfold pull Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4-NZ5@1c900ea0294e28a8e9ab56c1156c0338eed60aef` | Two GB10s at TP=2: @Bizuayeu served it. 160.2 GiB of weights. | [Native CUDA](recipes/glm-5.3-flash-cuda.md), in 1.2.10 (#2894). Jammed XSFP4 refitted with E2M1's -0 code read as +5 (`NVFP4_NZ5`, read only by this path). Nearer BF16 than Jammed XSFP4 ([its card](https://huggingface.co/Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4-NZ5#measured)). |
| GLM-5.3, EXLR8 `home` | `tensorfold pull kindlingai/glm-5.3-exlr8-k2-k3-k4@f459f5d0272a529403dd9b3fd32f771f4250a0d4 --exlr8 home --node 0/2 --dir ~/models/glm-5.3-exlr8-home` | Two M5 Ultra Macs, 256 GB each; about 160 GB resident per Mac at 8k context / four streams. | [Two-Mac recipe](glm-5.3-exlr8.md). Use `--node 1/2` on the other Mac; Thunderbolt 5 and MCDMA required. No CUDA backend. |
| ERNIE-5.5-Flash-Preview, FP8 with MXFP4 experts | `hf download baidu/ERNIE-5.5-Flash-Preview --revision ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe --local-dir ~/models/ernie55` | Two GB10s at TP=2: @Bizuayeu served it. 154.5 GiB of weights; rank 0 loads 80.31 GiB of them. | [Native CUDA](recipes/ernie-5.5-flash-cuda.md), in 1.4.1 (#6679). Text and tools; the bundled DSpark draft with `--drafter`. |
| ERNIE-5.5-Flash-Preview, TFQ v6 4-bit experts (A8) | `hf download baidu/ERNIE-5.5-Flash-Preview --revision ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe --local-dir ~/models/ernie55`<br>`hf download Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8 --revision cced8660ebc62149fcdd4fd0edcd78ad8285f9a7 --include "moe_L*.tffp6" --local-dir ~/models/ernie55` | Two GB10s at TP=2: @Bizuayeu served it. The release's other weights with 126.5 GiB of routed experts; rank 0 loads 76.64 GiB of them. | [Native CUDA](recipes/ernie-5.5-flash-cuda.md#tfq-v6-routed-experts), in 1.4.1 (#6789). Every routed expert at 4.0 bpw on the A8 route; nearer BF16 than the release's MXFP4 experts by the three measures in [its card](https://huggingface.co/Bizuayeu/ERNIE-5.5-Flash-Preview-TFQ6-Uniform4-A8#at-a-glance). |
| Mistral 5 NemoChonk 95B-A7B, BF16/LBF11 + MXFP4 (or EXL3+LBF11) | Use a local `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint (`params.json`, `tekken.json`, shards). | Native CUDA (`tensorfold-nemochonk`, standalone build): measured on one DGX Spark GB10 (`sm_121`, 56.70 GiB total at 32K / 4 lanes; 32.47 plain / 51.13 drafted tok/s C=1, 121.0 tok/s code C=4) and RTX PRO 5000 72GB (`sm_120`); `--tp 2` also wired. Also served on Apple Silicon Metal (`tensorfold-native`) and Radeon Vulkan (`engines/vulkan_tf`, 64 GiB+ BF16-WMMA UMA). | [NemoChonk 95B recipe](recipes/nemochonk-95b.md); verbatim BF16 KV cache, built-in Tree-MTP drafter, and `--tp 1` Pixtral `--vision` / DFlash2 `--drafter` on CUDA ([head-screen receipts](receipts/nemochonk-cuda-head-screen/README.md), [long-context receipts](receipts/nemochonk-cuda-par-topk/README.md)). |
| LFM2.5-24B-A2B, MLX 4 / 6 / 8-bit | `tensorfold pull LiquidAI/LFM2.5-24B-A2B-MLX-4bit@667408d494bde191c2cb9dd4f4549827816b9275`<br>`tensorfold pull LiquidAI/LFM2.5-24B-A2B-MLX-6bit@1deec53eb49571e21cdcbf82fd5839248f07ed88`<br>`tensorfold pull LiquidAI/LFM2.5-24B-A2B-MLX-8bit@67ab417dd02d0c9545802a726df668620eae049d` | One Mac (M4 Pro checked), or one NVIDIA GPU with the 4-bit export (GB10 checked). | [Native recipe](recipes/lfm2.5-24b-a2b.md) ([CUDA](recipes/lfm2.5-24b-a2b.md#cuda)), [release history](../CHANGELOG.md). Weights: LFM Open License v1.0. |
| Qwen3.6-35B-A3B, MLX with MTP | `tensorfold pull TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP@81169a9bc511a27c1b4eedb77a2cd98ced431847` | One GB10; 20.9 GB checkpoint. | [Qwen3.6](recipes/qwen3.6-moe.md). Native CUDA receipt here. Metal also registers this model type; the recipe's Metal commands describe Python 0.6.6. |
| Qwen3.6-35B-A3B, NVIDIA NVFP4 with MTP | `tensorfold pull nvidia/Qwen3.6-35B-A3B-NVFP4@1355db6a052410cfd62085d94b58866fd0f2c3c5` | One GB10; 20.3 GiB on the device, 20.9 GiB with the drafter. | [Native CUDA](recipes/qwen3.6-moe.md#nvidias-nvfp4-checkpoint-native-cuda). Serve with `--drafter` naming the same checkpoint for MTP drafts. |
| Gemma 4 31B, MLX 4-bit | `tensorfold pull mlx-community/gemma-4-31B-it-4bit@696d436c404745a59f30e4939a658162b0a9e57f`<br>`tensorfold pull z-lab/gemma-4-31B-it-DFlash@eabd648301ce28583cc14757912e5e0f84e152e1` | One Mac (M5 Ultra checked), or one GB10 on CUDA. Pre-M5 Metal has a row path; the 31B DFlash drafter requires M5 tensor units. | [Native 31B on Metal](recipes/gemma-4-native.md), [CUDA commands](recipes/gemma-4-native.md#cuda), [CUDA qualification](../CHANGELOG.md#114). Metal uses the named DFlash drafter with `--drafter`; CUDA also qualifies the Google MTP assistant. `--vision` has Metal served checks; CUDA image cells remain unlaunched. |
| Gemma 4 12B, converted MLX 4-bit | `hf download google/gemma-4-12B-it --revision 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --local-dir ~/models/gemma-4-12b-hf`<br>`hf download google/gemma-4-12B-it-assistant --revision 46d4c6f13f0ac0ad827b915669b8df9b81c64c51 --local-dir ~/models/gemma-4-12b-assistant` | One Mac (M5 Ultra checked); converted text weights 6.3 GB, image weights 100 MB, plus assistant/caches. MLX 4-bit also served on one GB10. Pre-M5 Metal has a row path; the MTP assistant requires M5 tensor units. | [Convert and serve](recipes/gemma-4-12b-native.md). Upstream download needs `hf`; conversion needs Python, mlx and mlx-lm. Serving is native; [CUDA qualification](../CHANGELOG.md#114) includes the MTP assistant. `--vision` has Metal served checks; CUDA image cells remain unlaunched. |
| Step-5-Preview, converted affine | `hf download stepfun-ai/Step-5-Preview --local-dir ~/models/step5-preview-fp8` | One 256 GB Mac; text 166.9 GiB, MTP adds 2.5 GiB and vision 3.7 GiB. | [Convert and serve](recipes/step-5-preview.md). The documented 256 GB setup serves converted affine weights; converting the upstream FP8 download needs Python and mlx. |
| MiniMax-M3.1-Flash, community affine 3/4-bit | `hf download BobClawblaw/MiniMax-M3.1-Flash-MLX-mix34 --revision 9524999057e0d277d26438606e033e2191fb465c --local-dir ~/models/MiniMax-M3.1-Flash-MLX-mix34`<br>`hf download BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k --revision 916e7ca1044f1c3e7566163096243c940327224d --local-dir ~/models/MiniMax-M3.1-Flash-MLX-mix256k` | One 256 GB M5 Ultra; 203.7 GiB (32,768-token window) or 189.2 GiB (147,456), plus caches. | [MiniMax-M3.1-Flash](recipes/minimax-m3.1-flash.md). Set `MINIMAX_LOAD_LIMIT_GB`; images with `--vision`. Community checkpoints: lossy conversions of MiniMax's NVFP4 release (KL 0.244 / 0.295). MiniMax Community License. |
| Recursive Flint 40B-A2.5B, MLX INT4 | `hf download RecursiveSI/flint-int4 --revision 3b93f9053b530488405ae9fca51d4900d6ce21f0 --local-dir ~/models/flint-int4` | One M5 Mac; M5 Ultra checked; 21.4 GiB resident plus caches. M1-M4 untested. | [Flint](recipes/flint.md). Text and tools; always reasons. Optional `incoai/Flint-DFlash2` through `--drafter` on M5, up to four streams. |
| Bienenelfe-1 (formerly Kolibri-1), block FP8 (research) | `tensorfold pull Aleph-Alpha/Kolibri-1@e52eb4627d11516b0c01de49210ab5a4e4061444` | One NVIDIA GPU; GB10 measured; 78.9 GB checkpoint. | [Bienenelfe-1](recipes/kolibri-1.md). Text only; copy drafts, EAGLE-3 drafter with `--drafter`. |
| Liquid AI d1-3B, decisions | Not documented yet. | Native CUDA; RAM minimum not published. | [API section](run-guide.md#serve-flags). `/v1/systemone` and `/v1/decisions`. |
| Fish Audio Drama 3, speech | Not documented yet. | Native Metal or CUDA; GB10 measured. | [Release audio instructions](../CHANGELOG.md#110), [reference voices and dialogue speakers](drama-http-voices.md). `/v1/audio/speech` with [sampling controls](speech-sampling.md); checkpoint and `codec.pth` required. |
| Drama 3 pruned NVFP4, speech | `hf download plotarmordev/drama-3-NVFP4-Pruned --revision 494db08481db952f834b2241bce63fb3dfa72554 --local-dir drama-3-NVFP4-Pruned` | Native Metal or CUDA; roughly 21 GiB checkpoint plus runtime state. Not a minimum-RAM or cross-backend quality claim. | Packed experts, BF16 dense/tower weights and FP32 accumulation; no conversion. [Serve and check it](drama-3-nvfp4.md); the archived [receipt](receipts/README.md) `drama3-pruned-main` covers Metal and a GB10. |
| DeepSeek-V4.1-Flash-1214, EXL3 2.9 bpw with packed Engram (experimental, opt-in) | `hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir ~/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`<br>`hf download Sibbers/DeepSeek-V4.1-Flash-1214-engram-packed --local-dir ~/models/DeepSeek-V4.1-Flash-1214-engram-packed` | Native Metal only, one 256 GB Apple Silicon Mac. A community clean run served the full 1,048,576-token context in about 195 GiB of a 230 GiB budget. No revision pinned yet. | [256 GB Metal recipe](recipes/deepseek-v41-metal.md#serving-an-exl3-pack-with-engram-on-a-256-gb-mac). Experimental and not release-qualified: needs `TF_EXPERIMENTAL=deepseek` and the `tensorfold-dsv41` binary. Only the default exact prefill was checked; `twosum` and `turbo` prefill are opt-in and not bit-identical. |

### GLM-5.3: one machine or two?

The native release does not qualify GLM-5.3 on one machine. GLM-5.3 EXLR8 `home` needs two 256 GB M5 Ultra Macs;
[its recipe](glm-5.3-exlr8.md) gives both pull and serve commands. GLM-5.3-Flash is a different model:
its native Metal setup needs two M5 Ultras. Native CUDA has recorded TP=2 and TP=3 setups, including
FP4-Local and XSFP4 on two and three GB10s. The single-256-GB-Mac
GLM-5.3-Flash command in the older recipe is for Python 0.6.6, not this release.
For the NVFP4 path, see [GLM-5.3-Flash on CUDA](recipes/glm-5.3-flash-cuda.md) and what
[the contributed run](https://github.com/ashhart/TensorFold/issues/1040) on two GB10s covered.

DeepSeek checkpoints are not served by any release CUDA binary. Native Metal support remains experimental and requires
explicit opt-in.
MiMo's native backend is not in a release yet. Bonsai's ternary pack and Gemma 4 26B-A4B remain Python-only;
they are not native download recommendations. [Known issues](known-issues.md) lists current limits,
including Flash Next shared-session cache/performance behavior and the 27B's drafter limits.

## Models on disk

```sh
tensorfold pull TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit
tensorfold models
tensorfold models --json
tensorfold info TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit
tensorfold rm TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit
```

`pull` downloads a checkpoint into the Hugging Face cache and checks what it downloads against the Hub: large files by sha256, small files by their git blob sha1.
Large files come down in pieces over up to 16 connections, and an interrupted pull resumes with the pieces it lacks.
It refuses a checkpoint whose `model_type` has no native family, and fetches the 27B's DFlash2 drafter for `--drafter`. `info` shows one checkpoint's family, format, context and memory floor; for TFQ3 it also shows the row-sign declaration in `pw_v3_tables.bin`, so a folder holding only that file and `config.json` can be checked before the large download.
`models` reads this machine's chip, memory, GPU limit and memory bandwidth, then lists the chat checkpoints from [Pick a model](#pick-a-model) that fit, largest first.
Each line gives the memory the engine keeps (weights, any drafter and a 2 GiB margin; context and caches take more) and a one-stream speed with drafts as shipped: measured on this chip, or `~` estimated from a measurement on another chip of the same backend, scaled by memory bandwidth.
Quality is the share of TensorFold Web's 228-item quality suite the checkpoint answers right, greedy with thinking off, measured once a checkpoint with `tools/quality_suite.py`; each score's receipt is in [quality receipts](receipts/quality-suite), and `-` means not rated yet.
The line under it installs the checkpoint. `--all` also lists what needs more memory, two machines or the other backend. To narrow the catalog before pulling, filter with `--backend metal|cuda|hip|vulkan|cpu`, `--max-gb N` (or `--fit` for this machine's GPU budget), and `--min-params B` / `--max-params B` (in billions), with optional `--json`. Last come the cached checkpoints with a model type it knows.
A gated repo (one whose terms you accept on its Hugging Face page first, such as Llama or Gemma) or a private one needs your Hugging Face token.
`pull` reads `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`, then the one token file the `hf` tools read: the file `HF_TOKEN_PATH` names, else `$HF_HOME/token`, else `~/.cache/huggingface/token`, where `hf auth login` saves it.
It sends the token only to the hub's own host (`huggingface.co`, or the host of `HF_ENDPOINT`), never to the storage hosts the hub redirects downloads to, and never prints it.
When the hub refuses a repo, `pull` names it and says whether a token is missing or the token lacks access; without a token, Hugging Face refuses a mistyped repo name the same way.
`models --json` prints one document for programs: `schema` 1 and `models`, each cached checkpoint's `repo`, `family` and `model_type` (`family` is a display title and `model_type` is the key to match on), plus `machine` and `catalog`, each entry's `need_bytes`, `fit`, `tok_s` (null when unmeasured), `quality` (passed, items, share, suite digest and receipt; null when unrated), `on_disk` and `install`.
`tensorfold serve REPO` serves a cached checkpoint by its repository name.
`tensorfold serve --router` serves every cached checkpoint, or the models a `--router-config` file lists, at one address, each loaded when a request's `model` field names it; see [several models at one address](router.md).
`rm REPO` removes a cached checkpoint with all its snapshots, blobs and refs, and then the repo's folder.
`rm REPO@REVISION` removes one snapshot, named by a ref such as `main` or by its commit, and the refs that name it. Blobs another snapshot still links to stay.
Before deleting, it lists each snapshot and the bytes freed, counting a blob two snapshots share once, and asks.
`--yes` skips the question and is needed when stdin is not a terminal. `--dry-run` only lists.
A pull or removal already using this cache causes a busy refusal. After confirmation, removal checks a fresh plan.
If the cache changed, nothing is removed: review the new plan and retry. A snapshot held by a running server is refused by name.
External Hugging Face clients, older TensorFold binaries and programs writing cache paths directly do not share this lock.
Stop them before removing a checkpoint; concurrent external cache writes are not supported. The filesystem must support advisory locks.
On Windows the persistent cache lock is `.tensorfold-lock` in the cache root.
It takes a cached repo id, never a path, deletes only inside that repo's cache folder, and removes a link without following it.
TensorFold's own files inside a snapshot, such as the `--slide` originals in `.tensorfold-original`, go with the snapshot.
Flash Next packs and the learned, spilled and Recall states under `~/.cache/tensorfold` are shared rather than kept per repo, so they stay.
Stop a server that holds the checkpoint before removing it; `rm` refuses its leased snapshot by name.

## Model discovery

`GET /v1/models` (also `/models`) advertises each served name and alias. When the engine reports a finite
context window, each entry includes equal `context_length` and `max_model_len` integer extensions. These
are the loaded engine's effective prompt-plus-reply token limit, including any startup memory fitting;
they are not the default reply limit. An unspecified engine window omits both fields. Clients should
still handle per-request memory refusals: an advertised context is not a guarantee that every workload fits.

A model that thinks also carries an OpenRouter-style `reasoning`: `default_enabled`, `default_effort` (only
with `--reasoning-effort`), and `supported_efforts`, the levels its template names, highest first, then `none`
when the template has a thinking switch. A template that names no level leaves `supported_efforts` out. These
describe chat and Responses requests.
