# Nemotron 3.5 Decision on native CUDA

The native CUDA engine serves NVIDIA's `NemotronForDecision` checkpoints (a Ministral 3 decoder read
bidirectionally, `model_type` `ministral3`): [NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
and its ModelOpt export [NVIDIA-Nemotron-3.5-Decision-8B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4).
It answers `/v1/systemone` only and writes no text. It is measured on a GB10 (sm_121) only.

```sh
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
zig-out/native/bin/tensorfold-native serve MODEL_DIRECTORY --name nemotron-decision --host 127.0.0.1 --port 8090
```

A request is the checkpoint's own: `{"model", "state", "questions": {name: {"type": "choice" | "noul" | "score",
"instructions", "criteria"}}, "read_kwargs": {"decision_attention_layout": ...}}`. The server renders
`decision_template.jinja` (any other template is refused), closes the state with the state-end token, ends each question
at the readout token, and reads `decision.json`'s code labels; an added token spelled in the request is read as plain
text, as `sanitize_control_tokens` does. Answers are transformers' `Question.answer` (`noul` also lists both
probabilities, as vLLM does), and `usage.input_tokens` counts every read.

- `state_sees_own_question` (the default): one read a question, the state copied into each; a request's reads run in
  one pass.
- `state_sees_no_questions`: one read; the state attends to itself, each question to the state and itself, positions
  restarting after the state.
- `state_sees_all_questions` is refused.

`--context` lowers the read window (default `max_input_tokens`, 131,072).

## What runs

| Responsibility | Files |
|---|---|
| Config, `decision.json`, ModelOpt formats | `zig/src/families/nemotron_decision/config.zig`, `quant.zig` |
| Weights: BF16 stacked, FP8 and NVFP4 parts | `weights.zig`, `weights_packed.zig` |
| One pass over packed groups (a trunk, branches over it) | `model.zig`, `project.zig`, `scaled.zig` |
| Norms, YaRN rotary, the Llama 4 query scale, SiLU, readout, activation quantizers | `zig/kernels/cuda/nemotron_decision.cu` |
| Attention over segment tables | `zig/kernels/cuda/nemotron_decision_bf16attn.cuh`, opt-in `nemotron_decision_fp8.cuh` |
| The engine, its queue | `zig/src/native/nemotron_decision.zig`, `nemotron_decision_batch.zig` |
| Prompt pieces and answers | `zig/src/server/nemotron_prompt.zig`, `nemotron_systemone.zig` |
| Kernel contract | `zig/tests/cuda/contract_nemotron_decision*.zig`, `zig/src/core/contract/nemotron_decision_records.zig` |

The BF16 checkpoint keeps torch's rounding points (RMSNorm, the three roundings of the rotary products, the query
scale, SiLU, the head's BF16 logit). Rotary tables are built on the device with `cosf`/`sinf` from the release's frozen
`inv_freq` words (`rope_inv_freq.txt`; transformers' float32 `pow` is one ulp off at one frequency). Only readout rows
go through the final norm, and only the candidate code rows of `lm_head` are read.

The NVFP4 checkpoint runs each projection in its stored format through cuBLASLt: per-tensor FP8 W8A8 with the static
input scale, or NVFP4 W4A4 with group-16 e4m3 block scales (weights tiled 128x4 at load). The norms and SiLU write
the next projection's codes directly.

## Switches

| Switch | Default | Effect |
|---|---|---|
| `TF_NEMOTRON_DECISION_FP8_ATTENTION=1` | off | FP8 attention (e4m3 Q.K and P.V, FP32 online softmax), sm_120a-class builds only; approximate |
| `TF_NEMOTRON_DECISION_BATCH=1` | off | one pass takes every waiting read that fits (16,384 rows or the window); NVFP4 replies may then differ from their solo runs |

## Accuracy and speed

See the pull requests' receipts for the measurements: agreement with NVIDIA's transformers reference on a 269-case,
707-question set in both layouts, and single-request latency from 650 to 32K tokens against vLLM on the same GB10.
