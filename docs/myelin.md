# Myelin

Myelin is TensorFold's 0-ULP schedule-tuning runtime and universal Day-0 executor on Metal and CUDA. While the server
is idle, it searches kernel schedule and launch parameters for both prefill and decode (never training model weights),
verifies every candidate against the baseline kernel for 0-ULP byte equality, and swaps in a variant only when it is
faster and output-byte identical.

- **Zero-chore Day-0 (default ON for unseen architectures):** When you run `tensorfold serve <org/model-or-dir>` on a
  checkpoint that no handwritten family claims (or a Metal checkpoint a handwritten family does not support), TensorFold
  auto-pulls it (disable with `--no-pull`), automatically falls back to Day-0 (disable with `--no-myelin-day0`), runs
  live 0-ULP background schedule tuning for prefill and decode (disable with `--no-myelin`), and persists verified
  winners under `$HOME/.cache/tensorfold/myelin/` (disable with `--myelin-no-cache`).
- **Handwritten families (e.g. Qwen3.8-27B):** Handwritten families keep their exact default runtime unless you opt into
  live schedule tuning with `--myelin` or explicitly force the Day-0 executor with `--myelin-day0`.

## Switches

| Flag | Default | What it does |
| --- | --- | --- |
| `--myelin` | Handwritten: off; Day-0: on | Enables live 0-ULP schedule tuning and `/v1/myelin/*` routes for Qwen3.8-27B (and explicitly keeps them enabled on Day-0). Mutually exclusive with `--no-myelin`. |
| `--no-myelin` | off | Opts out of Day-0 live background tuning, disk schedule caching, and `/v1/myelin/*` operational routes (runs baseline kernels only). Mutually exclusive with `--myelin`. |
| `--myelin-cache-dir DIR` | `$HOME/.cache/tensorfold/myelin` | Overrides the hardware-keyed schedule cache directory when live tuning is active. It turns nothing on by itself on handwritten families. |
| `--myelin-no-cache` | off | Starts cold and disables disk cache reads and writes on both Qwen3.8-27B and Day-0, even when `$HOME` or `--myelin-cache-dir` is supplied. |
| `--myelin-day0` | Auto-fallback on unseen checkpoints | Forces the Day-0 executor on Metal or CUDA even when a handwritten family claims `model_type`. Mutually exclusive with `--no-myelin-day0`. |
| `--no-myelin-day0` | off | Disables automatic Day-0 fallback for unclaimed architectures (returns the standard no-backend refusal instead). Mutually exclusive with `--myelin-day0`. |
| `--no-pull` | off | Disables automatic Hugging Face checkpoint pulls when a repo ID is not yet cached locally. |

### Schedule cache locations

When live tuning is active and `--myelin-no-cache` is not set:

- **Qwen3.8-27B (`--myelin`):** `$HOME/.cache/tensorfold/myelin/<identity>.myelin` (or `DIR/<identity>.myelin` with
  `--myelin-cache-dir DIR`).
- **Day-0 Metal (default ON unless `--no-myelin`):** `$HOME/.cache/tensorfold/myelin/myelin-<chip>.myelin` and
  `day0-<chip>.myelin` (or under `DIR/` with `--myelin-cache-dir DIR`).
- **Day-0 CUDA (default ON unless `--no-myelin`):** `$HOME/.cache/tensorfold/myelin/day0-cuda-sm<sm>-<chip>.myelin`
  (or under `DIR/` with `--myelin-cache-dir DIR`).

If `HOME` is absent and no `--myelin-cache-dir` is supplied, no disk cache is read or written. `--myelin-no-cache`
and `--no-myelin` always prevent disk cache reads and writes.

### HTTP status codes when Myelin is inactive

When Myelin is inactive (a handwritten model without `--myelin`, or a Day-0 model started with `--no-myelin`):

- `GET /myelin` returns HTTP `200` with the dashboard HTML (showing inactive status).
- `GET /v1/myelin/status` returns HTTP `200` with `{"enabled":false,"mode":"baseline",...}`.
- `GET /v1/myelin/events` returns HTTP `200` SSE with `event: disabled`.
- All operational, receipt, source, graph, and mutation routes (`GET /v1/myelin/receipts`, `/source`, `/graph`,
  `/export-pckg`, and `POST /v1/myelin/install`, `/uninstall`, `/check`, `/mode`, `/step`, `/reset`, `/profile`,
  `/graph/inspect`, `/graph/fuse`) return HTTP `501`.

There is no split-K option: a schedule that changes split-K changes the order of a projection's sums, so the
search never tries one and the check refuses one.

The `/myelin` page explains itself: hovering a button, label or column heading shows a short note, and its Guide
(or the **?** beside a panel title) describes each panel, the checks, the genes and the search.

## Exact only

A variant replaces the served kernel only if its output bytes equal the served kernel's:

- **Lane projections.** A candidate is compared at every row count from 1 to its test rows, at most 64, and
  timed at one of them. A dispatch of more than 16 rows takes its shape's wide slot whether a prompt pass or a
  decode round made it: the served kernel has one key for both, and a wide dispatch has schedules a one-block
  round cannot use.
  A variant runs a dispatch only if it was compared at that many rows and timed no slower than the served
  kernel at that count of 16-row blocks. A promotion covers the block count it was timed at. While the server
  is idle the variant is timed at each other block count its slot dispatches, and compared at every row count
  past its test rows on the way, up to 128 (one dispatch of the served kernel's short key). Where it is
  slower, differs, or has not been checked yet, the dispatch keeps the served kernel.
  A candidate is timed against what a dispatch of its benched rows runs today, which is the served kernel
  wherever the variant in place does not run. `/v1/myelin/status` reports each shape's `checked_rows`,
  `served_blocks` (bit b set: it runs dispatches of b + 1 blocks) and `peak_rows`, and counts as witness calls
  only the dispatches the variant ran.
- **Helper kernels** (norms, the MLP activation, the group sums, the DeltaNet gate, attention's output gate and
  the MoE activation). These are compared at one row and replace the served kernel only in one-row (decode)
  dispatches.
- **Test inputs.** The activations are BF16 values with exponents from 2^-12 to 2^12 (plus adversarial high-dynamic-range
  outlier passes for fused add-norm), so a change in summation order shows up in the bytes.

The comparison runs on these test inputs, not on every input a model can see. That is strong evidence, not a
proof: a variant could behave differently on other values. Myelin's own variants keep the served kernel's
order of operations by construction. Source from an install request (below) has only this comparison behind it.

## Installing a kernel

`POST /v1/myelin/install` compiles kernel source from the request. TensorFold Web's synthesizer and its Hive
install through this route too. **An installed kernel runs inside the serving process, on the serving device,
with access to that process's memory, including other requests' buffers.** The byte comparison cannot rule
out a kernel that reads or writes other buffers, or one that behaves differently on real inputs.

So the route ALWAYS refuses:

- with `501` when Myelin is inactive (handwritten model without `--myelin`, or Day-0 with `--no-myelin`);
- with `403` `keys_required` when the server has no API keys (`--api-key` or `--api-key-file`), even when Day-0 live
  tuning is active by default;
- with `403` `admin_required` for a key that is not an admin key (a key file entry with `[inference]` or `[read]`).

Only install source you would run inside the server yourself. `POST /v1/myelin/uninstall` returns a target to
its previous kernel, and `POST /v1/myelin/mode` with `{"mode":"baseline"}` returns every target to the served
kernels.

`POST /v1/myelin/graph/inspect` describes the served checkpoint only; a request that names a `dir` is refused
with `400`.

## Day-0 admission

Day-0 admits checkpoints purely from **`config.json` fields and tensor graph shapes** — never from a hardcoded
`model_type` allowlist. Any new decoder-only `model_type` whose math and weights fall inside the supported
primitive set runs out of the box on Metal and CUDA and improves automatically as schedules are verified and
cached under `$HOME/.cache/tensorfold/myelin/`.

Tuning performs **no weight training**: it searches kernel schedules and launch parameters only, promoting
candidates that pass 0-ULP byte comparisons and A-B-B-A timing checks.

### Supported subset and fail-closed refusals (Metal and CUDA)

Day-0 fails closed, naming the unsupported config key, tensor, or flag:

- **Geometry bounds:** Even `head_dim <= 256`, `hidden_size >= 64`, whole GQA/MQA query groups
  (`num_attention_heads % num_key_value_heads == 0`), `2..256` MoE experts, `top_k` in `1..16` (at most `experts`).
- **Weights and quantization:** BF16, F16, or F32 weights (F16/F32 converted to BF16 at load) or MLX affine
  `2/3/4/6/8`-bit quantization with group size `32`, `64`, or `128` (including per-module overrides). Unimplemented
  quantization methods (e.g. GPTQ, AWQ) are refused by name.
- **Activations, norms, and positions:** `silu`, `gelu_tanh`, `gelu_exact`, `relu`, `relu2`; pre-norm, sandwich,
  and post-only RMSNorm/LayerNorm (including zero-centered `+1` weights and per-head or full-width QK-norm);
  RoPE (`default`, `linear`, `llama3`, `yarn`, `longrope`, partial rotary, dual local/global, NoPE), sliding
  windows, and Gemma/Granite multipliers and softcaps.
- **Hybrid and multimodal configs:** Text-only GQA/MQA, hybrid GatedDeltaNet linear attention, and Top-K MoE
  (with optional shared experts). Multimodal checkpoints that wrap text settings in `text_config` unwrap text
  tensors only and ignore vision/audio/MTP weights.
- **Refused architectures:** Encoder-decoder models (`encoder_config`, `decoder_config`, `is_encoder_decoder`),
  MLA (`kv_lora_rank`, `q_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`), Mamba/SSM (`ssm_state_size`,
  `mamba_num_heads`, `mamba_d_state`, `state_size`, `conv_L_cache`), ALiBi (`alibi`, `use_alibi`),
  cross-attention (`cross_attention_layers`), recurrent loop configs (`num_recurrent_steps`, `loop_settings`),
  and unknown tensor layouts are refused by name.
- **Refused serving flags:** `--vision`, `--drafter`, `--slide`, `--kv-cache fp8`, `--prompt-precision int8`,
  `--loops`, `--record` (CUDA), `--tp > 1`, `--rank != 0`, `--rope-yarn`, `--speed-up` (Metal), `--learn`,
  `--recall`, `--spill-gib`, and `--variant`.

## Independent Hugging Face parity verification

Use `tools/myelin_hf_parity.py` to verify real fixed-revision dense and MoE checkpoints against Hugging Face
`transformers` (PyTorch BF16) with live tuning OFF (`--no-myelin --myelin-no-cache`) and ON (zero-chore default):

```bash
python3 tools/myelin_hf_parity.py \
  --repo allenai/OLMoE-1B-7B-0125-Instruct \
  --revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e \
  --binary ./zig-out/native/bin/tensorfold-native \
  --backend metal \
  --out /tmp/myelin_hf_parity_olmoe.json
```

The harness checks top-1 agreement, logprob/logit max-abs-error and cosine similarity, greedy token SHA-256
determinism (tuning ON == tuning OFF), `/v1/myelin/status` and `/v1/myelin/receipts` status codes, and zero
cache writes under `--no-myelin --myelin-no-cache`. Executed Metal and CUDA receipts live in
[`docs/receipts/myelin-day0-hf-parity.md`](receipts/myelin-day0-hf-parity.md).
