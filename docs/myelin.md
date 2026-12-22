# Myelin

Myelin is an optional schedule-tuning runtime for Qwen3.8-27B on Metal and for Day-0 checkpoints on Metal and
CUDA. While the server is idle, it searches kernel schedule and launch parameters (never training model weights),
checks each candidate against the baseline kernel on synthetic inputs, and swaps in a variant only if it is faster
and its output bytes are equal. Day-0 is a separate, opt-in executor (`--myelin-day0`) for automatic onboarding of
a documented subset of decoder-only checkpoints on Metal and CUDA.

Everything here is off by default. Without these flags the server behaves exactly as it does without Myelin.

## Switches

| Flag | Default | What it does |
| --- | --- | --- |
| `--myelin` | off | Starts live schedule tuning for Qwen3.8-27B or a `--myelin-day0` model, and serves the `/myelin` page and `/v1/myelin/*` API. Without it those routes answer `501` and Day-0 runs baseline kernels only. |
| `--myelin-cache-dir DIR` | Qwen3.8-27B: automatic; Day-0: none | Overrides the Qwen3.8-27B schedule directory; Day-0 reads and writes disk schedules only when both `--myelin` and an explicit `--myelin-cache-dir DIR` are passed. It turns nothing on by itself. |
| `--myelin-no-cache` | off | Starts cold and disables disk cache reads and writes on both Qwen3.8-27B and Day-0, even when `--myelin-cache-dir` is supplied. |
| `--myelin-day0` | off | Opts into Day-0 automatic onboarding for supported decoder-only checkpoints on Metal and CUDA (admission rules below). Without it, neither Metal nor CUDA falls back to Day-0 automatically. |
| `--allow-myelin-install` | off | Opts into `POST /v1/myelin/install` (HTTP kernel source compilation/installation). Remains disabled by default even when `--myelin`, API keys, and an admin key are enabled. |

For Qwen3.8-27B, with `--myelin` enabled and no directory override, schedules use
`$HOME/.cache/tensorfold/myelin/<identity>.myelin`. If `HOME` is absent, no disk cache is used unless a directory
is supplied. `--myelin-no-cache` disables cache reads and writes even when a directory is supplied.

For Day-0, schedules are cached only with `--myelin --myelin-cache-dir DIR` (and without `--myelin-no-cache`),
writing `DIR/myelin-<chip>.myelin` and `DIR/day0-<chip>.myelin` on Metal or `DIR/day0-cuda-sm<sm>-<chip>.myelin`
on CUDA. Without `--myelin-cache-dir`, Day-0 never creates or writes under `$HOME`.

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
- **Test inputs.** The activations are BF16 values with exponents from 2^-12 to 2^12, so a change in
  summation order shows up in the bytes.

The comparison runs on these test inputs, not on every input a model can see. That is strong evidence, not a
proof: a variant could behave differently on other values. Myelin's own variants keep the served kernel's
order of operations by construction. Source from an install request (below) has only this comparison behind it.

## Installing a kernel

`POST /v1/myelin/install` compiles Metal source from the request. TensorFold Web's synthesizer and its Hive
install through this route too. **An installed kernel runs inside the serving process, on the serving device,
with access to that process's memory, including other requests' buffers.** The byte comparison cannot rule
out a kernel that reads or writes other buffers, or one that behaves differently on real inputs.

So the route refuses:

- with 501 when the server runs without `--myelin`;
- with 403 `myelin_install_disabled` unless the server was started with `--allow-myelin-install`;
- with 403 `keys_required` when the server has no API keys (`--api-key` or `--api-key-file`);
- with 403 `admin_required` for a key that is not an admin key (a key file entry with `[inference]` or `[read]`).

Only install source you would run inside the server yourself. `POST /v1/myelin/uninstall` returns a target to
its previous kernel, and `POST /v1/myelin/mode` with `{"mode":"baseline"}` returns every target to the served
kernels.

`POST /v1/myelin/graph/inspect` describes the served checkpoint only; a request that names a `dir` is refused
with 400.

## Day-0 admission

Day-0 (`--myelin-day0`) is **opt-in automatic onboarding for a documented subset of decoder-only checkpoints** on
Metal and CUDA. Without `--myelin-day0`, neither Metal nor CUDA falls back to Day-0 automatically.

Tuning performs **no weight training**: it searches kernel schedules and launch parameters only, promoting
candidates that pass synthetic 0-ULP byte comparisons and A-B-B-A timing checks. Matching TensorFold's own
baseline on generated inputs is strong evidence for schedule equivalence, not a proof across every input or
against an independent model implementation.

### Flags and defaults

- **`--myelin-day0`:** Opts into the Day-0 executor on Metal or CUDA. Without `--myelin`, Day-0 runs baseline
  unfused kernels, performs no background tuning, writes no cache files, and exposes no `/v1/myelin/*` API
  (all routes, including `POST /v1/myelin/install`, return `501`).
- **`--myelin`:** Enables live background kernel tuning and the `/v1/myelin/*` HTTP/SSE API.
- **`--myelin-cache-dir DIR`:** Explicit cache directory for saved schedules (`myelin-<chip>.myelin` /
  `day0-<chip>.myelin` on Metal; `day0-cuda-sm<sm>-<chip>.myelin` on CUDA). Only used when `--myelin` is also
  set and `--myelin-no-cache` is not set; nothing is written under `$HOME` by default.
- **`--myelin-no-cache`:** Disables disk schedule caching even when `--myelin-cache-dir` is given.

### Supported subset and refusals (Metal and CUDA)

Day-0 fails closed, naming the unsupported config key, tensor, or flag:

- **Geometry bounds:** Even `head_dim <= 256`, `hidden_size >= 64`, whole GQA/MQA query groups (`num_attention_heads % num_key_value_heads == 0`), `2..256` MoE experts, `top_k` in `1..16` (at most `experts`).
- **Weights and quantization:** BF16, F16, or F32 weights (F16/F32 converted to BF16 at load) or MLX affine `2/3/4/6/8`-bit quantization with group size `32`, `64`, or `128` (including per-module overrides). Unimplemented quantization methods (e.g. GPTQ, AWQ, FP8/NVFP4/EXL3) are refused by name.
- **Activations, norms, and positions:** `silu`, `gelu_tanh`, `gelu_exact`, `relu`, `relu2`; pre-norm, sandwich, and post-only RMSNorm/LayerNorm (including zero-centered `+1` weights and per-head or full-width QK-norm); RoPE (`default`, `linear`, `llama3`, `yarn`, `longrope`, partial rotary, dual local/global, NoPE), sliding windows, and Gemma/Granite multipliers and softcaps.
- **Hybrid and multimodal configs:** Text-only GQA/MQA, hybrid GatedDeltaNet linear attention, and Top-K MoE (with optional shared experts). Multimodal checkpoints that wrap text settings in `text_config` unwrap text tensors only and ignore vision/audio/MTP weights.
- **Refused architectures:** Encoder-decoder models, MLA (`kv_lora_rank` / `qk_nope_head_dim` / `qk_rope_head_dim`), Mamba/SSM, ALiBi, cross-attention, and unknown config keys or tensor layouts are refused by name.
- **Refused serving flags:** `--vision`, `--drafter`, `--slide`, `--kv-cache fp8`, `--prompt-int8`, `--loops`, `--tp > 1` / `--rank != 0`, `--learn`, `--recall`, `--spill`, and `--variant`.
