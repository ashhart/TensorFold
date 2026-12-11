# Myelin

Myelin is an optional runtime for Qwen3.8-27B on Metal. While the server is idle, it builds schedule variants of
the lane projections and helper kernels, checks each against the kernel main serves, and swaps in a variant only
if it is faster and its output bytes are equal. Day-0 is a separate, optional executor for the BF16 and MLX
affine 4/8-bit dense or MoE GQA layouts it implements, in checkpoints that no Metal engine serves.

Everything here is off by default. Without these flags the server behaves exactly as it does without Myelin.

## Switches

| Flag | Default | What it does |
| --- | --- | --- |
| `--myelin` | off | Starts the runtime for Qwen3.8-27B, or for a Day-0 model, and serves the `/myelin` page and the `/v1/myelin/*` API. Without it those routes answer 501. |
| `--myelin-cache-dir DIR` | Qwen3.8-27B: automatic; Day-0: none | Overrides the Qwen3.8-27B schedule directory; Day-0 uses an explicit directory only. It turns nothing on by itself. |
| `--myelin-no-cache` | off | Qwen3.8-27B starts cold and writes no cache; see the Day-0 exception below. |
| `--myelin-day0` | off | Lets Day-0 serve a model type that no Metal engine claims, if Day-0 admits it (below). Without it, such a model is refused with the same message as before. |

For Qwen3.8-27B, with Myelin enabled and no directory override, schedules use
`$HOME/.cache/tensorfold/myelin/<identity>.myelin`. If HOME is absent, no disk cache is used unless a directory
is supplied. `--myelin-no-cache` disables cache reads and writes even when a directory is supplied.

Day-0 currently caches only with `--myelin --myelin-cache-dir DIR`, in `DIR/day0_cache.json`. It does not
apply `--myelin-no-cache`; omit the directory to run Day-0 without a disk cache.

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
- with 403 `keys_required` when the server has no API keys (`--api-key` or `--api-key-file`);
- with 403 `admin_required` for a key that is not an admin key (a key file entry with `[inference]` or `[read]`).

Only install source you would run inside the server yourself. `POST /v1/myelin/uninstall` returns a target to
its previous kernel, and `POST /v1/myelin/mode` with `{"mode":"baseline"}` returns every target to the served
kernels.

`POST /v1/myelin/graph/inspect` describes the served checkpoint only; a request that names a `dir` is refused
with 400.

## Day-0 admission

With `--myelin-day0`, Day-0 serves a checkpoint only if its `config.json` and tensors are ones it implements.
It refuses, naming the key or tensor:

- **Config keys** other than its supported sizes, norms, rope, activation, embedding, dtype, bias/window,
  MLX quantization and MoE fields, and inert metadata such as `architectures` or token ids. Extra keys from
  Gemma, Granite and multimodal configs are refused by name.
- **Missing core values.** Geometry, maximum positions, norm epsilon, rope theta, activation and tied-head
  choice must be given. `head_dim` may be derived from hidden size over heads. Quantization mode defaults
  to affine; MoE width may use `intermediate_size`, and Mixtral routing is renormalized.
- **Values it does not implement:** an activation other than `silu`; rope scaling other than complete
  `llama3` (yarn, linear and dynamic are refused); a sliding window in use; `attention_bias` or `mlp_bias`
  other than false; a declared dtype other than `bfloat16`; a head dimension over 256 or odd.
- **Quantization:** only MLX affine 4/8-bit weights, with group size 32, 64 or 128 and one width/group for
  every quantized tensor. Per-module overrides and conflicting quantization declarations are refused.
- **MoE:** experts must occur in every layer, with 2 to 256 experts and top K from 1 to 16, at most the
  expert count. Qwen's `num_experts` requires `norm_topk_prob`; Mixtral's `num_local_experts` uses
  renormalized routing. `decoder_sparse_step`, if present, must be 1; `mlp_only_layers` must be empty.
- **Tensors:** only the implemented names, dtypes and config-derived shapes: BF16 weights, norms, biases
  and paired q/k norms; or MLX packed u32 weights with BF16 scales/biases when quantization is declared.
  Q/k norms and complete q/k/v bias sets must each occur in every layer or none; partial sets and a
  separate head on a tied model are refused.

Without `--myelin`, a Day-0 model runs Day-0's unfused kernels and has no `/v1/myelin` API.
