# Myelin

Myelin is an optional runtime for Qwen3.8-27B on Metal. While the server is idle, it builds schedule variants of
the lane projections and helper kernels, checks each against the kernel main serves, and swaps in a variant only
if it is faster and its output bytes are equal. Day-0 is a separate, optional executor for plain BF16 GQA
checkpoints that no Metal engine serves.

Everything here is off by default. Without these flags the server behaves exactly as it does without Myelin.

## Switches

| Flag | Default | What it does |
| --- | --- | --- |
| `--myelin` | off | Starts the runtime for Qwen3.8-27B, or for a Day-0 model, and serves the `/myelin` page and the `/v1/myelin/*` API. Without it those routes answer 501. |
| `--myelin-cache-dir DIR` | none | Where `--myelin` keeps the schedules it chose. It turns nothing on by itself. |
| `--myelin-no-cache` | off | `--myelin` starts cold and writes no cache. |
| `--myelin-day0` | off | Lets Day-0 serve a model type that no Metal engine claims, if Day-0 admits it (below). Without it, such a model is refused with the same message as before. |

There is no split-K option: a schedule that changes split-K changes the order of a projection's sums, so the
search never tries one and the check refuses one.

## Exact only

A variant replaces the served kernel only if its output bytes equal the served kernel's:

- **Lane projections.** The variant is compared at every row count from 1 to its test rows, at most 64. It then
  serves only those row counts; larger dispatches keep the served kernel.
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

- **Config keys** other than the architecture's own sizes, `rms_norm_eps`, `rope_theta`, `rope_scaling`,
  `hidden_act`, `tie_word_embeddings`, `head_dim`, the dtype, and metadata such as `architectures` or token
  ids. Gemma's, Granite's and multimodal configs are refused this way.
- **Missing values.** Every value Day-0 uses must be given; only `head_dim` may be absent, as hidden size
  over heads.
- **Values it does not implement:** an activation other than `silu`; rope scaling other than complete
  `llama3` (yarn, linear and dynamic are refused); a sliding window in use; attention or MLP bias flags; a
  dtype other than `bfloat16`; a head dimension over 256 or odd.
- **Tensors:** any tensor it does not read, any non-BF16 tensor, any tensor whose shape differs from the
  config's, q/k/v biases in some layers only, or a separate head on a tied model.

Without `--myelin`, a Day-0 model runs Day-0's unfused kernels and has no `/v1/myelin` API.
