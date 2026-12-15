# MiniCPM5 MoE (`minicpm5_moe`)

Host only: nothing is served and no kernel is added. `tensorfold serve` on Metal, CUDA or the engine-less build now
reads a `minicpm5_moe` folder and answers with its host admission. Either it names the first file, key or tensor that
does not match, or it states the admitted shape, the stored weight bytes and the key/value bytes a token. Then it
says that no Metal or CUDA kernels run the model yet.

| Checkpoint | Layout | Non-expert bytes |
| --- | --- | --- |
| `TensorFold/MiniCPM5-15B-A2.5B-TFQ-4.50` | `model-nonmoe-00001-of-00001.safetensors` + `moe_L01.tffp6` .. `moe_L27.tffp6` | 2,656,162,688 |
| `openbmb/MiniCPM5-15B-A2.5B` (BF16) | safetensors with every expert under `mlp.experts.N` and `mlp.shared_experts` | (all tensors) |

The model is `MiniCPM5MoEForCausalLM`:
- 28 layers at 2048 wide.
- Grouped-query attention with 32 query heads over 2 key/value heads of 128, and rotary at theta 5e6 over the whole head.
- A sigmoid output gate on each head's attention output.
- Layer 0 is a dense SwiGLU MLP of 8192 (`first_k_dense_replace: 1`).
- Layers 1 to 27 route each token to 16 of 160 SwiGLU experts of 512, add one shared expert of 512, and scale the routed sum by `routed_scaling_factor` 3.66.

## What the host package checks

`zig/src/families/minicpm5_moe/`:

- `config.zig` admits the release's `config.json` with its own values. It refuses by key:
  - another model type or architecture;
  - a key no module reads (for example `scale_emb`, `dim_model_base` or `norm_topk_prob`);
  - a dtype other than `bfloat16`, an activation other than `silu`, or `rope_scaling` that is not null;
  - geometry the reference cannot run.

  Keys the release omits are not defaulted.
- `names.zig` names every stored tensor with its shape and dtype, for both layouts. For the release, the index's 228
  tensors and its `metadata.total_size` match byte for byte. The gated `q_proj` has 8192 rows (each head's query,
  then its gate), and each router has a float32 `e_score_correction_bias`. The test proves that both are what make
  the total add up.
- `checkpoint.zig` reads the index (or a single `model.safetensors`) and every header. It refuses by name a missing,
  extra, retyped, reshaped or misplaced tensor, and a `total_size` that disagrees. `sidecars.zig` requires one
  TFQ v6 `moe_LNN.tffp6` per MoE layer, holding 3 x (160 + 1) projections, and refuses a sidecar for the dense
  layer 0, a sidecar past the last layer, or any sidecar beside a BF16 checkpoint. Admission reads each sidecar's
  header only: its flags, and its tensor records, scales, vectors and weight words in order inside the file, as the
  core TFQ v6 validator bounds them. It does not read the records or check checksums or shapes. `sidecars.bind`
  binds a sidecar's `eNNN` and `shared` projections through `core/tfq6_moe_layout.zig`, with every XXH64 checked;
  serve does not call it yet.
- `fit.zig` plans the stored weights, 28,672 BF16 key/value bytes a token (15,032,385,536 over the full 524,288-token
  window) and a float32 working set a row. Admission names the shortfall and the longest context that fits.
- `reference.zig` runs the forward one token at a time over a key/value cache. It computes each op in float64 and
  stores each result as BF16 where a torch BF16 module stores it. Router logits, sigmoid scores and routing weights
  are kept in float32. `oracle.zig` is a second transliteration, layer by layer over whole sequences with no cache.
  The tests require the two to agree bit for bit on synthetic models with the release's flags and with every flag
  flipped. Hand-checked tests cover:
  - routing: picks by score + bias, weights from the unbiased scores, normalized, then scaled by 3.66;
  - the dense layer 0 and top-k sparsity;
  - the gate: zero gate rows exactly halve each head;
  - the shared expert.

```sh
zig build test-minicpm5-moe-host
```

## Open points before kernels

The release files fix the tensor set and every shape. The reference also follows these choices, which the files do
not pin and which the published modeling code must confirm:
- sigmoid scoring with the correction bias used only to pick experts;
- normalization of the picked weights;
- the query-then-gate order inside each head's rows of `q_proj`;
- rotate-half rotary over the full head;
- no embedding or residual scaling;
- the BF16 layout's expert names (`mlp.experts.N.*_proj`, `mlp.shared_experts.*_proj`), which follow the release's
  `mlp.gate` naming but need the BF16 release's own index to confirm.

A wrong choice here changes logits without changing any shape. Agreement with the reference implementation on the
release's weights needs those weights and stage dumps, as do the Metal and CUDA kernels.
