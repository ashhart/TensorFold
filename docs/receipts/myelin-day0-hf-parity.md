# Myelin Day-0 Independent Hugging Face / PyTorch Parity Receipts

Independent real-checkpoint parity verification comparing fixed-revision Hugging Face `transformers` (`5.27.1`, `torch 2.16.0`, `torch.bfloat16`) against `tensorfold-native serve --myelin-day0` on both **Metal** and **CUDA**, with live tuning **OFF** and **ON** (`--myelin --myelin-cache-dir`).

## Summary Matrix (6 / 6 Executed Receipts Passing)

| Backend | Hardware | Checkpoint (Pinned Revision) | Architecture | First-Token Match vs HF | Exact 32-Tok SHA vs HF | Tuning ON == OFF | `/v1/myelin/receipts` (Off / On) | Mean Greedy Decode (Off -> On) | Raw Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cuda` | NVIDIA GB10 (CUDA SM12.1) | `allenai/OLMoE-1B-7B-0125-Instruct@b89a7c4bc24f` | MoE 64x top-8 BF16 (16L) | 3/3 | 2/3 | **3/3** | `501` / `200` | `61.6` -> `63.1` tok/s | [`cuda_olmoe_1b_7b.json`](myelin-day0-hf-parity/cuda_olmoe_1b_7b.json) |
| `cuda` | NVIDIA GB10 (CUDA SM12.1) | `Qwen/Qwen3-0.6B@c1899de289a0` | Dense Qwen3 QK-norm BF16 (28L) | 3/3 | 2/3 | **3/3** | `501` / `200` | `128.6` -> `137.4` tok/s | [`cuda_qwen3_0_6b.json`](myelin-day0-hf-parity/cuda_qwen3_0_6b.json) |
| `cuda` | NVIDIA GB10 (CUDA SM12.1) | `HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366` | Dense Llama BF16 (30L) | 3/3 | 2/3 | **3/3** | `501` / `200` | `293.7` -> `330.6` tok/s | [`cuda_smollm2_135m.json`](myelin-day0-hf-parity/cuda_smollm2_135m.json) |
| `metal` | Apple M3 Ultra (Metal) | `allenai/OLMoE-1B-7B-0125-Instruct@b89a7c4bc24f` | MoE 64x top-8 BF16 (16L) | 3/3 | 2/3 | **3/3** | `501` / `200` | `108.1` -> `111.7` tok/s | [`metal_olmoe_1b_7b.json`](myelin-day0-hf-parity/metal_olmoe_1b_7b.json) |
| `metal` | Apple M3 Ultra (Metal) | `Qwen/Qwen3-0.6B@c1899de289a0` | Dense Qwen3 QK-norm BF16 (28L) | 3/3 | 2/3 | **3/3** | `501` / `200` | `192.3` -> `203.0` tok/s | [`metal_qwen3_0_6b.json`](myelin-day0-hf-parity/metal_qwen3_0_6b.json) |
| `metal` | Apple M3 Ultra (Metal) | `HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366` | Dense Llama BF16 (30L) | 3/3 | 1/3 | **3/3** | `501` / `200` | `363.1` -> `364.8` tok/s | [`metal_smollm2_135m.json`](myelin-day0-hf-parity/metal_smollm2_135m.json) |

## Exactness Bug Caught and Fixed by Independent Parity

Running live Metal Day-0 parity against `HuggingFaceTB/SmolLM2-135M-Instruct` caught a real tuner-vs-baseline divergence (`prompt[1]` and `prompt[2]` diverged when `--myelin` promoted `day0_add_norm` `NORM·TG256·V4`):

1. **Root cause:** `day0_kernels_attn.zig` compiled a scalar stride-256 `day0_fused_add_norm` baseline while `day0_codegen.zig` generated a vectorized `bfloat4` (and variable threadgroup-size) reduction with a different FP32 summation order. Single-seed uniform synthetic checks in `open_verify_day0.zig` missed the 1-ULP FP32 difference, which surfaced on real transformer residual outliers.
2. **Fix included in this PR:**
   - Deduplicated `day0_fused_add_norm` into a single source of truth (`day0_kernels_attn.add_norm_body` shared by `day0_kernels.add_norm_source`) using vectorized `bfloat4` loads at `TG=256` when `(hidden & 3) == 0`.
   - Locked `day0_add_norm` codegen/sweep on both Metal (`sgs_per_tg = 8`, matching `vec_load`) and CUDA (`warps = 8`, `block_x = 256`) to preserve exact FP32 reduction order against baseline.
   - Added an adversarial high-dynamic-range outlier pass (`eps = 1e-5`) to `verifyDay0AddNorm` in `open_verify_day0.zig`.
   - Aligned CUDA `/v1/myelin/status` JSON (`day0_cuda_tuner.zig`) to include `"enabled":true` matching Metal.
3. **Result:** Re-running live Metal Day-0 parity moved `SmolLM2-135M` from `1/3` to **3/3 exact tuning ON == OFF**, with all 6 Metal + CUDA dense and MoE receipts passing cleanly.

## Reproducing

```bash
python3 tools/myelin_day0_parity.py \
  --repo allenai/OLMoE-1B-7B-0125-Instruct \
  --revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e \
  --binary ./zig-out/native/bin/tensorfold-native \
  --backend metal \
  --out /tmp/metal_olmoe.json
```
