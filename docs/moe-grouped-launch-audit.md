# MoE grouped expert launch audit

This document records a static code-marker audit of `zig/src/families/` tracked under issue
`#3622` and checked by [moe_grouped_audit.py](../tools/zig/moe_grouped_audit.py). Static markers
screen for grouped-dispatch primitives in non-test Zig code (with comments and string literals
stripped); runtime per-backend prompt-and-decode verification and follow-up fixes remain tracked
under `#3622`.

## 1. Summary across `zig/src/families/`

Scanning all 64 family directories under `zig/src/families/` identifies 30 MoE directories:

- **24 GPU-served MoE families** carrying static grouped-dispatch / bucketing / plan-building code
  markers across CUDA, Metal, HIP, XPU, and Vulkan.
- **6 host-only / shared-helper MoE directories** with no full GPU MoE serve forward loop yet.
- **0 GPU MoE families missing static grouped-dispatch markers** at the family level; **7
  multi-backend or shared-helper families** still have individual backends without direct grouped
  markers in backend-named files (listed below for targeted `#3622` runtime follow-up).

## 2. GPU-served MoE families (24)

| Family | GPU backends | Direct backend markers | Representative grouped dispatch entry points |
|---|---|---|---|
| `deepseek_v41` | CUDA, Metal | CUDA, Metal | [block_moe.zig](../zig/src/families/deepseek_v41/block_moe.zig), [metal/experts.zig](../zig/src/families/deepseek_v41/metal/experts.zig) |
| `drama3` | CUDA, Metal | CUDA, Metal | [cuda/forward.zig](../zig/src/families/drama3/cuda/forward.zig), [metal/forward.zig](../zig/src/families/drama3/metal/forward.zig) |
| `ernie5_5` | CUDA | CUDA | [cuda_moe.zig](../zig/src/families/ernie5_5/cuda_moe.zig), [moe_local.zig](../zig/src/families/ernie5_5/moe_local.zig) |
| `flashnext` | CUDA, Metal, HIP, XPU | CUDA, Metal, HIP, XPU | [cuda_batch_moe.zig](../zig/src/families/flashnext/cuda_batch_moe.zig), [hip/forward.zig](../zig/src/families/flashnext/hip/forward.zig) |
| `flint` | Metal | Metal | [forward.zig](../zig/src/families/flint/forward.zig) (`expertsByExpert`, `affine_mm.gather`) |
| `gemma4` | CUDA, Metal, XPU | CUDA (Metal/XPU indirect) | [cuda_moe.zig](../zig/src/families/gemma4/cuda_moe.zig) |
| `glm` | CUDA, Metal | CUDA, Metal | [cuda_experts.zig](../zig/src/families/glm/cuda_experts.zig), [cuda_moe.zig](../zig/src/families/glm/cuda_moe.zig) |
| `glm_dsa` | Metal | shared `moe.zig` | [moe.zig](../zig/src/families/glm_dsa/moe.zig) (`Plan.build`) |
| `glm_loop` | Metal | Metal | [rdma_moe.zig](../zig/src/families/glm_loop/rdma_moe.zig) |
| `hy4_flash` | CUDA, Metal | CUDA, Metal | [fp8/mlp.zig](../zig/src/families/hy4_flash/fp8/mlp.zig), [metal_exl3_experts.zig](../zig/src/families/hy4_flash/metal_exl3_experts.zig) |
| `inkling2` | CUDA, Metal, HIP, XPU | CUDA, Metal (HIP/XPU indirect) | [metal/experts_plan.zig](../zig/src/families/inkling2/metal/experts_plan.zig), [hip_experts.zig](../zig/src/families/inkling2/hip_experts.zig) |
| `kimi_k3` | Metal | Metal | [experts.zig](../zig/src/families/kimi_k3/experts.zig) (`k.plan`) |
| `kolibri1` | CUDA, Metal | CUDA, Metal | [cuda.zig](../zig/src/families/kolibri1/cuda.zig) (`Fp8Experts`) |
| `lfm2_moe` | CUDA, Metal | CUDA, Metal | [cuda_forward.zig](../zig/src/families/lfm2_moe/cuda_forward.zig), [forward.zig](../zig/src/families/lfm2_moe/forward.zig) (`encodeGrouped`) |
| `ling` | CUDA, Metal | CUDA, Metal | [metal_moe.zig](../zig/src/families/ling/metal_moe.zig), [rdma_moe.zig](../zig/src/families/ling/rdma_moe.zig) |
| `minimax_m3` | CUDA, Metal | CUDA, Metal | [grouped_slots.zig](../zig/src/families/minimax_m3/grouped_slots.zig), [expert_choice.zig](../zig/src/families/minimax_m3/expert_choice.zig) |
| `muse_spark` | CUDA | CUDA | [forward.zig](../zig/src/families/muse_spark/forward.zig) (`bucketOf`) |
| `nemochonk` | CUDA, Metal | CUDA, Metal | [layer_moe.zig](../zig/src/families/nemochonk/layer_moe.zig), [kernels_exl3_moe.zig](../zig/src/families/nemochonk/kernels_exl3_moe.zig) |
| `nemotron` | CUDA, Metal, HIP, XPU | CUDA, Metal, XPU (HIP indirect) | [hip/moe.zig](../zig/src/families/nemotron/hip/moe.zig) |
| `qwen27` | Metal | Metal | [exl3_moe.zig](../zig/src/families/qwen27/exl3_moe.zig), [moe_gpu.zig](../zig/src/families/qwen27/moe_gpu.zig) |
| `qwen3_5` | CUDA, Metal, HIP, Vulkan | CUDA, HIP, Vulkan (Metal indirect) | [cuda_native_moe.zig](../zig/src/families/qwen3_5/cuda_native_moe.zig), [cuda_modelopt_experts.zig](../zig/src/families/qwen3_5/cuda_modelopt_experts.zig) |
| `qwen4` | CUDA, Metal, Vulkan | CUDA, Metal (Vulkan indirect) | [cuda_experts.zig](../zig/src/families/qwen4/cuda_experts.zig), [cuda_safetensors_experts.zig](../zig/src/families/qwen4/cuda_safetensors_experts.zig) |
| `step5` | Metal | Metal | [forward.zig](../zig/src/families/step5/forward.zig) (`expertsByExpert`, `affine_mm.gather`) |
| `uocr` | CUDA, Metal | Metal (CUDA via shared `prompt_plan.zig`) | [cuda_decoder_pass.zig](../zig/src/families/uocr/cuda_decoder_pass.zig), [prompt_plan.zig](../zig/src/families/uocr/prompt_plan.zig) (`TF_UOCR_GROUPED_PROMPT`) |

Note on `uocr`: prompt expert grouping is computed on the host via `prompt_plan.zig` for both CUDA
and Metal, and the Metal `ud_grouped_prompt` kernel path remains gated behind
`TF_UOCR_GROUPED_PROMPT` in [prompt_plan.zig](../zig/src/families/uocr/prompt_plan.zig#L6).

## 3. Host-only and shared-helper MoE directories (6)

| Directory | Status |
|---|---|
| `ergo` | Config, MXFP4 layout validation, and uneven expert-split math (no GPU serve loop yet) |
| `gigachat4` | Config, weight map, and standalone GatedNorm CUDA kernel (no GPU MoE forward yet) |
| `glm_ax` | MLX pack config, tensor map, and packing fixtures for GLM-5.3 |
| `gpt_oss` | Host-only router and MXFP4 reference tests |
| `qwen_shared` | Shared EXLR8 layout/reader helper imported by Qwen families |
| `river1` | Host config and safetensors layout admission for River-1-Base (no engine yet) |

## 4. Running the audit

```bash
python3 tools/zig/moe_grouped_audit.py --check
python3 -m unittest tools/test_moe_grouped_audit.py
```
