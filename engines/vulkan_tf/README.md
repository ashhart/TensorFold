# TensorFold `vulkan_tf`

Standalone bare-metal Vulkan 1.2-1.4 LLM & VLM inference engine, Zig SPIR-V compiler, GPU TFQ3 quantizer, heterogeneous hardware interop (MALL streaming, XDNA 2 NPU, VCN), C ABI, Python SDK, and OpenAI server for all AMD GPUs (RDNA 2, RDNA 3, RDNA 3.5 Strix Halo/Point, RDNA 4) on Windows and Linux.

Zero HIP. Zero ROCm. Zero DirectML. Zero Vulkan SDK. Zero external shader compilers (`glslang`, `shaderc`, `amd_comgr`).

## Capabilities

- **Direct Vulkan 1.2-1.4 Runtime (`src/vk.zig`, `src/gpu.zig`, `src/os.zig`)**: Dynamically loads `vulkan-1.dll` (Windows) or `libvulkan.so.1` (Linux), dispatches directly via `vkGetDeviceProcAddr`, zero descriptor sets on hot compute ops (64-bit `VK_KHR_buffer_device_address` in 128-byte push constants), `HOST_CACHED` SDMA readback staging, persistent `VkPipelineCache`, and live RDNA ISA / VGPR / SGPR / LDS dumps.
- **Clean-Room Zig SPIR-V Compiler (`src/spv.zig`, `src/kernels_*.zig`)**: Validated SPIR-V emitted directly from Zig for wave32 FP16/BF16/Q4/Q8/QK4/TFQ3 GEMV, 144-byte contiguous `qk4_256` tile packer + streaming `.vktf` pack cache (5.0 GB/s `ReadFile` -> `HOST_CACHED` staging -> GPU copy), hardware 16x16x16 WMMA (`VK_KHR_cooperative_matrix`, including `K_TILE=64` 128-bit burst Split-K `gemm_wmma_qk4_m16` + `splitk_reduce`, fused `gemm_wmma_qk4`, `gemm_wmma_q4`, `gemm_wmma_q8`, `gemm_wmma_bf16`, and double-buffered `gemm_wmma_f16_dblbuf`), wave32 FlashAttention GQA, Qwen3.5 Gated DeltaNet, Sparse MoE, Nemotron-H Mamba-2 SSD, LFM2 ShortConv, DeepSeek/GLM MLA, Qwen3.5-VL / Gemma 3 SigLIP Vision Transformer, and GPU Argmax.
- **Heterogeneous Hardware Interop (`src/xdna_npu.zig`)**: optional MALL-preserving SPIR-V `OpLoad Nontemporal` streaming (`VULKAN_TF_MALL_STREAM=1`, verified `global_load_b128/b32 ... slc dlc` on RDNA 3.5), clean-room Windows MCDM (`gdi32.dll` `D3DKMT*`) & Linux `/dev/accel` AMD XDNA / XDNA 2 AIE2P NPU discovery + live MCDM device open/protocol negotiation (`50 TOPS`, `8x4=32` tiles on Strix Halo `0x1022:0x17f0`), zero-copy `VK_KHR_external_memory_win32` GPU->NT `HANDLE` export, and VCN hardware video decode/encode (`H.264`/`H.265`/`AV1`) queue discovery.
- **Speculative Decoding, General GGUF, Inkling-2-Mini Looped MoE, Serving, Quantizer & SDK**: Native GGUF v2/v3 loader (`src/gguf.zig`, `src/config.zig`, `src/weights.zig`, `src/tokenizer.zig`) for BOTH standard architectures (`llama`, `mistral`, `mixtral`, `qwen2`, `qwen3`, `qwen3moe`, `gemma`, `gemma2`, `gemma3` across `Q4_K_M`/`Q4_K_S`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`F16`/`BF16`/`F32` with ByteLevel + SentencePiece Metaspace `scores` tokenization, `rope_interleaved`, `rope_freqs.weight`, automatic `QK4_256` repacking, and warm `.vktf` pack caching) AND the 48-visit looped MoE Inkling-2-Mini / `nokeepai/Inkling-2-Mini-Prime` engine (`src/inkling2.zig`, `src/kernels_inkling2*.zig`), DFlash2 block-diffusion speculative decoding (`--draft` for Qwen, `--dflash2` for 5-layer Inkling-2 DFlash2 in `src/dflash2_ink2.zig` with 2-tap dynamic grouped convs, fused `grouped_conv_norm` side-1 conv + residual + RMSNorm + 7-wave lockstep `absorb`/`draft` overlap eliminating 10 dispatches and up to 17 GPU barriers per draft step, top-16 CandidateSelector, 0.5 ms GPU-gathered 32K hot-vocab `lm_head`, and 100% mathematically lossless `T > 0` Leviathan/Chen rejection sampling), 3-pass 40-CU parallel MoE bucket builder + GPU `vkCmdDispatchIndirect` zero-empty-WG MoE dispatch, 128-bit `v4u32`-LDS (`ds_store_b128`) + bit-exact IEEE-754 packed `v2f16` QK4 dequant + software-pipelined 2-CTA/CU `128x128` MoE `Gate+Up+SiTU->F16` (`191` VGPRs) and `128x256` MoE Down (`188` VGPRs) + 0-epilogue-barrier vectorized `v4f32`/`v2u32` epilogues across `K_TILE=64` 8-wave `128x64` dense QK4, 56-VGPR `gemm_wmma_qk4_m16_v4`, `64x64` Split-K F16 `LoopCtrl`, 119-VGPR fused 3-role QKV `LoopCtrlUpBlend` + FP16 `y` output mode + 21-VGPR 128-bit `rms_norm_f16_inout`, 36-VGPR `1,024 B`-LDS 128-bit `v4f32` `AttnRes` + 31-VGPR `512 B`-LDS 128-bit `LoopNormPair*`, 4-wave transposed `BM=64 BN=16` zero-LDS-softmax register-Q Flash-Rel-Attention (`12.5 KiB` LDS) + 8-wave cooperative `attn_decode_multi` sharing a single KV DRAM read across all `rows=2..8` verify queries and 3 GQA heads (`ATTN_MAX_SPLITS=64`, cutting 128K KV traffic up to 8x) + 8-wave 14-VGPR `attn_prep_prefill` + 8-wave hardware WMMA `rel_bias`, 55/57-VGPR direct-FP16-act `M4` bucketed MoE GEMV + Split-K=2 KV projections, 8-row/thread 128-bit `v4f32` ShortConv prefill, official `DSpark` Markov-GRU speculative decoding (`--dspark mtp.safetensors`, `v3` fused `[q;k;v]` + `[gate;up]` QK4 packing, `markov_w1`-ranked 32K/65K remapped hot-vocab table, dynamic lossless GPU reach early-exit + 16-CU parallel `dspark_recurrent` + lockstep overlapped `absorb`/`draft`, `0.17 s` warm cache, 0 spills across all pipelines), optional `--tfq3` 3.5-bit FWHT-128 overdrive, full OpenAI HTTP/SSE `serve` (for ALL standard safetensors, standard GGUF, AND Inkling-2 + DFlash2/DSpark with multi-turn KV prefix reuse), hybrid KV+GDN+Mamba-2 prefix cache, `/v1/stream-parallel` lockstep batched waves, pure-Zig PNG/BMP/TGA/PPM/base64 VLM loader (`--image` / `image_url`), GPU TFQ3 (`.tffpw`) + multi-threaded affine quantizers (`vulkan_tf convert`), C ABI (`include/vulkan_tf.h`, supporting safetensors, standard GGUF, and Inkling-2 + DFlash2/DSpark), and pure-stdlib Python `ctypes` SDK (`python/vulkan_tf/`).

## Build (Zig 0.17.0)

```sh
# From engines/vulkan_tf or parent TensorFold root (`zig build vulkan-tf`)
zig build -Dtarget=x86_64-windows --release=fast
zig build -Dtarget=x86_64-linux-gnu --release=fast
```

Use the GNU target for a glibc-based Python SDK host; match Python's C runtime when targeting other Linux systems.

Host checks do not require a Vulkan device:

```sh
zig build test
python3 tests/test_suite.py --unit-only
```

The sparse-KV test skips unless `VULKAN_TF_TEST_PAGED_KV=1` enables its device check.
The router NaN test skips its device check unless `VULKAN_TF_TEST_ROUTERS=1` is set; Mesa's lavapipe is enough to run it.

On discrete GPUs the Inkling 2 MoE bucket sort runs as 2 dispatches (`ink2_moe_bucket_par_scatter_meta`) instead of the 3 that unified-memory devices keep. The host tests check its bucket order on the CPU against the 3-dispatch path and pin its SPIR-V slots and stores; only `vulkan_tf bench` (section 9b) runs both kernels on a device and fails when their outputs differ, so run it on a discrete GPU after changing either path.

## Usage

```sh
vulkan_tf info
vulkan_tf bench [--isa] [--hw-interop] [--device N]
vulkan_tf generate MODEL_PATH --prompt "..." [--draft DFLASH_DIR] [--dflash2 DFLASH2_DIR] [--dspark mtp.safetensors] [--draft-depth 7] [--image IMG] [--tfq3] [--no-pack] [--zero-copy]
vulkan_tf model-bench MODEL_PATH --prompt-len 1024 --tokens 128 [--dflash2 DFLASH2_DIR] [--dspark mtp.safetensors] [--tfq3]
vulkan_tf convert SRC_DIR DST_DIR --format tfq3 --profile 3.5b
vulkan_tf serve MODEL_PATH --host 127.0.0.1 --port 8080 --name local-model [--draft DFLASH_DIR] [--dflash2 DFLASH2_DIR] [--dspark mtp.safetensors] [--draft-depth 7]
```

For Inkling 2, set `VULKAN_TF_INK2_PREFIX_CACHE_DIR` to a local SSD directory to persist the shared system prefix across server restarts.
OMP requests can reuse that prefix while supplying their own workspace instructions.
On hardware with Vulkan sparse buffer residency and aliasing, set `VULKAN_TF_INK2_PAGED_KV=1` to share Inkling and DSpark global KV in 256-token device pages.
The server retains eight recent page-boundary checkpoints for edited prompts and branches.
The sliding-window and recurrent state still use bounded snapshots, and continuation from a shared partial page copies only the rows already written in that page.
Set `VULKAN_TF_INK2_PREFILL_CHUNK` to `4096` or `8192` to benchmark larger chunks with more GPU scratch space.
The default is `2048`.
On devices with BF16 cooperative matrices (`VK_KHR_shader_bfloat16`), `VULKAN_TF_NATIVE_BF16=1` sends BF16 projections and BF16 drafter heads through the native BF16 GEMM.
Unset, blank or any other value keeps the FP16-emulated BF16 GEMM and its output bytes.
An Intel integrated GPU that still runs SIMD8 (before Xe2) has no matrix engine, so cooperative matrices its driver reports are left off and the SIMD kernels run, as on a device without them; `VULKAN_TF_INTEL_IGPU_COOPMAT=1` keeps them. Every other device is unchanged.
`VULKAN_TF_GDN_CHUNK_SCAN=1` runs the Gated DeltaNet prefill recurrence over 16-row prefetched chunks with the default scan's per-row arithmetic; any other value keeps the default scan.

The server refuses a request that a web page on another origin makes (403), and on a loopback address it also refuses a request whose `Host` does not name this machine, so a page the user visits can neither drive the model nor read its replies. Replies carry no `Access-Control-Allow-Origin` header unless `VULKAN_TF_CORS_ORIGIN` names one origin to allow, exactly as a browser sends it, for example `VULKAN_TF_CORS_ORIGIN=http://localhost:3000`. Clients that are not browsers, such as curl and the OpenAI SDKs, send no `Origin` and are served as before.

Before an Inkling 2 load allocates anything, its weights, prefill scratch and KV are counted against the device-local heap less `VULKAN_TF_VRAM_RESERVE_MIB` (default `1024`, `0` for none), and a load that does not fit is refused.
A chat request's `thinking_budget` (tokens, above 0) caps an Inkling 2 reply's thinking: past it, the next tokens close the thought and the answer follows; the DSpark drafter path ignores it and logs so.
By default an Inkling 2 effort line renders as before; `VULKAN_TF_INK2_EFFORT_TEMPLATE=1` writes a numeric `reasoning_effort` in its shortest form (`0.5`, not `0.50`) and reads `chat_template_kwargs.reasoning_effort`.

## Verified Live Benchmarks (AMD Ryzen AI Max+ PRO 395, AMD Radeon 8060S Strix Halo `gfx1151`, Windows 11)

### Microbenchmarks & Hardware Interop (ALL PASS, 0 scratch spills)

| Benchmark | Latency | Throughput | Accuracy |
|---|---:|---:|---:|
| QK4 Packed GEMV (8192x8192, 144B tiles) | 0.164 ms | **230.3 GB/s raw (817.5 GB/s FP16-eq)** | `max_err=2.38e-6` |
| TFQ3 + FWHT-128 GEMV (8192x8192) | 0.095 ms | **353.2 GB/s raw (1,409.9 GB/s FP16-eq)** | `max_err=1.67e-6` |
| FP16 GEMV (8192x8192) | 0.772 ms | **174.0 GB/s** (21 VGPRs) | `max_err=2.03e-6` |
| Double-Buffered WMMA FP16 (4096^3 NT) | 7.195 ms | **19.10 TFLOPS** | `max_err=1.59e-4` |
| Fused WMMA QK4 Prefill (256x4096x4096) | 0.521 ms | **16.50 TFLOPS** | `max_err=1.34e-4` |
| WMMA QK4 M16 K64 Burst (8x8192x8192, sk=1) | 0.230 ms | **4.67 TFLOPS** (165.9 GB/s raw) | `max_err=5.21e-4` |
| WMMA QK4 M16 Split-K (8x5120x5120, sk=4) | 0.068 ms | **6.20 TFLOPS** (**221.7 GB/s raw**) | `max_err=4.48e-5` |
| Wave32 GQA Decode (8h/2kv, hd=256, kv=512) | 0.026 ms | **159.0 GB/s head** | `max_err=1.49e-8` |
| MALL-Preserving Nontemporal QK4 GEMV (8192x8192, `slc dlc`) | 0.238 ms | **159.1 GB/s DRAM** (53 VGPRs, bypasses 32 MiB MALL) | `diff_vs_std=0.0` |
| AMD XDNA 2 NPU (`0x1022:0x17f0`, Windows MCDM) + Win32 ExtMem | 0.517 ms export | **50 TOPS** (`8x4=32` AIE2P tiles, `proto=metadata`, 4 MiB NT `HANDLE`) | `live_dev_open=true` |
| Dedicated SDMA Transfer Queue (64 MiB) + VCN Media Queues | 0.733 ms | **183.0 GB/s (R+W)** / VCN H.264+H.265+AV1 dec+enc | exact |

### Live End-to-End LLM & VLM Inference on Radeon 8060S (`gfx1151`)

| Model | Format / Arch | Warm Load | Prefill | Decode | Notes |
|---|---|---:|---:|---:|---|
| `Qwen3.5-0.8B-4bit` | QK4 / Hybrid GDN+GQA | **0.35 s** | **7,666.7 tok/s** (512 tok) | **323.8 tok/s** (short) | 42/42 bit-exact vs `mlx_tf` |
| `Qwen3.5-0.8B-4bit` (VLM) | Pure-Zig PPM + SPIR-V ViT | 0.50 s | **4,739.5 tok/s** (84 tok) | **286.0 tok/s** | Correctly identified solid red image |
| `Qwen3.5-2B-4bit` | QK4 / Hybrid GDN+GQA | **0.70 s** | **5,983.1 tok/s** (512 tok) | **141.9 tok/s** (kv=512) | `+51.1%` prefill from backported `128x64_k64_v4`; streaming `.vktf` cache |
| `Qwen2.5-1.5B` | Raw BF16 (3.12 GiB) | 2.1 s | **3,687.5 tok/s** (256 tok) | **66.3 tok/s** | 32/32 bit-exact vs `mlx_tf` |
| `Qwen2.5-1.5B-Q8_0.gguf` | General GGUF -> QK4 (1.34 GiB) | **2.09 s** | **6,047.9 tok/s** (512 tok) | **186.9 tok/s** (short) / **120.2 tok/s** (kv=512) | 197 QK4 tiles + warm `.vktf` cache; `--no-pack` F16 bit-exact vs BF16 safetensors |
| `Qwen2.5-1.5B-tfq3` | GPU TFQ3 3.5-bit (1.09 GiB) | 1.57 s | 469.8 tok/s (512 tok) | **141.9 tok/s** (2.14x vs BF16) | Converted on GPU in 4.2 s (19.31 dB SNR) |
| `Nemotron-3.5-30B-A3B` | QK4 / 128-exp MoE + Mamba-2 | 113 s | 161.6 tok/s (14 tok) | **80.4-81.0 tok/s** | 17.5 GiB live on Strix Halo UMA |
| `Qwen3.8-27B-MLX-4bit` | QK4 / 64L Hybrid GDN+GQA | **5.04 s** | 132.8 tok/s (13 tok) | **14.3 tok/s** (~250 GB/s eff.) | 14.5 GiB QK4 packed (497 tiles) |
| `Qwen3.8-27B + DFlash2` | QK4 + Block-8 Split-K Diffusion | **5.54 s** | 148.2 tok/s (25 tok) | **40.6 tok/s** (**2.84x**, 4.41 tok/r) | 100% bit-exact C code (`98/191 = 51.3%` accept), backported `m16_v4` + `128x64_k64_v4`; 0.50 s warm drafter cache |
| `Inkling-2-Mini-Prime` | Lossless QK4 / 48-Visit 128-Exp Looped MoE | **5.08 s** | **2,235.7 / 2,211.0 / 1,980.7 / 1,719.3 / 1,115.4 tok/s** (`4K`/`8K`/`16K`/`32K`/`128K`) | **59.0 tok/s** (short) / **54.4 tok/s** (`kv=4K`) | 0 spills across all pipelines; 2-CTA/CU software-pipelined `128x128` MoE Gu+SiTU (`191` VGPRs) & `128x256` MoE Down (`188` VGPRs), transposed `BM=64 BN=16` zero-LDS-softmax register-Q Flash-Rel-Attention (`12.5 KiB` LDS) |
| `Inkling-2-Mini-Prime + DFlash2` | Lossless QK4 + Official 5-Layer `DFlash2` (`--dflash2`) | **5.25 s** (`0.23 s` draft) | **2,235.7 tok/s** (`4K`) / **1,115.4 tok/s** (`128K`) | **104.4 tok/s** greedy avg (**85.1** code / **97.8** reason / **130.3** math) / **93.1 tok/s** at `T=1.0` (**81.5** code / **77.0** reason / **120.7** math) / **50.7 tok/s** at `128K` | 5-layer DFlash2 with 2-tap dynamic grouped convs, top-16 CandidateSelector, 0.5 ms GPU-gathered 32K hot-vocab `lm_head`, dual F32+F16 `rms_norm`, 100% lossless `T > 0` rejection sampling, and 8-wave `attn_decode_multi` (`50.7 tok/s` at `128K`, `avg_accept=5.33`, `99.0%` accept) |
| `Inkling-2-Mini-Prime + DSpark` | Lossless QK4 (`nokeepai`) + Official `mtp.safetensors` | **4.84 s** (`0.17 s` draft) | **1,631.7 / 1,882.0 / 2,030.9 tok/s** (`pp512`/`pp1024`/`pp2048`) | **92.2 tok/s** (coding, 384 tok) / **89.7 tok/s** (`--think` math, 512 tok) / **91.8 tok/s** (`serve` HTTP/SSE) | 100% lossless full-200K target verification (greedy & `T > 0`); 0.0% accept-rate drop at `32K` hot vocab (`65.1%` coding / `59.5%` math) |
| `Inkling-2-Mini (--tfq3)` | 3.5-bit `QK3_128` v2 + FWHT-128 (10.7 GiB) | **3.00 s** | 892.4 tok/s (`pp512`) | **54.6 tok/s** (short) / **53.1 tok/s** (`kv=512`) | 128-bit coalesced packed-3-bit bursts, 3.3 GiB smaller VRAM footprint |

### Head-to-Head vs LM Studio `llama.cpp` Vulkan and ROCm/HIP (Same Strix Halo Windows 11 Machine)

| Model / Metric | `llama.cpp` ROCm/HIP (`916 MB` install) | `llama.cpp` Vulkan (`64 MB` install) | **`vulkan_tf` (single exe, zero SDKs)** | Delta vs ROCm / Vulkan |
|---|---:|---:|---:|---|
| Binary + Runtime Footprint | 916.2 MB | 64.2 MB | **8.8 MB** (zero SDKs/DLLs) | **104x smaller / 7.3x smaller** |
| `Qwen3.5-0.8B` Warm Load | 2,246 ms | 4,505 ms | **350 ms** | **6.4x faster / 12.9x faster** |
| `Qwen3.5-0.8B` Prefill (`pp512`) | 5,187.8 tok/s | 5,337.1 tok/s | **7,666.7 tok/s** | **+47.8% / +43.6%** |
| `Qwen3.5-0.8B` Decode (short, 128 tok) | 198.7 tok/s | 231.0 tok/s | **323.8 tok/s** | **+63.0% / +40.2%** |
| `Qwen3.5-2B` Warm Load | 1,352 ms | 1,356 ms | **697 ms** | **1.94x faster / 1.95x faster** |
| `Qwen3.5-2B` Prefill (`pp512`) | 3,184.3 tok/s | 2,987.9 tok/s | **5,983.1 tok/s** | **+87.9% / +100.2%** |
| `Qwen3.5-2B` Decode (`tg512`, 128 tok) | 114.7 tok/s | 128.8 tok/s | **141.9 tok/s** | **+23.7% / +10.2%** |
| `Inkling-2-Mini` Prefill (`4K` / `8K` / `16K` / `32K`) | 415.1 tok/s (`pp613`) | 457.3 tok/s (`pp613`) | **2,235.7 / 2,211.0 / 1,980.7 / 1,719.3 tok/s** | **5.39x / 4.89x faster** |
| `Inkling-2-Mini` Standalone Decode (`tg`) | 30.5-31.8 tok/s | 36.2-36.9 tok/s | **59.0 tok/s** (lossless QK4) | **+86% / +60% faster** |
| `Inkling-2-Mini-Prime` Lossless Speculative Decode (`--dflash2`) | N/A | N/A | **104.4 tok/s** greedy (**85.1** code / **97.8** reason / **130.3** math), **93.1 tok/s** at `T=1.0`, **50.7 tok/s** at `128K` | **3.3x-4.2x ROCm / 2.8x-3.5x Vulkan** |

## Ergo configuration

Ergo reads the published `local_attention_window`, `global_attention_every_n_layers`,
`moe_routed_scaling_factor`, `first_dense_intermediate_size` and `num_dense_blocks` fields.
The first dense width is separate from the routed expert width. Missing or malformed required
geometry and policy fields are refused with the field name. The implemented routing policy is
`sigmoid_topk` with `moe_expert_output_rms_norm` enabled. Other policies are refused.
Supported Ergo geometry allows at most 256 experts and 128 layers; larger counts are refused by field name.


See [Inkling memory errors and effort hints](docs/memory-and-effort.md) for load-budget diagnostics, warm-cache failures, KV growth and request effort precedence.

The library also exports the `tensorfold_*` functions of [`include/tensorfold.h`](../../include/tensorfold.h), shared with `mlx_tf`; the [Python, JavaScript, Rust, Swift and C bindings](../../bindings/README.md) use them.

Non-editable Python SDK installs do not search the current working directory for the shared library or CLI binary; set `VULKAN_TF_LIB` and `VULKAN_TF_BIN` when loading binaries outside the package tree.
