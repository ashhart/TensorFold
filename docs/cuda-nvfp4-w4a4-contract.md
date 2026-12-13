# CUDA sm_120a W4A4 NVFP4 routed-expert contract

The normal CUDA contract registers the online activation quantizer (`tf_nvfp4_quant_act_b16`), the W4A4 SwiGLU gate-up tile (`tf_nvfp4_w4a4_swiglu_sm120`), and the W4A4 FP32 down tile (`tf_nvfp4_w4a4_down_f32_sm120`) plus four planted red controls on `sm_120a`/`sm_121a`.
`QuantCase` checks every byte of quantized codes, block-16 E4M3 scales, and `inv_g` against `nvfp4_w4a4.reference.quantRow` across finite and padded-stride inputs.
`TileCase` executes `W4a4.run` on real packed `Nvfp4Experts` weights and `grouped.Router` 128-row plans, verifying W4A4 numerical parity, Gate 4 FP4-exact FP32 accumulation, repeatability, and live predecessor parity (`Nvfp4Experts` FACT128 cosine >= 0.98).

Planted controls fail Gate 3 (`shapes`) as required:
- `control: CUDA nvfp4_w4a4 quant drops last row`
- `control: CUDA nvfp4_w4a4 swiglu 2x global scale`
- `control: CUDA nvfp4_w4a4 down_f32 2x global scale`
- `control: CUDA nvfp4_w4a4 down_f32 skips item`

Host checks, without CUDA images or devices:

```sh
zig build test-nvfp4-w4a4-host test-nvfp4-w4a4-contract-host
zig build test-gradient-serving test-environment-host check-native-cuda-host
```

Device contract and resource checks on `sm_120`/`sm_121`:

```sh
zig build fatbins kernel-contract-fatbins install-cuda-contract-runner -Dnvcc="$NVCC" -Dsm=120
zig-out/bin/tf-cuda-test nvfp4-w4a4-contract
zig-out/bin/tf-cuda-test kernel-contract-limits zig-out/fatbin
zig-out/bin/tf-cuda-test kernel-contract
```

The resource records (`zig/src/core/contract/nvfp4_w4a4_records.zig`) stay pending on unmeasured compilers (`null`, `13.0`, `13.2`, `14.0`) and bind the measured `nvcc 13.3` tuples explicitly to release `13.3` via `pending_132.zig` (`min_sm = 80` for `tf_nvfp4_quant_act_b16`; `min_sm = 120` for both `sm_120a` FP4 MMA tiles).

## Nondefault approximate mode and qualification gate

Both `TF_FLASHNEXT_W4A4_PREFILL` and `TF_FLASHNEXT_W4A4_UP_ONLY` are strictly opt-in (`0` or `1`, default `0`, blank and invalid text refused at startup), and occupy distinct cost-cache form bits (`38` and `39`, preserving `gdn_vsplit` at bit `37`).
Because online activation quantization is approximate even with `TF_FLASHNEXT_W4A4_UP_ONLY=1`, promotion requires:
1. Default-off (`unset` and `0`) bit-identical outputs against `main`.
2. Live device contract passes (`nvfp4-w4a4-contract` gates 1-4 plus Gate 5 compiler receipts) on `sm_120a` and `sm_121a`.
3. Per-arm model-level quality and isolated `tools/perf_receipt.py` timing and peak-memory receipts for both `TF_FLASHNEXT_W4A4_PREFILL=1` and `TF_FLASHNEXT_W4A4_PREFILL=1 TF_FLASHNEXT_W4A4_UP_ONLY=1`.
