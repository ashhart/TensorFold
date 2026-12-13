# CUDA W8A8 FP8 prompt GEMM contract

The normal CUDA contract registers the rowwise activation quantizer (`tf_qmmf_quant_x_fp8_rowwise`) and all four `sm_120a` W8A8 FP8 prompt GEMMs (`mxfp8_bf16`, `mxfp8_f32`, `bf16_bf16`, `bf16_f32`) plus five planted red controls on `sm_120`/`sm_121`.
`QuantCase` checks every byte of `x_fp8` (in `qmmf` 16-element order) and `x_scales` (UE8M0) against the independent host reference across finite, padded-stride (`ldx > K`), and nonfinite (`NaN -> 0x7F`, `+/-Inf -> +/-448` with `UE8M0 = 0xFD`) inputs.
`GemmCase` exercises all four GEMMs through `qmmf_prompt_fp8.tryLaunch` on eligible shapes (`M >= 256`, `N % 64 == 0`, `K % 64 == 0`), checking W8A8 numerical parity, cosine against exact FP64, repeatability, nonfinite propagation, and E4M3-exact FP32 accumulation (Gate 4 cancellation witness).

Planted controls fail Gate 3 (`shapes`) as required:
- `control: CUDA qmmf_prompt_fp8 quant_x drops last row`
- `control: CUDA qmmf_prompt_fp8 mxfp8 scale 2x`
- `control: CUDA qmmf_prompt_fp8 mxfp8 tail row`
- `control: CUDA qmmf_prompt_fp8 bf16 scale 2x`
- `control: CUDA qmmf_prompt_fp8 bf16 tail row`

Host checks, without CUDA images or devices:

```sh
zig build test-qmmf-prompt-fp8-host test-qmmf-prompt-fp8-contract-host
zig build test-gradient-serving test-environment-host check-native-cuda-host
```

Device contract and resource checks on `sm_120`/`sm_121` with the matching CUDA compiler:

```sh
zig build fatbins kernel-contract-fatbins install-cuda-contract-runner -Dnvcc="$NVCC" -Dsm=120
zig-out/bin/tf-cuda-test qmmf-prompt-fp8-contract
zig-out/bin/tf-cuda-test kernel-contract-limits zig-out/fatbin
zig-out/bin/tf-cuda-test kernel-contract
```

The resource records (`zig/src/core/contract/qmmf_prompt_fp8_records.zig`) declare real launch identities (`threads = 256`, `min_sm = 120`, `dynamic = 0` for `quant_x`, `49152` for MXFP8 GEMMs, `41472` for BF16 GEMMs) and keep per-compiler usage pending until raw local compiler receipts exist.

## Nondefault approximate mode and qualification gate

`TF_QMMF_PROMPT_FP8_TC` is strictly opt-in (`0` or `1`, default `0`, blank refused at startup).
When unset or `0`, `apply()` does not load `qmmf_prompt_fp8_sm120` or allocate scratch, and eligible shapes (`M >= 256`) continue through the baseline `Lane` path unchanged.
Because `TF_QMMF_PROMPT_FP8_TC=1` dynamically quantizes activations (and online BF16 weights) to block-32 E4M3, it is a documented approximate mode.
Before promotion, require:
1. Default-off (`unset` and `0`) bit-identical outputs against `main` on eligible shapes.
2. Live device contract passes (`qmmf-prompt-fp8-contract` gates 1-4 plus Gate 5 raw compiler receipts) on `sm_120a` and `sm_121a`.
3. Measured model-level quality qualification for `TF_QMMF_PROMPT_FP8_TC=1` against exact defaults.
4. Isolated `tools/perf_receipt.py` A/B speed and peak-memory receipts bound to the final head.
