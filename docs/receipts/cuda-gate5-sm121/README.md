# CUDA Gate 5 resources on sm_121

## Qwen4 routed FP8 prompt kernels

The 2026-12-15 DGX Spark gate build for the first q4wide change reported the following
resources for the `q4wide_fp8` image. Both rows are provisional. The compiler release
and byte identity with the image built from `f0ee03ec` remain unconfirmed.

| Symbol | Registers per thread | Stack bytes | Raw shared bytes | Local bytes | Gate 5 static shared bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tf_q4wide_up` | 182 | 0 | 33,792 | 0 | 32,768 |
| `tf_q4wide_down` | 182 | 0 | 33,792 | 0 | 32,768 |

On sm_121, [the cubin reader](../../../zig/src/core/contract/cubin.zig) subtracts the
1,024 reserved bytes from the image's shared memory size. The result matches the four
8,192-byte panels in [the kernel](../../../zig/kernels/cuda/q4wide_fp8.cu).
Both kernels declare `__launch_bounds__(128)`. [Fp8Experts.run](../../../zig/src/cuda/experts.zig)
launches 128 × 1 × 1 threads with zero dynamic shared bytes and no cluster.

The [records](../../../zig/src/core/contract/q4wide_records.zig) use these observations
as provisional base values. Check the compiler release and both symbols against the
reviewed fatbin with `tf-cuda-test kernel-contract-limits zig-out/fatbin` before qualification.
Measurements for sm_80, sm_86, sm_89, sm_120 and later compiler sets remain pending.

## nvcc 13.0.88 measurement updates

Only sm_121 changed in these [base records](../../../zig/src/core/contract/measurements/main_130.zig).

| Change | Symbol | Registers per thread | Static shared bytes | Thread bound |
| --- | --- | ---: | ---: | ---: |
| `4cec39c18` changed prompt cache hints | `tf_nvfp4_fact128_down_f32` | 146 | 0 | 256 |
| `4cec39c18` changed prompt cache hints | `tf_nvfp4_fact_down_f32` | 146 | 0 | 256 |
| `4cec39c18` changed prompt cache hints | `tf_ck4_up_nvfp4_prompt` | 118 | 46,080 | 256 |
| `cc6a45ed1` specialized the row mix | `tf_ink2_mix_rows` | 54 | 656 | 512 |

## BF16 prompt projections

The five-entry image was compiled on Linux arm64 with nvcc 13.0.88 from the CUDA sources of this change,
which add `tf_q4wide_hc_norm` (`q4wide_hc.cuh`) to it. The table records compiler output. It does not
establish device execution or performance.

```bash
nvcc -fatbin -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
  -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
  --expt-relaxed-constexpr -std=c++20 -O3 --fmad=false --ftz=false \
  --prec-div=true --prec-sqrt=true -Izig/kernels/cuda \
  -gencode=arch=compute_121,code=sm_121 -Xptxas=-v,-warn-spills \
  -o dense.fatbin zig/kernels/cuda/q4wide_dense.cu
cuobjdump -res-usage dense.fatbin
cuobjdump -sass dense.fatbin
```

| Symbol | Registers | Raw shared B | Gate 5 shared B | Thread bound | Stack B | Spill store/load B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tf_q4wide_bf16_64` | 248 | 50,176 | 49,152 | 256 | 0 | 0/0 |
| `tf_q4wide_bf16_32` | 179 | 25,600 | 24,576 | 128 | 0 | 0/0 |
| `tf_q4wide_bf16_tiny` | 36 | 0 | 0 | 128 | 0 | 0/0 |
| `tf_q4wide_hc_norm` | 40 | 1,284 | 260 | 256 | 0 | 0/0 |
| `tf_q4wide_dense` | 255 | 50,176 | 49,152 | 256 | 8 | 4/4 |

The contract cubin reader confirms all five register counts, shared sizes and launch bounds.
Only the generic kernel contains an STL and LDL in this image. The raw counts include 1,024
reserved bytes for kernels with a shared allocation. The SHA-256 values below identify this
single-target build with the kernels directory mounted at `/kernels`.

- `q4wide_dense.cu` — `84786019b538fe1158c13517870a97188afc0d5337ec471959970428f4a06d95`
- `q4wide_hc.cuh` — `b3a23b7b45adf691d49f01b22a6e685a4a38d76ee7f680db5d6dacc667720253`
- `dense.fatbin` — `dfacd12557f4334c98d2c6e97a8f047791b7076ba986d96c11144284f5ec4286`

The image is byte-identical to main's `1a1d15934c`, built before `tf_q4wide_hc_norm`'s body became a template.

### sm_121 device contract for `tf_q4wide_hc_norm` at `52c035b83d`

Source commit `52c035b83d31`, on main `1a1d15934c`. The commit that adds this section changes only this file.
The test binary was built with `zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=<mode>` (nvcc 13.0.88)
and ran `tf-cuda-test kernel-contract q4wide qwen4_prompt_state` on a GB10 (sm_121). It printed these lines in
ReleaseSafe, and ReleaseFast printed the same lines:

```text
PASS sums q4wide_dense tf_q4wide_hc_norm (native rounding): within its bound at k 1; fp16 sums would miss 0x, bf16 0.5x (each stress output is pinned to the one bf16 value fp32 sums give)
PASS sums q4wide_dense tf_q4wide_hc_norm (hf rounding): within its bound at k 1; fp16 sums would miss 0x, bf16 0.5x (each stress output is pinned to the one bf16 value fp32 sums give)
CONTROL control: tf_q4wide_hc_norm with eps 1e-2: red at shapes, as planted
CONTROL control: tf_q4wide_hc_norm skips the last row: red at shapes, as planted
FAIL sums control: tf_q4wide_hc_norm summing its squares in bf16: output leaves its signed pointwise interval
CONTROL control: tf_q4wide_hc_norm summing its squares in bf16: red at sums, as planted
PASS limits live q4wide_dense tf_q4wide_hc_norm: 256 threads launched, the driver allows 256; 40 registers, 260 + 0 shared bytes (recorded 40, 260)
(filtered) SUMMARY 37 kernels: 37 pass gates 1-4, 0 fail, 0 known findings; 18 controls: 18 red as planted, 0 missed; 0 limit problems
```

Gates 1 to 3 pass for both rounding modes. The two shapes controls fail at byte 278,528 (eps) and byte 262,144
(last row) of the 17-row case.

## Prompt GDN

`qwen4_prompt_state` is generated by `zig/src/families/qwen4/cuda_prompt_state.zig` and compiled by `zig build` with
nvcc 13.0.88 for sm_121 (`--fmad=false --prec-div=true --prec-sqrt=true`). `ptxas -v` and the contract cubin reader
give:

| Symbol | Registers | Gate 5 shared B | Thread bound | Stack B | Spill store/load B |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4_gdn_prompt` | 61 | 2,060 | 1,024 | 0 | 0/0 |
| `qwen4_gdn_prepare` | 53 | 0 | 128 | 0 | 0/0 |
| `qwen4_gdn_recur` | 80 | 0 | 64 | 0 | 0/0 |
| `qwen4_gdn_finish` | 19 | 516 | 128 | 0 | 0/0 |

The table records compiler output only. Device equality is the contract's Gate 3.
