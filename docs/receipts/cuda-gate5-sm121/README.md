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

The four-entry image was compiled on Linux arm64 with nvcc 13.0.88 from the CUDA sources of this change.
Folding three comments after the first receipt changed the source hash below but not the fatbin's.
The table records compiler output. It does not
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
| `tf_q4wide_dense` | 255 | 50,176 | 49,152 | 256 | 8 | 4/4 |

The contract cubin reader confirms all four register counts, shared sizes and launch bounds.
Only the generic kernel contains an STL and LDL in this image. The raw counts include 1,024
reserved bytes for kernels with a shared allocation. The SHA-256 values below identify this
single-target build with the kernels directory mounted at `/kernels`.

- `q4wide_dense.cu` — `3c440bd5d892ad17a32f307627e58652c3bb548c27f0c31047a64ce6ee1a3e6a`
- `dense.fatbin` — `1d8c35c8e4c6c31d6cc6da78d8d5731f6e5105c4ea223db4367dd3e6f3d6581d`
