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
