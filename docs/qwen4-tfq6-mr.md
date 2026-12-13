# Experimental multi-row TFP6 experts

`TF_QWEN4_TFQ6_MR=1` requests multi-row pre-quantized TFP6 experts and the fused
BF16 router. Unset/0 preserves main's expert kernels and workspace budget.
The strict flag rejects empty, whitespace and malformed text by name at startup.
It is independent of `TF_QWEN4_TARGET_NAX_Q8` and does not enable Metal 4.

MR serves hidden width 2048, intermediate width 512, 256 experts and top-8,
for up to 16 rows. A larger admitted batch reserves the 16-row plan and keeps
the existing kernels for wider passes. Unsupported geometry, pipeline limits,
compiler failure or workspace acquisition failure falls back to main. An active
older expert-block plan takes priority and prevents MR acquisition.

`metal_tfq6_mr.workspace` computes the exact five-buffer reservation used by
admission and loading. It validates row bounds and checks products, alignments
and totals. Loading reserves these bytes before placing layers, and refuses an
insufficient MR allowance before compiling pipelines or allocating buffers.
The optional loader releases all acquisitions on every normal-null return.
A failed optional fused-router pipeline does not discard usable unfused MR.
If optional acquisition fails, the conservative admission reservation remains.

Host tests exercise the real loader at every mandatory/optional pipeline and
buffer acquisition, library and SIMD-limit failure. They check zero retained
resources and exact-budget versus budget-minus-one behavior. These tests record
device boundaries and do not execute shader arithmetic.

The enabled path reorders expert sums and remains unqualified for main byte
equality. On M5 Ultra, compare every pick/weight, shared/routed expert output,
mix, recurrent/KV/logit word and final token ID against matched main before
timing. Repeat rows 1..16 and wider fallback, plain/drafted, fresh/resumed,
solo/concurrent and cancellation. Bind immutable checkpoint/tokenizer/assets,
compiler/device identities and canonical receipts. Use independent float64 and
replacement-byte references with planted nonfinite/repeat/tail/sum controls.
Historical same-build draft/plain equality and sampled token differences do not
qualify this carry, and no new device or performance result is claimed here.
