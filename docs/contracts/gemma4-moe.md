# Gemma 4 MoE CUDA contracts

`core.contract.gemma_moe` declares all twelve symbols in `gemma4_moe` and their
served shapes. The CUDA runner owns thirty-one fixtures: seventeen production output
registrations and fourteen planted controls. `contract_gemma_ops.zig` appends
these through `contract_gemma_moe.zig`; the image resolver uses `gemma4_moe`.

Prep and combine register both BF16 output planes and the FP32 64-element group
sums separately. Their references use FP64 norms and the checkpoint's BF16
rounding points. The BF16 router uses an independent dot reference and mirrored
integer accumulation stress, with host proofs for FP16/BF16 separation in all
three replay orders. The selection contract checks scaled softmax
weights, lower-ID ties, distinct legal IDs, and every field of the fused M=1
plan. A separate FP32 weight-output registration exercises simulated sums. NaN, positive infinity and all-negative-infinity softmax rows retain NaN
weights while publishing legal IDs. Finite rows remain in the same fixture.

The six expert entry points use the serving pack layout and non-identity member
plans, with eight active experts and all eight slots per token. They cover
2816-to-704 up and 704-to-2816 down, decode and 64-pair prompt tiles, partial
members, column tails, and 64-element K edges. FP64 affine references include the
GeGLU rounding points. Four-warp and prompt outputs must also equal one-warp
outputs on identical data; prompt plans are split into 16-member decode items
for that oracle. Reduced-accumulator simulations report their margins; the
nonlinear outputs do not claim a universal FP16/BF16 separation factor.

The fused head covers rows 1 through 16, the 262144-token vocabulary, all four
admitted hidden widths (2560, 2816, 3840 and 5376), short vocabulary tails, zero
rows of logits for ties, and persistent multi-tile blocks using the serving occupancy/SM-count limit. Its replacement hook
runs the existing segmented affine head with split-K equal to one, BF16 softcap,
and `tf_round_bf16_argmax`. Token and non-finite flag bytes must agree. A second
check compares every block's partial value, token and flag with those logits.
The reduction stage also has an independent host merge, including 255/256/257
partial boundaries, lowest-ID ties, invalid IDs, and OR of all three flag bits.
The head contracts declare selection outputs; projection accumulation remains
covered by the shared affine contracts and the exact unfused replacement hook.

Controls omit required inputs/outputs, mask invalid routing inputs, alternate
routing bindings, omit the eighth expert, or drop the final token/partial. They
run at their stated gate; the common harness supplies guard, input, overlap and
five-repeat checks. Host tests and consumer compilation do not execute these
GPU controls.

Launch records declare the actual threads and dynamic shared-memory sizes.
Their resource usage is explicitly pending (`registry.none`); the limit gate
refuses missing compiler receipts. No register count or zero-spill measurement
is inferred from host compilation. Qualifying the image still requires matching
CUDA compiler resource records, device gates and checkpoint comparisons.
