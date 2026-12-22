# Carry notes

These are historical M5 Max measurements against the recorded pre-rebase main, with both switches opt-in.

**Small-row Metal decode kernels.** Decode on Metal was launch- and occupancy-bound, not bandwidth-bound: the
weight-only projection gave a 1-8 row pass a few threadgroups, and Qwen4's TFQ expert blocks were off on M5.
`TF_WO_SPLIT=1` runs group-64 bf16, mlx4 and mlx8 projections of 1-8 rows as one thread a column group, summed
in the production kernel's order, so the bytes match; `TF_QWEN4_EXPERT_BLOCKS=1` now runs the block plan on M5
with a block dot that fixes the rate per launch and stages activations in threadgroup memory. Both are opt-in.

| Family | Gain (measured) | Where |
| --- | --- | --- |
| qwen4 (TFQ Ultra) | against main 77bd229, A-B-B-A twice: plain greedy 18.97 → 59.47 tok/s, drafted 23.25 → 69.99 tok/s; cold 2k-64k prompts no slower; tokens equal | M5 Max |
