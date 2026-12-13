# Allotrope KV slab, host ABBA receipt

`zig/src/core/allotrope.zig`: one chunked byte arena shared by every layer, a
(layer, kv, block) virtual page table and a per-layer format policy. Dense bf16
everywhere is the fp16 arm; the q8 arm keeps the first two layers and the first
block of every layer dense and stores the rest affine Q8; the q4 arm does the
same at Q4. Quantized pages use the production host codec in `affine4_host.zig`
(group 64, bf16 scales and biases), not a new format.

Run: `zig build tf-allotrope-abba` on the head commit, x86_64 Linux host, Zig
0.17.0 from `.zig-version`, ReleaseFast. Shape is Qwen3.8-class: 36 layers,
8 KV heads x 128 head_dim = 1024 bf16 elements a row, 16384 tokens, 64-token
blocks. Order is fp16, q8, q4, q4, q8, fp16 (ABBA). Every arm decodes the same
generated token blocks, so slab bytes are directly comparable.

| Arm  | KV slab bytes | vs fp16 | fill (ms, two reps) | readout (ms, two reps) | Pages (k side) |
|------|--------------:|--------:|--------------------:|---------------------:|---------------:|
| fp16 |   2,415,919,104 |     -   | 6199 / 5977         | 241 / 216            | 9216           |
| q8   |   1,413,218,304 | -41.5%  | 8838 / 8426         | 1828 / 1580          | 9216           |
| q4   |     878,444,544 | -63.6%  | 8860 / 8445         | 1697 / 2010          | 9216           |

Slab bytes are deterministic across reps because the arena holds only sealed
whole blocks; sub-block tails stay dense in the pending buffer and mint no
pages on decode-step updates (the quadratic-page hazard from the MLX port's
first review).

Exactness: the parity section decodes every (layer, k/v) dense view from the
slab and from `LayeredCaches` (the naive per-layer dense reference) under the
same policy and compares element-for-element. `parity.q8` and `parity.q4` are
both true on this head, so the packed pages round-trip exactly through the
staging path a fused-SDPA consumer would read.

Byte counts match the omarchy-mlx port's independent GPU receipt exactly
(fp16 2415919104, q8 1413218304, q4 878444544), which cross-checks the policy
arithmetic, not just the codec.

Caveats: host-only measurement on one machine; fill_ms includes quantize work
that a real prefill overlaps, readout_ms is the staged-dequant cost a paged
attention kernel would amortize per block. Not yet wired to a serving path -
this is the allocator and table layer from the #2444 roadmap.

Raw output: `abba.json`. Test suite: `zig build test-allotrope-host`, 10/10
pass on the same head.
