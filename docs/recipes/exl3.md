# EXL3 weights

ExLlamaV3's trellis quantization (EXL3) is what many of the community's best low-bit NVIDIA checkpoints ship as:
`mul1` codebook at 2 to 6 bits for MiMo-V2.6-Flash, Qwen3.8-27B and Flash Next, `mcg` at 4 bits for
GLM-5.3-Flash.

## Where it stands

- The native engine has the format and a reference decoder in core (`zig/src/core/exl3_format.zig`, @akol1, #496),
  and Metal has a standalone EXL3 projection (`zig/src/core/exl3_projection.zig`, @akol1, #681). On CUDA, `qwen3_5`
  serves EXL3 packs of the Qwen3.5 models and of the dense Qwen3.8-27B ([using it](#using-it)). Flash Next's one- and
  two-rank CUDA integration is in review; see [its recipe](flash-next-cuda.md#exl3-checkpoints) for qualification scope.
- CUDA's EXL3 operators, projections and grouped routed experts landed in 1.1.0 (#740, #741, #806, #837). On CUDA,
  GLM-5.3-Flash runs its routed experts through them and `qwen3_5` serves dense EXL3 packs. Another family needs a
  loader for its EXL3 tensors before it can serve a checkpoint.
- The Python engine served EXL3 on CUDA from 0.3.6 to 0.6.6 through the module @vcruz305 wrote (#42): every codebook,
  widths 1 to 8 mixed per tensor, a row-invariant linear for 1 to 128 rows, and grouped routed experts, for the 27B,
  Flash Next and mixed-width packs. It is at the
  [`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6/src/tensorfold/cuda/exl3).
- This page's format description and arithmetic came with that module. The native decoder and the CUDA operators in
  review follow them.

The first native CUDA Flash Next slice uses 64 leaves of 8 expert IDs, the shared expert in leaf 63,
an FMA chain in pick order inside each leaf, and a fixed balanced tree above them. Leaf sums and tree
additions stay in float64; only the root rounds once to float32, round-to-nearest-even.
This differs from the unreleased 11-slot-chain prototype. The later TP slice partitions the same tree and
transports float64 partials without narrowing. Other Flash Next formats retain their existing reduction.
Empty siblings contribute their actual `+0` additions before the root's conversion, preserving the same
zero sign at every partition.

## Engine versions

The sections below describe the Python 0.6.6 engine's module: its files are under `src/tensorfold/` at the
[`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6), and its numbers were measured on that engine. The
format, the layer's arithmetic and the traps hold for any implementation.

## What a family has to say

A family whose CUDA engine reads every codebook and width declares it, and TensorFold checks the checkpoint's
`config.json` before downloading anything:

```python
QUANT_METHODS = {"cuda": ("mlx", "exl3")}
EXL3_VARIANT = "any"          # any codebook and any width of BITS (the average bits may be fractional)
```

A family that reads one variant declares it as a dict instead (`families/glm5_next`) and checks it in its own
`check()`. The per-tensor widths are the module's business, not the config's: one checkpoint mixes them across
layers, projections and the experts of one MoE layer, and `config.json`'s `bits` is only the model's average
(`head_bits` is the head's, `mtp_bits` the MTP head's).

## The format, in one paragraph

A quantized linear layer with K inputs and N outputs (both multiples of 128; ExLlamaV3 pads) is a group of
tensors under one prefix: `trellis` int16 `[K/16, N/16, 16 * bits]`, `suh` fp16 `[K]` (or the packed sign words
`su` int16 `[K/16]` of older checkpoints), `svh`/`sv` for the outputs, an optional fp16 `bias`, and a zero-size
marker tensor `mcg` or `mul1` naming the codebook (no marker: the original `3inst`). Each tile holds 256 values
in a circular bitstream; the codebook maps a 16-bit state to an fp16 value; the tiles' layout is the tensor-core
permutation. The exact bit arithmetic follows; `tests/test_exl3_format.py` checks `format.py`'s decoder against
one written from this description, bit by bit, for all 27 codebook-and-width combinations.

```text
The tile. A tile holds 256 values in R = 256 * bits bits (16 * bits int16 words). Its int16 words, read in pairs as
little-endian 32-bit words, form a circular bitstream of R bits read from the most significant bit of each 32-bit
word. Value p of the tile (p = 0..255) is decoded from the 16 bits of the stream that end at bit E(p) (exclusive,
wrapping around past the tile's last bit), taken as an unsigned integer s, first bit most significant:

    E(p) = (p + 1) * bits                                   integer bits
    E(p) = ((p + 1) * (2 * KA + 1) - ((p + 1) % 2)) / 2     bits = KA + 1/2: positions alternate KA and KA + 1
                                                            new bits, the odd positions taking the extra bit

and the codebook maps the 16-bit state s to an fp16 value:

    3inst  x = (s * 89226354 + 64248484) mod 2^32; x = (x & 0x8FFF8FFF) ^ 0x3B603B60;
           value = fp16(x & 0xFFFF) + fp16(x >> 16)         one fp16 addition, rounded to nearest even
    mcg    x = s * 0xCBAC1FED mod 2^32, then as 3inst
    mul1   x = s * 0x83DCD12D mod 2^32; h = 1024 + (the sum of x's four bytes);
           value = h * fp16(0x1EEE) + fp16(0xC931)          one fused multiply-add, rounded once (1/147.7, -10.39)

Value p lands in its tile at row 2 * (l % 4) + (j & 1) + 8 * ((j >> 1) & 1), column l // 4 + 8 * (j >> 2), where
l = p // 8 and j = p % 8: lane l of a warp holds values 8l..8l+7, exactly its B fragments of the two
mma.m16n8k16 of the tile (columns 0-7 and 8-15). The tiles make W_q [K, N], the weight in the rotated domain.

The layer. With H the 128x128 Sylvester Hadamard matrix scaled by 1/sqrt(128), applied to each block of 128 inputs
or outputs,

    y = x @ W + bias,   W = diag(suh) @ H_K @ W_q @ H_N @ diag(svh),
    so  y = ((((x * suh) @ H_K) @ W_q) @ H_N) * svh + bias

(``out_scales`` in the config only says whether the quantizer folded per-column scales into svh; the formula is the
same.) Splitting a layer keeps whole tiles and whole Hadamard blocks: by outputs, take columns of tiles and of svh
and all of suh; by inputs, rows of tiles and of suh and all of svh, and add the partial outputs.
```

## Using it

```python
from tensorfold.cuda.exl3 import format as exl3_format
from tensorfold.cuda.exl3.linear import Exl3Linear

layer = Exl3Linear.load(model_dir, "model.language_model.layers.0.self_attn.q_proj")
y = layer(x)                                  # x [1..128, K] fp16/bf16/fp32 -> y, same dtype
```

`load` reads one group with safetensors and copies the trellis, never changing it, into the read order the
kernel wants (`layout="strips"`: a 128-column block's tiles in k order, so a warp walks contiguous words).
`layout="stored"` reads the checkpoint's own order instead; both give the same bits.

To serve a whole checkpoint, walk `format.scan(model_dir).groups`, build one `Exl3Linear` per group, and treat
the checkpoint's plain tensors (`checkpoint.plain`: embeddings, norms, routers, sometimes a head) as ordinary
weights of the family's engine. `python -m tensorfold.cuda.exl3.inspect MODEL_DIR` prints exactly that split,
the bits per category, and every group that does not parse.

## The layer's arithmetic

```
y = ((((x * suh) @ H_K) @ W_q) @ H_N) * svh + bias        H = the 128x128 Hadamard / sqrt(128)
```

`rot_in` rotates the input once per call (fp16 out, as ExLlamaV3 does), `linear` decodes each k tile straight
into tensor-core fragments and multiplies in fp32. Rows are independent by construction: the k ranges of warps
and of K splits depend only on (K, N) (`plan(k, n)`), every sum runs in a fixed order, and `mma.m16n8k16` keeps
its rows independent, which is the verify path's contract (`docs/recipes/cuda.md`).

## Prompts

Prompt chunks take their own arithmetic, as the MLX 4-bit path's prompt matmul does (`src/tensorfold/cuda/exl3/prefill.py`): the
input rotation is decode's, W_q is decoded once a chunk into fp16, a fixed-tile fp16 GEMM with fp32 accumulation
multiplies it, and its epilogue rotates each 128-column block (the accumulator's bf16 high and low halves times
H) before `svh` and the bias. Tiles depend on the shape alone, so a row's bits never depend on its chunk and a
resumed prompt equals a fresh one; they differ from decode's, so the engines keep prompt ends and prefill a reply
again, as for the MLX checkpoints. A family's head, read one row a prompt, keeps the decode linear.

## Numbers

`tools/bench_exl3.py` prints this table. It cycles over enough weight copies to exceed L2, so these are DRAM
figures, medians of 9 runs of a CUDA graph of back-to-back calls on an idle DGX Spark (GB10), the same tensors
through ExLlamaV3's own `LinearEXL3`:

| MiMo-V2.6-Flash 2.50bpw tensor | bits | bytes | rows | TensorFold | ExLlamaV3 |
| --- | --- | --- | --- | --- | --- |
| `layers.0.self_attn.q_proj` | 2 | 12.6 MB | 1 | 57.0 us (221 GB/s) | 59.0 us (213 GB/s) |
| `layers.0.self_attn.q_proj` | 2 | 12.6 MB | 16 | 60.0 us (210 GB/s) | 65.9 us (191 GB/s) |
| `layers.2.self_attn.o_proj` | 3 | 12.6 MB | 1 | 72.9 us (173 GB/s) | 73.0 us (172 GB/s) |
| `layers.2.self_attn.o_proj` | 3 | 12.6 MB | 16 | 68.4 us (184 GB/s) | 63.5 us (198 GB/s) |
| `layers.41.self_attn.o_proj` | 6 | 25.2 MB | 1 | 114.0 us (221 GB/s) | 113.5 us (222 GB/s) |
| `layers.41.self_attn.o_proj` | 6 | 25.2 MB | 16 | 123.7 us (203 GB/s) | 116.0 us (217 GB/s) |
| `lm_head` | 6 | 468.7 MB | 1 | 2074.5 us (226 GB/s) | 2071.8 us (226 GB/s) |
| `lm_head` | 6 | 468.7 MB | 16 | 2113.0 us (222 GB/s) | 2045.8 us (229 GB/s) |

Rows cost little: every tensor above is within 5% from 1 row to 16, because one program's weights are decoded
once and reused by all its rows. 6-bit is at ExLlamaV3's level (221-226 GB/s of a 237 GB/s streaming ceiling on
this box) and so is 2-bit at 1 row (221 vs 213 GB/s). 2 bits is where the decode itself is the work (four weights
per byte), so the loader there has a warp fetch a k step's words as one coalesced run and hand each lane its two
words of a 16x16 tile by shuffle, and keeps the next k step in flight while the current one decodes; that is worth
40% at 2 bits (q_proj 156 -> 221 GB/s at 1 row, o_proj 76 -> 187) and 10-15% at 3 to 5 bits. Above 6 bits a step
is 224 or 256 B of words a warp and prefetching it measured 1-2% slower than loading per tile, so those widths
load per tile. What is left is the small-N 3-bit shapes at 16 rows (o_proj 184 vs 198 GB/s) and, on the 27B packs,
rows 8 and 16 of the 3-bit shapes, where the split a shape alone picks is 3-19% off the best cell of the
(K split, warps) grid. An earlier version of this kernel streamed the tiles through shared memory with `cp.async`; that was
three to five times slower than these per-lane cached loads on GB10, whose L1 serves a warp's 256-byte search
from one line.

## Traps

- `config.json`'s `bits` is the average, `head_bits` the head's. Read the width from each tensor's trellis
  (`16 * bits` words per tile), never from the config.
- Half bits (1.5, 2.5, 3.5) exist only with the `mul1` codebook, and their tiles are not a whole number of
  bits per value: the bitstream alternates KA and KA + 1 bits, so the window ends are `E(p)` of `format.py`,
  not `(p + 1) * bits`.
- `suh`/`svh` are scales, not signs: the sign of a weight lives in its 16-bit state. The packed `su`/`sv` words
  of older checkpoints are signs only (`1` bit set = -1), and `format.unpack_signs` expands them.
- A model may keep some tensors unquantized (a head, an MTP head, embeddings, norms): `scan` lists them under
  `plain`.
- The Hadamard blocks run along K and N, so both must be multiples of 128. A split of K must keep whole tiles
  and whole blocks: `plan` only ever splits 128-aligned k ranges.

### Consolidated Flash Next n-grams

Flash Next EXL3 packs may store `ngram_embedding.trellis` as one int16 `[rows, words]` tensor instead of
`ngram_embedding.shard_N.trellis`. Both layouts use the same scale-plus-160-values row codec. CUDA maps either
layout read-only and gathers only requested rows; the consolidated layout does not require re-sharding or
requantization. Admission treats the packed table as reclaimable mapped pages, while head metadata remains
resident. Mapped pages still consume physical RAM when touched; keep the normal cache/workspace reserve.

A backend-neutral Zig reference decoder for this format (@akol1, #496) lives at
`zig/src/core/exl3_format.zig`: the bitstream, the three codebooks, tile placement and
the Hadamard rotations, written deliberately naive (one bit at a time) so it reads
exactly like this page. It is the correctness oracle for the native tile decoders: the
standalone Metal projection (`zig/src/core/exl3_projection.zig`, @akol1, #681) today, and
a CUDA one to come; `zig test zig/src/core/exl3_format.zig` from the repository root
reproduces the numpy oracle on every codebook and width and on real checkpoint bytes
(the oracle vectors ship beside the test). Its real checkpoint bytes are one 128x128 block from
`UnstableLlama/Qwen3.5-2B-exl3-8.00bpw` (mcg codebook, 8.00 bpw), in `zig/tests/fixtures/exl3_oracle.bin`.

The scalar decoder and its oracle tests do not register an EXL3 model on their own; the native CUDA kernels below
are checked against them.

On Metal, one unrouted row goes through `tf_exl3_matmul_row` (`zig/kernels/metal/core/exl3_projection.metal`): each
lane owns one output column, decodes that column's 16 values of each k tile, multiplies them by the fp16 rotated input
(exact in fp32) and adds them in ascending k with `tf_exl3_matmul`'s TwoSum, then writes `high + low`; its bits equal
that kernel's. `zig build test-exl3-gpu` holds its decoded W_q bit-equal to `exl3_format.zig` and to the real block
above, and its sums bit-equal to the serial reference `zig/src/core/exl3_projection_row_ref.zig` and to
`tf_exl3_matmul_hoisted` at DeepSeek-V4.1's dense decode shapes.

Two to 16 unrouted rows go through `tf_exl3_matmul_rows{rp}x{q}` (`zig/kernels/metal/core/exl3_rows.metal`): q lanes
share a column, each decoding 16/q of its values in a k tile and taking the rest by shuffle, and each lane keeps rp
rows, every row with the one-row kernel's chain, so row r of a launch is bit-equal to that row launched alone. Two rows
always take it; 3 to 16 take it while `tf_exl3_matmul_hoisted` would launch fewer than 12 simdgroups a GPU core
(`Pipelines.gpu_cores`), the measured crossover on a 20-core M4 Pro and a 64-core M5 Ultra. `exl3_projection.gate_up`
runs an expert's w1 and w3 that way and then one epilogue, `tf_exl3_swiglu`: both rotate_outs to bf16, the clamped
SwiGLU and its act_quant round trip in `tf_dsv41_f_swiglu`'s expressions, bit-equal to that chain.

DeepSeek V4.1's routed experts on Metal (`zig/kernels/metal/deepseek_v41/experts_exl3.metal`) reuse those pieces per
(token, expert) pair: `tf_exl3_rotate_in` by pair, a slot kernel that gives each pair's sums in `tf_exl3_matmul_row`'s
order (so each equals that kernel run on the pair alone), an epilogue that rotates gate and up out to bf16 and applies
the MXFP4 lane's clamped SwiGLU and route weight, `tf_exl3_rotate_out` for the down, and the MXFP4 lane's combine.
Experts may differ in width and codebook. The serial reference is
`zig/src/families/deepseek_v41/metal/experts_exl3_ref.zig`; the kernel contract holds the lane bit-equal to it.

DeepSeek V4.1's Metal lane loads and runs EXL3 packs: `quant_method` in `config.json` picks the format, and
`zig/src/families/deepseek_v41/metal/weights_exl3.zig` reads every trellis group (dense projections, `wo_a` per
group as `attn.wo_a.slice.G`, the compressor, the indexer's keys and queries, Engram's `wkv`, the head and each
routed expert) into the layer's buffers, refusing a group whose shape is not the config's or whose width and codebook
the kernels do not decode. `exl3_lane.zig` runs the linears 16 rows a launch through the one-row and row kernels,
the shared expert's gate and up through `exl3_projection.gate_up`, and the routed experts through the slot kernels.
Each linear reads the input the FP8 lane gives its FP8 weight (act_quant'ed where the release quantizes it), so only
the weight format changes; CUDA's EXL3 lane feeds unquantized inputs, so the two backends may pick different tokens.
DSpark drafts run on FP8 blocks only: serve an EXL3 pack with `--no-drafts`. The boot checks the packed Engram tables
against the model folder's `engram.embed` tensors, which an EXL3 pack does not carry: list the release's two Engram
shards in the folder's index beside the pack.

## Native CUDA (Zig)

The Zig engine carries the same arithmetic as hand-written CUDA, ported from the Python engine's kernels so a
row's bits match it:

- `zig/kernels/cuda/exl3_decode.cuh`, `exl3_linear.cu`, `zig/src/cuda/exl3.zig`: the input rotation and the linear
  for 1 to 128 rows, every codebook and width (the `mul1` half steps included), with the K split planned from the
  layer's shape alone. `exl3.Dense` runs prompt rows in 128-row blocks of the same kernel, so a prompt row's bits
  equal its decode-row bits wherever its chunk starts; `qlinear.Weight` has an `.exl3` arm for both.
  The split counters are zeroed on the calls' stream when they grow, and each block's last program resets its own.
  On sm_90 and newer the input rotations and the linear, alone or grouped, go out as programmatic dependent
  launches: a linear loads its weights while the kernel before it finishes, then waits for its rows.
  `TF_EXL3_PDL=0` makes them plain stream-ordered launches with the same bits, to time a change without them or to
  rule them out when chasing a fault; below sm_90 they are plain already.
- `zig/kernels/cuda/exl3_experts.cu`, `zig/src/cuda/exl3_experts.zig`: grouped routed experts (member lists,
  each expert's rotation, gate and up, GLM's SwiGLU roundings, down and the weighted combine), widths mixed within
  a layer; an expert's member count never changes a row's bits.
- `zig/src/core/exl3_load.zig`: every trellis group of a checkpoint from its safetensors headers;
  `zig/src/cuda/exl3_upload.zig` puts a group, or a layer's experts, on the device.

`tf-cuda-test exl3 DIR` checks them: every width and codebook against float64 references built on
`exl3_format.zig`, row and chunk invariance, and, when `DIR` holds bytes the Python engine recorded on real checkpoint
layers, those layers bit for bit, two whole layers of RED-SNOW-5.3-Flash (a KDA and a DSA layer, all 288 experts
under real routing) included. The program that records them runs the Python engine and is not in this repository;
`none` skips those checks. `tf-cuda-test exl3-tp2 RANK HOST:PORT DIR` runs the GLM split rules on two ranks over
NCCL (output-column cuts, input-row cuts with fp32 partials summed rank 0 first, and the experts' intermediate cut)
and checks every rank's bytes and the sums the same way.

The Metal projection (#681) and these CUDA pieces are what a family's engine takes, through `qlinear` and
`exl3_experts`. On CUDA, `qwen3_5` serves EXL3 packs of the Qwen3.5 MoE models and of the dense
[Qwen3.8-27B](qwen3.8-27b.md#cuda), whose DFlash2 drafter reads the head through column views
(`exl3.Weight.columns`: whole 128-column blocks with the parent's strides).
