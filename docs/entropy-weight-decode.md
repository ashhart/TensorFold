# Entropy-coded MXFP4 and FP8 weights on Metal

`zig/src/core/entropy_weight.zig` codes a weight tensor without loss, and the kernels in
`zig/kernels/metal/core/entropy_weight_decode.metal` multiply by it. A SIMD group decodes the codes in its registers,
right where it multiplies them, so the GPU reads only the smaller stream from memory. The kernels do the plain
kernels' operations in the plain kernels' order, so a row's sums keep their bits.

**Status.** Every model loads coded tensors: the shared loaders decode them back to the checkpoint's own bytes
(see [Loading](#loading)), so the plain kernels run on them unchanged. No family runs the kernels below yet, and they
have not been compiled or timed on a Mac. The sizes below are exact. They bound the gain: a row product limited by
memory bandwidth can cover at most 1.07 to 1.20 times as many weights a byte read, and only if decoding keeps up with
memory. Measure that before wiring a family's projections to them.

**Cost.** Counted in the kernels' sources for one activation row, a coded FP8 row takes 1.6 times the plain kernel's
operations a weight, and a coded MXFP4 row 1.2 times Kimi K3's or 2.0 times DeepSeek V4.1's. So coding can only gain
where the plain kernel, reading memory at full speed, keeps the GPU's ALUs under about 64%, 80% or 51% busy.

## Sizes

Whole tensors of released checkpoints, or their first rows where the table says so. The coded bytes are everything the
device holds in place of the source: streams, padding, offsets and table. FP8's block scales stay as they are and are
in neither column. The tool decodes each tensor again and compares every byte before it prints a size.

| Tensor | Kind | Rows x columns | Source bytes | Coded bytes | Coded / source | Weight a byte read |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| DeepSeek-V4.1-Flash layer 3 `attn.wq_a` | FP8 | 1280 x 5120 | 6,553,600 | 5,470,924 | 0.835 | 1.198 |
| DeepSeek-V4.1-Flash layer 3 `shared_experts.w1` (first rows) | FP8 | 1152 x 5120 | 5,898,240 | 4,958,168 | 0.841 | 1.190 |
| Qwen3-4B-Instruct-2507-FP8 layer 0 `down_proj` (first rows) | FP8 | 1024 x 9728 | 9,961,472 | 8,528,428 | 0.856 | 1.168 |
| Qwen3-4B-Instruct-2507-FP8 layer 0 `gate_proj` (first rows) | FP8 | 4096 x 2560 | 10,485,760 | 8,867,728 | 0.846 | 1.182 |
| Qwen3-4B-Instruct-2507-FP8 layer 0 `q_proj` | FP8 | 4096 x 2560 | 10,485,760 | 8,912,872 | 0.850 | 1.176 |
| Kimi-K3 layer 1 expert 0 `w1` | MXFP4 | 3072 x 3584 | 5,849,088 | 5,281,644 | 0.903 | 1.107 |
| Kimi-K3 layer 1 expert 0 `w2` | MXFP4 | 3584 x 3072 | 5,849,088 | 5,281,052 | 0.903 | 1.108 |
| DeepSeek-V4.1-Flash layer 3 expert 0 `w1` | MXFP4 | 2304 x 5120 | 6,266,880 | 5,833,472 | 0.931 | 1.074 |
| DeepSeek-V4.1-Flash layer 3 expert 0 `w2` | MXFP4 | 5120 x 2304 | 6,266,880 | 5,851,684 | 0.934 | 1.071 |
| gpt-oss-20b layer 18 expert 0 `down_proj` | MXFP4 | 2880 x 2880 | 4,406,400 | 4,078,968 | 0.926 | 1.080 |
| gpt-oss-20b layer 18 expert 0 `gate_up_proj` | MXFP4 | 5760 x 2880 | 8,812,800 | 8,133,372 | 0.923 | 1.084 |

Revisions: `deepseek-ai/DeepSeek-V4.1-Flash` at `314113f8a7da`, `Qwen/Qwen3-4B-Instruct-2507-FP8` at `8591804019c8`,
`moonshotai/Kimi-K3` at `0352df43ab9a`, `openai/gpt-oss-20b` at `6cee5e81ee83`. To measure another tensor:

```bash
python3 tools/zig/entropy_weight_sizes.py model.safetensors TENSOR [--rows N] [--chains C]
```

## Loading

A coded tensor stays in its safetensors shard as four or five tensors beside the ones left plain. For the codes'
tensor `NAME` they are:

| Tensor | Holds |
| --- | --- |
| `NAME.ewd.meta` | U32 [32]: `TFEW`, version 1, the kind, the coder's shape, the plain tensors' dtypes and dims, and the SHA-256 of the plain bytes (codes, then MXFP4's scales) |
| `NAME.ewd.words` | U32: every strip's stream, then 32 zero words |
| `NAME.ewd.starts` | U32 [strips + 1]: where each strip starts, and where the last one ends |
| `NAME.ewd.table` | U32 [512] for MXFP4, [1024] for FP8 |
| `NAME.ewd.scales` | MXFP4 only, U8: the name of the scales tensor the group codes too |

There is no switch. `core/checkpoint.zig` (`Checkpoint`, mapped, lazy or bound) and `core/checkpoint_metal.zig` find
every group when a shard opens, through `core/checkpoint_entropy.zig` and `core/checkpoint_metal_entropy.zig`. Both
answer `NAME` and the scales' name with the plain dtype, shape and bytes, so a family's loader is unchanged. The
`Checkpoint` decodes a group on its first `get` and keeps it until it closes, as long as a mapped tensor lives. The
Metal checkpoint decodes it while the shard loads, into a shared buffer of its own, and drops the group's parts.

Decoding is checked before any byte is served, and every failure names the tensor and stops the load:

- the header: magic, version, kind, the coder's shape, and dims that hold exactly the bytes the shape codes;
- the parts: present, U32 rows of the counts the shape needs, and an MXFP4 scales name that is a plain name;
- the table: every entry a code of 1 to 8 bits (FP8: 10) with its value only in the bits the kernels place;
- the starts: from 0, in order, the last strip ending 32 zero words before the end, and each stream ending at its strip;
- the bytes: their SHA-256 equals the header's;
- the names: a name stored plain as well as coded, or coded twice, is refused.

A byte-range read (`readAt`, `locate`) of a coded tensor is refused by name, since its file holds no plain bytes.
`entropy_weight_load.write` makes a group's tensors, and decodes them back and compares every byte before it gives
them. On the host the loaders decode with the scalar `Coded.decode`, a cost paid once per load.

## The stream

A group is 32 codes of one row, the codes that share a scale. A strip is `blocks` blocks (4 by default) of
`32 / chains` rows and belongs to one SIMD group: lane `chains * o + c` takes groups `c`, `c + chains`, ... of the
block's row `o`. Those are the chains in which the plain kernels sum, so each lane decodes just the codes it multiplies.

The 32 lanes of a strip read one stream of 32-bit words. It holds each lane's first word, then each lane's second
word, and then repeats two things: the uncoded words of the next codes, one or two a lane, and a word for each lane
that has used up its first. Lanes ask together, and a lane's word is the one at its rank among the lanes that ask. So
each lane finds its word with one SIMD ballot and one bit count, and no lengths or lane offsets are stored.

| | FP8 (E4M3) | MXFP4 (E2M1, E8M0 scales) |
| --- | --- | --- |
| Coded symbol | the exponents of two codes, at most 10 bits | the magnitudes of two codes or one scale, at most 8 bits |
| Stored as is | signs and mantissas | signs |
| Table | 1,024 words | 256 words for magnitudes, 256 for scales |
| Symbols between refills | up to 3 | 4 |

There is one table a tensor. An entry's low five bits are its code's length. Its other bits are the symbol's, already
at their place in the `half2` or the fp32 scale that the kernel multiplies, so a lookup needs no conversion. Codes are
length-limited prefix codes (package-merge), numbered by length and then by symbol.

## What is refused

- FP8 tensors with a NaN code or a scale byte above 246, and MXFP4 scales above 240: the row kernels do not form those
  values exactly.
- Row products on FP8 with fewer than 8 chains or more than 32 groups a chain. Use 16 chains above 8,192 columns.
- `pack` returns null for a tensor that coding does not make smaller, and an error if the decoded bytes ever differ.

## Checks

- `zig build test` covers the coder and its host decoder: round trips, streams equal to the Python reference's, damaged
  streams, refusals and failed allocations.
- `zig build test-entropy-weight-load-host` runs the loaders in Debug and ReleaseSafe. Coded and plain checkpoints give
  equal bytes, the shared FP8 reader and MXFP4 row products give equal bits, and damage to every part is refused. The
  Metal checkpoint loader runs on host memory buffers.
- `python3 -m unittest entropy_weight_sizes_test` in `tools/zig` checks the size tool against the same streams.
- `tf-kernel-contract --only "core ewd"` on a Mac runs the four kernels through the gates of the
  [kernel contract](kernel-contract.md), and ten planted faults that must fail them.
