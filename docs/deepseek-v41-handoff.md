# DeepSeek-V4.1 prefill hand-off (CUDA to Metal)

A GB10 pair prefills a prompt; a Mac decodes it. The hand-off is the state a prefill leaves behind, in a neutral
bf16/f32 form that is converted to the Metal engine's own cache layout on arrival.
The library is `zig/src/families/deepseek_v41/handoff/`; it is host-only and independent of the transport.

## What travels

Everything is bf16 or f32 in a neutral form; no CUDA or Metal byte format crosses the link.

| part | layers | dtype, shape | content |
|---|---|---|---|
| `swa` | every backbone layer (0..39) | bf16 `[min(upto,128), 512]` | the last window's keys, oldest first (positions `upto-rows .. upto-1`), normed and roped, fp8 NoPE dequantised exactly |
| `carry` | the ratio-2 KV sources (2, 8, 14) | f32 `[2, 512]` | the compressor's open-group row of position `upto-1`: kv then gate |
| `ring` | the DSpark blocks (40..42) | bf16 `[rows, 512]` | the drafter's last keys, `rows = min(upto, 128)`; optional |
| `comp@P` | the KV sources (2, 8, 14, 20) | bf16 `[n, 512]` | compressed rows `P*page_rows ..` of the paged pool, exact |
| `ixk@P` | the KV sources | bf16 `[n, 128]` | index keys of the same rows, exact |

`comp`/`ixk` windows are whole pages cut to at most 2 MiB (one MKVH frame each); `P` is the first logical page. The
mailbox frame limit is the reason for the cut: a part is one frame. The manifest is one `recurrent` layer per model
layer, `parts` in the order above, dims `{tap, channel}`; `prompt_tokens` is `upto`, `tp_rank` / `tp_size` name the
shard. Nothing is added to the wire: no new dtype, dim name or protocol.

Not shipped: token ids (the decoder holds the prompt, and the manifest's `token_sha256` is verified; Engram's lookback ids
are the last 3 prompt tokens), the position (it is `upto`), the CED stash (the decoder recomputes it), fp8 bytes.

## Why bf16

CUDA stores comp rows as 584 bytes (448 e4m3 NoPE codes with a UE8M0 scale per 64 dims, 64 bf16 RoPE dims, a pad),
index keys as 132 bytes (128 e4m3 and a power-of-two fp32 scale). The Metal engines store other formats:

| engine | window | pool row | index key |
|---|---|---|---|
| release lane (`metal/kv.zig` `Slot.initExactKeys`) | bf16 (1024 B), mirrored over `window + 16` slots | bf16 (1024 B) | 256 B bf16 (default `keys_stride = 256`; legacy 68 B opt-in) |
| served lane (`metal.Packed`) | bf16 1024 B (`.bf16`, default; legacy 528 B opt-in) | bf16 1024 B (`.bf16`; legacy 288 B opt-in) | 256 B bf16 (`.bf16`; legacy 68 B opt-in) |

CUDA fp8 decodes to bf16 without loss only when every scaled element fits bf16 exactly (`codec.zig` rejects inexact rows).
With default exact-bf16 landing (`Release.keys_stride = 256`, `Packed.format = .bf16`), real CUDA exports—including E4M3
index keys, 64-dim bf16 RoPE tails, and off-E2M1 compressor blocks—land bit-for-bit, and Metal index consumers
(`tf_dsv41_ix_scores_dec_bf16`, `tf_dsv41_ix_scores_dec_segs_bf16`, `tf_dsv41_c_copy_bf16*`) read the 256 B bf16 keys
directly without rounding or tolerance. Legacy 68 B / `.fp4` modes keep scalar mirrors (`fp4.zig`) that refuse any
off-grid row with `error.NotExact` rather than rounding.

## Shards

* **Replicated KV**: one producer, `tp_size 1`, the rank-0 view.
* **KV_SPLIT**: logical page `pg` lives on rank `pg % world`. Each rank exports a shard (`tp_rank`, `tp_size = world`):
  shard 0 carries `swa`, `carry`, `ring` and its pages, the others only their `comp`/`ixk` pages. The decoder pulls every
  shard into one import.
* The CUDA snapshot must hold the rings of every layer; a state without one is an error (`MissingRing`), never zeros.

## What a reader does

* **Protocol 1 reader**: refuses the manifest and every header as foreign (`BadManifest` / `Protocol`); it never lands a
  byte. Nothing falls back to a wrong layout.
* **Protocol 2 reader** (`fabric.decoder.pull` with `protocol = 2`): receives each part as a recurrent-layer part
  (`rows = 1`, `row_start` = part index). `p2.ShardSink` maps it to `Import.put`, which accepts exactly the parts of the
  plan its shape implies (name, dtype, shape, byte length; duplicates and unknown parts refused; every bf16 row and f32 carry finite).
  `Import.complete()` fails (`Incomplete`) until every part has landed. A release layout whose window ring or drafter
  ring holds fewer rows than the window is refused at `Import.init` (`RingTooSmall`), before any row lands.
* The decoder builds the shape itself: `upto` from the prompt it pulls, `shards` from its link set, the drafter rows
  `min(upto, 128)` or 0. `p2.check` compares a manifest with that plan exactly.

## Assumptions that the library cannot prove

* The Metal engines compute the same normed, roped, compressed row as CUDA for the same tokens, to bf16 noise. The
  library converts layouts; it does not make two engines agree. A first comparison run measures it.
* The drafter ring of a position is `p % 128`-indexed on both sides. A wrong drafter ring only lowers draft acceptance.
* A ratio-2 carry is the projection of position `upto-1`; only the odd-`upto` case occupies a slot on Metal (the other is
  reset: kv 0, score `-inf`).

## Tests

`zig build test-dsv41-handoff` (host only): codec exhaustively against independent tables, packers against independent
f64 references, plan partitions, export-to-import round trips for both Metal layouts (replicated, split 2 and 3 shards,
split `swa`/`ring` parts, short, odd and even `upto` with both real off-grid CUDA exports in `.bf16`/256 B mode and on-grid legacy `.fp4`/68 B controls), poisoned-carry `NonFinite` controls and legacy `.fp4`/68 B `NotExact` refusals, protocol 2 end to end over the fake link, and layout guards that fail when an engine's constants
change. `compile-dsv41-handoff-aarch64-linux` / `-macos` compile the tests for the targets.
