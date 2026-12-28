# Exact Agent Hibernation (`.tfsnap`), O(1) Fork, and Signed Receipts

TensorFold freezes a live agent session mid-generation into a lossless, content-addressed `.tfsnap` file,
thaws it in a brand-new process after a hard kill (`SIGKILL`), forks independent branches with zero-copy
prefix page sharing, and emits an Ed25519-signed JSON execution receipt.

**Current scope (`v1.4.10`):** Live CLI (`tensorfold-native session`) and HTTP (`POST /v1/sessions/*`)
execution currently supports dense-GQA GGUF checkpoints on the host CPU runner (`llama`, `mistral`,
`qwen2`, `qwen3`; `srv.config.model_dir`). Live Metal/CUDA `srv.engine` lane hibernation is planned for
`v1.5.0` (see [Metal / CUDA Swap Contract & Honest Limitations](#metal--cuda-swap-contract--honest-limitations)).
NemoChonk CUDA lanes already freeze and thaw through `.tfsnap`, live through its `--learn` prompt states.

Every layer of the format is strictly lossless (0 ULP, 0.0000 KL): KV tensors and last-step logits pass
through TensorFold's `kv_compress_lossless` (`TFKV` frames with exponent-plane packing, byte-plane RLE, or
verbatim fallback and per-page SHA-256 verification). No approximate quantization or lossy pruning is used.

## 5-Minute Reproducible Demo

For a turnkey shell walkthrough (including a zero-download synthetic GGUF mode for CI), see
[5-Minute Exact Agent Hibernation Demo](agent-hibernation-demo.md).

Build the CPU server/CLI binary and run the end-to-end proof against any dense GQA GGUF checkpoint
(`llama`, `mistral`, `qwen2`, or `qwen3`):

```bash
zig build native-cpu
python3 tools/demo_agent_hibernation.py \
  --binary ./zig-out/native-cpu/bin/tensorfold-native \
  --model /path/to/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prefix-tokens 16 \
  --cont-tokens 24
```

The script proves all five invariants against uninterrupted single-pass control runs:
1. Greedy (`T=0`) cross-process freeze -> process exit -> fresh process thaw matches control bit-for-bit.
2. Seeded sampled (`T=0.8`, `seed=20261225`) cross-process freeze -> thaw matches control bit-for-bit.
3. 4-way `O(1)` COW branch fork from one `.tfsnap` matches all four uninterrupted controls bit-for-bit.
4. Live `tensorfold-native serve` `POST /v1/sessions/freeze` -> `SIGKILL` -> fresh server PID
   `POST /v1/sessions/thaw` + `POST /v1/sessions/verify` matches control bit-for-bit.
5. Single-field tampering of a signed receipt is rejected fail-closed by `Ed25519.Signature.verifyStrict`.

## Measured Reference Results (`SmolLM2-135M-Instruct-Q8_0.gguf`, CPU FP32)

Measured on `SmolLM2-135M-Instruct-Q8_0.gguf` (30 layers, 3 KV heads, head dim 64, 49,152 vocab, 139 MiB,
SHA-256 `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83`, prompt 7 tokens + 16 generated
prefix tokens + 24 continuation tokens):

| Proof Case | Uncompressed | `.tfsnap` Size | Lossless Ratio | Freeze | Thaw / Fork | Control == Thaw SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Greedy (`T=0`, CLI cross-process) | 1,256,601 B | 1,059,728 B | 1.186x | 113.25 ms | 47.35 ms | `fbf594ef...dc196e` (exact) |
| Seeded (`T=0.8`, `seed=20261225`) | 1,256,601 B | 1,054,275 B | 1.192x | 49.79 ms | 40.10 ms | `8a7f77b4...b8ad66993` (exact) |
| Live HTTP `SIGKILL` (PID1 -> PID2) | 1,256,601 B | 1,059,728 B | 1.186x | 33.33 ms | 25.44 ms | `fbf594ef...dc196e` (exact) |
| 4-way COW Fork (17 shared 64 KiB pages) | 1,256,601 B | 1,059,728 B | 1.186x | (reused) | 60.55 ms root / 0.10-0.12 ms fork | 4/4 branches bit-exact |

FP32 KV and logit tensors are split bit-exactly into IEEE-754 `hi16` (sign + 8-bit exponent + top 7 mantissa
bits, identical to BF16) and `lo16` (low 16 mantissa bits) planes. All 11 `hi16` planes compress via
`exp_plane_pack` while the 11 `lo16` planes preserve exact full FP32 mantissa bits losslessly. Native BF16
and FP16 caches (`KvLayout.bf16` / `.fp16`) bypass the `lo16` plane completely.

## CLI & HTTP API

Standalone CLI (`tensorfold-native session`; CPU dense-GQA GGUF checkpoints `llama`, `mistral`, `qwen2`, `qwen3`):
- `tensorfold-native session freeze --model M.gguf --prompt TEXT --steps N --out state.tfsnap [--temperature F --seed S] [--tool-state JSON] [--receipt r.json] [--key k.key]`
- `tensorfold-native session thaw --model M.gguf --in state.tfsnap --steps M [--extra-prompt TEXT] [--control-hash HEX] [--receipt r.json] [--key k.key]`
- `tensorfold-native session fork --model M.gguf --in state.tfsnap --steps M --branch P1 --branch P2 ... [--receipt-prefix dir/b]`
- `tensorfold-native session resume --model M.gguf --in state.tfsnap --steps M [--extra-prompt TEXT] [--prefill-tps F] [--read-mib-s F] [--decode-mib-s F] [--deadline-ms N] [--json]`
- `tensorfold-native session control --model M.gguf --prompt TEXT --prefix N --steps M [--extra-prompt TEXT]`
- `tensorfold-native session verify --receipt r.json [--tfsnap state.tfsnap] [--pubkey HEX]`

Live server HTTP routes (`tensorfold-native serve M.gguf --session-dir DIR`; CPU dense-GQA GGUF runner on the
served checkpoint in `v1.4.10` — live Metal/CUDA `srv.engine` integration is planned for `v1.5.0`):
- **Off by default.** Without `--session-dir` every `/v1/sessions/*` route answers 404. `--confidential` refuses
  `--session-dir` at start-up.
- **Admin only.** Freeze, thaw, fork, resume and control need an API key that lists `[admin]` explicitly; an unscoped
  key is not enough, as for `/v1/switch`. A server without keys answers only a direct loopback caller. Verify of an
  inline receipt needs `[inference]`; reading a kept receipt by name needs the admin rule.
- **Names, not paths.** A request names its session with `name` (and thaw's optional `receipt_name`): 1 to 128
  letters, digits, `_` or `-`. The files are `DIR/<name>.tfsnap` and `DIR/<name>.receipt.json`, created exclusively
  with mode `0600` (an existing name is a 409) and never read through a symlink. `model_path`, `key_path`,
  `tfsnap_path` and `receipt_path` are refused with 400: the routes run the served checkpoint and sign with
  `DIR/receipt.key`, created mode `0600` on first use.
- **Bounded numbers.** `freeze_ms` must be a finite, non-negative number of milliseconds; anything else is a 400.
- `POST /v1/sessions/freeze` — prefill + mid-stream decode + lossless `.tfsnap` write.
- `POST /v1/sessions/thaw` — verify digests, decompress KV/logits/RNG/tool state, continue decode, return signed receipt.
- `POST /v1/sessions/fork` — thaw once into shared `CowPagePool`, fork `1..64` branches in `O(1)` page retentions.
- `POST /v1/sessions/resume`: thaw or recompute from the snapshot's stored tokens, by the admission gate below.
- `POST /v1/sessions/control` — uninterrupted reference run on the served checkpoint; it takes an admission slot
  (`--max-inflight` and the other limits) like any inference request.
- `POST /v1/sessions/verify` — strict Ed25519 signature verification over receipt JSON.

## Admission gate

`session resume` and `POST /v1/sessions/resume` pick the state route before running:
- **Manifest match.** The snapshot's model digest, contract digest, backend, KV layout, layer count, KV heads, head dim and vocab size must equal the target's. Any difference refuses the snapshot and recomputes on the target from the tokens stored in the snapshot instead.
- **Cost.** With no measured rates, a matching snapshot takes the exact thaw route. When all three rates are given (`--prefill-tps`, `--read-mib-s`, `--decode-mib-s`; HTTP `prefill_tps`, `read_mib_s`, `decode_mib_s`), the gate estimates `restore_ms = file_bytes / read + uncompressed_bytes / decode` and `recompute_ms = seq_len / prefill_tokens_per_s`. Recompute wins ties. An optional `deadline_ms` selects recompute when the restore misses it and recompute meets it.
- **Response.** Both routes report `route` (`snapshot` or `recompute`), `reason`, `restore_ms` and `recompute_ms` when measured, the continuation tokens and text, hashes, and the stored tool state. A recompute rebuilds state from tokens on the target; on the CPU GGUF runner its continuation matches the control run token for token.

## Phase 0 Reuse-Economics Bench (`session bench`)

`tensorfold session bench --model M.gguf [--prompt TEXT | --tokens CSV] [--steps N] [--rounds K]
[--disk-read-mib-s F] [--gpu-cost-per-hr F] [--ram-cost-per-gb-hr F] [--retain-hours F]
[--temperature F --seed N --top-k N] [--snapshot FILE.tfsnap] [--keep-snapshot] [--json]` runs `K`
deterministic rounds (default 3) of three arms on the same checkpoint. Each arm decodes `N` tokens (default 16)
after a prefix of `N` generated tokens:

- **Control:** one uninterrupted run (prompt prefill, `N` prefix tokens, `N` continuation tokens).
- **E-Snapshot:** freeze after the prefix, write the `.tfsnap`, read it back, thaw, decode `N` tokens.
- **R-Recompute:** cold prefill of prompt + prefix tokens, then decode `N` tokens.

A round counts only when `control_hash == snapshot_hash == recompute_hash` (SHA-256 of the continuation token
IDs) and the control hash matches round 1. Otherwise the command exits `1` and the north star is `0`.
Timings are medians over the rounds. `freeze` and `thaw` are the runner's own serialize and deserialize times,
excluding the prompt prefill and prefix decode before the freeze; write, read, restore and recompute are wall
clock.
`--temperature F` above 0 with `--seed N` and `--top-k N` runs every arm seeded instead of greedy.

The snapshot goes to `--snapshot PATH` (default `tensorfold-session-bench.tfsnap` in the current directory). The
bench creates that file exclusively: when the path already exists it refuses with exit `1` before loading the
model, so it never replaces or removes a file it did not create. It removes its own file at the end unless
`--keep-snapshot` is given.

The economics (`zig/src/core/agent_hibernate/bench.zig`):

| Symbol | Definition |
| --- | --- |
| `decode` | snapshot restore time minus thaw time (the continuation decode both arms share) |
| `F/S` | recompute time minus `decode`: accelerator seconds to rebuild the prefix |
| `C/B` | compressed bytes / (`--disk-read-mib-s` × 2^20): seconds to read the snapshot |
| `d` | retained GB (compressed bytes / 1e9) × `--ram-cost-per-gb-hr`, in $/hr |
| `e` | `--gpu-cost-per-hr` × (freeze + thaw seconds) / 3600, the one-off snapshot cost in $ |
| `g/P` | `g` = `--gpu-cost-per-hr`, `P` = recomputes per accelerator-hour = 3600 / `F/S`; `g/P` is $ per recompute |
| `R` | `(d·T + e) / (g/P)` at `T` = `--retain-hours`; `R < 1` means retaining beats recomputing |
| `T*` | break-even retention `(g/P − e) / d` hours; `0` if `g/P ≤ e`, unbounded (`null`) if `d = 0` |
| north star | verified accelerator-seconds saved per GB retained, `(F/S − thaw) / retained GB` |

`snapshot_wins_io` is `C/B + thaw < F/S`. On the host CPU GGUF runner the "accelerator" is the CPU engine.

## `.tfsnap` v1 Format & Signed Receipt

- **Container (`zig/src/core/agent_hibernate/format.zig`):** 256-byte explicit little-endian header (`magic="TFSN"`,
  `version=1`, backend kind, KV layout, geometry, token cursor, sampling RNG parameters, `model_digest`,
  `contract_digest`, `parent_state_sha256`, `state_sha256`), followed by LE `u32` token IDs, verbatim
  `tool_state_json`, `TFKV`-framed KV / logits / recurrent sections, and a trailing whole-file SHA-256.
- **Receipt (`zig/src/core/agent_hibernate/receipt.zig`):** JSON document binding `model_digest`,
  `contract_digest`, `prompt_hash`, `state_hash`, `tfsnap_sha256`, `continuation_hash`, `uncompressed_bytes`,
  `compressed_tfsnap_bytes`, `compression_ratio`, `freeze_ms`, `thaw_ms`, `code_rev`, `exact_match`, and
  `public_key`, signed with Ed25519 under domain `"tensorfold-hibernation-receipt-v1\n"` and verified via
  `Ed25519.Signature.verifyStrict`.

## Metal / CUDA Swap Contract & Honest Limitations

- **Measured today:** End-to-end live execution is proven on the host CPU GGUF dense GQA engine (`llama`,
  `mistral`, `qwen2`, `qwen3` in FP32 KV with `f32_split16`). Unit tests also verify BF16/FP16 container
  compression, recurrent/SSM blob round-trip, tamper rejection, and 4-way COW page-table isolation.
- **GPU lanes (NemoChonk CUDA):** `exportLaneSnapshot` and `importLaneSnapshot`
  (`zig/src/core/agent_hibernate/lane_snapshot.zig`) freeze and thaw a lane through `LaneHibernateVTable`
  (`cow_fork.zig`). The lane's KV rows go in the KV section. Its recurrent, conv, index, MTP, `h_last`,
  logits and cursor bytes go in the recurrent section as a named part table. Export thaws its own output and
  returns it only when the state SHA-256 and every byte match. Import checks the backend, KV layout and lane
  shape in the header, then the model digest, the lane contract and every hash, before the lane changes.
  `zig/src/families/nemochonk/cuda/tfsnap_lane.zig` implements the vtable over the live CUDA slots (BF16 DSA
  KV and IX rows, GDP S and conv state, MTP rows), with a contract digest over every dimension, the FP8 flags
  and the world size. Tensor-parallel lanes, lanes in a verify window and lanes with drafter state are refused.
- **Live CUDA path:** `--learn` on the NemoChonk CUDA server writes kept prompt states as `.tfsnap` files
  (`tfsnap_learn.zig`) and reads them back through the same checks. Its directory is keyed by the checkpoint
  and build digest and by the lane contract. It serves one rank, without `--drafter`, with a prompt cache.
- **Current scope limits:** Live `/v1/sessions/*` routes currently support dense GQA GGUF checkpoints on CPU,
  only with `--session-dir`, and only for explicitly listed `[admin]` keys or keyless loopback callers. Metal lanes, other CUDA families and multi-rank
  TP/EP lane eviction remain follow-up slices on the same `.tfsnap` v1 container and lane part table.
