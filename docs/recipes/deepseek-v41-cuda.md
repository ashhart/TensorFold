# Experimental DeepSeek-V4.1 CUDA asset preparation

The native engine remains experimental. CPU build and host-test results do not qualify a checkpoint or GPU.
Serving still applies the native checkpoint representation and architecture refusals.

Build the CPU generators before preparing the CUDA images:

```sh
zig build dsv41-assets
zig build test-dsv41-assets-host test-dsv41-token-map
zig-out/bin/tf-dsv41-token-map --tokenizer MODEL/tokenizer.json --config MODEL/config.json --output ASSETS/engram-token-map.bin
zig-out/bin/tf-dsv41-assets aot-needs ASSETS/sigs.json ASSETS/needs.json
```

The token-map generator validates release geometry and records the original tokenizer and config SHA256 values.
Its metadata reader accepts the official unquantized configuration for asset generation; this does not admit that
matrix representation to the serving loader. The file uses `DSENGR01`, including prime buckets, multipliers and
lookup ids, with a JSON provenance sidecar. The legacy `engram-host.bin` fixture format is not a serving asset.

`aot-needs` executes the family's actual symbolic planner on the CPU. Supply the intended rank, world, context,
slot, draft, sampling, prefill and image settings through the same environment used for serving. It never opens a
CUDA driver. Enumerating an image or two-rank plan does not execute a GPU or distributed model.

The external Triton reference tools produce `sigs.json`, compile every specialization in `needs.json` for the
actual target SM, and write `aot/`. The reference RoPE generator writes `rope.bin` using fixed CPU table blocks;
its rows must cover context plus 2048. Keep the reference revision, compiler versions, options, manifests and
hashes with these generated assets. Do not substitute captured images from another checkpoint or profile.
The recipe's reference tools are versioned separately from this native runtime.

Build installable ARM64 binaries on the native ARM64 host with real runtime and family CUDA images:

```sh
zig build dsv41-serve -Doptimize=ReleaseSafe -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc -Dsm=121
```

This installs rank zero's `tensorfold-dsv41` and the follower tool `tf-dsv41`. The runtime reads
`TF_DSV41_ASSETS/{rope.bin,engram-token-map.bin,aot/}`. Compile-only targets use inert synthetic images and
cannot produce a serving qualification receipt. Keep generated images and compiler caches outside source control.

The start-up inputs can be flags instead of variables, which `--confidential` needs since it refuses every `TF_*`
variable. One rank on one GPU:

```sh
tensorfold-dsv41 serve PACK --confidential --tp 1 --experimental deepseek \
  --dsv41-assets ASSETS --dsv41-engram-dir ENGRAM --api-key-file KEYS --prompt-cache-gib 0
```

Without `--confidential`, two hosts run `--tp 2 --rank 0` and `--tp 2 --rank 1` with the same `--master`,
`--master-port` and `--rank-secret FILE`; rank 1 loads its share and follows rank 0 like `tf-dsv41 follow`.


## Repeat-divergence diagnostics

Set `TF_DSV41_LAYER_HASH=PREFIX` on every rank to retain the existing per-layer trace hashes.
Use that setting when generating AOT needs too; the CPU planner emits the traced variants without opening a hash file.
Each process creates a new `PREFIX.rankN.jsonl` file and refuses an existing file. Use a fresh prefix per run.
Unset or empty attaches no writer and adds no trace launches, device copies or synchronizations.

JSONL version 1 starts with a header. Request records carry a sequence, slot and SHA-256 of the full prompt's
little-endian u32 token IDs. Layer records add the logical window, phase (`prefill`, `replay`, `decode`), start,
rows, row offset, columns, layer, window-token SHA-256 and SHA-256 of the post-only BF16 streams.
Rank zero shares request metadata over the plan link before executing it. Sequence zero marks boot/calibration.
Mixed windows are recorded per slot; padding is excluded. Compare the same rank, request and window shape across runs.
A resumed prompt omits cached-prefix layers, so missing records alone do not show an arithmetic mismatch.

Hashing synchronizes and reads back the producing stream at every layer. Traced programs run eagerly, including
batched windows, whatever `TF_DSV41_GRAPHS` asks for. This can hide a timing race
and has unmeasured overhead. Check traced/untraced tokens separately; equal traced runs do not qualify graph replay,
cache resume, RoCE ordering or a checkpoint. Keep both ranks' logs and exact request/output IDs with the receipts.

Compare hashes on and off with `TF_DSV41_GRAPHS=0` in both arms, and keep a separate graphs-on arm without hashes.
The eager hash path cannot reproduce a failure confined to graph replay.
## Reply logprobs

The experimental CUDA lane adapter accepts reply `logprobs` with up to 20 alternatives, including tensor parallel
runs. Scored requests gather each rank's raw FP32 head columns before sampling or grammar masks, then normalize
the complete vocabulary in float64 on rank zero. Unscored requests do not gather or copy these extra head rows.
The head and sampling arithmetic are unchanged. This path has host-reference checks; real TP=2 qualification is
still required. `prompt_logprobs` remains unsupported, since the CED prompt path does not evaluate every head row.

## Prepared-only boot

First boot with the checkpoint available, `TF_DSV41_PREPARED=PREPARED_DIR` and `TF_DSV41_PREPARED_WRITE=1`.
The loader publishes each rank's `manifest.json` alongside its prepared images.
The manifest keeps config JSON, checked tensor/file bounds, codebook markers, pack identity and builder/key fields.
Publication errors log a warning and ordinary checkpoint loading continues. Existing image keys remain valid.

For subsequent CUDA boots set `TF_DSV41_PREPARED_ONLY=1` and the same prepared directory, assets and rank settings.
The loader needs no source checkpoint. The external serving assets and tokenizer remain required.
`TF_DSV41_PREPARED_KEY` selects a 64-digit hexadecimal key folder. Without it, exactly one key folder for that rank
must exist; zero or several are refused. Staged CUDA loading is refused in this mode.

Every prepared entry is SHA-256 checked even when `TF_DSV41_PREPARED_VERIFY=0`. Missing or damaged images,
changed engine builders, or incompatible rank/world/blocks/draft settings fail closed. Restore the checkpoint and
rebuild with prepared-only mode off to repair them. Session disk identities use the stored raw pack digest.
JSON nesting is limited to 64 containers; manifests are limited to 256 MiB and decoded config JSON to 16 MiB.
Codebook markers use a sealed in-memory file owned by the pack. This mode requires Linux with procfs available.
Version 2 manifests require rebuilding older metadata.
Unset or `TF_DSV41_PREPARED_ONLY=0` retains ordinary checkpoint loading and cache-miss rebuilding.
The HTTP frontend still needs its small config/tokenizer files; only the rank loader is checkpoint-free.
Host checks cover the loader; checkpoint/GPU serving and session-resume qualification remain separate gates.
