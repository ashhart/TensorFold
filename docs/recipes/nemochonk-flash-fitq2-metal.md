# NemoChonk Flash 422B-A24B FITQ 2.0 on Apple Metal

This recipe serves the stored FITQ 2.0 NemoChonk checkpoint
`Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw` on one Apple Silicon
GPU with `tensorfold-native`. Both decode and prefill use the exact
integer-rounded Metal path; the lossy FP16 prefill path has been removed.

## Checkpoint

- Repository: `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`
- Pinned revision: `382e7a98a2a53b4e49c1c2e84782aa638bafaaef`
- Download size: **170.05 GiB** in **36** `safetensors` shards
- Required files: `config.json`, `tekken.json`, `fitq_manifest.json`, `model.safetensors.index.json`
- Loaded footprint: the text model maps **160.71 GiB** (`mapped=160.71 GiB`); the rest is scratch and private GPU memory.

The checkpoint exposes no vision tower in this configuration and is served
text-only. No conversion is needed.

## Build

From the repository root:

```sh
zig build native -Dcpu=apple_m1 -Dversion=1.0.0
```

This writes `zig-out/native/bin/tensorfold-native`.

## Serve

```sh
./zig-out/native/bin/tensorfold-native serve /path/to/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw \
  --host 127.0.0.1 --port 8080 --name nemochonk-flash-fitq2 \
  --context 32768 --parallel 1
```

The native adapter accepts `--parallel` from 1 through 8; this recipe is verified
at `--parallel 1`. Budget memory for the requested `--context` per stream.

Then query it from another terminal:

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-flash-fitq2","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":256}'
```

## Exactness and performance

On Apple M5 Ultra (`applegpu_g17`), `tf-nemochonk-check --bench` with the
checkpoint directory in `TF_NEMOCHONK_MODEL` gave, as the slower of two cold
trials:

| Prefill tokens | Chunk | ms | Tokens/s |
| ---: | ---: | ---: | ---: |
| 2,048 | 2,048 | 3,085.4 | 663.8 |
| 4,096 | 4,096 | 6,207.5 | 659.8 |
| 8,192 | 4,096 | 12,384.4 | 661.5 |

The same 2K run measured exact `M=1` decode at **51.09 tok/s** (raw text) and
**51.37 tok/s** (chat code) over 127 tokens. Exact prefill is slower than the
removed FP16 path, and the receipts record that slower measurement.

Prefill is exact: **KL = 0** against the exact Kulisch decode reference and
**0/262144** chunk-invariance differences for `1x2048 vs 2x1024`,
`1x2048 vs 8x256`, `1x2048 vs 32x64`, and `1x256 vs 4x64`. `1x64 vs 64x1`
crosses the prefill/decode seam and is not a chunk-equivalence case.

## Known limits

- The loader refuses a checkpoint whose required FITQ 2.0 features include an
  unsupported feature such as `output_mask`; it fails before GPU allocation
  instead of approximating.
- Text only: this checkpoint exposes no vision tower, so `--vision` is refused.
- Structured output (`response_format`, guided JSON, grammars) needs
  `libtfgrammar.dylib` beside the binary; a release archive ships it. Without it
  the server refuses the request.
- One Metal device: `--tp 1` and `--rank 0` only.
