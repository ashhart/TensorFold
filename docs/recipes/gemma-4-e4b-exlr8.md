# Gemma 4 E4B EXLR8

This adapter binds the text tensors of
[`kindlingai/gemma-4-e4b-exlr8`](https://huggingface.co/kindlingai/gemma-4-e4b-exlr8/tree/0f1e200dba),
revision `0f1e200dba`, through TensorFold's EXLR8 format core. Thanks to @kindlingai for the format specification
and checkpoint. The [format notes](../exlr8.md) describe attribution and decoding.

The release has 42 dense layers, hidden width 2560, 256 per-layer input channels, a tied BF16 vocabulary and
18 layers that read shared KV. All three profiles use PMCGX. `--variant bit217`, `--variant bit245` and
`--variant bit309` select their manifests. The card lists bit217 first without declaring a default;
TensorFold uses bit217 when the flag is absent. The documented audio and vision towers remain unbound because
the existing E4B graph does not serve them. `--vision` refuses this checkpoint.

Place the complete pinned release, including its manifests and published `hashes/` sidecars, in `MODEL`.
The loader validates all text records, original checksums and selected files' SHA-256 before allocating weights.
The width alternatives share their layer files, so each profile opens the same 42 dense files, vocabulary
and per-layer extra file. Audio and vision files are not opened. Every selected trellis keeps its original
packing and scales; recorded BF16 projections stay BF16. The row table keeps FP32 reconstruction until the
trained token-scale operation. No load-time requantization is performed.

On Metal:

```sh
zigb native -Dcpu=apple_m1
zig-out/native/bin/tensorfold-native serve "$MODEL" --backend mlx --variant bit217 \
  --context 4096 --parallel 1 --prompt-cache-gib 0 --port 8888
```

On CUDA, use the CUDA server built with the matching kernel images:

```sh
zigb native -Dsm=121 -Dnvcc="$NVCC"
zig-out/native/bin/tensorfold-native serve "$MODEL" --backend cuda --variant bit217 \
  --context 4096 --parallel 1 --prompt-cache-gib 0 --port 8888
```

Change only the profile flag for the other two manifests. Whole-checkpoint GPU loading, greedy determinism,
weight equality against the independent reference and decode timing still require device receipts. Host metadata
placement and synthetic value tests establish the reader and packing contract; they do not qualify inference.
Existing Gemma affine checkpoints and Qwen EXLR8 checkpoints retain their original path when this new manifest
and profile flag are absent.
