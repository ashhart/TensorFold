# Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw) on one CUDA GPU

[0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)
is a clean-base `Qwen4-35B-A3B` quantized with FITQ 2.0 at 5.70 bpw: 20 shards, 63.8 GiB on disk,
24.82 GiB of text decoder weights (25.64 GiB including vision and MTP) and a 38.15 GiB exact-BF16
PLE n-gram table that is host-mapped, not copied to the GPU.

This branch adds the FITQ 2.0 reader, verifier and `qwen4_moe` kernels (CUDA and Metal) that serve
this container through the native engine (`families/qwen4`). The global quant method is inferred from
the folder's `fitq_manifest.json` and `config.json` (`quantization_config.quant_method == "fitq"`);
no flag selects it.

## Build

Zig 0.17.0 and a CUDA 13 nvcc are required (`.zig-version`, `zig/build/cuda_compiler.zig`):

```sh
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
# -> zig-out/native/bin/tensorfold-native
```

Use the plain `-Dgpu` build. Do **not** add `-Dflashnext-qwen4-moe`: FITQ 2.0 routes only through
`families/qwen4`, and the `-Dgpu` product set refuses that option.

## Fetch the pack

```sh
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
```

The folder carries `fitq_manifest.json`, `model-00001..00020-of-00020.safetensors`,
`model.safetensors.index.json`, `config.json` and the tokenizer files. `python -m fitq.cli verify .`
reports PASS (33,164 payload hashes; weights SHA-256 `d8685f46…`).

## Serve

```sh
zig-out/native/bin/tensorfold-native serve ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --name kearuga-fitq2 \
  --parallel 1 \
  --context 8192 \
  --temperature 0 \
  --no-drafts
```

- **Context.** For FITQ 2.0 on CUDA the default context is 8,192 tokens (`qwen4_cuda.zig`). Pass
  `--context 0` for the trained context, or an explicit value for a larger window.
- **Drafts.** Use `--drafter <dflash2-dir>` for DFlash2 speculative decoding on FITQ targets (#12043,
  merged into `main` on 2026-12-28; skips borrowing dense target `lm_head`). Without `--drafter`,
  per-expert MTP layer-0 weights are currently refused (`Qwen4: MTP drafting is off
  (mtp.layers.0.mlp.experts.gate_up_proj); copied drafts remain`); pass `--no-drafts` for plain
  decode with clean logs.
- **No FITQ-specific environment variable** is required. Optional Qwen4 settings:
  `TF_QWEN4_FUSED_ARGMAX=1` (fused BF16 LM-head greedy argmax), `TF_QWEN4_DFLASH_PRICES_MS` (CUDA
  DFlash2 pricing), `TF_QWEN4_DFLASH_SHARED_2=1`, `TF_QWEN4_PLE_HOST_MIB=N` (cap resident mapped
  PLE pages), `TF_QWEN4_PROFILE=N` (diagnostics). `TF_QWEN4_LAZY_MAPS=1` is refused for FITQ 2.0.
  Note that `TF_QWEN4_PLE_POPULATE=1` currently applies only to `.scaled_fp8` PLE tables
  (`ple_shards.zig`), not exact-BF16 PLE tables.
- **Tokenizer (required on source builds).** `zig build -Dgpu=spark` does not install the pinned
  Qwen4 Ultra release assets; copy `tokenizer.json` (SHA-256 `acfb8b5f…83262e`) and
  `chat_template.jinja` (`33d8fe1c…eb958e0`) into
  `zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/`.
- **Grammar.** Install or build `libtfgrammar.so` (`zig build grammar -Dxgrammar=DIR`, xgrammar
  v0.2.8) for structured output and `tool_choice: "required"`.
- **Shard verification speed.** This rebased branch includes parallel shard SHA-256 verification
  (`zig/src/core/fitq2_verify.zig`, also submitted standalone as #12324) to avoid hashing all
  63.82 GiB sequentially on one thread before hashing entries in parallel.

## Status

- Branch `kearuga-qwen4-fitq2` (rebased onto `main` `b70eae4ea`, Refs #11417, #12043, #12223/#12263,
  #12276, #12324) adds the FITQ 2.0 container reader/verifier, 16-code decoder (`fq0p5`…`fq6`,
  `plain8`, `fq5p5`), `int8row`/`packedrow` support, and Qwen4 FITQ 2.0 CUDA/Metal engines.
  Absorbs #12043 (DFlash2 on FITQ targets) and #12149 (vectorized FITQ2 decode/FWHT).
  Open policy question from #11417: whether extending main's existing FITQ 1.0 CUDA IMMA/A8 pipeline
  (`fitq_rot.cu`) is acceptable or an unquantized BF16 `mma.sync` path is required.
  Host/contract tests: `zig build test-fitq-host test-fitq2-host`,
  `zig build test-qwen4-cuda-fitq-host`, `zig build test-fitq-cuda-host`.
- The same branch carries the Metal FITQ 2.0 kernel stack and its contract doc,
  [metal-fitq2.md](metal-fitq2.md).
- **Measured on one GB10 (2026-12-27).** TensorFold 1.4.10 CUDA booted this pack with the recipe
  above (`serve <pack> --host 127.0.0.1 --port 8899 --name kearuga-tb-fitq201`; default context
  8192, 57 lanes). `loaded in 2431.0 s` (dominated by the one-time serial SHA-256 verification).
  `tensorfold bench` (seed 20261220, greedy, 128 output tokens, thinking off):
  - decode `tg128`: **32.1 tok/s**, TTFT 525.5 ms, ITL p50 30.5 ms / p95 35.6 ms;
  - concurrency c=1 aggregate 28.95 tok/s (per-stream 32.48); **c=4 aggregate 69.70 tok/s**
    (stream 19.30, TTFT p50 752.8 ms / p95 1276.3 ms), 4/4 ok.
  Drafts were not used (MTP refused for FITQ; copied drafts only) — the numbers are plain decode.
  These are single-run descriptive figures on default settings, not a tuned benchmark.
- Upstream repository: `ashhart/TensorFold`. This recipe lives on a Kearuga branch, not an upstream
  release.
