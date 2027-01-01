# Muse Glimmer 1.5 HIP `--vision` Live Server Receipt (`r9700-gfx1201`)

Machine-readable record: [`vision-serve-receipt-r9700.json`](./vision-serve-receipt-r9700.json).
Text serving non-regression & DFlash-2 speedup receipt: [`vision-dflash-receipt-r9700.json`](./vision-dflash-receipt-r9700.json).

## Exact-Head Provenance

- **Merge-base (`origin/main`)**: `95723eff10d9978374aabb627e2933ca70f19298`
- **Measured code head**: `b8e9923a66ef9db407bccdf3a7edff73c6d8f0f8`
- **Hardware**: AMD Radeon AI PRO R9700 32GB (gfx1201, ROCm) (`linux/x86_64`)
- **Checkpoints**:
  - Target: `meta-models/Muse-Glimmer-1.5-30B-NVFP4@10be8b0abc`
  - Drafter: `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd30`
- **Exact-head ReleaseSafe binaries (`-Dhip=true -Dhip-arch=gfx1201 -Doptimize=ReleaseSafe`)**:
  - `tensorfold-native`: `f93b5a90dd177286fe96e13e96a239ac6b411b06767c102e973e73d9fa26e7d0`
  - `tf-muse-glimmer-vision-hip`: `eaf518ef3e1616ca60b7a1c38c348d05c3f7ce2fb9e2e4032ab9bed3c9325a11`
  - `tf-hip-kernel-contract`: `e23f10a304e6e346d8aaa843ee683ff43e47e09400bc73d252b75a8f5721457f`
- **Serve commands (sanitized, `--prompt-cache-gib 0` forces cold image encode on every request)**:
  - Mode A (`--vision --drafter`): `tensorfold-native serve <model_dir> --drafter <drafter_dir> --vision --host 127.0.0.1 --port <port> --prompt-cache-gib 0 --parallel 4 --context 131072`
  - Mode B (plain `--vision`): `tensorfold-native serve <model_dir> --vision --host 127.0.0.1 --port <port> --prompt-cache-gib 0 --parallel 4 --context 131072`
- **Request parameters**: `max_tokens=64`, `temperature=0`, `top_p=1`, `seed=42`, `stream=true`, `stream_options={"include_usage": true}`.

## Live Server `--vision` Image Requests

`prefill_ms` is `tensorfold.prefill_seconds * 1000` (covers `Hip.encodeImages` + multimodal LLM prompt prefill); `server_ttft_ms` is `tensorfold.time_to_first_token * 1000` (covers HTTP PNG decode/resize/patch prepare + `prefill_ms` + first decode step). Isolated GPU vision tower encode time on the exact matching patch grid is measured with exact-head `tf-muse-glimmer-vision-hip` in packed MXFP8/NVFP4 storage (as served by `--vision`), verified 0-bit-diff against BF16.

| Image | Dimensions & PNG SHA-256 | Grid / Image Tokens | Prompt Tokens (Image vs Text-Only) | Isolated Tower Encode (packed, first / warm) | Live Server Cold `prefill_ms` (Mode A drafted / Mode A plain / Mode B plain) | Live Server Decode (`plain -> drafted`) | Deterministic `token_sha256` & `output_sha256` |
|---|---|---|---|---|---|---|---|
| `sq448` | `448x448` (`3935 B`)<br>`12c06d3ca611f39c07efb08c8d20e591aef0b9b114ead5495dd493fea0fe0c19` | `32x32` (`1024` patches)<br>**`256` image tokens** (`+2` markers = `258`) | **`422`** vs `164` (`+258`, `cached=0`) | `517.1 ms` / **`266.9 ms`** (`0/1703936` diffs vs BF16) | First: `955.48` / — / `908.64`<br>Steady: **`642.18`**, **`643.58`** / **`630.26`** / **`646.70`** (text-only: `214.94` / `230.17`) | `32.39 -> 49.74 tok/s` | **7/7 identical** (incl. 2-stream concurrent)<br>`token_sha256`: `01dd73edf62ff7e7d29e809a347a0807f574f014744bea98498190f73da50b38`<br>`output_sha256`: `3a2e8087a9eedd19b8d3d355a66c6ea5f947385c6d0e968e12e4ea68faa9a036` |
| `rect672x448` | `672x448` (`4575 B`)<br>`2f77218984dd1834390e3887285de46a49fa166393610891efc0eb1b02b909bf` | `48x32` (`1536` patches)<br>**`384` image tokens** (`+2` markers = `386`) | **`551`** vs `165` (`+386`, `cached=0`) | `655.5 ms` / **`404.0 ms`** (`0/2555904` diffs vs BF16) | Steady: **`897.46`**, **`896.01`** / **`882.87`** / **`904.23`**, **`907.06`** (text-only: `208.05` / `208.38`) | `32.52 -> 49.03 tok/s` | **6/6 identical** (incl. 2-stream concurrent)<br>`token_sha256`: `250c25d8c1d0bbe4118febd110114785c2325dc6abd355531d475f69955b5b77`<br>`output_sha256`: `cf0be831c261d751b7ebc8fb53ae5dad3e20aa6923e4ab867be2a4833bcfde09` |

- **Distinct-image negative control**: `sq448` and `rect672x448` produce distinct `token_sha256` and `output_sha256` digests, and both diverge from their matched text-only baselines (`89f9ea2048a8...` and `af302a5bb6d6...`).
- **Exact-head `muse_glimmer_vision` kernel contract**:
  `SUMMARY muse_glimmer_vision HIP full: 13 kernels: 13 pass gates 1-4, 0 fail, 0 known findings; 3 controls: 3 red as planted, 0 missed; 0 limit problems; gates 5997 ms, limits 8 ms`
- **Exact-head `12x16` HIP vs CUDA (`cuBLASLt`) parity (0 overrides under tightened defaults)**:
  `hip packed vs hip bf16: [48, 6656] bf16_diffs=0/319488`, `hip(packed) vs cuda(cublasLt): max_ulp=32464 max_abs=3.250e0 (max_ref=28.375) mean_abs=4.621e-2 max_rel_l2=2.251e-1 mean_rel_l2=6.242e-2 cos=0.997120 min_row_cos=0.974670` (PASS).
