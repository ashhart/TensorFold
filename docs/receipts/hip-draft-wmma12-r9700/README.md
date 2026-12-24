# HIP gfx12 WMMA DFlash2 drafter (`TF_HIP_DRAFT_WMMA=1`) on Radeon AI PRO R9700

- Source tested: `87a116aa1821725f7e2fdac017be58b2b732452a`, against main `1266a8ad112e42c1b0e622e6420737334293f8d1`.
- Date: 2026-12-24. Grades: kernel contract (Gates 1-5), model-free GPU tests, served speed, and served exactness.
- Setup: `jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3@48f2070541a10df2c2b47be7cc8b78c3d24257c1` with drafter `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, single AMD Radeon AI PRO R9700 (`gfx1201`), single stream (`--parallel 1 --context 8192 --prompt-cache-gib 0`, `TF_FLASHNEXT_HIP_EXL3=1`).
- Kernel contract & GPU tests (`gfx1201`):
  - Live `tf-hip-kernel-contract` (all `draft` + `wmma12` kernels on `87a116aa18`): `50/50` kernels pass Gates 1-4 (`0` fail, `0` known findings), `23/23` planted controls red as planted (`13/13` new `contract_draft_wmma12` operators pass Gates 1-4 and all `13/13` planted Gate 3 controls fail for their planted reasons), `48/48` new `wmma12_records` pass Gate 5 live limits (`0` scratch bytes).
  - Offline `hip-kernel-contract-limits` across all 4 RDNA arches (`gfx1030`, `gfx1100`, `gfx1151`, `gfx1201`): `196` checks across our drafter records (`70` PASS, `126` N/A, `0` FAIL, all records current).
  - Filtered `hip-kernel-test` (`draft`, `packed_w12`, `code objects load`): `30/30` passed, including `packed_w12 partial-column tile (M=21, N=48, K=4096) matches unpacked via go and direct NT=2 launch` and `fused WMMA conv/rms/dynconv launches match unfused project + dynConv + rms byte for byte`.
- Served opt-in ABBA (`TF_HIP_DRAFT_WMMA=1` vs main):
  - Order: four fresh starts (`base`, `head`, `head`, `base`), each warmed up once unscored over the four supported prompts and recorded once via `tools/perf_receipt.py record-group`.
  - Measured: `94.713 -> 98.389 tok/s` (**+3.881%**, base-vs-base noise `0.777%`). All four non-logprobs prompts produce bit-identical `token_sha256` (`exactness_sha256`: `a0253c1834da9d2853d7b3faa730d4182c0bea628d0cf78517c0a8162f6d7dea`); the pack's logprobs prompt is skipped identically on both arms because this model/backend does not serve logprobs; the planted negative control diverged (`prose_seeded`).
  - Record: [perf-receipt.json](perf-receipt.json) (`receipt_sha256`: `cb2896a9381666d84ac08b9a4ba554321905f06469c1db9115eb7b12d34fd476`), verified with `tools/perf_receipt.py verify`.

| run | arm | agg tok/s | started (UTC) |
|---|---|---:|---|
| 1 | base (`main`) | 95.0796 | 2026-12-24T03:55:59Z |
| 2 | head (`TF_HIP_DRAFT_WMMA=1`) | 98.6932 | 2026-12-24T03:56:20Z |
| 3 | head (`TF_HIP_DRAFT_WMMA=1`) | 98.0841 | 2026-12-24T03:56:41Z |
| 4 | base (`main`) | 94.3465 | 2026-12-24T03:57:02Z |

- Served default-off control (`TF_HIP_DRAFT_WMMA` unset vs main, same commit `87a116aa18`, verified via `tools/perf_receipt.py verify --allow-no-speedup`, `receipt_sha256`: `ceecd1f502b37c9d6ccd4eb1f0147ab5da493b8c389abb60e5c9a2a5fc88b16f`): `94.763 -> 94.501 tok/s` (`-0.276%`, base-vs-base noise `0.15%`), identical `exactness_sha256` (`a0253c1834da9d2853d7b3faa730d4182c0bea628d0cf78517c0a8162f6d7dea`).
- The gfx12 WMMA drafter path remains off by default unless `TF_HIP_DRAFT_WMMA=1` is set.
