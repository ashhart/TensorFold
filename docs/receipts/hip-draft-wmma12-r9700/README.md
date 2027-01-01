# HIP gfx12 WMMA 4-bit MLX DFlash2 drafter tiles (`TF_HIP_DRAFT_WMMA=1`) on Radeon AI PRO R9700

- Source tested: `7c9ed9186ab70568e433cc767d6964ee0080f929`, against main `55d0da9e5223f0a2213de9c03ccf7eb545292548`.
- Date: 2027-01-01. Grades: kernel contract (Gates 1-5), model-free GPU tests, served speed, and served exactness.
- Scope: opt-in gfx12 WMMA 4-bit MLX affine drafter tiles (`tf_affine_wmma12_*`, `packed_w12` layout, fused `silu(gate) * up` pair epilogue, fused conv/RMS/dynconv WMMA passes) layered cleanly onto `main`'s fused/batched DFlash2 runtime (`hip_serve/draft/absorb.zig`, `hip_records_draft_ext.zig`). Scalar FP32 draft attention and `main`'s fused draft kernels remain unchanged with zero approximate-math intrinsics.
- Setup: `jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3@48f2070541a10df2c2b47be7cc8b78c3d24257c1` with drafter `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`, single AMD Radeon AI PRO R9700 (`gfx1201`), single stream (`--parallel 1 --context 8192 --prompt-cache-gib 0`, `TF_FLASHNEXT_HIP_EXL3=1`).
- Kernel contract & GPU tests (`gfx1201`):
  - Offline 5-arch Gate 5 limits on `7c9ed9186a`: `156` RDNA checks across the `39` added `tf_affine_wmma12_*` records (`39` PASS `(record current)` on `gfx1201`, `117` N/A unserved on `gfx1030`/`gfx1100`/`gfx1151`, `0` FAIL, `0` scratch bytes); `39/39` `gfx942` wave64 trap rows verified (`0` VGPR, `6` SGPR, `0` AGPR, `0` LDS, `0` spills).
  - Live focused `tf-hip-kernel-contract` (verified on identical kernel/runtime code `208824d240`; zero kernel/runtime diff in rebase to `7c9ed9186a`): `54/54` kernels pass Gates 1-4 (`0` fail, `0` known findings), `21/21` planted controls red as planted (`0` missed), and `39/39` added `tf_affine_wmma12_*` records pass Gate 5 live limits (`0` fail, `0` scratch bytes).
  - Filtered `hip-kernel-test` (`draft`, `packed_w12`, `code objects load`, verified on identical kernel/runtime code `208824d240`): `37/37` passed (`0` skipped, `0` failed).
- Served opt-in ABBA (`TF_HIP_DRAFT_WMMA=1` vs main `55d0da9e52`):
  - Order: four fresh starts (`base`, `head`, `head`, `base`), each warmed up once unscored over the four supported prompts and recorded once via `tools/perf_receipt.py record-group` and `assemble`.
  - Measured: `95.534 -> 97.266 tok/s` (**+1.812%**, base-vs-base noise `0.587%`). All four non-logprobs prompts produce bit-identical `token_sha256` (`exactness_sha256`: `a0253c1834da9d2853d7b3faa730d4182c0bea628d0cf78517c0a8162f6d7dea`); the pack's logprobs prompt is skipped identically on both arms because this model/backend does not serve logprobs; the planted negative control diverged (`prose_seeded`).
  - Record: [perf-receipt.json](perf-receipt.json) (`receipt_sha256`: `abbd25d269e616761ddf32fd81c34565e299ebc66b40f439bcd75eca0fe319a2`), verified with `tools/perf_receipt.py verify`.

| run | arm | agg tok/s | started (UTC) |
|---|---|---:|---|
| 1 | base (`main`) | 95.8139 | 2027-01-01T19:47:43Z |
| 2 | head (`TF_HIP_DRAFT_WMMA=1`) | 97.3670 | 2027-01-01T19:48:05Z |
| 3 | head (`TF_HIP_DRAFT_WMMA=1`) | 97.1644 | 2027-01-01T19:48:25Z |
| 4 | base (`main`) | 95.2547 | 2027-01-01T19:48:46Z |

- Served default-off control (`TF_HIP_DRAFT_WMMA` unset vs main, verified on identical kernel/runtime code `208824d240` via `tools/perf_receipt.py verify --allow-no-speedup`, `receipt_sha256`: `99ea697c4f5b4d37165693f34cee4078523c2484201556d2f93408ec85adf892`): `95.097 -> 95.190 tok/s` (`+0.097%`, base-vs-base noise `0.715%`), identical `exactness_sha256` (`a0253c1834da9d2853d7b3faa730d4182c0bea628d0cf78517c0a8162f6d7dea`).
- The gfx12 WMMA drafter path remains off by default unless `TF_HIP_DRAFT_WMMA=1` is set.
