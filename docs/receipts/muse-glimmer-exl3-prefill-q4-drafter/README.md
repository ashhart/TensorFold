# Muse Glimmer 1.5 Chunked Fused EXL3 Prefill & SWAR Q4_g64 DFlash-2 Receipt

Matched Apple M5 Ultra mirrored ABBA decode + cold prefill throughput and 0-ULP token exactness receipt for PR #10732.

## Measured Revision & Environment

- **Base (`main`):** `91b8d42c51ce9b62feeb37f3b5e8b9609bba1610`
- **Measured code head:** `c66d7c88714bc27367c1a8bd16c1505636582ddf`
- **Hardware / OS:** Apple M5 Ultra (96 GiB unified memory, `applegpu_g17`), `darwin` / `arm64`
- **Checkpoint:** `mrv777/Muse-Glimmer-1.5-30B-EXL3-SC-5.00bpw` + `Muse-Glimmer-1.5-30B-assistant` DFlash-2 drafter (`--context 32768 --prompt-cache-gib 0`)
- **Base binary SHA-256 (`zig build native -Dcpu=apple_m1`):** `16acc6903f193b94d64b01e391767731d554ff0a9676799ea5f8dbe2c3a10a2e`
- **Head binary SHA-256 (`zig build native -Dcpu=apple_m1`):** `ab53cd80158b146ff4c7f35dd9b62c25587730e48f2a9e47b305c6f21f734cc5`
- **Rebase revalidation:** Rebased onto `upstream/main` (`96188630c9`, code commit `458feec691`, `0`-byte diff across all `muse_glimmer` runtime/kernel/contract files vs `c66d7c8871`, resolved 1-line `test_root.zig` conflict; `decode-ab-receipt.json` unchanged and `perf_receipt.py verify` PASS).

## Drafted Decode ABBA Receipt (`tools/perf_receipt.py verify` PASS)

- **Raw receipt JSON:** [`decode-ab-receipt.json`](decode-ab-receipt.json) (`receipt_sha256`: `ca087242b09f864a95e5bd952ddf53ef653f6389fe76f451de44419d41db866a`)
- **Served drafter mode (`--drafter-bits 0`):** `Q8_g64` drafter layers + SWAR `Q4_g64` draft LM head + `fixed_draft_block` pricing (0 extra RAM vs base)
- **ABBA order:** `base`, `head`, `head`, `base`
- **Aggregate throughput:** `113.066 -> 117.340 tok/s` (**`+3.78%`**, base-vs-base noise **`2.566%`**; rounds: `114.499`, `116.776`, `117.904`, `111.634`)
- **Exactness:** `token_equal: true` on all 4 supported prompts (`prose_greedy`, `code_greedy`, `reasoning_greedy`, `prose_seeded`; `logprobs_long` skipped identically on both arms); `exactness_sha256`: `b62697ab8ada31e9e3625971091571eae7c492783c14a42227ea3e0b1cc53395`
- **Draft vs plain check (`prose_greedy`):** `equal: true` (`ed35ed9876d808a67c3ba5d09cd3b46004f9ae18bd0d205e11f211c86464f30b`)
- **Planted negative control (`prose_seeded`, seed `424242` vs `989898`):** `diverged: true` (`ac87178bd74a...` vs `23b243940c75...`)
- **Memory-saver mode (`--drafter-bits 4`, all-`Q4_g64` drafter layers + SWAR `Q4_g64` LM head, saves ~1.8 GiB RAM on EXL3 targets):** matched ABBA run on the same binaries yields 4/4 `token_equal: true` (identical `exactness_sha256` `b62697ab8ada...`) and `draft_check.equal: true`, at `117.579 -> 112.331 tok/s` (`-4.46%`, base noise `0.16%`) on high-bandwidth M5 Ultra due to slightly lower 4-bit drafter acceptance on prose prompts.

## Cold Prefill ABBA Receipt (`--no-drafts`, `--prompt-cache-gib 0`, `T=0`, `max_tokens=32`)

- **Raw receipt JSON:** [`prefill-ab-receipt.json`](prefill-ab-receipt.json) (`receipt_sha256`: `b20069fd97153c06432792c75c2e4525e4004ea1fbe58e06bca0f0a437d02c8d`, `original_receipt_sha256`: `bc133b2de7559fd19352fb13c97dccf43c5d6b721aa236a188a5a1cfc23bff21`)
- **Reproducible fail-closed harness:** [`bench_prefill_ab.py`](bench_prefill_ab.py)

| Prompt | Tokens | Base TTFT (mean) | Head TTFT (mean) | Base Prefill (tok/s) | Head Prefill (tok/s) | Gain | Base Noise | 32-tok Greedy SHA |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2k` | 2,007 | 1.7413 s | 1.7121 s | 1,153.01 | 1,172.78 | `+1.72%` | `3.92%` | Match (`3bf1fb60b964`) |
| `8k` | 7,810 | 6.8791 s | 6.7297 s | 1,135.72 | 1,161.03 | `+2.23%` | `3.77%` | Match (`0ac80bfd7527`) |

## Verify

```sh
python3 tools/perf_receipt.py verify \
  docs/receipts/muse-glimmer-exl3-prefill-q4-drafter/decode-ab-receipt.json \
  --expect-base 91b8d42c51ce9b62feeb37f3b5e8b9609bba1610 \
  --expect-head c66d7c88714bc27367c1a8bd16c1505636582ddf
```
