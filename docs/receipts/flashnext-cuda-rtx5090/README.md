# Flash Next CUDA PR #10422 Receipts (RTX 5090, `sm_120`)

Measured on a single NVIDIA RTX 5090 (32 GB, `sm_120`, CUDA 13.3, Linux `x86_64`) built with `zig build native -Dnvcc=nvcc -Dsm=120 -Doptimize=ReleaseFast -Dflashnext-qwen4-moe=true`.

- **Base:** `055e4353ccc6faa0aa9655715f5db27961cfaa14` (`main`)
- **Measured head:** `e7d59b6714ebb433931abc7a46f05ca42c85a11a`
- **Checkpoint:** `BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw@d9a86ee1ee4b5b68e387cb55048933f4c28cf7e7`
- **External drafter (where drafted):** `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`

## Fixed-Pack ABBA Receipt (`fixed-pack.json`)

The standard challenge-pack receipt is stored as [`fixed-pack.json`](fixed-pack.json) (following `docs/receipts/flashnext-hip-bounce-rx9070xt/fixed-pack.json` and `docs/receipts/inkling2-sm120-prompt-64x16/fixed-pack.json`) because community EXL3 checkpoint `BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw@d9a86ee1ee4b5b68e387cb55048933f4c28cf7e7` is not listed in the private `TF_GOLDEN_TOKEN_HASHES` secret map.

- **Default-off `TF_FLASHNEXT_GDN_FAST_WY`, DFlash2 drafted (`--draft --check-draft`, `--context 65536 --parallel 1 --prompt-cache-gib 0`):**
  - Speedup: **+12.13%** (`307.932 -> 345.279 tok/s`, base-vs-base noise `3.51%`, ABBA `base,head,head,base`)
  - Exactness: `token_equal=true` on all four active prompts, `draft_check.equal=true` (`drafted == plain`), `control.diverged=true`
  - `exactness_sha256`: `1eb0e2439ecb9b3008b430fa1cf3a51546c109066bf10d4591d89ce746f23ed0`
  - `receipt_sha256`: `fbf9c6129dbc43e960ec2e17c8e574e5da05a36881f2e46388a924a568e36622`
  - Verified with `python3 tools/perf_receipt.py verify docs/receipts/flashnext-cuda-rtx5090/fixed-pack.json --expect-base 055e4353ccc6faa0aa9655715f5db27961cfaa14 --expect-head HEAD` -> `PASS`.
- **Plain (`--no-drafts`) ABBA** on the same binaries preserved the identical `exactness_sha256` (`1eb0e2439ecb9b30...`, `163.731 -> 163.859 tok/s`, `+0.08%`, `0.24%` base noise).

## Concurrency & Resume Equivalence (`e7d59b6714`)

- **Concurrent-vs-solo (`tools/bench_concurrent.py`, `levels=1,4`, `tokens=128`, `reps=2`, `temperature=0`, `--context 32768 --parallel 4 --prompt-cache-gib 16`):**
  - Plain (`--no-drafts`): `code` `163.4 -> 532.8 tok/s` agg (`549.5` steady, `8/8` `alone` equal); `chat` `163.1 -> 531.1 tok/s` agg (`546.5` steady, `8/8` `alone` equal).
  - DFlash2 drafted: `code` `341.8 -> 699.8 tok/s` agg (`744.2` steady, `8/8` `alone` equal, `1/1` `serial` equal); `chat` `249.4 -> 586.6 tok/s` agg (`621.9` steady, `8/8` `alone` equal, `1/1` `serial` equal).
- **Resumed-vs-fresh (`2,221` prompt tokens, `2,172` cached vs `0` cached, `temperature=0`, `max_tokens=128`):**
  - Plain (`--no-drafts`) and DFlash2 drafted both produced identical `token_sha256` `1ad95db25b40feaa19a0c5471a758a4d3509661c65ef5238567f3e2b48177ea6` across resumed and fresh runs.

## Opt-In `TF_FLASHNEXT_GDN_FAST_WY=1` Qualification (`e7d59b6714`)

Measured with `--no-drafts --context 40960 --parallel 1 --prompt-cache-gib 0` (Flash Next CUDA advertises `logprobs: false, prompt_logprobs: false`, so `tools/quality_receipt` KL scoring is not available on this backend):

| Check | Default (`WY=0`) | Opt-in (`WY=1`) | Delta |
|---|---:|---:|---:|
| Cold prefill 2K (`1,964` tok, 2 reps) | 12,600.8 tok/s (0.1559s) | 14,442.5 tok/s (0.1361s) | **+14.62%** |
| Cold prefill 8K (`8,059` tok, 2 reps) | 13,347.3 tok/s (0.6038s) | 15,507.4 tok/s (0.5197s) | **+16.18%** |
| Cold prefill 32K (`32,386` tok, 2 reps) | 12,969.5 tok/s (2.4971s) | 15,041.5 tok/s (2.1532s) | **+15.98%** |
| Needle recall (4K / 16K / 32K, 40% depth) | 3/3 (100%) | 3/3 (100%) | 3/3 exact token match |
| 5-domain greedy (`temperature=0`, 128 tok) | baseline | 4/5 bit-identical | minor phrasing diff on `math_greedy` |
| 10-question logic suite (`thinking=off`) | 10/10 (100%) | 10/10 (100%) | 0 errors / 0 cuts |
