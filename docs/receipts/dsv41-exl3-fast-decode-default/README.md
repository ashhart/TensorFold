# DeepSeek-V4.1 Metal EXL3 fast decode default-on

## Carry status

The supplied receipt is historical author evidence from PR #10193 measuring the original base commit (`c44436b7a5c0c5775b97288384bca9780fcfc7b1`) and code commit (`f78c87a1084074876ebf845d494b405c973f5446`). It does not measure this rebased carry on a newer `main` or the trailing host-test commit (`zig/tests/exl3_walk_host.zig`). The unchanged payload is preserved verbatim as `author-perf-receipt.json`; a current performance gate requires a fresh canonical `perf-receipt.json` generated for the exact receiving base and measured code head.

## Original measurement summary (`author-perf-receipt.json`)

- **Chip / OS:** Apple M5 Ultra (`darwin`, `arm64`)
- **Checkpoint:** `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (`draft: false`)
- **ABBA order:** `base`, `head`, `head`, `base`
- **Mean throughput:** `5.98 tok/s` (base) -> `37.066 tok/s` (head), `+519.833%` (`base_noise_pct: 0.033%`)
- **Exactness:** `token_equal: true` on all five prompts (`prose_greedy`, `code_greedy`, `reasoning_greedy`, `prose_seeded`, `logprobs_long` — 10,162 tokens) with planted negative control diverging (`diverged: true`).
