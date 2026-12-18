# DeepSeek-V4.1 Metal EXL3 fast decode bedrock and multi-row MoE

## Carry status

The supplied receipt is historical author evidence from PR #9936 measuring the original base commit (`c4fab634acca0d2823be55e5e9d674b609325d65`) and code commit (`4281cab27d2309e8d2c84c7256234486a4a7d02f`). It does not measure this rebased carry on a newer `main`. The unchanged payload is preserved verbatim as `author-perf-receipt.json`; a current performance gate requires a fresh canonical `perf-receipt.json` generated for the exact receiving base and measured code head.

## Original measurement summary (`author-perf-receipt.json`)

- **Chip / OS:** Apple M5 Ultra (`darwin`, `arm64`)
- **Checkpoint:** `DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` (no draft)
- **ABBA order:** `base`, `head`, `head`, `base`
- **Mean throughput:** `41.208 tok/s` (base) -> `44.302 tok/s` (head), `+7.511%` (`base_noise_pct: 0.022%`)
- **Exactness:** `token_equal: true` on all five prompts (`prose_greedy`, `code_greedy`, `reasoning_greedy`, `prose_seeded`, `logprobs_long` — 10,107 tokens) with planted negative control diverging (`diverged: true`).
