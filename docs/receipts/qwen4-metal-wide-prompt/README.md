# Qwen4 Metal wide prompt passes

These are historical contributor measurements against the source commits named below. Their payloads and measured IDs are unchanged; they do not qualify the receiving current-main carry.

Three opt-in switches on Metal, all set on the head arm: `TF_WO_SPLIT=1`, `TF_QWEN4_EXPERT_BLOCKS=1` and
`TF_QWEN4_WIDE_PROMPT=1`. The base arm runs main with none of them; main does not read `TF_WO_SPLIT` or
`TF_QWEN4_WIDE_PROMPT` and ignores `TF_QWEN4_EXPERT_BLOCKS` on M5, so its arm runs the default kernels either way.

- Machine: Apple M5 Max, 40-core GPU, 128 GB, macOS 27, Xcode 27.2 Metal toolchain, Zig 0.17.0, `-Dcpu=native`.
- Checkpoint: `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw@ecc9af014a43f7fe9d2774f008dae816544dfce4`.
- Server: `tensorfold-native serve MODEL --prompt-cache-gib 0 --parallel 4`, one server at a time, no `TF_METAL4`.
- Base: main `98efb52c7c79d0ec48a1597db464c7610a8f9372`. Head: `c497426edefaab29498d83d54786892b0be3e69c`, stacked on
  #7617; the receiving carry retains the later ledger note in this README.

## Performance receipts

`author-perf-receipt.json` (plain) and `author-perf-receipt-draft.json` (MTP drafts, with the drafted-equals-plain check) are
`tools/perf_receipt.py run --pairs 2 --serve-arg=--parallel --serve-arg=4` with the three switches in the environment of
both arms; both pass `verify`. Their decode gain includes #7617's kernels, which this branch is stacked on. Each
prompt's tokens are equal on both arms.

## Benches in `raw/`

Per-chunk timings are trimmed; every rate and token hash is kept.

- `prefill-*.json`: `tools/bench_xpu_context.py` cold 2,048, 8,192, 32,768 and 65,504-token prompts with
  `--context 65536`, one run an arm. The first token's hash is equal on both arms at every length.
- `exact-*.json`: `bench_concurrent.py --tokens 256 --temperatures 0,0.7 --levels 1,4 --alone --serial`, and
  `exact-long-*.json` the same on the four ~4,900-token prompts in `long4-prompts.json` at 64 tokens. Token hashes are
  the same on base and head in every cell; every reply equals its run alone and `"draft": false`.
- `turns-*.json`: `bench_tail_turns.py --user-words 40`, nine turns on the head. With the prompt cache on, turns 2 to 9
  reuse about 4,900 tokens; every turn's token and output hashes equal a run with the cache off.
- `decode-*.json`: `bench_openai.py --tokens 256 --reps 3 --temperatures 0,0.7`, run head, head without
  `TF_QWEN4_WIDE_PROMPT`, base, head.
- `long4-*.json`: `bench_concurrent.py --prompts long4-prompts.json --levels 4 --tokens 32 --reps 2`, runs alternating
  base, head, head, base.
- `drafts-*.json`: head with and without `--no-drafts`, `bench_openai.py --tokens 256 --reps 3 --temperatures 0,0.7`,
  alternating off, on, off, on. Drafts are faster in every cell: code greedy 73.1, 73.3 against 57.6, 57.4 tok/s; chat
  greedy 70.8, 65.9 against 57.4, 55.7; code sampled 70.5, 65.7 against 56.5, 53.9; chat sampled 68.7, 64.7 against
  56.5, 53.9.

| Cell | Base | Head |
| --- | --- | --- |
| Cold TTFT, 2,048 tokens (s) | 16.6 | 3.5 |
| Cold TTFT, 8,192 tokens (s) | 69.3 | 17.7 |
| Cold TTFT, 32,768 tokens (s) | 282.7 | 73.4 |
| Cold TTFT, 65,504 tokens (s) | 568.3 | 148.4 |
| 4 ~4,900-token prompts at once, slowest TTFT (s) | 101.2, 101.7 | 26.0, 25.9 |
| Decode, code, greedy, 1 stream (tok/s) | 28.9 | 68.2, 73.4 (64.8 without `TF_QWEN4_WIDE_PROMPT`) |
| Decode, chat, greedy, 1 stream (tok/s) | 28.1 | 63.5, 64.2 (63.4 without) |
| Decode, code, sampled 0.7, 1 stream (tok/s) | 28.0 | 62.7, 63.2 (62.6 without) |
| Decode, chat, sampled 0.7, 1 stream (tok/s) | 27.7 | 61.2, 62.0 (61.8 without) |

Only the M5 Max ran this. M1 to M4 are not run.

## Resolved head

Measured again after the rebase onto main `7be3773004da85967fb13c3e8bf6e5014e7cf595`, head
`59c8cd2677196e3797b77afe638a820d7d6432fd`, same machine, checkpoint and server flags. Three arms: main (default),
off (this head, no switches) and on (this head with the three switches). Files are in `resolved/`.

- `perf-receipt.json` and `perf-receipt-draft.json`: `tools/perf_receipt.py run --pairs 2 --serve-arg=--parallel
  --serve-arg=4`, the three switches in the environment of both arms. Both pass `verify` against this base and head.
- `contract.txt`: `tf-kernel-contract --only "weight-only"` (119 pass, 380 planted controls red), `--only "frozen"`
  (the default kernels against frozen main, 22 pass) and `--only "qwen4 blocks"` (5 pass, 8 controls red). The M5 NAX
  byte gate compared 307,584 gate/up and 410,112 down words; none differ.
- `exact-*.json`, `exact-long-*.json`: as above, on all three arms. All 200 token hashes are equal across main, off
  and on; every reply equals its run alone and `"draft": false`.
- `turns-resumed-*.json`, `turns-fresh-*.json`: off and on, nine turns each. Every turn's token and output hashes
  equal a run with the cache off.
- `decode*.json`: runs main, off, on, on, off, main. `drafts-*.json`: on with and without `--no-drafts`, off, on, off,
  on. `long4-*.json`: main, on, on, main. `prefill-*.json`: main, then on. Token hashes are equal across the arms.

| Cell | Main | Off | On |
| --- | --- | --- | --- |
| Cold TTFT, 2,048 tokens (s) | 16.5 | | 3.6 |
| Cold TTFT, 8,192 tokens (s) | 66.8 | | 14.2 |
| Cold TTFT, 32,768 tokens (s) | 267.9 | | 58.0 |
| Cold TTFT, 65,504 tokens (s) | 535.7 | | 119.8 |
| 4 ~4,900-token prompts at once, slowest TTFT (s) | 95.9, 96.2 | | 21.0, 21.0 |
| Decode, code, greedy, 1 stream (tok/s) | 28.3, 27.6 | 28.9, 26.7 | 65.9, 60.9 |
| Decode, chat, greedy, 1 stream (tok/s) | 27.8, 27.6 | 27.8, 27.0 | 62.5, 60.6 |
| Decode, code, sampled 0.7, 1 stream (tok/s) | 27.5, 28.4 | 27.5, 26.0 | 61.5, 59.2 |
| Decode, chat, sampled 0.7, 1 stream (tok/s) | 27.3, 27.7 | 27.3, 26.8 | 60.5, 58.4 |
| Drafts off / on, code greedy (tok/s) | | | 58.7, 58.8 / 73.4, 73.5 |
| Drafts off / on, chat sampled 0.7 (tok/s) | | | 56.8, 57.0 / 68.8, 69.1 |

## Additional contributor measurement note

| 45. Wide Metal prompt passes | ? | ? | ? | ? | ? |
| 45. Wide Metal prompt passes | ? | ? | ? | ? | ? |
| 45. Wide Metal prompt passes | ? | ? | open M (opt-in) | no (no engine) |
| 45. Wide Metal prompt passes | ? | ? | ? | ? |
| 45. Wide Metal prompt passes | ? | ? | ? | ? |
| 45. Wide Metal prompt passes | big | none | none | Metal Qwen4 TFP6 (M5 Max): cold 2k-64k prompts 3.8-4.7x faster, tokens equal; opt-in |
45. **Wide Metal prompt passes.** Qwen4 TFP6 packs read prompts 16 tokens a pass, and the weight-only projections of
    9-128 rows fell back to a kernel that gave each output one thread. `TF_QWEN4_WIDE_PROMPT=1` reads 128 tokens a pass,
    GDN keeping only its last state with the step kernels Metal 4 already loads; `TF_WO_SPLIT=1` now runs 9-128 rows in
    8-row split slices, 64x32 tiles, or tiles whose groups split across threadgroups, all summed in production's order.
    Both are opt-in.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | qwen4 (TFP6 Ultra) | against main 98efb52: cold TTFT 16.6 → 3.5 s at 2k, 69.3 → 17.7 s at 8k, 282.7 → 73.4 s at 32k, 568.3 → 148.4 s at 64k; tokens equal | M5 Max |

The `author-` filenames retain historical payloads outside the canonical current-PR receipt names. The unchanged gate rejects their old base for the receiving tree; fresh owner measurements must supply new canonical receipts before a speed claim for that tree. No measured commit ID, token hash or payload is rewritten.
