# Qwen4 Metal wide prompt passes

Three opt-in switches on Metal, all set on the head arm: `TF_WO_SPLIT=1`, `TF_QWEN4_EXPERT_BLOCKS=1` and
`TF_QWEN4_WIDE_PROMPT=1`. The base arm runs main with none of them; main does not read `TF_WO_SPLIT` or
`TF_QWEN4_WIDE_PROMPT` and ignores `TF_QWEN4_EXPERT_BLOCKS` on M5, so its arm runs the default kernels either way.

## This PR's head

Main `da6ebd00647fcde3b5cd8fb9738ec903ce9c952d` against head `fa702319e89c2a21b16d7ff5c8c73592e2f2eb14`, 29 December 2026,
macOS 27.0.1, Xcode 27.3; the machine, checkpoint and server flags below. `TF_METAL4` is unset, so on M5 both arms run
Metal 3's kernels on a Metal 4 queue. Three arms: main (default), off (this head, no switches) and on (this head, the
three switches). Desktop apps and a virtual machine were open, so rates carry some noise.

- `perf-receipt.json`: 37.4 to 56.9 tok/s, +52%, base-against-base noise 8.1%.
- `perf-receipt-draft.json`: 32.1 to 66.7 tok/s, +108%, noise 1.9%, drafted equals plain.
- Both are `tools/perf_receipt.py run --pairs 2 --serve-arg=--parallel --serve-arg=4` with the three switches in the
  environment of both arms, and both pass `verify` against this base and head.

The rest is in `resolved/`, trimmed to rates and hashes. **Every token hash is equal across the arms.**

- `exact-*.json` (256 tokens) and `exact-long-*.json` (64 tokens, the four long prompts): `bench_concurrent.py
  --temperatures 0,0.7 --levels 1,4 --reps 1 --alone --serial` on all three arms. Every reply equals its run alone and
  `"draft": false`.
- `turns-resumed-*.json` and `turns-fresh-*.json`: off and on, nine turns each. With the prompt cache on, turns 2 to 9
  reuse about 4,900 tokens, and every hash equals the run with the cache off. The fresh files say `"qualified": false`
  because they reuse nothing.
- `decode*.json`: runs main, off, on, on, off, main. `drafts-*.json`: on, with and without `--no-drafts`, alternating.
- `long4-*.json`: main, on, on, main. `prefill-*.json`: main, then on, one run an arm.
- `contract.txt`: kernel contract summaries.

| Cell | Main | Off | On |
| --- | --- | --- | --- |
| Cold TTFT, 2,048 tokens (s) | 19.9 | | 4.1 |
| Cold TTFT, 8,192 tokens (s) | 78.6 | | 15.7 |
| Cold TTFT, 32,768 tokens (s) | 315.4 | | 63.9 |
| Cold TTFT, 65,504 tokens (s) | 625.5 | | 129.8 |
| 4 long prompts at once, slowest TTFT (s) | 108.0, 107.8 | | 25.1, 24.4 |
| Decode, code, greedy, 1 stream (tok/s) | 34.1, 33.2 | 35.8, 34.6 | 75.6, 65.2 |
| Decode, chat, greedy, 1 stream (tok/s) | 34.5, 33.9 | 36.4, 35.3 | 71.2, 61.4 |
| Decode, code, sampled 0.7, 1 stream (tok/s) | 33.1, 32.4 | 34.8, 33.7 | 62.0, 62.5 |
| Decode, chat, sampled 0.7, 1 stream (tok/s) | 33.7, 33.1 | 35.6, 34.4 | 59.1, 60.3 |
| Drafts off / on, code, greedy (tok/s) | | | 59.1, 59.2 / 73.6, 74.3 |
| Drafts off / on, chat, greedy (tok/s) | | | 59.0, 59.0 / 70.0, 70.4 |
| Drafts off / on, code, sampled 0.7 (tok/s) | | | 57.2, 57.3 / 70.4, 70.8 |
| Drafts off / on, chat, sampled 0.7 (tok/s) | | | 57.2, 57.3 / 67.3, 68.0 |

The second `on` decode run was slower than the first on greedy text; both are shown. Small-row decode on this head is in
[the small-row receipts](../qwen4-metal-small-row-decode/README.md). Only the M5 Max ran this. M1 to M4 are not run.

## Earlier measurements

Historical runs against the commits named here. They do not describe this PR's head.

- Machine: Apple M5 Max, 40-core GPU, 128 GB, macOS 27, Xcode 27.2 Metal toolchain, Zig 0.17.0, `-Dcpu=native`.
- Checkpoint: `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw@ecc9af014a43f7fe9d2774f008dae816544dfce4`.
- Server: `tensorfold-native serve MODEL --prompt-cache-gib 0 --parallel 4`, one server at a time, no `TF_METAL4`.
- Base: main `98efb52c7c79d0ec48a1597db464c7610a8f9372`. Head: `c497426edefaab29498d83d54786892b0be3e69c`, stacked on
  #7617.

### Performance receipts

`author-perf-receipt.json` (plain) and `author-perf-receipt-draft.json` (MTP drafts, with the drafted-equals-plain check) are
`tools/perf_receipt.py run --pairs 2 --serve-arg=--parallel --serve-arg=4` with the three switches in the environment of
both arms; both passed `verify` against that base and head. Their decode gain includes #7617's kernels, which this branch
is stacked on. Each prompt's tokens are equal on both arms.

### Benches in `raw/`

Per-chunk timings are trimmed; every rate and token hash is kept. The four long prompts are the
ones in [the small-row receipts](../qwen4-metal-small-row-decode/README.md), which rebuild them from a commit and hashes.

- `prefill-*.json`: `tools/bench_xpu_context.py` cold 2,048, 8,192, 32,768 and 65,504-token prompts with
  `--context 65536`, one run an arm. The first token's hash is equal on both arms at every length.
- `exact-*.json`: `bench_concurrent.py --tokens 256 --temperatures 0,0.7 --levels 1,4 --alone --serial`, and
  `exact-long-*.json` the same on the four long prompts (2,195 to 3,380 tokens) at 64 tokens. Token hashes are
  the same on base and head in every cell; every reply equals its run alone and `"draft": false`.
- `turns-*.json`: `bench_tail_turns.py --user-words 40`, nine turns on the head. With the prompt cache on, turns 2 to 9
  reuse about 4,900 tokens; every turn's token and output hashes equal a run with the cache off.
- `decode-*.json`: `bench_openai.py --tokens 256 --reps 3 --temperatures 0,0.7`, run head, head without
  `TF_QWEN4_WIDE_PROMPT`, base, head.
- `long4-*.json`: `bench_concurrent.py --prompts PROMPTS --levels 4 --tokens 32 --reps 2`, runs alternating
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
| 4 long prompts at once, slowest TTFT (s) | 101.2, 101.7 | 26.0, 25.9 |
| Decode, code, greedy, 1 stream (tok/s) | 28.9 | 68.2, 73.4 (64.8 without `TF_QWEN4_WIDE_PROMPT`) |
| Decode, chat, greedy, 1 stream (tok/s) | 28.1 | 63.5, 64.2 (63.4 without) |
| Decode, code, sampled 0.7, 1 stream (tok/s) | 28.0 | 62.7, 63.2 (62.6 without) |
| Decode, chat, sampled 0.7, 1 stream (tok/s) | 27.7 | 61.2, 62.0 (61.8 without) |

Only the M5 Max ran this. M1 to M4 are not run.

## File names

`perf-receipt*.json` are this head's. The `author-` files are the earlier runs, unchanged; `verify` rejects their old
base by design.
