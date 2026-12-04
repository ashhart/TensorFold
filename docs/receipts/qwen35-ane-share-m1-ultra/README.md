# Metal qwen3_5 ANE prompt-column share (TF_ANE_COLUMNS)

Receipts for the opt-in Neural Engine share of the qwen3_5 prompt MLP. With `TF_ANE_COLUMNS=C` set before
`tensorfold-native serve`, the first C columns of every `gate`/`up` projection in a prompt pass wider than
`batch_rows` (32) run on the ANE through a reusable `ane_share` program; the GPU computes the remaining columns
and the SiLU·up merge for the full width, and keeps the down projection. Passes a merged decode round can reach
(<= 32 rows) never touch the share, so decode and the lane verify windows are the stock GPU path bit-for-bit.
With the variable unset the binary takes the stock path.

Measured on 2026-12-04 on an Apple M1 Ultra, against `main` at merge-base `bf1a2eb22`.

## Builds and hardware

- Head: `4fef6fb89` (`w7r/qwen35-ane-rows-v2`). Base: `main` merge-base `bf1a2eb22`.
- Zig 0.17.0. Binaries: `zig build native` in each tree.
- `tensorfold-native` SHA-256, base: `735eca22f65aecbde702eefa9c4265dd7d02c15911023377bab764248de62886`;
  head: `d3a9407a12fcc8b34dfc46a285bc3f3766ad6df892a4e8ef3999735301c6f683`.
- Chip: Apple M1 Ultra (apple-m1-ultra), macOS, arm64. One host, quiet box during the runs.
- Checkpoint: `mlx-community/Qwen3.5-2B-MLX-4bit@93760be4f1f69842a46bc13dbdc0f19e291392a3`, local copy
  `~/models/qwen35-2b-4bit`.
- Served model name `qwen35-2b-4bit`. Servers: `tensorfold-native serve <ckpt> --host 127.0.0.1 --port <port>
  --prompt-cache-gib 0`; the head arm sets `TF_ANE_COLUMNS=2048` in its environment.

## What the share changes, in bits

The ANE evaluates the shared gate/up columns in fp16 where the GPU path uses bf16. The prompt pass's logits can
differ from the GPU-only path by the fp16-vs-bf16 rounding, and greedy decode then amplifies it: on the
`tf-receipt-v1` pack two of four greedy prompts (`code_greedy`, `reasoning_greedy`) emit different tokens on head
than on base; the other two are identical. The token stream stays internally consistent on the head build —
every reply still equals its `"draft": false` run and its solo run on the same server — but it is not
bit-identical against the GPU path, so no `perf_receipt.py` receipt can verify. `decode-abba-51fa1a34.json`
keeps the raw mirrored ABBA pass as evidence instead of as a verified receipt.

## Exactness: consistent on the head build

`tools/bench_concurrent.py --alone --serial` on head (`TF_ANE_COLUMNS=2048`): `alone.equal` 12/12 on all four
prompt rows (concurrent replies equal their solo runs), `serial.equal` clean with drafts accepted (196 and 135
accepted drafts on the code rows). The same run on base is 12/12 equal as well. The row floor confines the
share to prompt bulk, so co-batched decode rows never change a stream's tokens.

## Speed

Decode tok/s, mirrored ABBA (`base,head,head,base`), pack `tf-receipt-v1`, `decode-abba-51fa1a34.json`:

| mean base | mean head | delta | base-vs-base noise |
|---|---|---|---|
| 117.602 tok/s | 117.587 tok/s | -0.01% | 2.29% |

`tools/bench_openai.py` (256-token replies): base 118.0–119.2, head 119.0–120.7 tok/s — parity.

Cold first-request `ttft_s`, `tools/bench_cache.py --require-cold` (2571-token fixture), both `qualified: true`:

| arm | runs, s | median, s |
|---|---|---|
| base | 1.506, 1.454, 1.460, 3.005, 1.587 | 1.506 |
| head | 1.542, 1.404, 1.411, 1.535, 2.945 | 1.535 |

Long-prompt TTFT, mirrored ABBA on a 9013-token prompt (runs/abba logs under `runs/`):

| arm | runs, s |
|---|---|
| base | 6.349, 6.320 |
| head C=2048 | 6.288, 6.200 |

The share is at the crossover on M1 Ultra: steady-state ANE eval (~0.7 ms/layer) barely beats the GPU's time on
the shared columns, so it wins only once the prompt is long enough for the pack to amortize; at 2.5k tokens it
loses ~2%. `TF_ANE_COLUMNS=5632` loses (+75% TTFT): the wider share's eval outruns the GPU tail and the serial
handoff dominates. Off by default; the flag only opts in.
