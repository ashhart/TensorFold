# Many prompts a regime: adaptive width against fixed widths, measured and replayed

One Arc Pro B70 (`ZE_AFFINITY_MASK=0`), Qwen3.8-27B GPTQ Int4 with the DFlash2 drafter, `--parallel 1 --context 132096
--prompt-cache-gib 0`, thinking off, 256 tokens a request, greedy unless stated. Each arm is one fresh server: a warm-up
request, each prompt once, then the first prompt again (drift). Prompts: `scripts/prompts-manifest.json` (ids, token
counts, hashes); each regime's first prompt is the receipt's reference prompt (29-token text, 34-token code, 7,588 and
121,022 tokens).

| Regime | Prompts | Contents |
|---|---:|---|
| text | 10 (+2 of another genre, reported apart) | ~30-token instructions over text slices |
| code | 10 (+2) | ~35-token instructions over code slices |
| deep | 16 (+2) | ~7,600-token code slices, all under 8,192 |
| long | 8 | ~121,000-token code slices (114,620 to 122,061) |

Every arm of a regime gives the same `token_sha256` on every prompt.

## Exact replay

The trace build (`scripts/trace-build.diff`, never for merge) logs the full 15-node tree at every position of a reply
while committing one token a round (`XPU_LONE_FORCE=0`): node ids, parents, own chances, the tokens. Greedy replies do
not depend on the width, so any width rule's rounds can be replayed offline (`scripts/simlib.py`). Controls:

- the logged trees equal forced-15 trees at shared positions;
- simulated rounds equal the server's for every fixed arm run, request by request (`scripts/fixedcheck.py`): fixed 11
  text 12/12, fixed 11 code 12/12, fixed 5 deep 18/18, fixed 2 and 3 long 8/8 each, fixed 13 text 12/12, fixed 14
  code 12/12, fixed 7 deep 18/18, seeded sampled fixed 15 text 12/12;
- the replayed `Landing` reproduces every chance the server printed;
- replaying the head's rule with its logged prices reproduces its picks round for round, apart from print-rounding
  ties and calibration trials.

`criterion.out`: the criterion written before the data was seen. Halves of each regime's prompts, train on one, test on
the other; per-round rules A (this PR's), B (a cost-of-a-lost-token objective, per regime or stream-relative) and C (a
logistic landing model on eight features) against D (one fixed width per band, learned from realized throughput) and
the best fixed width. No per-round rule beats D by two standard errors on text and deep; A ties the best fixed width
within one standard error on all three. At ~121,000 tokens D learns width 3 on both halves and A replays 7.6 % ± 1.4
above it.

## Measured on the PR head

Adaptive: two servers, prompts forward then reversed (`requests/confirm/a1-*`, `a2-*`), averaged per prompt. Fixed:
the trace build's `XPU_LONE_FIXED=1 XPU_TREE=N` (fixed widths do not calibrate). ± is the standard error of the
prompt-paired difference.

| Regime | Best fixed width | Adaptive tok/s | Fixed tok/s | Adaptive against it | Prompts ahead | Per prompt |
|---|---:|---:|---:|---:|---:|---|
| text | 13 | 93.74 | 93.97 | −0.21 % ± 0.75 | 4/10 | −3.5 % to +3.8 % |
| code | 14 | 149.14 | 148.61 | +0.36 % ± 0.56 | 7/10 | −2.4 % to +3.4 % |
| deep | 7 | 82.31 | 82.50 | −0.29 % ± 0.53 | 6/16 | −6.3 % to +3.1 % |
| long | 3 | 31.84 | 29.99 | +6.17 % ± 1.26 | 8/8 | +1.7 % to +10.5 % |

At ~121,000 tokens adaptive is also +9.74 % ± 1.62 over fixed 2 (`requests/long8/fixed2-long`). The two adaptive
servers differ by +0.14 ± 0.78, −0.52 ± 0.63, −0.38 ± 0.50 and −0.58 ± 1.57 % (text, code, deep, long).

The reference prompts: 29-token text 77.02 and 79.51 tok/s against 81.09 at fixed 13; 34-token code 135.61 and 139.11
against 139.31 at fixed 14; 7,588 tokens 65.92 and 69.08 against 72.05 at fixed 7; 121,022 tokens 28.15 and 30.93
against 28.42 at fixed 3.

## Sampled, seeded

Server-default sampling with a fixed `seed` per prompt (`requests/seeded/`): the same tokens on the one-token-a-round,
adaptive and fixed-15 servers on all 12 text prompts. Adaptive against fixed 15: −0.07 % ± 0.38 (84.7 against 84.8
tok/s); fixed 15's rounds replay exactly, 12/12.
