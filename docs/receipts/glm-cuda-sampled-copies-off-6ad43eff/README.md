# GLM on CUDA: sampled MTP drafts without copies (TP=3, GB10)

Receipts for `6ad43effc1` against main `b333fa36c7`: GLM-5.3-Flash (`Bizuayeu/GLM-5.3-Flash-XSFP4` at `88736f916f`)
on three GB10s at TP=3 over RoCE, `--mtp-confidence 0.5`, `TF_GLM_COPIES=0`, lone streams.

| Receipt | Pack | main → head | Base-vs-base noise | `verify` |
|---|---|---|---|---|
| `sampled-receipt-gb10x3.json` | `sampled-pack.json` | 52.565 → 57.729 tok/s (+9.82%) | 3.40% | passes with `--pack` |
| `standard-receipt-gb10x3.json` | the standard pack | 54.168 → 52.701 tok/s (−2.71%) | 2.01% | passes only with `--allow-no-speedup` |

Both packs give the same tokens on both builds. The sampled pack is 8 chat prompts from `tools/bench_prompts.json`
at temperature 1.0, 256 tokens, seeds 4201–4208. In the standard pack, the three greedy prompts are −0.72% and
the seeded `prose_seeded` is −11.2%: its drafts per round go from 1.44 to 2.4–3.4 while its accepted drafts per
round go from 0.85 to 0.91–1.10. These split figures come from the servers' done lines of the same launches, not
from the receipts, whose prompt rows hold the first pair alone.

## How they were taken

One container per build. Each container's first load timed its window costs and is left out of the receipts; four
later launches loaded the kept costs and ran in the order main, head, head, main, each `record-group --rounds 2 --draft`
(rank groups `gb10-trio-1` and `gb10-trio-2`), put together with `assemble --pairs 2`. Window costs at 1, 4 and 32
rows: main 27.50, 43.74 and 127.38 ms; head 27.51, 44.53 and 128.40 ms.

## Verify

```
python3 tools/perf_receipt.py verify docs/receipts/glm-cuda-sampled-copies-off-6ad43eff/sampled-receipt-gb10x3.json \
  --pack docs/receipts/glm-cuda-sampled-copies-off-6ad43eff/sampled-pack.json \
  --expect-base b333fa36c789f7a2a51005674590cff327fde1da --expect-head 6ad43effc1d7261746758774c45ae66cd1b485d9
python3 tools/perf_receipt.py verify docs/receipts/glm-cuda-sampled-copies-off-6ad43eff/standard-receipt-gb10x3.json \
  --expect-base b333fa36c789f7a2a51005674590cff327fde1da --expect-head 6ad43effc1d7261746758774c45ae66cd1b485d9 \
  --allow-no-speedup
```
