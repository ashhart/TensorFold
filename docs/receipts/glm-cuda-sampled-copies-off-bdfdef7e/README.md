# GLM on CUDA: sampled MTP drafts without copies (TP=3, GB10)

Receipts for `bdfdef7e0d` against main `b333fa36c7`: GLM-5.3-Flash (`Bizuayeu/GLM-5.3-Flash-XSFP4` at `88736f916f`)
on three GB10s at TP=3 over RoCE, `--mtp-confidence 0.5`, `TF_GLM_COPIES=0`, lone streams.

| Receipt | Pack | main → head | Base-vs-base noise | `verify` |
|---|---|---|---|---|
| `sampled-receipt-gb10x3.json` | `sampled-pack.json` | 52.234 → 56.641 tok/s (+8.44%) | 2.91% | passes with `--pack` |
| `standard-receipt-gb10x3.json` | the standard pack | 54.221 → 54.829 tok/s (+1.12%) | 2.06% | passes only with `--allow-no-speedup` |

Both packs give the same tokens on both builds. The sampled pack is 8 chat prompts from `tools/bench_prompts.json`
at temperature 1.0, 256 tokens, seeds 4201–4208. In the standard pack, the three greedy prompts are +1.03%, +0.09%
and −0.44%, and the seeded `prose_seeded` is +5.48%: its verified drafts per round go from 1.44 to 1.84 and its
accepted drafts per round from 0.85 to 1.03. These split figures come from the servers' done lines of the same
launches, not from the receipts, whose prompt rows hold the first pair alone.

## How they were taken

One container per build. Each container's first load timed its window costs and is left out of the receipts; four
later launches loaded the kept costs and ran in the order main, head, head, main, each `record-group --rounds 2 --draft`
(rank groups `gb10-trio-1` and `gb10-trio-2`), put together with `assemble --pairs 2`. Window costs at 1, 4 and 32
rows: main 27.48, 43.72 and 127.52 ms; head 27.52, 43.77 and 128.31 ms.

## Verify

```
python3 tools/perf_receipt.py verify docs/receipts/glm-cuda-sampled-copies-off-bdfdef7e/sampled-receipt-gb10x3.json \
  --pack docs/receipts/glm-cuda-sampled-copies-off-bdfdef7e/sampled-pack.json \
  --expect-base b333fa36c789f7a2a51005674590cff327fde1da --expect-head bdfdef7e0d0ef26c77382efb56226323cf6bc0ed
python3 tools/perf_receipt.py verify docs/receipts/glm-cuda-sampled-copies-off-bdfdef7e/standard-receipt-gb10x3.json \
  --expect-base b333fa36c789f7a2a51005674590cff327fde1da --expect-head bdfdef7e0d0ef26c77382efb56226323cf6bc0ed \
  --allow-no-speedup
```
