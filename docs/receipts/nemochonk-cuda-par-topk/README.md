# NemoChonk CUDA Chunk-Parallel 0-ULP Exact Top-2048 Receipts

Hardware-verified interleaved ABBA `tools/perf_receipt.py` receipts for chunk-parallel `0-ULP` exact Top-2048 DSA Pass-2 (`nc_dsa_topk_par.cu`, resolving #11642) on NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, BF16+MXFP4), rebased onto `ded10366c60c` with `active_len <= 8192` staying on single-launch `dsaIxTopk` (`GraphKey.par_topk`).

## Files
- `long-context-pack.json`: Deterministic 65,736-token + 125,419-token greedy prompts (`max_tokens=256`) plus seeded negative control (`prose_seeded`).
- `short-4k-8k-pack.json`: Deterministic 4,091-token + 7,867-token greedy prompts (`max_tokens=256`, staying `<= 8,192`) plus seeded negative control (`prose_seeded`).
- `plain-long-receipt.json` (`188c09fdbc9616b2`, `--pairs 2`, `--no-drafts`): **+3.08%** aggregate (`83.492 -> 86.061 tok/s`, base noise `1.40%`); **+2.28%** at 65.7K (`84.355 -> 86.281 tok/s`), **+4.64%** at 125.4K (`80.580 -> 84.320 tok/s`), neutral TTFT (`19.335s -> 19.320s`), bit-identical `token_sha256`.
- `draft-long-receipt.json` (`4bd95bd991ef4af6`, `--pairs 2`, `--draft --check-draft`): **+0.58%** aggregate (`122.951 -> 123.667 tok/s`, noise `0.34%`; `+1.70%` at 65.7K, `-0.36%` at 125.4K — primary E2E gain is on plain decode, drafted is slight positive / non-regressive), `draft_check.equal = true` at 65.7K.
- `short-4k-8k-receipt.json` (`86b6768a126d43cf`, `--pairs 2`, `--no-drafts`): **-0.05%** aggregate (`89.828 -> 89.782 tok/s`, noise `0.40%`; `-0.04%` at 4,091 tok, `-0.07%` at 7,867 tok), confirming zero short-context regression.
- `standard-prompts-receipt.json` (`a2a36c3a8c30a921`, `tools/receipt_prompts.json`, `--pairs 1`): **+0.00%** (`97.587 -> 97.587 tok/s`, noise `0.27%`), bit-identical `exactness_sha256`.

## Verify
```sh
python3 tools/perf_receipt.py verify docs/receipts/nemochonk-cuda-par-topk/plain-long-receipt.json \
  --pack docs/receipts/nemochonk-cuda-par-topk/long-context-pack.json \
  --expect-base ded10366c60cbb6907737aed1b71ecfb08278998 \
  --expect-head 8a78cb58903496d96da3ac01a0ddc8ca85b60202
python3 tools/perf_receipt.py verify docs/receipts/nemochonk-cuda-par-topk/draft-long-receipt.json \
  --pack docs/receipts/nemochonk-cuda-par-topk/long-context-pack.json \
  --expect-base ded10366c60cbb6907737aed1b71ecfb08278998 \
  --expect-head 8a78cb58903496d96da3ac01a0ddc8ca85b60202
python3 tools/perf_receipt.py verify docs/receipts/nemochonk-cuda-par-topk/short-4k-8k-receipt.json \
  --pack docs/receipts/nemochonk-cuda-par-topk/short-4k-8k-pack.json \
  --expect-base ded10366c60cbb6907737aed1b71ecfb08278998 \
  --expect-head 8a78cb58903496d96da3ac01a0ddc8ca85b60202 \
  --allow-no-speedup
python3 tools/perf_receipt.py verify docs/receipts/nemochonk-cuda-par-topk/standard-prompts-receipt.json \
  --pack tools/receipt_prompts.json \
  --expect-base ded10366c60cbb6907737aed1b71ecfb08278998 \
  --expect-head 8a78cb58903496d96da3ac01a0ddc8ca85b60202 \
  --allow-no-speedup
```
