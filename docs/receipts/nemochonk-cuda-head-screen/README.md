# NemoChonk CUDA 0-ULP Certified 4-bit Shadow Proxy LM Head Receipts

Hardware-verified interleaved ABBA measurements for the 0-ULP certified group-64 4-bit shadow proxy LM head and exact analytical `min_p` cutoff (`nc_head_screen.cu`, resolving #11924) on NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`, LBF11 LM head + MXFP4 routed experts).

- Source tested (verified receipts): `ec3c018fceee5ed015c15ecbbd1cb33d860efa03`, against `main` `0a393499d03c5139650f07221a5afad28c5c0860`.
- Both builds ran with default settings (`TF_NEMOCHONK_HEAD_SCREEN` unset / default on for head; absent on base), fresh server starts per round, and `tools/perf_receipt.py` mirrored ABBA (`--pairs 2`) on `tools/receipt_prompts.json`.

## Verified `perf_receipt.py` Receipts
Both files below pass `tools/perf_receipt.py verify` against `tools/receipt_prompts.json`:

- [plain-standard-receipt.json](plain-standard-receipt.json) (`8e3f36e29fdf44c8`, `--pairs 2`, `--no-drafts`, `tools/receipt_prompts.json`): **+10.33%** aggregate (`98.690 -> 108.888 tok/s`, base-vs-base noise `1.82%`), bit-identical `exactness_sha256` (`fde55802f795cb52...`). Per prompt: `prose_greedy` **+12.53%**, `code_greedy` **+12.80%**, `reasoning_greedy` **+12.71%**, `prose_seeded` (`top_p=0.95` fail-closed control) `+0.20%`.
- [draft-standard-receipt.json](draft-standard-receipt.json) (`effac3ebdaca84e4`, `--pairs 2`, `--draft --check-draft`, `tools/receipt_prompts.json`): **+0.82%** aggregate (`142.465 -> 143.639 tok/s`, base-vs-base noise `0.38%`), bit-identical `exactness_sha256` and `draft_check.equal = true`. Per prompt: `prose_greedy` `-0.22%`, `code_greedy` **+1.40%**, `reasoning_greedy` **+2.42%**, `prose_seeded` (`top_p=0.95` fail-closed control) `-0.23%`.

### Verify
```sh
python3 tools/perf_receipt.py verify docs/receipts/nemochonk-cuda-head-screen/plain-standard-receipt.json \
  --pack tools/receipt_prompts.json \
  --expect-base 0a393499d03c5139650f07221a5afad28c5c0860 \
  --expect-head ec3c018fceee5ed015c15ecbbd1cb33d860efa03
python3 tools/perf_receipt.py verify docs/receipts/nemochonk-cuda-head-screen/draft-standard-receipt.json \
  --pack tools/receipt_prompts.json \
  --expect-base 0a393499d03c5139650f07221a5afad28c5c0860 \
  --expect-head ec3c018fceee5ed015c15ecbbd1cb33d860efa03
```

## Unverified Custom ABBA Summary (`min_p` Sampling)
Because `tools/perf_receipt.py` hardcodes `top_p = 0.95`, `top_k = 20`, and `min_p = 0` on its seeded prompt, `min_p`-screened sampling cannot be exercised through `perf_receipt.py` without modifying the harness. The file below is therefore an **unverified custom ABBA summary** (not a `perf_receipt.py verify` schema receipt), recorded on the same Blackwell GPU with `--prompt-cache-gib 0`, mirrored `base,head,head,base` rounds, and a distinct-seed negative control on both arms (measured against pre-rebase commit `84baf608` vs `0f0b9e55`; no kernel or sampling math changed in `ec3c018f`):

- [minp-sampling-abba.json](minp-sampling-abba.json):
  - Plain (`--no-drafts`): `minp_005_plain` **+9.21%** (`97.410 -> 106.386 tok/s`), `minp_005_topk20` **+15.54%** (`87.581 -> 101.192 tok/s`), `topp_95_failclosed` `+0.15%`; all `exact = true`.
  - Drafted (bundled draft on): `minp_005_plain` **+0.18%** (`62.662 -> 62.777 tok/s`), `minp_005_topk20` **+4.39%** (`49.909 -> 52.103 tok/s`), `topp_95_failclosed` `+0.19%`; all `exact = true`.
