# Flash Next TFQ3: MLX 8-bit group-32 native weights, GB10 receipt (provenance note)

`perf-receipt.json` is the author's ABBA run on one GB10 (sm_121, Linux, aarch64) for
`TensorFold/Qwen3.8-Flash-Next-TFQ3@eeb675d7b778a82e8fa120c3a756bc32b7f4e140`, generated 2026-12-04T21:47:58Z.
It reports 47.81 tok/s for BF16 unpack against 63.43 tok/s native (+32.7%, base noise 6.1%), with equal greedy
tokens and a diverging seeded control.

## What it does not prove

- The receipt names `git.head_sha` `46d488a96a6ed666d33597dec36e0a1ff3550c15` and `git.base_sha`
  `83d7ba2b53594fd436273c88e864452026a6bdca`. The head is not a commit in this pull request's history, so
  `tools/perf_receipt.py verify` cannot tie it to the pushed head.
- Four commits came after the receipt: the group-32 rounding that now matches `dequantRow8`, and the stitched
  loader's ownership rework (three commits). The receipt measured neither.
- Its timing and token equality are therefore the author's result for an earlier build. They are not evidence for
  this head.

## What must be run before the claim ships

On one GB10, at the landed head, against main at the same checkpoint, prompt pack and seeds:
`tools/perf_receipt.py` in the same ABBA order. The greedy token SHA-256 must equal main's, the seeded control must
diverge, and the new receipt replaces `perf-receipt.json` with `git.head_sha` set to the landed head.
