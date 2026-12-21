# NemoChonk CUDA: run-to-run determinism receipts

Environment: `environment.txt`. Builds: `base` = merge base `b8bdf5fa6`; `fix1` = base plus both GDP barriers (no DSA change);
`head` = this branch. Prompts are slices of `corpus_ids.json` (a tokenization of the repository's own Markdown documents),
`[1] + ids[off:off + n - 1]`; `det_test.py` lists every length and offset. Tests: `det_test.py` (determinism) and
`speed_harness.py` (speed), both against `serve --parallel 8 --context 32768 --prompt-cache-gib 0`, one server at a time.

| Claim in the pull request | Receipt |
|---|---|
| Same 2100-token prompt sent alone 14 times: distinct outputs, base 7, fix1 5, head 1 | `logs/base_p2100.txt`, `logs/fix1_p2100.txt`, `logs/head_p2100.txt` |
| 8 prompts of 900-4000 tokens x 4: prompts with more than one output, base 3/8, fix1 3/8 (all above 2048 tokens), head 0/8 | `logs/base_sens.txt`, `logs/fix1_sens.txt`, `logs/head_sens.txt` |
| 30 two-token prompts decoded twice: unstable, base 4/30, head 0/30; prefill != decode cells, base 28/260, head 37/300 | `logs/base_e1short.txt`, `logs/head_e1short.txt` |
| Self-test, base | `logs/selftest_base.txt` |
| Self-test with the new determinism test: base kernels fail (5 runs), head passes (5 runs) | `logs/selftest_base_kernels_with_new_test_FAILS*.txt`, `logs/selftest_head*.txt` |
| Speed, base and head alternated A B B A, 3 cycles (12 servers) | `logs/speed_01_base.txt` ... `logs/speed_12_base.txt`, summary `speed_summary.txt` |

The failing receipt runs the new `selftest_cuda_det.zig` against the base kernels: the build is `b8bdf5fa6` plus the two test
files only.
