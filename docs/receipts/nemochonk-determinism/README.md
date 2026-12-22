# NemoChonk CUDA: run-to-run determinism receipts

Environment: `environment.txt`. Current builds: `base` = merge base `c4b5fa378b` (current main); `head` = this branch (`df956aa433`);
`base-test` = `c4b5fa378b` plus the two self-test files only. Receipts for `fix1` (base plus both GDP barriers, no DSA change),
`head7` (the first seven commits, top-k emission with one scalar span per thread), the per-kernel `ncu` times and the
broken-unaligned-path self-test were measured on the previous base `b8bdf5fa6`; they are kept as they were, and those rows are marked.
Prompts are slices of `corpus_ids.json` (a tokenization of the repository's own Markdown documents),
`[1] + ids[off:off + n - 1]`; `det_test.py` lists every length and offset. Tests: `det_test.py` (determinism) and
`speed_harness.py` (speed), both against `serve --parallel 8 --context 32768 --prompt-cache-gib 0`, one server at a time.

| Claim in the pull request | Receipt |
|---|---|
| Same 2100-token prompt sent alone 14 times: distinct outputs, base (c4b5fa378b) 5, head 1; on b8bdf5fa6: base 7, fix1 5, head7 1 | `logs/base_p2100.txt`, `logs/head_p2100.txt`; previous base: `logs/b8base_p2100.txt`, `logs/fix1_p2100.txt`, `logs/head7_p2100.txt` |
| 8 prompts of 900-4000 tokens x 4: prompts with more than one output, base 4/8, head 0/8; on b8bdf5fa6: base 3/8, fix1 3/8 (all above 2048 tokens), head7 0/8 | `logs/base_sens.txt`, `logs/head_sens.txt`; previous base: `logs/b8base_sens.txt`, `logs/fix1_sens.txt`, `logs/head7_sens.txt` |
| 30 two-token prompts decoded twice: unstable, base 3/30, head 0/30; prefill != decode cells, base 33/270, head 37/300; on b8bdf5fa6: base 4/30 (28/260), head7 0/30 (37/300) | `logs/base_e1short.txt`, `logs/head_e1short.txt`; previous base: `logs/b8base_e1short.txt`, `logs/head7_e1short.txt` |
| Self-test, main (existing checks) | `logs/selftest_base.txt` |
| Self-test with the determinism test (two row strides, 4608 aligned and 4607 with unaligned rows): main's kernels fail (5 runs), head passes (5 runs) | `logs/selftest_base_kernels_with_new_test_FAILS*.txt`, `logs/selftest_head*.txt` |
| Self-test, head7 passed the earlier one-stride version (5 runs; previous base b8bdf5fa6) | `logs/selftest_head7*.txt` |
| Test of the test: head with the unaligned-row branch of the emission deliberately broken (adjacent keys swapped) fails on the 4607 stride only, 3 runs (previous base b8bdf5fa6) | `logs/selftest_unaligned_path_broken_FAILS_run*.txt` |
| Speed on c4b5fa378b, base and head in palindromes base head head base, 2 cycles (8 servers): prefill 2K/8K/30K, decode no draft and MTP, prose and code; head within noise of base | `logs/speed_c4b5fa378b_01_base.txt` ... `logs/speed_c4b5fa378b_08_base.txt`, summary `speed_summary_c4b5fa378b.txt` |
| Speed on b8bdf5fa6, four builds in palindromes base fix1 head7 head head head7 fix1 base, 4 cycles (32 servers): the 30K prefill loss was the top-k emission (head7 -1.7 %, fix1 +0.1 %, head -0.1 %) | `logs/speed_b8bdf5fa6_01_base.txt` ... `logs/speed_b8bdf5fa6_32_base.txt`, summary `speed_summary_b8bdf5fa6.txt` |
| Per-kernel GPU time of one cold 30000-token prefill, base / head7 / head: `nc_dsa_ix_topk_fast` 79.7 / 273.3 / 86.8 ms, 991 launches (previous base b8bdf5fa6) | `logs/ncu_kernel_times.txt` |

The failing receipt runs the final `selftest_cuda_det.zig` against main's kernels: the build is `c4b5fa378b` plus the two self-test
files only. A log that starts with `# build:` names the build it came from.

Kernel times (previous base b8bdf5fa6) come from `ncu --clock-control none --cache-control none --metrics gpu__time_duration.sum` wrapped around the
server (one metric, one pass; `nsys` kernel records are empty on GB10), one cold 30000-token request per build. With unlocked
clocks the other kernels move by tens of milliseconds between runs; the `nc_dsa_ix_topk_fast` row is the only one that changes
by more than that.
