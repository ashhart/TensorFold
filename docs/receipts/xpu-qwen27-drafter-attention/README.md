# XPU Qwen3.8-27B: keep the drafter's prompt window, then make its attention and one-stream decode cheaper

Receipts for four commits on `main` at `8520b7a49f`, measured on 2026-12-11 (the contract and `perf_receipt` again on
2026-12-12 for the fourth; after the rebase onto `fec7a61cd7`, the contract and `perf_receipt` again on 2026-12-22):

- `a6942c2c40`, the guard. `Drafter.skip(n)` sets the context's `start` to its `end` (`zig/src/xpu/drafter.zig`), and
  the prompt feed called it for every chunk, `skip(0)` included. Each chunk that skipped no rows therefore dropped the
  window the earlier chunks had left, and the drafter read only the rows of the last chunk of a long prompt. The
  feed now calls `skip` only when it skips rows (`feedPrompt` in `zig/src/native/xpu_dflash2.zig`, used by
  `xpu_lanes.zig`). Served tokens do not change (the target verifies every draft); what the drafter sees does.
- `ab4a7dd2b6`: the drafter's attention, `dattn`, becomes `dscore4` (scores for the four query heads of a K/V head, K
  read once) and `dchain_s` (the l/o chain, V staged in local memory). The dot is dattn's in dattn's order and the l/o
  update runs key by key as in dattn; its running max is a subgroup prefix max of the same scores. Bytes equal.
- `b353a2786b`: `attn_decode1`, `attn_decode` with its multi-stream, KV-cap and prefix branches fixed at compile time,
  used for one bf16 stream at TP 1. Same arithmetic in the same order. Bytes equal.
- `e90b273600`: the kernel contract runs `attn_decode1` on `attn_decode`'s fixture inputs (one `input_group` for both
  registrations in `zig/tests/xpu/contract_attn.zig`). Test only; the served binary does not change.

With the window kept, the drafter attends up to `WIN` = 2,047 prompt positions every round instead of a few: its
acceptance rises (the needle prompt: 3.74 to 6.55 tokens a round), and so does its cost, which is why the guard alone
is slower than `main` at most lengths. The two kernels take that cost back.

## Builds and hardware

- Binaries: `zig build xpu-native -Doptimize=ReleaseFast -Dxpu=true -Docloc=/usr/bin/ocloc -Dxpu-device=bmg
  -Dngen-include=<nGEN>`. `binaries.sha256`: main (`ead0ae38…`), main + guard (`dc07c70d…`), head (`c031f71a…`); main
  and head are the binaries the receipt of 2026-12-12 recorded. The current `perf-receipt.json` records main at
  `fec7a61cd7` (`af279167…`) and head `dfdd73cb43` (`9a34b3bd…`), also listed in `binaries.sha256`. The guard binary was
  built before two lines of the guard's test changed, and the head binary was rebuilt at `b353a2786b` after the last
  comment change, and at `e90b273600`: same SHA-256.
- Cards: two Intel Arc Pro B70 (BMG-G31, PCI id `0xe223`), one behind a PCIe 5.0 x16 root port and one behind a
  PCIe 4.0 x4 root port (`environment.out`, which also prints each device's own link line). Every timing ran with
  `ZE_AFFINITY_MASK=0` and nothing else started on the other card; the byte benches and the kernel contract ran with
  `ZE_AFFINITY_MASK=1`, never during a timing.
- Host, OS, Zig and driver packages as printed in `environment.out`: Intel Core Ultra 7 270K Plus, 30 GiB RAM, Ubuntu
  26.04.1, Linux 7.0.0-48-generic, Zig 0.17.0, `intel-igc-core-2` 2.41.5, `intel-ocloc`, `intel-opencl-icd` and
  `libze-intel-gpu1` 26.35.39758.21, `libze1` 1.32.0.
- Checkpoints: `SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16@9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e` and its
  `Qwen3.8-27B-DFlash2` drafter at `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`.

## Tests and bytes

- Host tests on the head with a fresh cache (`test-qwen27-default-xpu-host test-drafter-attention-xpu-host
  test-shared-lane-regressions-host test-draft-xpu-host`): 21/21 steps, 700/701 tests passed, 1 skipped
  (`host-tests.out`). Lean checker: 43 problems on the base, 43 on the head (`lean.out`).
- The guard's tests fail without it: `fail-before/guard-condition-removed.diff` takes out only `if (k > 0)` at both
  call sites, and `test-draft-xpu-host` then fails its two window tests, `fail-before/test-draft-xpu-host.out`: the
  lone feed at a 1,500-token prompt in chunks of 1,024 (`expected 0, found 1024`), and the drafted feed at 28,946
  tokens in chunks of 4,096 (`expected 26899, found 28672`). The lone test also covers prompts of 2,047, 2,560, 28,946
  and 30,000 tokens; it stops at its first failure.
- `contract/drafter-attention.out` (`zig build xpu-drafter-attention-contract`, card 1): `dscore4` + `dchain_s` against
  `dattn` on 50 served cells, three repeats each, byte-equal; a NaN key, 12 of 12 equal; 6 cells of 2 and 3 KV blocks,
  byte-equal, with two controls red: the blocks' caches swapped, and a context start moved back to `end - WIN`. The
  cells are built in `zig/tests/xpu/drafter_attention.zig`: rows 1, 4 and 5, ends 17, 2,080 and 8,195, and the 2,080
  block with its context start at `end - 100`, above `end - WIN`. The split-grid bench (`dattn_scores` +
  `dattn_replay`): 50 cells byte-equal on five repeats; its control, the replay one key short, goes red in all 50.
- `contract/contract-run.out` (`zig build tf-xpu-contract-run -Dxpu-contract=true` at `e90b273600`, card 1): 58 kernels
  pass gates 1-4, 0 fail; 38 planted controls, 38 red. `attn_decode` + `attn_merge` and `attn_decode1` + `attn_merge`
  share the input group `xpu attn_decode + attn_merge (bf16 cache, tree)`, so their fixture seed (`inputSeed` in
  `zig/src/core/contract/gates.zig`: the group, else the kernel's name) and every input buffer are the same. On those
  inputs each pair is compared with upstream `1a5644892`'s `attn_decode` + `attn_merge`, run on the same input buffers:
  20 shapes bit-equal, five repeats byte-identical, nonfinite and sums PASS, for both. `attn_decode1` therefore equals
  `attn_decode` byte for byte on those 20 shapes. The three attention controls stay red at shapes: the merge losing its
  last slice, `attn_decode` on the old launch grid, its exponential vector half filled. The first line (`Size of SLM
  (163840) larger than available`) is printed by main's runner too
  (`docs/receipts/xpu-qwen27-attn-exp/contract/contract-run-main.out`); a NUL byte after it was removed from this copy.
- The drafter log ran on an earlier build of the drafter-attention commit, before the guard went under it. Since then
  `zig/kernels`, `zig/tests/xpu`, `zig/src/xpu` and `zig/build` changed by one comment (`zig/src/xpu/drafter.zig`) and
  by the input group in `zig/tests/xpu/contract_attn.zig`, which the drafter bench does not build.

## Speed

Tokens: in every cell below, every request of every build carries one `token_sha256`; the guard and the kernels change
speed, not output.

### perf_receipt

`perf-receipt.json`, from `tools/perf_receipt.py run` with the `perf_receipt.py` flags of `scripts/chain6.sh`, on
2026-12-22 after the rebase: base `main` at the merge-base `fec7a61cd7`, head `dfdd73cb43`, binaries `af279167…` and
`9a34b3bd…` (`binaries.sha256`), card 0, the only Arc Pro B70 in the host that day (`environment-dfdd73cb43.out`).
`verify --expect-base fec7a61cd71b19986efd4d027aec7012c6e4eac5 --expect-head dfdd73cb43fcfad59766a56b3ae224c49fcf63c3`:
PASS `b640569c5c00b9c4`. Aggregate 142.183 → 158.856 tok/s, **+11.7 %**, base noise 0.66 %; tokens equal on all five
prompts, `--check-draft` equal, the planted seed control diverged. `logprobs_long` (16,384 generated tokens) 143.333 →
160.511, +12.0 %; the four short prompts (one request each from an arm's last round: 128 tokens, `prose_seeded` 64) +0.7
to +1.6 %. On the base `8520b7a49f`, the run of 2026-12-12 gave +11.7 %; two earlier runs on the same two binaries, for
earlier head commits, gave +11.8 % and +11.7 %.

On the same head, on card 0 before the timing: the kernel contract (`contract/contract-run-dfdd73cb43.out`: 203
kernels pass gates 1-4, 0 fail; 138 planted controls, 138 red) and the drafter attention bench
(`contract/drafter-attention-dfdd73cb43.out`: 50 cells byte-equal on five repeats, 50 dropped-key controls red). On
the host: the four test steps of "Tests and bytes" with a fresh cache, 21/21 steps, 850/851 passed, 1 skipped
(`host-tests-dfdd73cb43.out`; the mismatch lines and the `failed command:` line above its summary are the stderr of
`test-shared-lane-regressions-host`'s passing run, which zig prints with the command, as the step tree below it
shows); lean 41 problems on the base, 41 on the head (`lean-dfdd73cb43.out`).

### Prompt lengths: main, main + guard, head

`scripts/chain4.sh` with `scripts/run_pass.sh` and `scripts/bench_tree.py`: six server passes on card 0 in the order
main, guard, head, head, guard, main (`--parallel 1 --context 132096 --prompt-cache-gib 0`, bf16 KV, the DFlash2
drafter), code prompts from `inputs/corp_code.txt`, 256 new tokens, thinking off, one warm-up and three measured
requests per cell; greedy at six depths, seeded sampling (T 1.0) at two. Decode tok/s: a pass's median, a side's mean;
pairs are pass 2 over 1 and pass 5 over 6 for the guard, pass 3 over 1 and pass 4 over 6 for the head. `runs/lengths/`,
`summary.out` from `scripts/summarize.py runs`.

| prompt tokens | main | guard | head | guard / main | head / main (pairs) | head / guard |
|---|---|---|---|---|---|---|
| 34 | 140.44 | 140.51 | 142.40 | 1.000 | 1.014 (1.013, 1.014) | 1.013 |
| 1,348 | 97.19 | 86.81 | 94.77 | 0.893 | 0.975 (0.952, 0.999) | 1.092 |
| 7,588 | 69.00 | 62.10 | 71.04 | 0.900 | 1.030 (1.035, 1.025) | 1.144 |
| 28,946 | 54.01 | 49.05 | 54.90 | 0.908 | 1.017 (1.020, 1.013) | 1.119 |
| 58,543 | 44.54 | 43.68 | 49.02 | 0.981 | 1.101 (1.094, 1.107) | 1.122 |
| 121,022 | 29.99 | 27.63 | 31.43 | 0.921 | 1.048 (1.048, 1.048) | 1.137 |
| 34, sampled | 158.45 | 159.26 | 161.21 | 1.005 | 1.017 (1.017, 1.018) | 1.012 |
| 121,022, sampled | 29.61 | 26.47 | 29.94 | 0.894 | 1.011 (0.990, 1.033) | 1.131 |

Each cell's 24 requests carry one `token_sha256`. At 1,348 tokens the head is 2.5 % under main on the mean; main's own
two passes there differ by 4 % (99.20 and 95.18), and the two pairs read 0.952 and 0.999.

### Profiles: main, main + guard, head

`scripts/chain4.sh` with `scripts/dwin_bench.py`: the same six-pass order and server settings, five tasks on
`inputs/`, 256 new tokens greedy, thinking off, one warm-up and three measured requests per task. `needle` asks for
one planted line of `corp_plant.txt` back verbatim (`plant_build.py` places it 1,700 to 1,800 tokens before the end). Accepted: median
tokens a drafted round, first pass of a side. `runs/profiles/`.

| task | prompt tokens | main | guard | head | guard / main | head / main (pairs) | accepted, first pass: main → guard and head |
|---|---|---|---|---|---|---|---|
| code-new | 6,491 | 73.9 | 71.7 | 80.8 | 0.970 | 1.093 (1.087, 1.099) | 4.13 → 4.34 |
| code-copy | 6,491 | 147.1 | 133.7 | 150.7 | 0.909 | 1.024 (1.025, 1.024) | 7.95 → 7.95 |
| prose-sum | 6,495 | 78.1 | 72.5 | 81.7 | 0.928 | 1.046 (1.046, 1.047) | 4.27 → 4.34 |
| needle | 6,328 | 69.6 | 110.6 | 124.8 | 1.590 | 1.794 (1.794, 1.795) | 3.74 → 6.55 |
| prose-copy | 6,498 | 90.2 | 85.7 | 96.6 | 0.950 | 1.071 (1.071, 1.071) | 4.91 → 5.13 |

Each task's 24 requests carry one `token_sha256`.

### Concurrency: main, head

`scripts/chain4.sh`: `tools/bench_concurrent.py --levels 1,4,8 --tokens 256 --reps 2 --alone --serial` against
`--parallel 8 --context 32768`, four passes main, head, head, main. Aggregate tok/s, a side's mean; pairs are pass 2
over 1 and pass 3 over 4 (`runs/concurrency/`).

| prompt | T | streams | main | head | head / main | pairs |
|---|---|---|---|---|---|---|
| code | 1.0 | 1 | 130.8 | 131.9 | 1.008 | 1.011, 1.006 |
| code | 1.0 | 4 | 249.1 | 253.2 | 1.016 | 1.025, 1.008 |
| code | 1.0 | 8 | 246.6 | 249.9 | 1.014 | 1.023, 1.004 |
| chat | 1.0 | 1 | 91.8 | 92.6 | 1.009 | 1.012, 1.005 |
| chat | 1.0 | 4 | 197.1 | 199.8 | 1.014 | 0.998, 1.031 |
| chat | 1.0 | 8 | 197.1 | 197.6 | 1.003 | 0.998, 1.008 |
| code | 0.0 | 1 | 140.6 | 141.1 | 1.004 | 1.005, 1.003 |
| code | 0.0 | 4 | 307.8 | 309.2 | 1.005 | 1.005, 1.005 |
| code | 0.0 | 8 | 309.0 | 310.4 | 1.004 | 1.005, 1.004 |
| chat | 0.0 | 1 | 88.4 | 88.7 | 1.003 | 1.000, 1.007 |
| chat | 0.0 | 4 | 221.9 | 222.1 | 1.000 | 1.046, 0.957 |
| chat | 0.0 | 8 | 226.1 | 220.1 | 0.973 | 0.947, 1.000 |

The `--alone` and `--serial` checks pass in every cell of the four passes: 0 unequal, 0 failed. The chat T 0 cells at
4 and 8 streams swing between pairs in both directions: +4.6 and −4.3 % at 4 streams, −5.3 and 0.0 % at 8.

## Reproduce

`scripts/build_inputs.sh INPUTS URL` rebuilds the inputs: `corp_code.txt` with
`docs/receipts/xpu-qwen27-attn-exp/scripts/build_corp_code.sh`, `prose.txt` as the concatenation of Ubuntu's
`GPL-3`, `MPL-2.0` and `Apache-2.0` license texts (`/usr/share/common-licenses`), and the needle with
`scripts/plant_build.py`, which sizes it on a running server's token counts and was not rerun for this receipt. The
SHA-256 of the copies measured here are in `inputs.sha256`. The scripts are as run, with machine paths replaced by
the variables named in their headers; in `fail-before/test-draft-xpu-host.out` the toolchain and worktree paths read
`<zig>` and `<worktree>`.
