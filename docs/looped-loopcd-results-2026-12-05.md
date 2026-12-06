# LoopCD-Hidden on Flash Next FP4-Local: GPU test results, 2026-12-05

Record of the GPU checks run on the LoopCD branch (`--loop-cd-omega`, `--loop-cd-ref`) on one NVIDIA DGX Spark (GB10).
Times are America/Denver (MST, UTC-7), the evening of 5 December 2026. This pack follows the
[looped-adapter results](looped-test-results-2026-12-05-fp4-local.md) for the adapter path the feature sits on.

## Summary

- LoopCD is off by default and is bit-identical to the branch's adapter path when it is off. With no flag, and with
  `--loop-cd-omega 0`, T=3 matched the baseline build token for token on all 11 cells (2,816 tokens), with MTP drafts
  on and off. T=2 with no flag matched the baseline and the committed T=2 references.
- With LoopCD on (ω 0.15, T=3), drafted output equals `--no-drafts` output (both reference modes), so MTP verification
  runs on the LoopCD-mixed rows. `--loop-cd-ref first` equals `prev` at T=2 and differs from it at T=3, as the
  definition says. Two planted controls (ω=0.15 differs from ω=0; `first` differs from `prev` at T=3) failed as planted.
- LoopCD does change tokens when it is on. That is the feature, as the extra passes are. It is not a speedup and this
  pack makes no speed claim; see [Speed](#speed-not-a-claim).
- On the 39-prompt eval, every T=3 `ref first` row (ω 0.1, 0.15, 0.25) scored 39/39 with no truncated replies. T=3 ω=0
  scored 38/39 with 2 replies cut at the 1,024-token cap. The movement is two math no-think prompts at that cap. At T=4
  `first` did not help; `prev` fixed one of the two prompts at ω 0.1 and 0.25. No config had a looping reply.
- This is a small, single-GPU, single-run-per-config result. It does not reproduce the model card's Gate-2 evaluation
  and it does not decide the best ω or reference. See [Limitations](#limitations).

## What LoopCD-Hidden is

After the last core pass the streams entering the first coda layer (layer 32) are extrapolated away from an earlier
pass's streams, then rescaled to the last pass's RMS:

```
m_cd = rms_match(m_{T-1} + omega * (m_{T-1} - m_ref), m_{T-1})
rms_match(src, ref) = src * sqrt(mean(ref^2) + 1e-6) / sqrt(mean(src^2) + 1e-6)
```

The mean is per token over all four hyper-connection streams (4 x 2560), in fp32, written back as bf16, on every token
(prompt and decode). There is no shallow branch, no second coda and no extra KV. At ω=0 it is the identity.
`m_ref` is `m_{T-2}` with `--loop-cd-ref prev` and pass 0's output `m_0` with `--loop-cd-ref first`; they are the same
tensor at two passes.

Sources:

- The overlay's sidecar `ckpt_final.json`: `loop_cd_omega` 0.0, `loop_cd_ref` `"prev"`, `loop_cd_rms_match` true,
  `loop_cd_thinking` true. The model card names the row "Looped T=3 + LoopCD (omega=0.15)" in its 24k Gate-2 table and
  sets `VLLM_LOOPED_CD_OMEGA=0.0` in its vLLM recipe.
- [alesha-pro/Strata](https://github.com/alesha-pro/Strata), branch `feat/looped-qwen4exp` at
  `aebf1cfa9b408e11e967a2c99fe2da5440665908`. The vLLM plugin, `modeling_looped_qwen4_exp.py` (the core loop, then
  `m_ref = m0 if loop_cd_ref == "first" else m_penult`) and `loop_guards.py` `outlier_guarded_loopcd_hidden`: the
  formula above, with reference `m_{T-2}`. Its C++/CUDA engine, `loop_adapter.cu` `loop_cd_hidden_kernel`, uses `m_0`
  and a per-stream RMS.
- Defaults follow the sidecar: `--loop-cd-omega` and `--loop-cd-ref` override it. The RMS match is over all four streams
  for both references; a per-stream RMS, the plugin's optional outlier guard and `<think>`-token gating are not
  implemented.

## What was tested

| Role | Commit | Subject |
|---|---|---|
| LoopCD build (head) | `2653c31f41911d76e4ecad2c2012dea042355c61` | `--loop-cd-ref prev\|first` picks LoopCD's reference |
| | `783be22f2343d91cd0b2c74657797bf62d9e0892` | LoopCD-Hidden after the looped adapter's last pass (`--loop-cd-omega`) |
| Baseline build | `c56850092c47b67c138662c5d6fa1817c0bc77df` | warn when `--loop-passes` is deeper than the overlay was trained for (the adapter stack without LoopCD) |
| Upstream base | `2f2bd35d6102e389f3d7c3a21683f3bf1850e847` | `origin/main` both builds are rebased on |

Every GPU run below used `2653c31f4`. The commits after it on this branch change comments, move two LoopCD tests into
files of their own, register `fn_loop_cd` with the kernel contract, retake two serving pins and add the changelog line.
`flashnext_loop.cu` compiled for `sm_121` with the build's flags gives a byte-identical cubin before and after, and the
other changed source files differ from `2653c31f4` only in comments and the moved tests. The kernel-contract GPU run and
the T=1 identity row used this tree and the same two server binaries.

The baseline is the same tree without the two LoopCD commits, built from `c56850092`, so "no flag", "ω=0" and the
baseline are compared on identical sources otherwise. The two builds' server binaries have SHA-256
`cdbafef93029863822520d732a21a00074b0b03b90918806ef1ee7235cd34c7f` (LoopCD) and
`34e2868c5ebfef73cc5c642217dabf0aea39484d35f51dc482a5298055fcb286` (baseline).

- Model: [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local), snapshot
  `b9ce18a6887e18c089fdea8509a33e63429a3300`.
- Adapter: `ckpt_final.safetensors` from
  [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) at
  `6dd1db3e9e66ae80e29cfc816f604cc0960e0cec`.
- Hardware: NVIDIA DGX Spark (GB10), compute capability 12.1 (`sm_121`), 121 GiB of unified memory, one process on the GPU.
  NVIDIA driver 580.142, CUDA 13.0 toolchain (nvcc 13.0.88), Ubuntu 24.04.4, Linux 6.17, Zig 0.17.0.
- Servers: a 65,536-token window, `--temperature 0 --no-thinking --prompt-cache-gib 0 --no-update-check`, MTP drafts on
  unless the row says `--no-drafts`. Each config is a fresh server; the sweep loads in 51-57 s.
- Memory at the startup line: T=3, model 73.64 GiB, 8 streams at 3.62 GiB each, 29.4 GiB left after a 12.2 GiB reserve;
  T=4, model 73.69 GiB, 6 streams at 4.30 GiB each, 29.4 GiB left. The line is the same with `ref first` and `prev`
  (`startup-lines.txt`); `first` keeps one bf16 copy of the streams per pass row (20 KiB a row), which the line does not
  itemize.

## Method

- Prompts: the 39-item set in `harness/prompts.py`, each with a machine check. 10 math (`m01`-`m10`), 8 short QA
  (`q01`-`q08`), 5 Python functions run against asserts (`c01`-`c05`), 4 JSON extractions (`j01`-`j04`), all no-think
  with `max_tokens` 1,024; then the 10 math prompts and `c02`, `c05` again in think mode with `max_tokens` 3,072
  (ids end in `t`). So `max_tokens` is 1,024 for the no-think items and 3,072 for the think items.
- Decoding: greedy (`temperature` 0), zero presence and frequency penalty, one request at a time. A reply that stops
  at `max_tokens` is `truncated`.
- Metrics, per config over the 39 items: accuracy is the fraction the machine check marks correct. Truncated is the
  fraction whose finish reason is `length`. Loop is the fraction whose last tokens are one repeated block (period of at
  most 256 tokens, repeated at least 16 tokens' worth and at least 4 times). Mean tok is the mean completion length.
  Decode tok/s is the median, over the replies of at least 64 tokens, of the server's reported `tokens_per_second`;
  the short QA and JSON replies are left out because their time to first token dominates. "Identical to ω=0" counts
  the items whose token ids equal the same T at ω=0 (`ref prev`), token for token.
- Identity phase: the repository's committed 11-cell parity corpus (the `client_v06.py --pair` and `client_extra.py`
  replays: identity, speed, seeded and long cells, 2,816 tokens), compared token for token against the baseline build.
  A check passes only with at least 11 cells, no empty cell and no differing token. A control passes only when tokens
  do differ. Any gating failure stops the run before the sweep.
- Sweep order: T=3 (ω 0, 0.1, 0.15, 0.25 with `prev`; 0.1, 0.15, 0.25 with `first`), then the same for T=4, each
  once, ω=0 first at each T. Not mirrored or repeated. The configs ran from 8:16 PM to 9:42 PM MST.

## Commands

Build both trees as the repository's `zig build native` does for one GPU, with `-Dsm=121` for the GB10:

```sh
git checkout 2653c31f41911d76e4ecad2c2012dea042355c61   # LoopCD build; then c56850092c47b67c138662c5d6fa1817c0bc77df
zig build native -Dsm=121 -Dnvcc=/usr/local/cuda-13.0/bin/nvcc
```

Kernel check, from the repository root:

```sh
nvcc -std=c++17 -O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true -Xcompiler -ffp-contract=off -arch=sm_121 \
  -Izig/kernels/cuda docs/looped-loopcd-results-2026-12-05/kernel-check/loopcd_kcheck.cu -o loopcd_kcheck && ./loopcd_kcheck
```

Identity phase and sweep (the harness starts its own servers on ports from 18090 and refuses to run while anything
else holds the GPU). `TFE_*` name the model snapshot, adapter, committed refs and the two builds:

```sh
export TFE_MODEL_DIR=SNAPSHOT TFE_ADAPTER=ckpt_final.safetensors TFE_GPU_DIR=DIR_WITH_refs_AND_parity
export TFE_NEW_BIN=LOOPCD_BUILD/tensorfold-native TFE_OLD_BIN=BASE_BUILD/tensorfold-native TFE_OUT=results
python3 docs/looped-loopcd-results-2026-12-05/harness/eval_loopcd.py --phase all
```

`--phase identity`, `--phase sweep` and `--configs T:omega[:prev|first],...` select parts. The committed refs are the
`refs/` and `parity/` files of the adapter results pack.

Kernel contract, after a `-Dnvcc` build of the CUDA runner, on a GPU of the recorded SM (or after
`zig build compile-cuda-tests` / `install-cuda-contract-runner` as above):

```sh
zig-out/bin/tf-cuda-test kernel-contract fn_loop_cd "loop cd"
```

T=1 identity, with the same `TFE_*` as the identity phase (the LoopCD build against the baseline, both
`--loop-passes 1`; the LoopCD side also sets `--loop-cd-omega 0.15 --loop-cd-ref first`). The harness starts its own
server and refuses to run while anything else holds the GPU:

```sh
python3 docs/looped-loopcd-results-2026-12-05/harness/t1_check.py
```

## Kernel check

`fn_loop_cd` was checked at 1, 17 and 128 rows, at ω 0.1, 0.15 and
0.25, with RMS matching on and off, against a float64 evaluation of the formula on inputs with a few massive channels,
as the hyper-connection streams have. 51 checks.

- With RMS matching off, the kernel is compared bit for bit with a no-contraction fp32 emulation of its own op
  sequence, rounded to bf16.
- With `ref == m` the output equals the input bit for bit (the identity).
- Planted controls: ω=0.15 against a different reference moves the rows; and scoring the same kernel output against
  the formula at ω+0.01 puts thousands of elements out of bound (51,827 of 174,080 at 17 rows, ω 0.1), so the
  bound is not vacuous.

**The first run failed 8 of the checks, and the bound was changed after seeing that.** The first bound was
`|want| * (2^-8 * 1.01 + 64 * 2^-24) + 2^-133`. At 17 and 128 rows, at ω 0.1 and 0.15, a few channels where
`m + omega * (m - ref)` cancels to about 1e-9 came back as 0, or as 3.7e-9 where float64 gives 2.1e-9: an absolute error near 1e-9 on operands of order 0.1, and a
relative error of 1 against a bound that scales with the tiny result (`kernel-check/first-run-failed.txt`).
The kernel source was not changed; both runs are on the head commit. The bound gained a term for the rounding of the
fp32 operands, `4 * 2^-24 * k * (|m| + |omega * (m - ref)|)` with `k` the RMS scale, the kind of term gate 3 of the
kernel contract uses (the output's half ulp times `|want|`, plus `gamma(depth)` times the magnitude of the terms summed).
The first check was written without it, and adding it after a failure is what this paragraph records; the old version
is `kernel-check/loopcd_kcheck.first-run.cu`. With it, all checks pass (`kernel-check/final.txt`,
`PASS fn_loop_cd: 0 failing checks`). The RMS-off comparison with the fp32 emulation is bit-exact and uses no bound, and
the omega+0.01 planted check uses the same widened bound and still fails thousands of elements.

This is a unit check of the kernel; the repository's kernel contract is separate. `fn_loop_cd` is registered with it
(`zig/tests/cuda/contract_flashnext_loop.zig`: three registrations, the RMS over the whole row, over each stream and
off, and three planted controls beside the overlay's four; its gate 5 record is in `flashnext_loop_records.zig`). A CPU
emulation of the kernel's fp32 arithmetic passes the gates' references and bounds and each planted fault fails
(`zig build test-flashnext-loop-contract-host`). The same registrations were then run on the GB10:

```
zig build compile-cuda-tests -Dsm=121 -Dnvcc=/usr/local/cuda-13.0/bin/nvcc
zig-out/bin/tf-cuda-test kernel-contract fn_loop_cd "loop cd"
```

The runner's line (`kernel-check/contract-gpu.txt`):

```
(filtered) SUMMARY 3 kernels: 3 pass gates 1-4, 0 fail, 0 known findings; 3 controls: 3 red as planted, 0 missed; 0 limit problems; gates 207 ms, limits 0 ms
```

All three registrations (one RMS over the four streams, one over each stream, and the RMS match off) passed gates 1 to 4.
The three planted controls went red as planted (own rows as the reference, and one column fewer, at `shapes`; the last
run's rows extrapolated again, at `repeat`). Gate 5 on this chip: `PASS limits live flashnext_loop fn_loop_cd: 256
threads launched, the driver allows 256; 30 registers, 64 + 0 shared bytes (recorded 30, 64)`. Exit status 0. No other
SM, HIP or Metal was run.

## Identity

Baseline for every row: the `c56850092` build ("base"). The two informational rows compare with the committed T=2
references from the adapter pack, which were taken before the rebase onto the current `origin/main`; they do not gate.
All gating rows below passed (11 cells, 2,816 tokens each); `identity.txt` has the run's lines.

| Check | Result |
|---|---|
| (info) LoopCD build T=2, no flag, equals the committed T=2 refs | PASS, 0 differ |
| (info) base T=2 equals the committed T=2 refs | PASS, 0 differ |
| LoopCD build T=2, no flag, equals base T=2 | PASS, 0 differ |
| LoopCD build T=3, no flag, equals base T=3 | PASS, 0 differ |
| LoopCD build T=3, `--loop-cd-omega 0`, equals base T=3 | PASS, 0 differ |
| T=3, `--loop-cd-omega 0`, `--no-drafts`, equals base T=3 `--no-drafts` | PASS, 0 differ |
| T=3, ω 0.15: drafts equal `--no-drafts` | PASS, 0 differ |
| Control: T=3, ω 0.15 differs from ω 0 | PASS, 9 of 11 cells differ (first divergence at token 3 to 195) |
| T=2, ω 0.15: `ref first` equals `ref prev` | PASS, 0 differ |
| T=3, ω 0.15, `ref first`: drafts equal `--no-drafts` | PASS, 0 differ |
| Control: T=3, ω 0.15, `ref first` differs from `ref prev` | PASS, 9 of 11 cells differ |
| T=1, LoopCD build with `--loop-cd-omega 0.15 --loop-cd-ref first`, equals baseline T=1 | PASS, 11 cells, 2,816 tokens, 0 differ |

The T=1 row used the same two binaries as the rows above, on 2026-12-06. Both sides passed `--loop-adapter` and
`--loop-passes 1`; the LoopCD server logged that one pass serves the stock model, that the adapter is not loaded, and
that `--loop-cd-omega 0.15` needs two passes or more and is not applied (`identity/t1-startup-lines.txt`). A comparison
of either build at T=1, or with no `--loop-adapter`, against a current `origin/main` binary was not run. Concurrent
streams, a resumed prompt against a fresh one, and the warm cache were not run for LoopCD.

## Sweep

All 39 prompts, drafts on, one run per config. Decode tok/s is the median over the replies of at least 64 tokens.
Loop was 0 for every config. Per-config rows: `sweep.csv`; per item: `items.csv`; raw replies and token ids: `raw/`.

| Config (T, ω, ref) | Correct of 39 | Truncated | Loop | Mean tokens | Median decode tok/s | Identical to ω=0 |
|---|---|---|---|---|---|---|
| T=3, ω 0, prev | 38 (0.97) | 2 | 0 | 307 | 45.07 | 39/39 |
| T=3, ω 0.1, prev | 37 (0.95) | 2 | 0 | 308.5 | 47.20 | 21/39 |
| T=3, ω 0.15, prev | 38 (0.97) | 1 | 0 | 299.9 | 48.29 | 20/39 |
| T=3, ω 0.25, prev | 38 (0.97) | 1 | 0 | 303.4 | 48.49 | 16/39 |
| T=3, ω 0.1, first | 39 (1.00) | 0 | 0 | 302.7 | 47.83 | 20/39 |
| T=3, ω 0.15, first | 39 (1.00) | 0 | 0 | 303.8 | 48.07 | 18/39 |
| T=3, ω 0.25, first | 39 (1.00) | 0 | 0 | 290.5 | 48.50 | 16/39 |
| T=4, ω 0, prev | 37 (0.95) | 2 | 0 | 318.2 | 39.01 | 39/39 |
| T=4, ω 0.1, prev | 38 (0.97) | 1 | 0 | 321.4 | 39.83 | 20/39 |
| T=4, ω 0.15, prev | 37 (0.95) | 2 | 0 | 306.3 | 40.23 | 19/39 |
| T=4, ω 0.25, prev | 38 (0.97) | 1 | 0 | 314.8 | 39.50 | 16/39 |
| T=4, ω 0.1, first | 37 (0.95) | 2 | 0 | 316.8 | 39.63 | 23/39 |
| T=4, ω 0.15, first | 37 (0.95) | 2 | 0 | 316.4 | 39.79 | 23/39 |
| T=4, ω 0.25, first | 37 (0.95) | 2 | 0 | 310.3 | 38.97 | 17/39 |

Accuracy by slice, to show where the movement is (correct of n, truncated):

| Config (T, ω, ref) | math, no-think (10) | math, think (10) | QA, code, JSON (19) |
|---|---|---|---|
| T=3, ω 0, prev | 9/10, 2 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=3, ω 0.1, prev | 8/10, 2 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=3, ω 0.15, prev | 9/10, 1 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=3, ω 0.25, prev | 9/10, 1 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=3, ω 0.1, first | 10/10, 0 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=3, ω 0.15, first | 10/10, 0 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=3, ω 0.25, first | 10/10, 0 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=4, ω 0, prev | 8/10, 2 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=4, ω 0.1, prev | 9/10, 1 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=4, ω 0.15, prev | 8/10, 2 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=4, ω 0.25, prev | 9/10, 1 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=4, ω 0.1, first | 8/10, 2 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=4, ω 0.15, first | 8/10, 2 cut | 10/10, 0 cut | 19/19, 0 cut |
| T=4, ω 0.25, first | 8/10, 2 cut | 10/10, 0 cut | 19/19, 0 cut |

### Per-item misses: `m05` and `m09`

Only two items were ever incorrect or truncated in any config, both no-think math at the 1,024-token cap.
`m05` is "What is the remainder when 7^2026 is divided by 100?" (49) and `m09` is "How many integers from 1 to 1000
inclusive are divisible by none of 2, 3 and 5?" (266). Each cell is the completion length, `ok` or `wrong`; `cut` marks a
reply stopped at the cap.

| Config (T, ω, ref) | `m05` | `m09` |
|---|---|---|
| T=3, ω 0, prev | 1024, wrong, cut | 1024, ok, cut |
| T=3, ω 0.1, prev | 1024, wrong, cut | 1024, wrong, cut |
| T=3, ω 0.15, prev | 1024, wrong, cut | 861, ok |
| T=3, ω 0.25, prev | 1024, wrong, cut | 1011, ok |
| T=3, ω 0.1, first | 880, ok | 879, ok |
| T=3, ω 0.15, first | 880, ok | 879, ok |
| T=3, ω 0.25, first | 754, ok | 879, ok |
| T=4, ω 0, prev | 1024, wrong, cut | 1024, wrong, cut |
| T=4, ω 0.1, prev | 870, ok | 1024, wrong, cut |
| T=4, ω 0.15, prev | 1024, wrong, cut | 1024, wrong, cut |
| T=4, ω 0.25, prev | 935, ok | 1024, wrong, cut |
| T=4, ω 0.1, first | 1024, wrong, cut | 1024, wrong, cut |
| T=4, ω 0.15, first | 1024, wrong, cut | 1024, wrong, cut |
| T=4, ω 0.25, first | 1024, wrong, cut | 1024, wrong, cut |

Reading it: at T=3, ω=0 `m05` is wrong and cut, and `m09` is cut with the right number. Every `ref first` row finishes
both inside the cap with the right answers. `ref prev` finishes `m09` at ω 0.15 (861 tokens) and ω 0.25 (1,011 tokens, 13
under the cap) and not at 0.1, where it is cut and wrong; it never finishes `m05`. At T=4 `ref prev` finishes `m05` at ω 0.1
and 0.25, and nothing else changes. These are completion lengths near a hard cap on two prompts: a longer cap could turn the
ω=0 truncations into answers too, so the table shows LoopCD changing how long these two replies run, not that it improves
the model's answers.

## Speed (not a claim)

This pack does not claim LoopCD is faster. The sweep's median decode tok/s is higher with LoopCD on than at ω=0 at the same
T (T=3: 45.07 at ω=0 against 47.20 to 48.50; T=4: 39.01 against 38.97 to 40.23), and that difference is unexplained.
What the pack does show:

- Each config ran once, in a fixed order with ω=0 first, with no mirrored order and no noise measurement, so a 5%
  difference is inside what these runs can resolve. No `tools/perf_receipt.py` run, `tools/bench_openai.py` or
  `tools/bench_concurrent.py` was made.
- With drafts off, decode speed does not depend on ω: the identity phase's four `--no-drafts` runs read 13.7 to 13.8
  tok/s on both speed cells and 13.4 to 13.5 on the long cells, at baseline, ω 0, ω 0.15 `prev` and ω 0.15 `first`. The
  kernel is one launch a forward and neither costs nor saves a measurable amount there.
- With drafts on, the identity phase's speed cells show MTP acceptance changes with the tokens. Over the four speed and
  long cells, accepted/drafted was 1,066/1,517 (0.703) at baseline, ω 0 and no flag (three runs, same tokens, tok/s
  within 1.2 of each other); 1,076/1,491 (0.722) at ω 0.15 `prev`; and 1,075/1,459 (0.737) at ω 0.15 `first`, with up to 3
  tok/s more on those cells. That is consistent with draft acceptance, not the kernel, moving the drafted rate. The sweep
  does not record acceptance, so it is not shown for the sweep rows.
- The default path is unchanged: T=2 with no flag read the same as baseline T=2 on the speed cells (71.2 / 68.4 and 57.3 / 57.1
  tok/s against 71.7 / 68.0 and 57.3 / 56.9).

## Limitations

- 39 prompts, greedy, one run per config, one GPU model. The accuracy and truncation differences are two prompts. No
  confidence interval would be tight on this.
- It is not the model card's Gate-2 evaluation. The card's 24k Gate-2 row ("Looped T=3 + LoopCD (omega=0.15)") is not
  re-run, and its task set, scoring and context are not the ones used here. The card's 64k table says it is a vLLM FP8 run;
  the text we read does not say which engine or reference produced the 24k row. The vLLM plugin (`prev`, one RMS over four
  streams) and the Strata C++ engine (`first`, a per-stream RMS) differ, so even a match to the card would not tell which
  semantics it used. Here the RMS stays over four streams for both references.
- The checkpoint is NVIDIA's FP4-Local, not the card's FP8; the numerics differ from the card's runs.
- Truncation at 1,024 (no-think) and 3,072 (think) tokens drives the two items that move.
- The reasoning mode of the card's ω=0.15 row is not stated. LoopCD here applies to every token of every request, as the
  vLLM default does.
- The kernel unit check's bound was changed once after a failing first run (see above). `fn_loop_cd` is registered with the
  repository's kernel contract. A CPU emulation and a later GB10 run of `tf-cuda-test kernel-contract fn_loop_cd "loop cd"`
  both passed; the GPU `SUMMARY` is in [Kernel check](#kernel-check). No other SM or backend was run.
- Only the GB10 (`sm_121`, CUDA) was run. No other GPU, SM, backend or platform was run. T=1 of the LoopCD build against
  the adapter baseline passed (11 cells, 2,816 tokens); a T=1 or no-adapter comparison with `origin/main` was not made.
- Concurrent streams, resumed prompts, the warm cache and `--parallel` greater than one were not run for LoopCD.
- ω is a per-process setting captured in CUDA graphs; per-request ω is not implemented.

## Recommendation

Leave the defaults as they are: LoopCD off (ω=0 from the overlay's sidecar), `ref prev` as the sidecar and the vLLM
plugin define it. That path is bit-identical to the branch without LoopCD, and nothing here measured enough to change a
default.

For someone who opts in at T=3: ω=0.15, the model card's value, and `--loop-cd-ref first`. It is the one setting that
scored 39/39 here, and ω 0.1 and 0.25 with `first` did the same, so the sweep does not separate those ω values.
`ref prev` at T=3 fixed one of the two cap-hit prompts at ω 0.15 and 0.25 and made one worse at ω 0.1. T=4 is not recommended
for LoopCD: `first` did not help there, and `prev` helped one prompt. The next step is a larger or longer-cap eval, and
the card's Gate-2 set if it can be run, before any default moves.

## Reproduction

1. Build the head (`2653c31f4`) and the baseline (`c56850092`) as in [Commands](#commands), each with `-Dsm=121` or your GPU's SM.
2. Pull the model snapshot and adapter revision named above and the adapter pack's committed refs.
3. Run the kernel unit check, then the contract (`tf-cuda-test kernel-contract fn_loop_cd "loop cd"` on a `-Dnvcc`
   build). Expect the `SUMMARY` in [Kernel check](#kernel-check): three kernels pass gates 1-4, three controls red as
   planted, no limit problems.
4. Run `eval_loopcd.py --phase identity`, then `t1_check.py`. Stop if any gating row fails; a failure there is a
   LoopCD or upstream change, and the harness does not run the sweep after a failed identity phase.
5. Run `eval_loopcd.py --phase sweep`. It takes about 5.5 to 7 minutes a config, including the load.
6. Compare `sweep.csv` and `items.csv`; the `token_sha256` columns let a rerun be diffed row by row. Expect the
   identity rows, including T=1, to match exactly and the sweep rows to match token for token on the same builds; speed will vary.

## Artifacts

Files in [looped-loopcd-results-2026-12-05/](looped-loopcd-results-2026-12-05/):

| File | Contents |
|---|---|
| `summary.md`, `summary.json` | The run's report: identity lines, and every config by slice (accuracy, mean tokens, distinct-2, loop, truncated, decode tok/s, identical-to-ω=0) |
| `sweep.csv` | One row per config: correct, truncated, loop, mean tokens, median decode tok/s, identical count, token digest |
| `items.csv` | One row per config and prompt: correct, truncated, loop, tokens, finish reason, token SHA-256, first divergence from ω=0 |
| `identity.txt` | The identity phase's check lines, including the later T=1 row |
| `identity/` | The 13 identity runs' cell outputs and the T=1 pair (tokens, text, timings), baseline and LoopCD; `t1-startup-lines.txt` has the T=1 servers' stock-model lines, paths removed |
| `raw/` | The sweep's replies with token ids and scores, one file per config |
| `startup-lines.txt` | Each server's adapter, LoopCD and memory lines, paths removed |
| `kernel-check/` | `final.txt`, the failing `first-run-failed.txt`, `loopcd_kcheck.cu`, the first version `loopcd_kcheck.first-run.cu`, and `contract-gpu.txt` (the GB10 `SUMMARY`) |
| `harness/` | `eval_loopcd.py`, the `eval_deep.py` it imports, `prompts.py`, `client_v06.py`, `client_extra.py`, `t1_check.py`; machine paths are read from `TFE_*` variables |
| `SHA256SUMS` | Digests of the files above |

Server logs, binaries, and build trees are not included; machine paths, hostnames and addresses are not in any file.
