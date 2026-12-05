# KV tier: a disk-recalled state near the rewind is the rewind

Control A is upstream `edb66d7e6`. Arm B is the same tree plus the change under test. Both were built natively and
run on one GB10, a single rank, `--parallel 2`, a 262,144-token window, bf16 KV and the NVIDIA FP4 checkpoint, with
`--prompt-cache-gib 6` and a disk tier. Only the image and the store root differ.

| | image |
|---|---|
| A control | `sha256:74096998a5570a83291c47cfea3f931e59e737f525dad6924e5afa796cb3be5f` |
| B arm | `sha256:8bfc2ca05022a174f059e58942a6834205a1a6d594cdaa959440b599e044f56f` |

The conversation is about 21k tokens. A 100k-token bf16 state is skipped (`StagingFull`) by the disk tier's 1 GiB
write buffer on both arms, so the cells run at a size the tier can write. The saving grows with state size.

Method: seed five turns to disk, snapshot, then each rep restores the snapshot, boots fresh and recalls from disk.
Append cells: 5 reps of t6 (disk recall) and t7 (next turn). Rewind cell: 3 reps of a turn that re-sends the history
with the last assistant reply edited, so recall returns the state at the rewind point.

## Environment

| | |
|---|---|
| Hardware | NVIDIA GB10 (sm_121), memory shared with the host; 123 GiB RAM class, aarch64 |
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-1019-nvidia-64k |
| Driver / CUDA | kernel driver 580.178.04; container CUDA 13.3 (compiler 13.3.73) in forward-compatibility mode (driver 610.43.02) |
| CUDA version note | `nvidia-smi` prints the CUDA version of the kernel driver (13.0); the container's CUDA 13.3 runs on it in forward-compatibility mode |
| Checkpoint | `nvidia/Qwen3.8-Flash-Next-FP4-Local` @ `b9ce18a6887e18c089fdea8509a33e63429a3300` (NVIDIA FP4, vision off) |
| Engine | version 1.3.7, `TENSORFOLD_CUDA_KERNELS=native`; control = upstream `edb66d7e6`, arm = the change on top of it |
| Serve | single rank, `--parallel 2`, `--context 262144`, bf16 KV, loopback only, `--prompt-cache-gib 6` plus a disk tier |

## Requests

`driver/kvdconv.py` builds the conversation deterministically from `(WORDS=16000, SEED=2)` (`requests/convcfg.json`)
and `driver/kvdreq.py` posts it: `temperature` 0, `top_p` 1, 32 generated tokens per measured turn. `requests/` holds
the exact message bodies of the measured turns: `t6.json` (disk recall), `t7.json` (next turn) and `t5alt.json` (the
history with the last reply edited, the rewind cell).

## Rewind turn (resumed from disk at 19488 on both arms)

| | kept states | RAM tier after | disk written | disk states |
|---|---|---|---|---|
| A control | 2 | 3164 MiB | 391.7 MiB | 19 |
| B arm | 1 | 2480 MiB | 279.1 MiB | 18 |

B keeps one state fewer and holds 684 MiB less in the RAM tier, identically on all 3 reps.
Append cells (t6, t7) are identical on both arms: 5 states / 1800 MiB and 8 states / 4010 MiB.

## Peak physical footprint (rewind cell, n=3 per arm, fresh container per rep, `--parallel 2`)

Per rep: the container's cgroup v2 `memory.peak`, the server process's `VmHWM`, and `nvidia-smi
--query-compute-apps=used_memory` (the GPU is unified memory, so `memory.used` reads `[N/A]`). Raw per-rep files are
under `peak/` (`host_memavail_gib` in each `peak.txt` is the host's available memory in GiB when the rep ended). All six reps recalled the same disk state (19488) and returned the same reply ids (`fa758b79051e0394`).

| arm | cgroup peak (MiB) | VmHWM (MiB) | GPU-side used (MiB) | RAM-tier states / MiB |
|---|---|---|---|---|
| A control | 6194.4, 6207.3, 6197.6 (mean 6199.8) | 5960.2, 5947.7, 5961.2 (mean 5956.4) | 78853 | 7 / 3164.3 |
| B arm | 6196.7, 6173.2, 6211.6 (mean 6193.8) | 5952.8, 5953.8, 5949.8 (mean 5952.1) | 78169 | 6 / 2480.6 |

The peak footprint does not separate the arms: the cgroup peak differs by 5.9 MiB and `VmHWM` by 4.2 MiB, inside the
spread within one arm. The saving is the resident KV state: GPU-side used memory is 684 MiB lower on B in all three
reps, equal to the RAM-tier difference. The cgroup peak includes reclaimable page cache from the disk tier, so it is a
ceiling and not a resident-set figure. This was measured at one conversation size (about 21k tokens).

## Time to first token (seconds)

| cell | A | B |
|---|---|---|
| t6 disk recall, n=5 | 0.506 0.407 0.400 0.418 0.414 (median 0.414) | 0.408 0.483 0.545 0.410 0.396 (median 0.410) |
| t7 next turn, n=5 | 0.193 0.177 0.182 0.188 0.191 (mean 0.186) | 0.183 0.204 0.188 0.180 0.189 (mean 0.189) |
| rewind turn, n=3 | mean 1.167 | mean 1.179 |

No difference outside run-to-run noise.

## Exactness

Reply token ids are identical on A and B in every cell. The sha256 of `t6.ids` is `65f9dde6…` in 5/5 reps per arm,
`t7.ids` is `af913cc4…` in 5/5, and the resumed-from-disk rewind `t5alt.ids` is `fa758b79…` in 3/3 (see the files and
`SHA256SUMS`). The golden set for the INT4 build was not run: this is the FP4 stock build.
