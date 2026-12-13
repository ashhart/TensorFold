# GLM-5.3-Flash on CUDA: `ring` and `bi` on each neighbour's own link (`TF_GLM_LINK_GRAPHS`), receipt

Built from `a6efe48250` (this change on main `e699e2f508`), TP=4 on four GB10s cabled as a switchless ring, each
host linked only to its two neighbours (`runs/`):

| | main, gather (2 arms) | this head, gather (2 arms) | ring + links (4 arms) | bi + links (4 arms) |
|---|---|---|---|---|
| cold prefill 4K (s, median) | 2.561 | 2.556 (×0.998) | 2.818 (×1.100) | 2.498 (×0.975) |
| cold prefill 32K (s, median) | 18.050 | 18.026 (×0.999) | 18.695 (×1.036) | 16.445 (×0.911) |
| cold prefill 64K (s, median) | 36.183 | 35.935 (×0.993) | 37.117 (×1.026) | 32.579 (×0.900) |
| decode, 1 stream (tok/s, median of the arms) | 40.10 | 40.09 | 40.21 | 40.18 |
| decode, 4 concurrent (sum, median of the arms) | 81.99 | 82.83 | 82.55 | 83.25 |
| TTFT, 14-token prompt (ms, median) | 74.1 | 74.7 | 74.3 | 75.3 |
| TTFT, 32-token prompt (ms, median) | 104.8 | 105.0 | 104.7 | 104.8 |
| TTFT, 1,024-token prompt (ms, median) | 679.9 | 680.3 | 680.0 | 680.0 |

Main runs with `TF_GLM_PREFILL_REDUCE=gather`: on this ring main's default (`split`), its `ring` and its `bi` don't
start (the recipe's "More ranks"; `bi`: `extra/refusals/xbx.txt`), and without the variable `ring` still doesn't
(`rcrx` below). "This head, gather" is the change with the variable unset. Every arm sets `TF_GLM_PROMPT_TAIL=1`,
`TF_GLM_EXPERT_FORM=factored` and `NCCL_CUMEM_ENABLE=1`, over each host's rank file: NCCL's IB transport on the
host's four RoCE devices with `NCCL_IB_SUBNET_AWARE_ROUTING=1` and `NCCL_IB_MERGE_NICS=0`, `NCCL_ALGO=Ring`, four
channels, `NCCL_RUNTIME_CONNECT=1`, a graph file per rank for the world's communicator (`NCCL_GRAPH_FILE`), and
`NCCL_DEBUG=INFO` with `INIT,NET`. The arms ran main, head, ring, bi twice, then ring, bi twice more, with no heat-cap
switch on any host (`runs/heat-cap.txt`). Cold prefill is two cold requests a length an arm (`prefill_seconds`,
`cached_tokens` 0); decode is 1,024-token prompts and 256 greedy tokens at 1 and 4 streams; TTFT is five 14-, five
32- and five 1,024-token prompts an arm, streamed. A prompt piece under 512 rows takes gather's all-gather on the
links too, so the short prompts' first token is gather's (`earlier/01a10faa/` has the measure that set 512).

Decode steps don't go through the links, and the links share the world communicator's NCCL resources
(`NCCL_COMM_SPLIT_SHARE_RESOURCES=1`, which this head sets when the variable names links and the environment leaves it
unset; `earlier/ce3329f5/` has why). At 4 streams the arms spread over main 81.31 to 82.66, the head's gather 82.11
to 83.55, ring + links 82.30 to 83.37 and bi + links 81.93 to 83.79 tok/s. At 1 stream one arm of ring (39.74) and one
of bi (39.79) ran below the others' 40.03 to 40.28. Rank 0's engine, sampled a minute (`runs/threads.txt`), holds 16
or 17 threads between the multi-stream steps and the starts in every arm, main's and the links' alike.

| Check | Result |
|---|---|
| Parity (`runs/ARM-beta.json`, `runs/ARM-cmp.txt`) | 21 greedy raw completions with `"draft": false`: 19 prompts of 4 to 33,143 tokens with `prompt_logprobs` on every prompt row, and 3,072 and 3,348 again without it (a paired step). Text, `token_sha` and every row's logprob equal main's first arm (`rcm1`) in all 11 others. The lengths end the last 2,048-row chunk on pieces of 119, 121, 122 and 128 rows; prompts of 4 to 53 tokens are one piece; 1,300 is one chunk of 512, 512 and 276 rows (links, links, all-gather), and 3,072 and 3,348 are two chunks. |
| Concurrent and drafted (`runs/ARM-concurrent.txt`, `tools/bench_concurrent.py --alone --serial`, 64 tokens) | In all 12 arms, at 4 streams every concurrent reply equals its request alone (4 of 4, for the code and the chat prompt), and the alone runs, drafts on (41 and 33 drafts accepted), equal `"draft": false`. At 1 stream the alone check has no overlap to compare, as the tool says. |
| GPU checks at TP=4 (`check/`) | `glm-solo-check` (`TF_GLM_CHUNK_SOLO=4096`) and `glm-pair-check`, each on bi + links, ring + links and gather: 8 and 6 prompts, one with a mark at chunk 1, each equal to its twin a chunk a step in the first token, the next window's logits and tokens, the rings' bases and every state byte; every rank PASS. |
| Ring without links (`runs/refusals/rcrx.txt`, the head) | The start stops: two ranks' queue pairs time out in `ibv_modify_qp` (23 and 35 times), then one rank's `ncclGroupEnd` reports an unhandled system error, and the others stop with it. |
| Bare `bi` on main (`extra/refusals/xbx.txt`) | The same (the arm ended after 130 s): two ranks' queue pairs time out in `ibv_modify_qp` (25 and 33 times), one rank's `ncclGroupEnd` reports an unhandled system error, and the others stop with it. |

`earlier/0d116cde/` is from `0d116cde04`, an earlier revision of this change on an older main (`c6a7778d93`): NCCL's
collective calls (`NCCL_DEBUG_SUBSYS=COLL`) over a 2,048- and a 4,096-token prompt on every rank, summed by op,
communicator size and type (`nccl-counts.txt`), and `TF_GLM_PROF=1`'s prompt spans for 14- and 32-token prompts, 20
chunks per mode (`prompt-spans.txt`). A 2,048-row chunk is three pieces at each of 45 layers and 2 exchange sites: per
rank, gather makes 270 all-gathers (4 ranks, f32), ring on links 3,240 f32 and 1,620 bf16 broadcasts (2 ranks), bi
on links 2,160 and 1,620. At 14 tokens the main stream waited on the links' exchange for 28.4 ms a chunk on bi and
32.1 ms on ring, against 8.8 ms of gather's all-gather.

`earlier/01a10faa/` is the measure that set the 512-row threshold, on `01a10faa0b` (this change without it), the same
hosts and lines, 2026-12-12: the first token of cold prompts of 1,024 to 2,048 tokens, gather (`qg1`, `qg2`) against
bi on the links (`qb1`, `qb2`), and the rule written before it ran (`tools/pre_sum.py`): if bi is not slower at 1,536
and 1,920 tokens (pieces of 512 and 640 rows), the threshold is 512. Bi was 3.7% slower at 1,024 (pieces of 384 and
256), 2.6% at 1,152 (384), even at 1,536 (512: ×1.0007, within the arms' spread) and 2.2% and 1.8% faster at 1,920
and 2,048 (`pre-sum.md`).

Tested implementation: the binaries (`binaries.txt`) are built together from `a6efe48250`'s tree on main `e699e2f508`,
each with an empty Zig global cache under `setarch -R`, pinned to GB10's Cortex-X925 cores (`docker --cpuset-cpus`),
since `zig build`'s native target follows the core it runs on; every one of main's 210 kernel images is among the
head's 251, byte-equal but 2 whose SASS is the same.
Test date: 2026-12-13 (`earlier/ce3329f5/` and `earlier/01a10faa/`: 2026-12-12; `earlier/0d116cde/`: 2026-12-08).
Platform: 4 × GB10 (sm_121, 128 GB shared memory each) over direct RoCE cables, driver 580.178.04, Ubuntu 24.04.5,
NCCL 2.30.7. Toolchain: Zig 0.17.0, nvcc 13.3 (V13.3.73), `-Dsm=121`. Checkpoint: `Bizuayeu/GLM-5.3-Flash-XSFP4` at
`88736f916f8939607fde8a4b881dcae749f7551d`, the `factored` expert form on every serve.

## Why the links share NCCL's resources (`earlier/ce3329f5/`)

An earlier head, `ce3329f525`, gave each link resources of its own, and its batched decode ran slower on the
links than on gather though decode never calls them. Two runs on its measured binary (`ccbc7f4c`, the same hosts and lines, 2026-12-12, no heat-cap switch on any host) looked for
why. Rates are the window rate: every chunk that arrived while all the streams were decoding, over that time
(`tools/dx_bench.py`); 256 greedy tokens a stream, drafts off, three reps an arm, each prompt at its own offset, the
same in every arm.

`decode/` (`tools/dx_bench.py`, `sum.txt` by `tools/dx_sum.py`): `d1s` one stream of a 16-token prompt, `d8s` eight
of 16-token prompts (nearly all batched decode), `d8l` eight of 1,024-token prompts (under the threshold, so their
prompts take gather). Kinds: `dg` gather; `db` bi on the links; `ds` the same with
`NCCL_COMM_SPLIT_SHARE_RESOURCES=1`; `dl` a diagnostic binary (`dx-binary.diff` on `ce3329f525`) whose gather opens
the links too and never uses them; `dh` that binary's gather without links (its code sits apart from the measured
binary's, so `dl` is compared with `dh`). Rank 0's engine threads at each arm's start (`hooks/threads-ARM.txt`) and
the means over each kind's arms, as a ratio to `dg`'s:

| kind (arms) | rank 0's engine threads | d1s | d8s | d8l |
|---|---|---|---|---|
| `dg` gather (4) | 16 | 40.41 | 116.95 | 120.23 |
| `db` bi on the links (4) | 22 | ×0.9938 | ×0.9844 | ×0.9792 |
| `ds` the same, sharing (4) | 16 | ×0.9969 | ×0.9944 | ×0.9915 |
| `dl` links opened, unused (3) | 20 | ×1.0030 | ×1.0005 | ×0.9994 |
| `dh` its gather (2) | 16 | ×1.0054 | ×1.0011 | ×0.9998 |

Each link opened adds two proxy-service threads (`dl`: 20), at no cost against its own gather (`dl`/`dh`: d8s
×0.9994, d8l ×0.9997). Used, each adds a progress thread too (`db`: 22), and batched decode runs 1.6 to 2.1% slower.
Shared, the links add no thread (`ds`: 16) and the cost falls to 0.6 to 0.9%, within the spread between arms of one
kind. Whether a split shares is the parent's config (NCCL 2.30.7, `ncclCommSplit`), so this head sets the variable
before the world's init. The arms ran `dg1 db1 ds1`, `dg3 db3 ds3 dl3`, then `dg db ds dl dh` twice (4, 5). The
chain stopped at `dl1`'s start and after `dl3`'s runs, both times when its count of NCCL's lines in the logs missed
one of the links' two inits (stdout is block-buffered, and some ranks exit without flushing it); from round 4 it
checks rank 0's thread count instead.

`prefill/` (`tools/dxp_bench.py`, `sum.md` by `tools/dxp_sum.py`): does sharing keep the links' long prefill? `pg`
gather, `pb` bi on the links with their own resources, `ps` the same, sharing, each twice in that order: d8s as above,
then cold prompts of 4,096, 32,768 and 65,536 tokens, each twice, 10 s apart, one token each. The first token's time
(the mean of 4):

| | 4,096 | 32,768 | 65,536 |
|---|---|---|---|
| `pg` gather (s) | 2.582 | 18.009 | 35.942 |
| `pb` links, own resources | ×0.977 | ×0.909 | ×0.904 |
| `ps` links, sharing | ×0.978 | ×0.916 | ×0.908 |

Sharing keeps the links' long prefill within 0.5 to 0.7% of their own resources; every cold reply's `token_sha256`
is the same in all six arms for each length and rep. Threads at the start: `pg` 16, `pb` 22, `ps` 16.

## Each rank's link files (`guard/`)

The same binaries and hosts, right after the arms above. `bi` on links with the right files, then three starts with
wrong or missing ones, with no heat-cap switch on any host.

| Check | Result |
|---|---|
| The right files (`gb`, `bi`) | Served: two-rank inits 2 on every rank (`runs/link-inits.txt`), its 21 parity replies equal `rcm1` (`runs/gb-cmp.txt`), and at 4 streams 4 of 4 for each prompt (`runs/gb-concurrent.txt`). |
| Every rank's two files swapped (`refusals/gs1.txt`, `bi`) | Every rank stops with `the previous link's file (the first) needs rank="1" on its gpu entries`. |
| Rank 2's two files swapped (`refusals/gs2.txt`, `ring`) | Rank 2 stops with that line, and ranks 0, 1 and 3 with `another rank's link file is unreadable or names the other end of its link`. |
| Rank 1's second file missing (`refusals/gm.txt`, `bi`) | Rank 1 stops with `a link file is missing, empty or over 64 KiB`, and the others with the line naming another rank's file. |

## Extra rows (2026-12-13, `extra/`)

The same binaries and hosts, the same lines in every arm. Main and the head with gather, ring and bi on links, each
twice, in the order main, head, ring, bi: first fresh (`xm1`, `xh1`, `xr1`, `xb1`), then resuming (`xm2`, `xh2`,
`xr2`, `xb2`), with no heat-cap switch on any host.

| | main, gather | this head, gather | ring + links | bi + links |
|---|---|---|---|---|
| decode, 8 concurrent (sum, tok/s: each arm's mean of 3 reps) | 106.55, 107.43 | 106.03, 106.51 | 103.60, 106.13 | 106.07, 106.91 |
| decode, 8 concurrent (a stream, tok/s: each arm's median of the reps' medians) | 13.09, 13.20 | 13.00, 13.07 | 12.67, 13.04 | 13.12, 13.18 |

| Check | Result |
|---|---|
| 8 streams (`runs/ARM-x.json`, `runs/link-and-streams.txt`) | The serve's widest (`--parallel 8`; rank 0 takes "8 streams at once" in every arm). Eight 1,024-token prompts of their own, 256 greedy tokens, drafts off, three reps an arm, each stream's tokens a second from its first chunk to its last. A rep counts only when all eight spans overlap; they overlapped 14.4 to 15.4 s. As at 4 streams, a stream's window can hold the others' prompt passes, which do post on the links. |
| Concurrent and drafted at 8 (`runs/ARM-concurrent.txt`, 64 tokens) | In all 8 arms every concurrent reply equals its request alone (8 of 8, for the code and the chat prompt), and the alone runs, drafts on (41 and 32 or 33 drafts accepted), equal `"draft": false`. |
| Resumed against fresh (`runs/xcmp.txt`) | Four prompts of 4,146, 4,473, 8,567 and 35,193 tokens. Fresh: each alone (`cached_tokens` 0). Resumed: first a prefix of it, which `TF_GLM_PROMPT_TAIL=1` keeps at its last chunk start, then the whole prompt, which resumes there (`cached_tokens` 4,096, 4,096, 6,144 and 32,768: tails of 50 rows, one piece; 377; and 2,423 and 2,425, a chunk and more). 64 greedy tokens, drafts off: `token_sha256` in all 8 arms, fresh and resumed, equals main's fresh arm `xm1` for all four. |
| The vote (`refusals/xv1.txt`, `refusals/xv2.txt`, the head) | `bi` on every rank with the links on ranks 0 and 1 alone, and `ring` with the links on every rank but 3: each start stops, every rank with `TF_GLM_LINK_GRAPHS="…": set on some ranks only; every rank or none` (the files' directory cut here). |

## Scope

`TF_GLM_LINK_GRAPHS` (default unset: off) carries `ring`'s and `bi`'s pieced prompt exchanges on a two-rank
communicator per neighbour, sharing the world communicator's NCCL resources. This receipt qualifies, on GB10 at TP=4
over a switchless ring of four: served speed at 1, 4 and 8 streams and exactness of both modes on links against
main's gather on the same hosts, fresh and resumed, the change unset against main, the solo and paired prompt steps on
links through the GPU checks, the refusals when only some ranks set the variable and when a rank's files are swapped
or missing, and (`earlier/ce3329f5/`) why the links share. It does not qualify links against bare `ring` and `bi`
(neither starts here), other GPUs or world sizes (refused), the server's full output logits (the GLM server offers
prompt logprobs; the GPU checks compare logits), or drafted speed.

## Files

- `runs/`: per arm (`rcm` main, `rch` the head with gather, `rcr` ring on links, `rcb` bi on links), `ARM-beta.json`
  (`tools/beta_bench.py`: the parity replies' hashes and the rows), `ARM-cmp.txt` (`tools/beta_cmp.py` against `rcm1`)
  and `ARM-concurrent.txt` (`tools/bench_concurrent.py`'s cells; `tools/concurrent_sum.py` sums them); `table.md`
  (`tools/rcpt_table.py`), `link-inits.txt` (each rank's two-rank inits: 2 on links, 0 on gather), `look.txt`,
  `heat-cap.txt` (hosts as ranks), `threads.txt` (rank 0's engine threads by name a minute, every arm of the night);
  `refusals/rcrx.txt`: each rank's engine lines from its warm-up on (the full logs are mostly NCCL's lines) and the
  timeouts' count.
- `check/`: `CASE-rR.txt`, each rank's engine lines and verdict, for `sb`, `sr`, `sg` (solo on bi, ring, gather) and
  `pb`, `pr`, `pg` (paired).
- `earlier/0d116cde/`: `nccl-counts.txt`, `prompt-spans.txt`.
- `earlier/01a10faa/`: `pre-sum.md`, `ARM-pre.json` (`tools/pre_bench.py`), `link-inits.txt`, `heat-cap.txt`.
- `earlier/ce3329f5/`: `decode/runs/ARM-dx.json` and `prefill/runs/ARM-dxp.json` (the rows, and each run's threads'
  CPU seconds), `hooks/` (rank 0's threads at the start; for `decode/`, the windows' prices), `link-and-streams.txt`,
  `look.txt`, `heat-cap.txt`, the summaries; `tools/`; `dx-binary.diff`.
- `guard/`: `runs/` for `gb` as in `runs/` above, with its link and look lines and the four starts' heat lines;
  `refusals/` for `gs1`, `gs2` and `gm`, as `runs/refusals/`.
- `extra/`: `runs/ARM-x.json` (`tools/beta_x.py`: the four prompts' hashes, `cached_tokens` and widths, and the
  8-stream rows), `ARM-concurrent.txt` at 8, `xcmp.txt` (`tools/beta_xcmp.py`), `link-and-streams.txt`, `look.txt`,
  `heat-cap.txt`; `refusals/`: each refused start's engine lines a rank, from its warm-up on.
- `tools/`: the clients above (`bench_concurrent.py` is upstream's), and `link_graphs.py`, which wrote this ring's
  `TF_GLM_LINK_GRAPHS` files.
- `binaries.txt`, `SHA256SUMS`.
