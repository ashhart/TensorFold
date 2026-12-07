# GLM-5.3-Flash on CUDA: one index-score launch for decode streams over one kept prefix, receipt

Built from `1ed0204b8a` (this change on main `bedfcdf1e7`), TP=4 (`runs/tp4`):

| Step time, ms (median of 3 reps; 256 greedy tokens, `"draft": false`) | main a | `TF_GLM_INDEX_SHARE=1` | main b | set against main |
| --- | --- | --- | --- | --- |
| 262,144-token prefix, 1 stream | 26.838 | 26.670 | 26.748 | −0.5% |
| 262,144-token prefix, 4 streams | 48.595 | 47.976 | 48.777 | −1.5% |
| 262,144-token prefix, 8 streams | 72.104 | 70.744 | 71.920 | −1.8% |
| 1,040,384-token prefix, 1 stream | 29.587 | 29.632 | 29.747 | −0.1% |
| 1,040,384-token prefix, 4 streams | 61.171 | 51.879 | 61.271 | −15.3% |
| 1,040,384-token prefix, 8 streams | 98.467 | 76.561 | 98.291 | −22.2% |
| Tokens | | equal to main a's in every cell | equal to main a's in every cell | |

Built from `a87ad93698` (this change on main `1b6745f4b6`, `runs/a87ad936`), TP=2 and TP=4:

| Step time, ms (median of counted reps; 256 greedy tokens, `"draft": false`) | main (two serves) | unset | `TF_GLM_INDEX_SHARE=1` | set against main |
| --- | --- | --- | --- | --- |
| TP=2, 262,144-token prefix, 1 stream | 38.644, 38.917 | 38.624 | 38.672 | −0.3% |
| TP=2, 262,144-token prefix, 4 streams | 75.311, 74.997 | 75.180 | 74.558 | −0.8% |
| TP=2, 1,040,384-token prefix, 1 stream | 41.406, 41.523 | 41.484 | 41.414 | −0.1% |
| TP=2, 1,040,384-token prefix, 4 streams | not counted, 87.985 | 88.182 | 79.013 (2 reps) | −10.2% |
| TP=4, 262,144-token prefix, 1 stream | 26.638, 26.746 | 26.966 | 26.728 | +0.1% |
| TP=4, 262,144-token prefix, 4 streams | 48.552, 48.650 | 48.619 | 48.242 | −0.7% |
| TP=4, 262,144-token prefix, 8 streams | 71.698, 72.052 | 72.102 | 69.938 | −2.7% |
| TP=4, 1,040,384-token prefix, 1 stream | 29.518, 29.661 | 29.601 | 29.563 | −0.1% |
| TP=4, 1,040,384-token prefix, 4 streams | 61.159, 61.279 | 61.292 | 52.072 | −14.9% |
| TP=4, 1,040,384-token prefix, 8 streams | 98.199, 98.685 | 98.346 | 76.100 | −22.7% |
| Tokens | | | | equal in every serve |

"Set against main" is against the mean of main's counted serves. A step is the time between two tokens of one stream
while every stream of the rep decodes.

Tested implementation: three builds of this change, each beside main built from the same base. Code commit on this
branch: `cd75aa0647` on main `1c63d1eabd`; its binaries (`runs/cd75aa06`) took the exactness cells at both TPs and the
GPU checks. The step-time table comes from `1ed0204b8a` on main `bedfcdf1e7` (`runs/`, `check/`), which differs from
`cd75aa0647` in two places: `tools/zig/env_lookups.py` (env_names' list of computed lookups, for the settings loop
that reads `TF_GLM_GRAPHS` and `TF_GLM_INDEX_SHARE`; not built into a binary) and `verifyShared`, where main's
`7883e5025d` added a flag that draws each stream alone when one carries a logits processor; this branch sets it in its
first loop, and the receipt's requests carry none. The full grid comes from `a87ad93698` on main `1b6745f4b6`
(`runs/a87ad936`): the same shared path; the later rebases added main's `TF_GLM_KV_SPLIT`, so the ranks' `Fingerprint`
goes from 25 to 26 (24 to 25 there), the shared path skips a cache with its own pooled-key table as it skips host
pages, and `selectTokensProfile` takes main's latent table. Test date: 2026-12-07 and 08. Platform: 2 × GB10 at TP=2 and 4 × GB10 at TP=4 (sm_121, 128 GB shared memory
each), over direct RoCE links, driver 580.178.04, Ubuntu 24.04.5, NCCL 2.30.7. Toolchain: Zig 0.17.0, nvcc 13.3
(V13.3.73), `-Dsm=121`, an empty Zig global cache a tree, built under `setarch -R`; for each build, every one of main's kernel images is among
the head's (with its tests), all byte-equal but 2 whose SASS is the same (`1ed0204b8a`: 190 and 227; `cd75aa0647`: 192
and 229; `a87ad93698`: 184 and 220). `binaries.txt` has the sha256s. Checkpoint:
`Bizuayeu/GLM-5.3-Flash-XSFP4` at `88736f916f8939607fde8a4b881dcae749f7551d`, the `factored` expert form on every
serve (`TF_GLM_EXPERT_FORM=factored`, `runs/form.txt`).

## Scope

Decode windows of two or more streams whose page lists start with the same kept prompt score that prompt's DSA index
pools in one `glm_index_scores` launch a run of streams (`TF_GLM_INDEX_SHARE=1`, default off). This receipt qualifies
served step time and exactness on GB10 at 1, 4 and 8 streams over a 262,144- and a 1,040,384-token kept prefix, with
the switch set against main: at TP=4 on `1ed0204b8a`, and at TP=2 and TP=4 on `a87ad93698` (with the switch unset
too); exactness at both TPs on each of the three builds. It does not qualify other GPUs, TP=1 or TP=3, prompt passes (the switch
does not act on them), `TF_GLM_KV_HOST` or `TF_GLM_KV_SPLIT` (each stream then scores its own pools, as unset), or
`TF_GLM_GRAPHS=1`, which the start refuses beside the switch.

## Results

| Check | Result |
| --- | --- |
| Step time on `1ed0204b8a`, TP=4, main, set, main (`runs/tp4`: `ma` `h1` `mb`) | First table; `summary.txt`. Three reps a cell, every rep counted; a cell's spread is 0.08% to 1.82%, and the two main serves differ by 0.16% to 0.54%. The set serve's and main b's grid replies equal main a's in every cell (`*-replies.txt`) |
| Exactness on `cd75aa0647` (`runs/cd75aa06/tp2`, `runs/cd75aa06/tp4`: `c0`…`c4`; `*-share.txt`) | The same cells as below, with this code commit's binary: each serve's reply sha256s equal the unset serve's (`c0`) for four set starts at each TP (`c1`…`c4`). Its lines, heat and GPU checks are in `runs/cd75aa06` (`check/`: `glm-index-share-check` PASS, planted control red; `glm-index-check` PASS, 11 cases) |
| Exactness on `1ed0204b8a` (`runs/tp2`: `c0`…`c4`; `runs/tp4`: `c0` `c1` `ma` `h1` `mb` `c2` `c3`; `*-share.txt`) | `tools/share_check.py`: 8 streams at TP=4 and 4 at TP=2 over two kept 65,536-token prefixes in turn, each greedy with drafts, seeded sampling with drafts or greedy with `"draft": false`, 128 tokens, 2 reps. Each serve's reply sha256s equal the unset serve's (`c0`): four set starts at each TP (TP=2 `c1`…`c4`, TP=4 `c1` `h1` `c2` `c3`) and both main serves at TP=4 |
| The switch's path taken (`runs/lines.txt`) | Each set start logs one line a rank for a shared window and one for a reordered window; unset and main starts log none |
| Heat (`runs/heat-cap.txt`, `runs/cd75aa06/heat-cap.txt`, `runs/a87ad936/heat-cap.txt`) | No clock cap change on any rank during any serve; the timed serves' GPUs at 51 to 56 °C (50 to 58 °C in the earlier build), 2,190 MHz |
| GPU checks on one GB10, `1ed0204b8a` (`check/`) | `tf-cuda-test glm-index-share-check`: PASS, 8 windows and 10 runs over 20,346 shared blocks; the shared path's scores, pools, token lists and counts byte-equal each stream's own; its planted control (a run placed at its own bucket's width) differs in 6 buffers, red as planted. `tf-cuda-test glm-index-check`: PASS (11 cases) |
| The earlier build, both TPs, main, unset, set, main (`runs/a87ad936`) | Second table; `tp2/summary.txt`, `tp4/summary.txt`. Five reps a cell at TP=2, three at TP=4. Every rep counted but at TP=2 with a 1,040,384-token prefix and 4 streams: the first main serve counted 1 of 5 (a cell needs two), the second main serve and the unset serve 4 of 5, the set serve 2 of 5; in each rep not counted, one stream's first token took 11.8 to 19.9 s and the streams decoded side by side for no round. Every serve's grid replies equal the first main serve's; exactness as above, four set starts at each TP, every reply equal to the unset serve's |

## Reproduction

Every rank: `tensorfold-native serve CKPT --tp TP --rank RANK --name glm-tf --host 127.0.0.1 --port 8095
--context 1048576 --max-tokens 32768 --no-update-check --reasoning-effort high --vision`, with `--parallel 4`,
`TF_KV_SHARE=16`, `TENSORFOLD_PREFILL_SHARE=0.7` and `TENSORFOLD_MEMORY_RESERVE_GIB=9` at TP=2; `--parallel 8
--mtp-confidence 0.5`, `TF_KV_SHARE=32`, `TENSORFOLD_PREFILL_SHARE=0.7`, `TENSORFOLD_MEMORY_RESERVE_GIB=14`,
`TF_GLM_PREFILL_REDUCE=gather` and `NCCL_CUMEM_ENABLE=1` at TP=4; `TF_GLM_PROMPT_TAIL=1`,
`TF_GLM_EXPERT_FORM=factored`, `TF_HEAT_HIGH=92` and `TF_HEAT_LOW=88` on both; `TF_GLM_INDEX_SHARE=1` on every rank
for the set serves. (The two earlier builds' serves gave the world and rank as `TF_GLM_WORLD` and `TF_GLM_RANK`,
which main has read as the same `--tp` and `--rank` since `70b9166381` and refuses from 1.4.0.) Each TP's serves ran one at a time on the same boxes, after a timing start for each binary.
Step time: `python3 tools/grid.py http://127.0.0.1:8095 LABEL BENCH --contexts 262144,1040384 --reps 3` (5 at TP=2);
`python3 tools/gsum.py BENCH ma h1 mb` makes `summary.txt`; `python3 tools/fxcheck.py BENCH ma LABEL` checks a serve's
replies. The prompts are one list of 1,578,844 token ids (`BENCH/grid-ids.json`, the first 64 bits of its sha256
`54c6382bf88d70ba`; not included, 8.6 MB), made by the server's `/tokenize` from a text corpus. Exactness:
`python3 tools/share_check.py http://127.0.0.1:8095 LABEL BENCH --streams 8` (4 at TP=2), then
`python3 tools/share_cmp.py BENCH c0 LABEL`. GPU checks: `zig build compile-cuda-tests`, then
`tf-cuda-test glm-index-share-check` and `tf-cuda-test glm-index-check`.
