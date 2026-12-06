# Shorter verified Recall matches on one DGX Spark

On the PR merge-base and measured code head, shorter Recall matches raised end-to-end output from **197.34 to 223.69 tokens/s** on eight related held-out requests, a **13.37%** paired gain over stock Recall. The four unrelated controls showed a **0.12%** difference. All 144 timed responses matched across arms. [PR-head timings and reproduction](PR-6700.md)

The repository’s standard challenge averaged 192.245 tokens/s on base and 192.082 on the measured head (−0.085%). It missed the default verifier’s 0.5% speed floor and its mirrored-arm test. Exactness-only verification passed on the four supported prompts. [Canonical receipt](perf-receipt-standard-pack.json)

## Earlier v1.3.10 measurement

Opting into shorter Recall matches increased end-to-end throughput on eight new, format-related tasks from 192.24 to 223.87 output tokens/s versus shipping defaults, a **1.164×** gain. Stock Recall using the same historical record delivered 197.13 tokens/s, giving the candidate **1.135×** over stock Recall. Four unrelated control tasks remained near 215 tokens/s in all arms. Across all 12 tasks the candidate delivered **1.090×** shipping defaults and **1.075×** stock Recall.

| Workload and metric | Shipping defaults | Stock Recall | Short Recall | Short / defaults | Short / stock Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight related tasks, full request tok/s | 192.24 | 197.13 | 223.87 | 1.164× | 1.135× |
| Eight related tasks, engine decode tok/s | 195.96 | 201.17 | 229.12 | 1.168× | 1.139× |
| Eight related tasks, first-to-last content tok/s | 197.53 | 202.83 | 230.57 | 1.166× | 1.136× |
| Four unrelated controls, full request tok/s | 214.66 | 214.65 | 214.59 | 0.999× | 0.998× |
| All 12 tasks, full request tok/s | 201.45 | 204.60 | 219.59 | 1.090× | 1.075× |

**Full request** divides total new tokens by total client time from each POST through its final SSE event. **Engine decode** uses tokens after the first and the server’s decode timer. **First-to-last content** uses tokens after the first and the interval between first and last streamed text. Rates in the table are the medians of four block rates. Gains are the medians of the four within-block ratios. Individual paired ratios for full requests ranged from 1.1614–1.1689× on related tasks, 0.9971–1.0020× on unrelated controls and 1.0880–1.0941× overall versus shipping defaults. Corresponding ranges versus stock Recall were 1.1308–1.1393×, 0.9971–1.0038× and 1.0708–1.0762×.

## Inputs, verification and scope

The workload was frozen before inference. An unmodified release built the record on eight synthetic training requests. The related held-out requests use distinct facts in incident notes, integer validation, shipment extraction and SQL. The four unrelated prompts cover different subjects. The record contained 1,945 token IDs. Every measured Recall server opened that same corpus read-only, and its component SHA-256 hashes stayed unchanged after every run. The prompt cache was disabled, shipping copy drafts stayed enabled in every arm, and the model decoded a fresh answer for every request. [Frozen prompts](../../../tools/bench/recall_short/workload.json)

The new path proposes continuations for verified 8–15-token matches, with a two-token continuation agreement gate and a short proposal length cap. Shipping Recall starts at 16-token matches. Across four passes through the related set, the new tier made 128 proposals totaling 696 tokens. The target accepted 468. The new tier made zero proposals on the unrelated controls. With the feature off, the candidate binary exactly matched stock Recall output, finish reasons and per-request Recall counters on all 12 cases.

All 144 primary greedy replies matched token IDs and finish reasons across the three arms and four blocks. A second comparison of 64-token sampled replies on one incident, one shipment and one unrelated task matched all token IDs across arms at temperature 0.7, top-p 0.9 and seed 20261206. The short tier proposed 24 tokens and the target accepted 23 during those three sampled requests. This evaluation covered one model, one physical Spark and 12 unique held-out prompts. Repeated blocks measure timing variability on that fixed sample. [Raw IDs, counters, runtime timing and hashes](recall-raw.json)

## Reproduction

Use NVIDIA GB10 SM121 with Zig 0.17.0, CUDA nvcc 13.0.88, driver 580.178.04 and `mlx-community/Qwen3.5-2B-MLX-4bit` at `93760be4f1f69842a46bc13dbdc0f19e291392a3`. The timed binaries used release v1.3.10 (commit `45aae07beacc2100ff9c72988b0d95878bd3615f`) and that release with the short-match change applied. To reproduce the candidate, start a separate checkout of v1.3.10 and run `git cherry-pick 3b71421c9c` after fetching this pull request. The independently tested PR rebases the same source change onto main. The raw receipt includes both executable hashes. [Model revision](https://huggingface.co/mlx-community/Qwen3.5-2B-MLX-4bit/tree/93760be4f1f69842a46bc13dbdc0f19e291392a3)

```sh
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda-13.0/bin/nvcc -Dversion=1.3.10 -j10
```

The Bash commands below use `STOCK` and `CANDIDATE` for the absolute executable paths, `MODEL` for the checkpoint directory, `FIXTURE` for the directory containing the evaluator and workload, and `OUT` for a new experiment directory. Run the server and client commands in separate shells, both with the same exported `TENSORFOLD_API_KEY`. The directory `$OUT/corpus` starts empty. Set the release runtime library search path if required. [Evaluation client](../../../tools/bench/recall_short/evaluate.py)

```sh
mkdir -p "$OUT/corpus"
common=(serve "$MODEL" --name recall-local --host 127.0.0.1 --port 8132 --context 2048 --parallel 1 --prompt-cache-gib 0)
client=(--base http://127.0.0.1:8132 --model recall-local)
"$STOCK" "${common[@]}" --recall-dir "$OUT/corpus"
# In the client shell, seed once. Then stop the seed server.
python3 "$FIXTURE/evaluate.py" seed "${client[@]}" --out "$OUT/seed.json"
```

For each measurement start a fresh server with one of the following commands. Leave `TF_RECALL_MIN_MATCH` and `TF_RECALL_SHORT_MAX` unset for the stock arms and the feature-off smoke check.

```sh
# default
"$STOCK" "${common[@]}"
# stock-recall
"$STOCK" "${common[@]}" --recall-dir "$OUT/corpus" --recall-read-only
# short-recall
TF_RECALL_MIN_MATCH=8 TF_RECALL_SHORT_MAX=8 "$CANDIDATE" "${common[@]}" --recall-dir "$OUT/corpus" --recall-read-only
```

The client sent one unmeasured eight-token greedy warm-up asking for two common garden colors before each measurement. Seed initialization had no warm-up. Model server readiness took 1.00–1.27 seconds across the 12 measured launches. Within each block, the evaluator sends all eight related tasks and four unrelated controls in a deterministic shuffled order with a 160-token output ceiling. Stop the owned server after each arm. The launch order was default / stock / short in block 0, short / default / stock in block 1, stock / short / default in block 2 and default / stock / short in block 3. The first block spanned candidate build time. The next three blocks ran back to back. A separate model service stayed resident throughout.

```sh
python3 "$FIXTURE/evaluate.py" measure "${client[@]}" --arm "$ARM" --block "$BLOCK" --out "$OUT/$ARM-$BLOCK.json"
# After all four blocks:
python3 "$FIXTURE/evaluate.py" compare "$OUT"/{default,stock-recall,short-recall}-{0,1,2,3}.json
```
