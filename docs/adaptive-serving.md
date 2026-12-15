# Replaying adaptive serving experiments

These three native controls default to off. Start with one change per experiment.

| Environment setting | What changes | Where to look |
| --- | --- | --- |
| `TF_EDIT_CACHE=1` | A previous change inside a long final user message can move its optional checkpoint earlier. The new position must already be a valid prefill boundary. | Compare cached tokens and time to first token on the third edit. |
| `TF_SUFFIX_VOTE=1` | When a suffix falls short of the normal admission length, try 2 to 8 tokens supported by at least three and at least 75% of up to 16 recent matches. The target verifies every proposal. | Inspect the pattern task, prose and code for changes in acceptance, rounds and throughput. |
| `TF_ADAPTIVE_DEPTH=1` | Each draft depth's acceptance estimate follows a slow and a fast forecast, leaning on whichever predicted recent rounds better, instead of one fixed-rate average. The estimates set how many drafts a round tries; the target verifies every draft. | Inspect `adjusted_estimates`, drafted and accepted tokens, rounds and throughput. |

The cache still checks the full prefix and state identity on restore. Editing needs a final user message of at least 8,192 tokens and enough cache space. Voting applies to the shared lane host's suffix lookup. A switch can have no effect on a particular model or request.

This export provides reply telemetry, offline paired-capture verification and bounded request-local replay through `draft_token_ids`. Replay proposes earlier answer IDs for ordinary target verification and falls back when a match is absent, ambiguous or exhausted. It is not a global predictor or auto-tuner. With `TF_ADAPTIVE_DEPTH=1`, `speculative.adaptive` reports `adaptive_depth: true` and `adjusted_estimates`, the depth estimates its forecasts moved during the reply; off, both stay false and zero.

## Check without a model

From the repository root with Python 3.11 or newer and the pinned Zig toolchain, run

```sh
python3 -B tools/tests/test_bench_adaptive.py -v
zig build test-shared-lane-regressions-host test-prompt-cache-host test-lane-api-host \
  test-environment-host test-root-copy-host test-x3-copy-cap-host test-adaptive-wire-host --summary all
```

The deterministic host target checks correct and wrong proposals, serial token equality, restored states, two streams and depth changes. The Python tests use an in-memory streaming fixture. Neither measures device speed.

## Collect four runs

Use a single native binary built from this checkout and one pinned checkpoint with the same tokenizer revision. Choose a model that supports cache salts, streamed usage, token digests, speculative counters and two concurrent lanes. Record the source commit, build command, model repository and revision, draft head, device type, RAM, OS, drivers and non-secret launch options with the experiment. Keep power settings and other load steady.

Run the control, candidate, candidate and control in that order. Restart the server before each capture. Use the same warmup each time. Do not run other requests during a capture. The example uses a model with an embedded draft head, two lanes, 64 GiB of RAM and an 8 GiB prompt cache. Adjust both commands for the actual hardware and checkpoint.

In the server shell set `TF_BINARY` to the native executable and `MODEL_DIR` to the pinned checkpoint. For the cache experiment set `EDIT=0` on A1 and A2 and `EDIT=1` on B1 and B2. Start the following command under the machine's usual resource manager.

```sh
TF_EDIT_CACHE="$EDIT" TF_SUFFIX_VOTE=0 \
  "$TF_BINARY" serve "$MODEL_DIR" --name local-model --host 127.0.0.1 --port 8080 \
  --parallel 2 --context 32768 --prompt-cache-gib 8
```

In a second shell on the same machine set `TF_BINARY` to the same file, `REVISION` to the 40-character lowercase checkpoint commit and `DEVICE` to a hardware description. Define this helper once.

```sh
capture_adaptive_run() {
  python3 -B tools/bench_adaptive.py capture "$1" --output "$1.json" \
    --binary "$TF_BINARY" --checkpoint "$REVISION" --drafter embedded \
    --backend metal --model local-model --device "$DEVICE" --ram-gib 64 \
    --lanes 2 --context 32768 --cache-gib 8 --tokens 128 --reps 5 \
    --launch "checkpoint defaults, thinking off, no persistent cache" "${@:2}"
}
```

Use Bash or Zsh. Run one line per fresh server after it is ready.

```sh
capture_adaptive_run A1
capture_adaptive_run B1 --feature TF_EDIT_CACHE
capture_adaptive_run B2 --feature TF_EDIT_CACHE
capture_adaptive_run A2
```

Each output filename must be new. For an authenticated server add `--api-key-env TENSORFOLD_API_KEY` to the helper. For other experiments change the server switches and pass one `--feature` per enabled switch on both B runs. Use `--drafter none` without a head or a pinned 40-character revision for a separate drafter.

The client checks the declared switches against the native server's `speculative.adaptive` response. It hashes the supplied executable and the benchmark code. The operator still identifies the running executable, checkpoint and hardware. Keep the non-secret recipe with the four JSON files. The receipts hash the device description, model alias and common launch description. They omit prompts, replies, local paths, cache salts and API keys.

## Verify offline

```sh
python3 -B tools/bench_adaptive.py compare A1.json B1.json B2.json A2.json > comparison.json
```

Each repetition has seven serial controls with drafting disabled, seven corresponding draft requests and one concurrent prose and code pair. All use a fresh cache salt except the three draft revisions of one document. The document changes after about 4,800 tokens. The second revision gives the cache an edit to learn from. Check reuse on the third. The sampled case uses temperature 0.7, top-k 20, top-p 0.95 and seed 1701 plus the zero-based repetition. All cases request a fixed length with EOS ignored.

Comparison requires the same rendered token IDs, inputs, output token and content digests, lengths and finish reasons across matching requests. It rejects missing evidence, unexpected cache hits, overlapping captures, nonoverlapping concurrent decodes and captures without an accepted draft. Cache candidates must reuse at least 2,048 tokens on each third revision. Reuse alone cannot establish an improvement over the control.

A vote experiment needs a verified vote in each candidate capture. The comparison shows how many voted tokens the target checked and kept. Inactive candidates fail the check and retain their raw receipts. A depth experiment sets `TF_ADAPTIVE_DEPTH=1` on both B runs and passes `--feature TF_ADAPTIVE_DEPTH`; each candidate capture needs at least one adjusted estimate.

The client times first output from request submission. Decode rate divides generated tokens after the first by seconds from first to last output. Pair throughput divides both replies' total tokens by elapsed time from the earliest submission through the last completed response. The two pair rows share that rate. The comparator recalculates these rates from the saved clocks.

Read the median changes alongside the control drift from A1 to A2, the nearest-rank p95 first-output latency and the sample counts. Positive throughput changes and negative latency changes favor the candidate. Repeat a noisy experiment. A successful comparison establishes agreement on this workload and reports measurements without certifying a speedup.
