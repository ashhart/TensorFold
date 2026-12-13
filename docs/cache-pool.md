# Sharing Gemma conversation cache capacity on one Mac

Separate Gemma 4 Metal text servers can lend idle snapshot space to one another. Each server keeps its own model, conversations, device buffers and disk files. The common directory holds a layout and empty lock files. No coordinator process is needed.

This is opt-in. Use it when the combined working sets do not fit, each important prefix can fit individually, and models take turns. Allowing both sets to stay resident avoids disk reads when there is room. A request can reprocess its prefix if another model is busy.

## Setup

Create a new directory on a local filesystem that supports process file locks. Keep the parent private to one trusted operator. Leave every file in place while servers are attached. Use one directory per Mac. Stop all participants before changing capacities or retiring a directory.

```sh
python3 tools/cache_pool.py init "$HOME/tf-pool" --total-mib 192 --minimum-mib 64 --unit-mib 16
python3 tools/cache_pool.py status "$HOME/tf-pool"
```

Use the same absolute pool path for the participating processes. For example, run the following in two separate shells, setting a distinct variant, store path and socket for each. Keep model revisions immutable.

```sh
TENSORFOLD_GEMMA_CACHE_POOL="$HOME/tf-pool" "$SERVER" serve "$MODEL" \
  --name test4b --backend mlx --variant "$VARIANT" --unix-socket "$SOCKET" \
  --parallel 2 --context 4096 --no-thinking --no-drafts --temperature 0 \
  --prompt-cache-gib 0.125 --learn-conversations --learn-dir "$STORE" \
  --learn-gib 1 --learn-daily-gib 2
```

Unset the environment variable to restore the ordinary local cache budget. The pool is for text snapshots with eager disk backing. Leave deferred spill and vision off. A nonempty setting with an unavailable store, invalid layout, insufficient local ceiling or unavailable minimum fails startup. Leave capacity for every process that needs to start.

## Accounting and recovery

- The layout supports 1 to 64 whole units of 1 to 4096 MiB each. The floor and total must be whole multiples. Each process keeps its minimum and grows up to the smaller of its local budget and its granted units.
- Exclusive file locks reserve units. They return to the OS on process exit, including abrupt termination. The status command samples one lock at a time. The observed total is approximate under concurrent changes.
- Idle participants first return spare capacity. A waiting process can ask an idle owner to release an eligible unpinned local snapshot with a completed disk record. The owner drops the buffer before unlocking units. Active work, scoped stores, pending writes, confidential keeps and guarded reservations restrict reclamation.
- The admission retry window is 160 ms when a larger snapshot could fit. Startup can retry the minimum for 600 ms. A partial grant at request time leaves the normal prefix selection and cold path available. Disk recovery still validates its own identity and data. No request depends on a peer remaining alive.
- The limit covers accounted prompt snapshot bytes. Budget separately for weights, live lanes, scratch, staging buffers, OS file cache and disk traffic. It cannot prevent total machine memory pressure.

## Replay

Build the native executable and choose a local checkpoint providing both `bit217` and `bit245`. These fixtures start two temporary processes with distinct Unix sockets and disk directories. Use a new log directory for each invocation. The contention test deliberately stops its own disposable child while idle and restarts it against the same private store.

```sh
zig build test-elastic-cache-host test-environment-host test-gemma4-disk-host
python3 -B tools/cache_pool_test.py
python3 -B tools/compare_cache_pool_test.py
python3 -B tools/bench_cache_pool.py "$SERVER" "$MODEL" fixed --first-mib 112 >fixed.jsonl
python3 -B tools/bench_cache_pool.py "$SERVER" "$MODEL" shared --shared >shared.jsonl
python3 -B tools/compare_cache_pool.py fixed.jsonl shared.jsonl
python3 -B tools/bench_cache_fanout.py "$SERVER" "$MODEL" fan-fixed >fan-fixed.jsonl
python3 -B tools/bench_cache_fanout.py "$SERVER" "$MODEL" fan-pool --shared >fan-pool.jsonl
python3 -B tools/compare_cache_pool.py fan-fixed.jsonl fan-pool.jsonl
python3 -B tools/bench_cache_contention.py "$SERVER" "$MODEL" busy >busy.jsonl
python3 -B tools/bench_cache_contention.py "$SERVER" "$MODEL" busy-pool --shared >busy-pool.jsonl
python3 -B tools/compare_cache_pool.py busy.jsonl busy-pool.jsonl
```

The fanout fixture sends four distinct lookups into one synthetic Python module. The expected result for each is one decimal integer. It verifies each returned value and records time to first committed token. Use `--fixed-total-mib 224 --first-mib 112` for a separate control where both snapshot sets fit. That changes the total memory, so keep it out of matched pairs.

The paired check rejects changed requests, variants, token IDs, message digests, finish reasons and usage counts. Read the per-process logs for disk reads, dropped bytes and limited grants. A matching response alone cannot prove the desired path ran. Sum request times only for the sequential fixture. Keep startup, concurrent streams and restart costs separate.
