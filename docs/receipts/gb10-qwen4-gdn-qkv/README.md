# Qwen4 wide prefill on one GB10

First committed tokens arrived **14.01% sooner** across three synthetic chats. The corresponding stock variation was 0.43%. All 60 responses had identical token IDs and text hashes across the two builds and zero cached tokens. This finding covers the opt-in block-FP8 path on one Spark. The matched decode comparisons check for regressions at one and four streams. Their pooled differences were within the measured stock ranges.

## Offline checks

From this directory run the following with Python 3.10 or newer. They use only the standard library. Each script checks the recording digest before replay. The chat replay also tests rejection of an incorrect cache count.

```sh
python3 -IB compare.py evidence.json --negative-fixture
python3 -IB checks.py
python3 -IB four.py
python3 -IB cold.py
```

## First output on cold chats

Each time is the median of ten fresh starts on that build. Each percentage is the median of five paired block comparisons. The two calculations use different denominators. All 15 paired first-token reductions exceeded 13%.

| Synthetic chat | Tokens | Stock ms | Candidate ms | First token saving | First text saving | Last text saving | Decode rate change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ferry timetable | 1,040 | 1,776.28 | 1,532.98 | 13.63% | 13.62% | 6.29% | −0.32% |
| Workshop scheduling | 1,160 | 1,924.52 | 1,654.98 | 14.24% | 14.24% | 6.89% | −0.34% |
| Library briefing | 1,435 | 2,333.03 | 2,007.02 | 14.01% | 14.01% | 7.48% | +0.18% |

During the 20 chat starts the largest sampled resident set was 35,447.05 MiB on stock and 35,447.21 MiB on the candidate. These are process measurements on a unified-memory device. They exclude any separate account of pinned allocations. There were no new out-of-memory kills.

## Reused prefixes

The correctness run includes five resumed prompts. Changed salts produced misses and the resumed outputs matched fresh requests. These are individual observations with tracing. The five-block timing result above uses only untraced cold requests.

| Total tokens | Cached | Stock first token ms | Candidate first token ms |
|---:|---:|---:|---:|
| 1,067 | 40 | 1,725.65 | 1,515.03 |
| 1,187 | 40 | 1,879.53 | 1,626.82 |
| 1,462 | 40 | 2,334.12 | 2,002.84 |
| 807 | 40 | 1,317.71 | 1,179.17 |
| 1,666 | 1,537 | 402.73 | 379.79 |

## Decode results

The ordinary one-lane run started at 51°C for stock and 57°C for the candidate. Candidate medians were lower by 0.20–0.43%. The matched comparison includes 96 scored replies across eight independent starts. A is stock and B is the candidate. Each matched change below uses the ratio of the means of the per-process medians. The only tested server widths were one and four. The inputs to the decode clients were 14 and 42 tokens long.

| Input | Temperature | Stock tokens/s | Candidate tokens/s | ABBA | BAAB | Both blocks | Stock range |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 0 | 35.1714 | 35.1358 | −0.201% | −0.002% | −0.101% | 0.267% |
| Chat | 0 | 35.1007 | 35.0799 | −0.066% | −0.052% | −0.059% | 0.138% |
| Code | 1 | 33.1857 | 33.1710 | +0.085% | −0.173% | −0.044% | 0.741% |
| Chat | 1 | 32.9097 | 32.9089 | −0.130% | +0.126% | −0.003% | 1.287% |

All four pooled single-stream changes were negative and smaller than the observed stock ranges. In the first block, greedy code was slower in both orders. Three individual repetitions lost more than their corresponding stock differences in both orders. None repeated that pattern in the counterbalanced block.

Four-stream comparisons used one ABBA block. The 192 scored replies matched the solo and serial references. Each case had three repetitions per process. The rates below use the mean of the two medians per build.

| Input | Temperature | Stock tokens/s | Candidate tokens/s | Stock first | Candidate first | Both orders | Stock spread | Elapsed rate change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code | 0 | 87.248 | 87.425 | +0.182% | +0.224% | +0.203% | 0.247% | +0.188% |
| Chat | 0 | 84.671 | 84.858 | +0.254% | +0.187% | +0.220% | 0.314% | +0.230% |
| Code | 1 | 71.347 | 71.477 | +0.186% | +0.177% | +0.182% | 0.359% | +0.204% |
| Chat | 1 | 70.877 | 71.003 | +0.115% | +0.241% | +0.178% | 0.447% | +0.191% |

One of 24 matched quartets was slower on each throughput metric. The aggregate changes were smaller than the differences between the two stock starts. These controls do not establish a generation speedup or equivalence across widths.

## Cold first output on token arrays

The 9,729-token prompt ended in a 1,537-row segment. First visible output arrived **355 ms sooner** on average, a 4.703% reduction. All four order comparisons were positive. The other inputs end on complete tiles. Their mean differences fell within the ranges of the stock measurements.

The two matched blocks used eight fresh processes and 120 measured replies, plus 24 conditioning replies. At each length, all measured replies had identical token and output hashes and zero cached tokens. Each timing uses only the first response of a three-request invocation. Times are means over four starts per build. Saving is the reduction divided by the stock mean. The stock range is the difference between the slowest and fastest stock starts divided by that mean. The largest cross-build difference in active median SM clocks was 0.810%.

| Tokens | Stock ms | Candidate ms | ABBA saving | BAAB saving | Both blocks | Stock range |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 1,252.62 | 1,249.42 | +0.272% | +0.239% | +0.255% | 0.636% |
| 8,192 | 5,163.12 | 5,166.13 | −0.081% | −0.036% | −0.058% | 0.091% |
| 9,729 | 7,548.39 | 7,193.41 | +4.629% | +4.777% | +4.703% | 0.384% |
| 32,768 | 21,153.17 | 21,160.23 | −0.124% | +0.057% | −0.033% | 0.394% |
| 65,536 | 43,875.43 | 43,878.06 | −0.073% | +0.061% | −0.006% | 0.249% |

At 65,536 the first block was 31.91 ms slower, a 0.073% loss against a 0.054% stock spread. Reversing the order gave a 26.65 ms improvement. Over all eight starts the difference was 2.63 ms slower in about 44 seconds. At 8,192 the direction changed with the order in both blocks. None of the aligned inputs showed a repeated loss larger than stock variation. Stock ranges describe the observed variation in this sample.

<details><summary>Order and position checks</summary>

The first table pairs adjacent starts within each block. Positive values mean earlier output.

| Tokens | ABBA stock first | ABBA candidate first | BAAB stock first | BAAB candidate first |
|---:|---:|---:|---:|---:|
| 2,048 | +0.184% | +0.361% | +1.111% | −0.638% |
| 8,192 | +0.051% | −0.213% | +0.041% | −0.112% |
| 9,729 | +4.466% | +4.791% | +4.905% | +4.648% |
| 32,768 | −0.218% | −0.030% | +0.239% | −0.126% |
| 65,536 | −0.003% | −0.142% | +0.267% | −0.146% |

The second table compares the same launch position across the two blocks. Each position has one stock and one candidate measurement.

| Tokens | First | Second | Third | Fourth |
|---:|---:|---:|---:|---:|
| 2,048 | −0.775% | +0.320% | +0.983% | +0.489% |
| 8,192 | −0.130% | +0.069% | −0.151% | −0.022% |
| 9,729 | +4.546% | +4.569% | +4.601% | +5.094% |
| 32,768 | −0.237% | −0.107% | +0.188% | +0.022% |
| 65,536 | −0.087% | −0.062% | +0.101% | +0.024% |

</details>

## Reproduce the work

The tested pair used a single DGX Spark GB10 (sm_121, 128 GB), Linux ARM64, driver 580.178.04, CUDA 13.0.88, Zig 0.17.0 and native 1.5.0. Run each build on its own with the same checkpoint and default clocks. The application clock was 2,418 MHz. We checked the active SM clocks separately. The two builds passed 275 build steps each. Their nine Qwen4 images matched byte for byte. A strict whole-file comparison failed on compiler metadata in nine other GPU images and Clef. All 173 CUDA code sections in those files matched, as did the Clef host instructions. The binaries have different hashes.

| Build | Git revision | Native executable SHA-256 |
|---|---|---|
| Stock | `2e93b2582163ac4fe348412ce6fbe1809a749171` | `ec164b55ffafdb836830bc21dd4abd4bcd82dbff99652c2657086102db862eb9` |
| Candidate | `1f8aac3ad5ef28d3e5f92c663e7c994961e5eb6c` | `0841f442302e1fba2fba976e5425b69d9ad5fa47f0bb2ac22c3612c6563e39a5` |

Use `Qwen/Qwen4-35B-A3B-FP8@4d35041fcd017a5608bd83bb65388757919d029c`. Build in separate checkouts with separate installation directories. Set `PREFIX`, `NVCC`, `MODEL` and an unused loopback `PORT` for the commands below. These are the single-stream chat settings. Set `URL` to the server's root URL for the clients. Use the stock checkout's tools for both builds.

```sh
zig build -j6 -Dgpu=spark -Dnvcc="$NVCC" -Doptimize=fast --prefix "$PREFIX" --summary all
TF_QWEN4_WIDE_PREFILL=1 "$PREFIX/native/bin/tensorfold-native" serve "$MODEL" \
  --backend cuda --host 127.0.0.1 --port "$PORT" --name packed-kv-study \
  --context 4096 --parallel 1 --no-drafts --prompt-cache-gib 0 --no-update-check
```

A is stock and B is the candidate. Each letter denotes a fresh process. Use the same device with no other GPU jobs. Record ownership, application clock, active SM frequency, temperature, clock events, memory pressure and successful cleanup. Reject unexpected clock events, sampling gaps over two seconds and cross-build differences above 1% in the corresponding active median SM clocks. Leave profiling off for timing.

### Cold chat

1. Use five ABBA blocks. For each server wait up to 12 seconds for 51°C or below and record the temperature reached. Render the three bodies from `evidence.json` at `/v1/chat/completions/render`. Check the length and digest of each returned `prompt_token_ids` array. Hash JSON using sorted keys, ASCII escapes, UTF-8, no extra spaces and no final newline.
2. Send the supplied 128-token warm-up to `/v1/completions` and exclude its timing. Send the ferry, workshop and libraries bodies to `/v1/chat/completions` in that order. Each asks for 64 output tokens. Record the client monotonic start immediately before the HTTP request. Use token stream version 1. Measure first committed token, first nonempty content and last nonempty content separately. Divide 63 by the interval between the first and last token events for decode rate.
3. Match all token IDs, zero cached tokens and the visible text digests. Hash comma-separated decimal token IDs without spaces and hash the concatenated UTF-8 text. The clock arrays record nanoseconds relative to the capture start, SM MHz, temperature in °C and the clock reason mask.
4. Within each block divide the difference in build means by the stock mean. A positive result means less time or a higher rate. Stock variation is the absolute difference between the stock runs divided by their mean. Take medians over the five blocks per prompt, then the median across prompts. Require at least 5% less time to the first committed token and an effect greater than stock variation. Each chat must beat the larger of 1% and its own median variation in at least four blocks. A regression of that size in four blocks on any measured metric fails the check.

### Correctness

`checks.json` retains one set of matching token IDs and hashes per paired response, with separate timing fields. It includes the synthetic request bodies keyed by request digest. Send bodies containing `messages` to the chat endpoint and token arrays to the completions endpoint. Use one process per suite and build. For diagnostics enable `TF_LANE_TRACE` to a fresh file. The trace is excluded from the timing runs.

- Serial runs cover four prompts, four seeded counterparts, five continuations and repeat samples. Cancel another ferry request after its first committed event by posting to `/v1/requests/{id}/cancel` on a second connection. Check the committed prefix, the retired request and a full retry on the same server.
- Set `--prompt-cache-gib 4` for reuse. Each triplet primes a prefix, resumes with the same salt and repeats with another salt. Require hit lengths of 40, 40, 40, 40 and 1,537 and zero on each changed salt.
- Set `--parallel 4` for concurrent replies. Compare eight solo requests with the two waves of four. For the separate embedded MTP suite, use one lane and omit `--no-drafts`. Send each plain and drafted pair consecutively.
- For the five long checks set context to 66,560. Copy `long_request` from `checks.json` and add `prompt` containing the first 2,048, 8,192, 9,729, 32,768 or 65,536 IDs from `request.prompt` in `cold.json`. Require two successive temperatures at or below 53°C before each input. Each response has eight tokens.

### Decode controls

Set `ARM` to `base` or `head`, and `OUT` to a fresh output file per invocation. Use one lane for the first command and four lanes for the second.

```sh
python3 tools/bench_openai.py "$URL" packed-kv-study --tokens 256 --reps 3 \
  --temperatures 0,1 --label "$ARM" --output "$OUT"
python3 tools/bench_concurrent.py "$URL" packed-kv-study --tokens 256 --reps 3 \
  --temperatures 0,1 --levels 1,4 --alone --serial --label "$ARM" --output "$OUT"
```

For the single-stream baseline, run A then B without a temperature match. For the matched blocks run ABBA then BAAB. First run a separate 2,048-token cold client as described below, then require two successive 54–55°C observations before launching the stock decode client. The client warms each case, then runs seeds 1234, 1235 and 1236. Preserve its unrounded median and two-decimal individual rates. Compare each adjacent pair in both orders. For the eight-start comparison divide the mean of the four candidate medians by the mean of the four stock medians. The stock range is the maximum minus minimum divided by the stock mean.

For four streams, use ABBA. The command alone runs the standard client. The measured run also wraps the client's `together` call. Pass single requests through unchanged. Repeat the first four-request batch once for conditioning before scoring. Require two successive 53–54°C readings before each scored quartet, with the latest no more than 0.5 seconds old at submission. Retain the solo and serial checks. Verify four-way overlap from the intervals in `four.json`. Each row gives submission, first output, last output and completion relative to the earliest submission. The first slot contains the matching length and output digests for each repetition. Divide 1,020 by the interval from earliest first output to latest last output for aggregate decode. Divide 1,024 by the full batch duration for elapsed rate. Use the median of three quartets for each case per server.

### Cold token arrays

Use one lane, context 66,560 and fresh KV on each request. Write each prefix of `cold.json` → `request.prompt` to its own file using Python’s default `json.dumps` without a trailing newline. Use the prefix length as `N` and the filename as `INPUT`.

```sh
python3 tools/bench_cache.py "$URL" packed-kv-study --tokens 64 --repeats 1 --streams 1 \
  --prompt-file "$INPUT" --expected-prompt-tokens "$N" --require-cold --output "$OUT"
```

Run ABBA then BAAB. On each fresh server first run a separate 8,192-token invocation for conditioning. Next run the five measured lengths in ascending order. Before each measured client require two consecutive 54–55°C readings. For 32,768 and 65,536 use a local copy of the stock client with 25 and 55 seconds of idle time respectively after each of the first two completed requests. Keep the first request unchanged. Require all three responses to complete with 64 tokens, no cache hits and the same output. Use only the first request’s `ttft_s`. This measures the first visible text or reasoning chunk. The chat metric uses a committed token event. Only 9,729 ends with a partial wide segment here, after four full 2,048-row segments. Compare the mean of the four first-request times on each build. Also report each block separately and compare the same positions across the two blocks. For the two longest inputs check the first request’s active clock median separately as well as the median for all three requests.

### Scope of the records

The comparisons check recorded inputs, outputs, rates and clocks. The server identity, successful native execution, telemetry and memory checks are author observations. No private machine logs, model weights or private golden hashes are included.

## Fixed upstream challenge

[The unmodified author recording](author-perf-receipt.json) is a diagnostic. Default verification failed. Both candidate rates exceeded the adjacent stock rates, but the mean increase of 0.329% fell short of 0.50%. The rates in ABBA order were 33.734, 33.872, 33.833 and 33.749 tokens/s. Stock variation under this verifier was 0.044%. The distinct-seed control changed the token digest. All four supported inputs matched on greedy or seeded output as applicable. Both servers skipped the unsupported logprobs case. The integrity-only check passed. There is no private golden-hash check or signature.

The four scored inputs have 35, 41, 48 and 59 tokens. None reaches a complete 128-row tile. The stock tool excludes time to first output from its score, so this control cannot measure the change above. The separate [cold-prompt guidance](https://github.com/ashhart/TensorFold/issues/6216#issuecomment-7402157716) calls for timing the affected workload on matched builds.

To check the saved diagnostic from the repository root, run the default verifier first. Expect a nonzero exit for the speed threshold. The second invocation checks integrity without requiring a speed gain.

```sh
FILE=docs/receipts/gb10-qwen4-gdn-qkv/author-perf-receipt.json
BASE=2e93b2582163ac4fe348412ce6fbe1809a749171
HEAD=1f8aac3ad5ef28d3e5f92c663e7c994961e5eb6c
python3 tools/perf_receipt.py verify "$FILE" --expect-base "$BASE" --expect-head "$HEAD"
python3 tools/perf_receipt.py verify "$FILE" --expect-base "$BASE" --expect-head "$HEAD" --allow-no-speedup
```

For a fresh run on the same source pair use the stock checkout, the two native executables and a new file for `OUT`. The launcher disables the prompt cache.

```sh
TF_QWEN4_WIDE_PREFILL=1 python3 tools/perf_receipt.py run \
  --base-bin "$BASE_BIN" --head-bin "$HEAD_BIN" --model "$MODEL" \
  --served-model packed-kv-study --chip gb10 \
  --checkpoint-id Qwen/Qwen4-35B-A3B-FP8@4d35041fcd017a5608bd83bb65388757919d029c \
  --base-sha "$BASE" --head-sha "$HEAD" \
  --claim "Qwen4 block-FP8 wide prompt dispatch on GB10 with packed GDN QKV" \
  --pack tools/receipt_prompts.json --pairs 1 \
  --serve-arg=--backend --serve-arg=cuda --serve-arg=--name --serve-arg=packed-kv-study \
  --serve-arg=--context --serve-arg=4096 --serve-arg=--parallel --serve-arg=1 \
  --serve-arg=--no-drafts --serve-arg=--no-update-check --out "$OUT"
```
