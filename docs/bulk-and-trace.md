# Bulk requests and arrival-trace qualification

These standard-library Python clients call an existing HTTP server. They do not run inference, create a native
server-side Batch API, or change TensorFold's scheduler. Use Python 3.11 or newer. The input format is one OpenAI
batch-style object per line, with exactly `custom_id`, `method`, `url` and `body`:

```json
{"custom_id":"example-1","method":"POST","url":"/v1/chat/completions","body":{"model":"local-model","messages":[{"role":"user","content":"Explain a stable merge sort."}],"temperature":0,"max_tokens":128}}
```

The model name belongs to the selected server. All requests use the single origin on the command line. Item paths
cannot select another host, carry a query or escape the supported inference routes. HTTP and HTTPS are supported;
HTTP carries requests and credentials in plaintext, so use it only on a trusted transport such as loopback.

## Execute a bounded bulk workload

```sh
python3 tools/bulk_openai.py http://127.0.0.1:8080 requests.jsonl results.jsonl \
  --concurrency 4 --timeout 120
```

Use `--api-key-env TF_BENCH_KEY` to read a credential from that environment variable. Credentials are never accepted
in a URL or copied into request metadata. Explicit output bodies are retained, with the selected credential
redacted from returned payloads. If redaction makes dictionary keys collide, numeric suffixes retain every entry
without restoring the credential text. Treat input and result files as sensitive application data.

Supported paths are `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank`,
`/v2/rerank`, `/v1/score` and `/v1/decisions`. Responses must be foreground, nonstreamed responses. These paths are
not a promise that the selected model supports every operation; unsupported operations remain recorded failures.

Before dispatch, every row is checked for valid JSON/envelope fields, IDs, supported paths, a required model and
the bounds below, then copied into a temporary SQLite plan. Endpoint-specific request-body validation remains
the selected server's responsibility. Limits are
100,000 rows, 512 MiB input, 1 MiB per line, 256 UTF-8 bytes per `custom_id`, and 64 nested JSON levels. IDs must be
unique. Duplicate JSON keys, non-finite numbers, invalid UTF-8, unpaired surrogates and unsupported paths are refused.
The input cannot be changed during this preflight. The temporary plan is removed when the client ends.

The default response bound is 2 MiB per request; `--max-response-bytes` changes it, up to 64 MiB. The client does
not follow redirects, inherit HTTP proxies, decompress responses or automatically retry. DNS resolution is pinned
for the run and has a bounded wait. Each request has an absolute deadline, including slow response bodies.
Cancellation closes active connections. HTTPS keeps certificate and hostname verification enabled.

At most `--concurrency` requests and results are outstanding (1 through 64). Results are committed in input order,
even if later requests finish first. A slow first row therefore limits further dispatch; this is intentional
backpressure for bulk execution. Every complete result is flushed and fsynced before it becomes resumable.

## Resume and failures

```sh
python3 tools/bulk_openai.py http://127.0.0.1:8080 requests.jsonl results.jsonl --resume
```

Resume checks the entire committed prefix before starting HTTP work. It checks each record's integrity checksum,
row index, original input-line hash, whole-input hash, canonical origin and salted credential binding. Changing
whitespace in the input changes its identity. The output is exclusively locked; existing files are never replaced,
and input/output aliases and symlink result files are refused.

A torn final record is refused unless `--resume --repair-tail` explicitly permits truncating only that incomplete
last line. Any preceding corrupt or mismatched record still refuses the run. Complete HTTP errors and transport
failures stay committed and are not retried. Failure classification uses the unredacted response and is stored as
a checksummed `_failed` boolean; resume uses that outcome even when redaction changed a returned `error` key.
To retry failures, deliberately create a new input and result file.

There is no server idempotency guarantee. If a process stops after the server executes a request but before the
result is committed, resuming can execute that uncommitted request again. Do not use this client to repeat
non-idempotent tool actions without their own idempotency contract. Integrity hashes detect accidental edits;
they are not signatures against an adversary who can rewrite the file and recompute them.

Exit codes: 0 means all committed results succeeded, 1 means one or more recorded requests failed, 2 means input,
output, configuration or transport setup was refused, and 130 means interruption. On interruption, only the
committed prefix is resumable. DNS failures before dispatch leave an empty output that can be resumed.

## Offer a reproducible arrival trace

Prepare an identity declaration. Use immutable checkpoint/tokenizer revisions and precise hardware and precision
names; the client records your declaration and does not attest that the server actually loaded those artifacts.

```json
{"checkpoint":"model@immutable-revision","tokenizer":"tokenizer@immutable-revision","template":"sha256:template-digest","precision":"checkpoint-affine4-g64-bf16","hardware":"specific-machine-and-gpu","ranks":1,"engine":"tensorfold","revision":"tested-commit"}
```

```sh
python3 tools/bench_trace.py http://127.0.0.1:8080 requests.jsonl trace.json \
  --identity identity.json --arrival poisson --rate 2 --seed 41 --max-inflight 8 \
  --ttft-ms 1000 --tpot-ms 50 --e2e-ms 10000
```

Trace inputs use chat or completions, one choice and one prompt per request. The client enables streaming and asks
for final usage. It does not turn on `ignore_eos`, disable thinking, switch drafts, change seeds or silently modify
other request settings. Put every desired setting in the input. Semantic content, reasoning and tool-name/argument
fragments count as output; headers, keepalives, progress and usage-only events do not.

`fixed` offers arrivals `i / rate`; `poisson` uses seeded exponential intervals and starts at zero. `explicit` takes
`--arrivals offsets.json`, an array of seconds with one entry per input row. Offsets must be ordered, nonnegative,
finite and within 24 hours. The entire realized schedule and its fingerprint are retained.

A request offered while all slots are occupied is recorded as `client_overload`. It is never queued to make the
load look easier. Dispatch lag is measured. Latency SLOs use the scheduled arrival as the start, including client
lag. The overall measurement includes draining the last requests, rather than ending at the last offered arrival.
Interrupted runs retain the planned schedule, including future `not_dispatched` rows, but receive no qualified
throughput/goodput rate. Their `offered` count describes the full planned schedule, not only reached arrivals.

All supplied SLO thresholds must pass for the same request. Unknown usage, missing output, malformed streams,
missing finish reasons, HTTP errors and overloads fail qualification and stay in the denominator. The report shows
observed successful latency percentiles with their sample counts, offered requests, unverified/failing requests,
SLO fraction, request goodput and output-token goodput. The exit code records execution failures, not a deployment
SLO acceptance decision; read `slo_fraction` to evaluate your chosen threshold.

TTFT is the first semantic output event's client arrival. TPOT is the first-to-last semantic output span divided
by the server's reported output tokens minus one. It is a client-observed mean estimate: semantic chunks can contain
several tokens or hide markup/EOS. A multi-token reply delivered as one output event has unknown TPOT and cannot
pass a TPOT SLO. Chunk counts are never substituted for token counts; these figures are not GPU iteration timings.

## Compare receipts without changing the workload

```sh
python3 tools/bench_trace_compare.py baseline.json candidate.json \
  --require-token-equality --output comparison.json
```

The comparison checks the retained summaries against the rows, and requires the same input bytes, realized
arrivals, client implementation hash, concurrency, deadline, output bound, SLO thresholds, checkpoint, tokenizer,
template, precision, hardware and rank count. Origins and declared engine/revision may differ. It refuses
interrupted runs. It reports complete token hashes as equal, different or unverified; `--require-token-equality`
requires complete replies with matching full hashes and matching positive token counts for every offered request.
If the hashes match but the counts disagree, the comparison marks that request unverified.

The default comparison reports rates even when token hashes are unavailable, with equality explicitly unverified.
A complete hash proves only the corresponding output identity. It does not prove semantic correctness, model
fidelity, equivalent cache warmth, statistical significance or server identity. Repeat and alternate matched runs;
retain actual load commands, checkpoint attestations, cache-state evidence, physical memory peaks and independent
quality checks beside the receipts. Use existing `conformance.py`, `bench_cache.py` and memory receipt tools for
those distinct gates. No performance win follows from the client tests in this source bundle.

## Validation

`python3 -m unittest discover -s tools/tests -p 'test_bulk_trace.py' -v` exercises strict input refusal, ordered
bounded dispatch, real loopback HTTP/SSE, redirects, HTTP/1.0 cancellation, slow-body deadlines, DNS waits,
resume integrity and identity, result-file locking, explicit tail repair, short-key redaction, deterministic
arrivals, overload accounting, joint SLOs, incomplete streams and comparison refusals. Existing benchmark tests
cover the original collector behavior; its new decoder argument defaults to the previous JSON decoder.
