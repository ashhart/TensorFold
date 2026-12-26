# Reproducible Benchmarks (`tensorfold bench`)

`tensorfold bench` is TensorFold's one-command, reproducible serving benchmark and SHA-256 bit-exactness witness CLI. It measures real OpenAI-compatible serving workloads against any running TensorFold server and emits both a canonical JSON receipt (compatible with TensorFold Web's standalone HTML report generator) and a clean Markdown table that anyone can reproduce with one command.

> **Publication Policy:** Public TensorFold benchmark docs and proof pages publish **only TensorFold's own reproducible, hardware-matched, SHA-256 bit-exact verified measurements** for the current release. Every published row must include its exact command line, TensorFold version/commit, model revision, precision, hardware metadata, error count, and `token_sha256` witness. Never include unverified estimates, omitted failures, or competitor speed claims.

## Quick Start

Start a TensorFold server, then run the full standardized suite against it:

```sh
tensorfold bench --url http://127.0.0.1:8080 \
  --suite standard \
  --prompt-tokens 512,2048,8192 \
  --concurrency 1,4,16 \
  --max-tokens 128 \
  --out bench-result.json \
  --markdown bench-table.md
```

If `--model` is omitted, `tensorfold bench` discovers the served model automatically from `GET /health` (with fallback to `GET /v1/models` for authenticated servers) and enriches hardware, model revision, and peak memory metadata from `/health` and `/v1/benchmark/manifest`.

### Focused Suites & Cross-Endpoint Exactness Parity

```sh
# Cold prefill sweep only (pp512, pp2048, pp8192)
tensorfold bench --url http://127.0.0.1:8080 --suite prefill --prompt-tokens 512,2048,8192 --out prefill.json

# Sustained single-stream decode only (tg128)
tensorfold bench --url http://127.0.0.1:8080 --suite decode --max-tokens 128 --out decode.json

# Concurrent multi-stream throughput scaling only
tensorfold bench --url http://127.0.0.1:8080 --suite concurrency --concurrency 1,4,16 --max-tokens 128 --out load.json

# Multi-turn prefix-cache reuse (cold vs warm TTFT + exact token parity)
tensorfold bench --url http://127.0.0.1:8080 --suite cache --out cache.json

# Bit-exactness witness comparing two servers (e.g., reference vs optimized build)
tensorfold bench --url http://127.0.0.1:8080 \
  --compare-url http://127.0.0.1:8081 \
  --suite exactness \
  --out exactness.json

# Authenticated server (key is read from file and never echoed to JSON, Markdown, or logs)
tensorfold bench --url http://127.0.0.1:8080 --api-key-file /path/to/key.txt --out bench-result.json
```

For single-stream community leaderboard submissions (`community-v2`), see [Community benchmarks](../community-benchmarks.md) (`tensorfold benchmark`). For standalone tamper-evident exactness seals, see `tensorfold verify --help`.

For multi-turn coding-agent session replay (48+ turns, warm prefix reuse, tool-call integrity, and turn-boundary freeze/resume parity), see [Multi-Turn Coding-Agent Trace Benchmark](../agent-trace-benchmark.md) (`tools/bench_agent_traces.py`).

For assembling a deterministic, TensorFold-only v1.5.0 public proof report from verified local receipts, see [TensorFold v1.5.0 reproducible proof report](../v150-proof-report.md) (`tools/v150_proof_report.py`).

## Standardized Methodology (`tensorfold-bench-suite-v1`)

Every run binds its suite specification, seed (`--seed 20261220` by default), prompt sizes, concurrency levels, and output budget into a deterministic `suite_sha256` digest. Only compare receipts that share the same `suite_sha256`, model revision, precision, and hardware profile.

1. **Cold Prefill (`prefill`):**
   - Generates fixed-seed structured prompts scaled to each requested `--prompt-tokens` target (`pp512`, `pp2048`, `pp8192`).
   - Sends streaming `/v1/chat/completions` (`temperature=0`, `enable_thinking=false`) with a run-scoped cold `cache_salt` (automatically falling back and noting if the endpoint does not support `cache_salt`).
   - Computes `uncached_prompt_tokens = prompt_tokens - cached_tokens` and reports `ttft_ms`, `prefill_ms`, `prefill_tok_s`, and `timing_source` (`server` when `prefill_seconds` is reported by the engine, otherwise `client_ttft`).
2. **Sustained Single-Stream Decode (`decode`):**
   - Runs a fixed deterministic prompt (`tg128` by default, `ignore_eos=true`, `temperature=0`, `return_token_ids=true`).
   - Records client stream delivery `decode_tok_s` (`(completion_tokens - 1) / decode_span_s`), optional `server_decode_tok_s`, `ttft_ms`, inter-token latency `itl_p50_ms` / `itl_p95_ms` / `itl_mean_ms`, speculative acceptance counters when active, and `token_sha256`.
3. **Concurrent Multi-Stream Throughput (`concurrency`):**
   - For each level in `--concurrency` (default `1,4,16`), launches synchronized worker threads behind an atomic start barrier so every lane enters the server together.
   - Reports `requests_ok`, `requests_failed`, `retries`, `wall_ms`, `aggregate_tok_s`, median `per_stream_tok_s`, `ttft_p50_ms`, `ttft_p95_ms`, `e2e_p50_ms`, and `e2e_p95_ms`.
   - Failed or timed-out requests are always counted in `errors` and fail the receipt verdict (`verdict: "FAIL"`, exit code `1`).
4. **Multi-Turn Prefix-Cache Reuse (`cache`):**
   - Measures Turn 2 cold (`cache_cold` salt), primes the shared Turn 1 prefix (`cache_prime` under `cache_warm` salt), then measures Turn 2 warm (`cache_warm` salt) on the identical multi-turn message list.
   - Reports `cold_ttft_ms`, `warm_ttft_ms`, `ttft_speedup`, `cached_tokens`, `cache_hit_ratio`, and `token_parity`. Parity requires matching complete canonical token evidence, completion counts, token hashes and content hashes.
5. **Bit-Exactness Witness (`exactness`):**
   - Computes canonical `token_sha256` as SHA-256 over comma-joined decimal token IDs (identical to `tensorfold verify`) and cross-checks against any server-reported `token_sha256` / `token_sha` (failing closed on `TokenShaMismatch`).
   - **`repeat_parity`**: Runs two greedy requests (`draft=false`) and requires identical complete canonical token evidence, counts and content hashes.
   - **`draft_vs_plain_parity`**: Compares `draft=false` against `draft=true`. Any token divergence fails closed (`exact=false`, exit code `1`). Speculative speedup is reported only when the server confirms active drafting (`drafts: true` or `speculative.drafted > 0`).
   - **`compare_url_parity`** (optional `--compare-url`): Verifies identical `token_sha256` against a second reference endpoint.

Complete token-ID evidence must cover the positive reported completion count; a canonical server hash also requires a positive completion count. Content-only evidence never establishes token parity. Empty or unfinished responses and incomplete token-ID streams are refused.

When prompt usage is missing, prefill prompt counts and token throughput stay null; approximate prompt targets are never substituted. Installed RAM capacity remains machine metadata, while unmeasured system peak and sample count stay null. A decode row has null comparison fields unless that response was compared with its own baseline; separate exactness prompts do not qualify it. Focused runs without parity report exactness as unavailable.

When decode timing is unavailable, decode span/rate and ITL statistics remain null (unavailable in tables). A complete non-streamed reply, a single content delivery, or token IDs alone do not measure decode duration. A positive server decode metric can supply duration/rate; it cannot supply client inter-delivery percentiles. Percentiles require at least two observed gaps; the mean uses observed gaps only. Aggregate concurrency throughput uses measured wave wall time, while unavailable per-stream decode rates remain null.

## Security & Redaction Guarantees

- **URL validation:** Only explicit `http://` and `https://` URLs with no embedded userinfo (`user:pass@`), query string, fragment, or control characters are accepted. Redirects are never followed.
- **Bounded network I/O:** Per-request deadlines cover connect, send, headers, and streaming reads (`--timeout`, default `120s`, max `3600s`). Response bodies are strictly capped (256 KiB metadata, 8 MiB SSE stream, 4 KiB error/key files).
- **Publication redaction:** API keys are loaded from `--api-key-file` (or `TENSORFOLD_API_KEY`) and are never echoed to stdout, stderr, JSON, or Markdown. Reproducible command lines redact key file paths to `<redacted>`, and every receipt renderer scrubs active key strings in server metadata and commands. Publication strings also sanitize local paths, URL userinfo/query fragments and credential labels even with no configured key. Raw request identifiers remain available internally. Raw command arguments are scrubbed before shell quoting; placeholders in shared commands need local values supplied before replay. HTTP error details scrub before display truncation, replacing active key strings with `[REDACTED]`.
- **Origin-scoped auth:** `--api-key-file` is never sent to `--compare-url`; pass `--compare-api-key-file` explicitly if the comparison endpoint requires its own key.

## JSON Schema & TensorFold Web Compatibility

`tensorfold bench --out bench-result.json` emits a `tensorfold-bench-v1` document (`schema_version: 1`, `kind: "tensorfold-bench-v1"`) containing:

- `tensorfold_version`, `suite`, `suite_sha256`, `seed`, `command`
- `target`: `/health` + `/v1/benchmark/manifest` metadata (`model`, `version`, `backend`, `device`, `max_batch_size`, `peak_memory_bytes`, `revision`, `config_sha256`, `quantization`, `cpu_model`, `gpu_name`, `gpu_count`, `system_memory_bytes`)
- `prefill`, `decode`, `concurrency`, `cache`, `exactness`, `errors`, `token_sha256`, `exact`, `verdict`
- TensorFold Web report fields (`id`, `created`, `finished`, `mode`, `status`, `model`, `engine`, `protocol`, `machine`, `memory`, `summary`, `results`, `notes`), so any saved receipt renders directly through `tensorfold_web.report.html_report(...)` without conversion:

```sh
python3 -c '
import json
from pathlib import Path
from tensorfold_web import report
doc = json.loads(Path("bench-result.json").read_text())
Path("bench-report.html").write_text(report.html_report(doc))
'
```

## Public Proof Page Specification (`tensorfold.dev/benchmarks`)

Verified current-release hardware tables on `tensorfold.dev/benchmarks` display only runs backed by a `tensorfold-bench-v1` JSON receipt meeting every gate below:

| Gate | Requirement |
| :--- | :--- |
| Version lock | `tensorfold_version` and `target.version` match the current release tag and commit SHA |
| Model lock | Public Hugging Face repo ID with pinned `target.revision` and `target.config_sha256` |
| Hardware lock | Populated `target.backend`, `target.device` / `target.gpu_name`, and `target.peak_memory_bytes` |
| Zero errors | `errors == 0` and `verdict == "PASS"` across every enabled case |
| Bit-exactness | `exact == true` with non-empty 64-char `token_sha256` witness |
| Reproducibility | Exact redacted `command` and `suite_sha256` published alongside every row |

### How Contributors Submit Current-Release Hardware Tables

1. Run the current release of `tensorfold serve` on a public checkpoint with documented flags.
2. Execute `tensorfold bench --url http://127.0.0.1:8080 --suite standard --out bench-result.json --markdown bench-table.md`.
3. Verify `verdict` is `"PASS"`, `exact` is `true`, and `errors` is `0`.
4. Inspect `bench-result.json` and `bench-table.md` to confirm zero local paths, hostnames, or secrets appear.
5. Open a PR attaching the `bench-result.json` receipt and updating the verified table for the matching release tag.

### Current-Release Verified Hardware Table Template

> No unverified numbers are pre-filled below. Populate rows only from signed-off current-release `tensorfold bench --suite standard` JSON receipts.

| Release | Commit | Hardware | Backend | Model (Revision) | Precision | `pp512` (tok/s) | `pp2048` (tok/s) | `pp8192` (tok/s) | `tg128` (tok/s) | Conc `c=4` (agg tok/s) | Conc `c=16` (agg tok/s) | Cache Speedup | Plain vs Spec | Peak Mem (GiB) | `token_sha256` |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
