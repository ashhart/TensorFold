# First-10-Minute Local Agent Telemetry Spec & Self-Check (`tools/first_run_check.py`)

[`tools/first_run_check.py`](../tools/first_run_check.py) is a 100% opt-in, local-only readiness diagnostic that verifies clean install to first successful multi-turn coding-agent session within a 10-minute (`600 s`) budget and emits a privacy-checked JSON and Markdown receipt.

## Local Agent Telemetry Spec (Zero-Phone-Home)

TensorFold ships with **zero background telemetry** and **zero phone-home beacons**. Adoption and onboarding quality are verified strictly on the local machine when the operator invokes `tools/first_run_check.py`:

- **Loopback-only by default:** `--url` and `--resume-url` fail closed on non-loopback hosts unless `--allow-remote` is explicitly passed.
- **No ambient proxy capture on loopback:** Local checks bypass `HTTP_PROXY`, `HTTPS_PROXY`, and `ALL_PROXY`.
- **No cross-origin credential leakage:** HTTP redirects (`3xx`) are unconditionally refused, and Bearer keys (`--api-key-env`) are only reused across URLs that share both `scheme` and `hostname`.
- **Strict public receipt hygiene:** Before printing or writing `first-run-receipt.json` and `first-run-receipt.md`, the tool redacts configured API keys and fails closed if any POSIX/Windows home path, non-loopback IPv4 address, API secret, or non-finite (`NaN`/`Inf`) JSON value appears.
- **TensorFold-only live measurements:** Every number in the receipt is measured live against the local binary or endpoint; no static numbers or external comparisons are embedded.

## Quick start

Verify a local TensorFold binary (`--version` cold startup latency) and a running loopback server together:

```bash
python3 tools/first_run_check.py \
  --binary zig-out/bin/tensorfold \
  --url http://127.0.0.1:8080 \
  --out-dir ./first-run-receipt-out \
  --rev v1.5.0
```

You can also run binary-only (`--binary zig-out/bin/tensorfold`), server-only (`--url http://127.0.0.1:8080`), pass an opt-in Bearer key (`--api-key-env TENSORFOLD_API_KEY`), enforce a minimum Turn-2 prefix reuse ratio (`--min-prefix-reuse 0.5`), or add `--check-session-freeze` (with optional `--resume-url http://127.0.0.1:8081`) to verify turn-boundary `.tfsnap` freeze/thaw parity.

## Verified stages & fail-closed guarantees

| Stage | Endpoint / Command | Verified Contract |
| --- | --- | --- |
| Binary startup | `<binary> --version` | Executable exists, exits `0`, prints non-empty version string, records `cold_startup_ms` (basename only in receipt). |
| Health ready | `GET /health` | HTTP `200`, `status == "ok"`, `warming != true`, records `latency_ms`. |
| Model discovery | `GET /v1/models` | HTTP `200`, non-empty `data[].id`; selects `--model` (or first served id) and fails closed if absent. |
| 2-turn coding agent | `POST /v1/chat/completions` | Turn 1 verifies structural `tool_calls` integrity (`0` silent drops, valid JSON object arguments); Turn 2 measures `cached_tokens / prompt_tokens` warm prefix reuse and `tensorfold` runtime `token_ids` / `token_sha256` witnesses. |
| Memory & energy read | `GET /memory` | Reads finite non-negative `device` VRAM, `process` footprint, `context_window`, and optional `energy` counters without guessing omitted scopes. |
| `.tfsnap` parity (opt-in) | `POST /v1/sessions/{control,freeze,thaw}` | Verifies `exact_match == true`, `continuation_hash`, and `receipt.state_hash` parity with `SIGTERM`-safe temporary `.tfsnap` cleanup. |
| 10-minute budget | End-to-end wall clock | Records `total_wall_ms` and `within_ten_min_budget` and fails closed if `--budget-seconds` (default `600.0`) is exceeded. |

## Related documentation

- [Quickstart](quickstart.md): install TensorFold, start a local server, and wire a coding agent.
- [Agent Hibernation (`tensorfold session`)](agent-hibernation.md): `.tfsnap` freeze/thaw CLI and HTTP `/v1/sessions/*` endpoints.
- [Reproducible Benchmarks (`tensorfold bench`)](benchmarks/README.md): standardized prefill, decode, and cache benchmark suites.
