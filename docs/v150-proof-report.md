# TensorFold v1.5.0 reproducible proof report

[`tools/v150_proof_report.py`](../tools/v150_proof_report.py) builds a deterministic, TensorFold-only Markdown report and canonical JSON summary from local TensorFold JSON receipts. Every published number traces to an input file SHA-256 digest, and omitted inputs appear explicitly as `NOT_SUPPLIED`.

## Proof dimensions

The report records five core v1.5.0 proof dimensions and an optional multi-turn agent trace summary:

1. Fresh vs resumed exact hash: from `--session-proof`, `--agent-trace` (`summary.freeze_resume`), or `--first-run` (`checks.freeze_thaw`).
2. Drafted vs plain parity: from `--parity` or `--session-proof` (`drafted_vs_plain`).
3. Concurrent vs solo exactness: from `--parity` or `--session-proof` (`concurrent_vs_solo`, requiring `concurrency >= 2`).
4. Energy per completed task: from `--energy`, or verified energy telemetry in `--session-proof` or `--first-run`.
5. Cold install to first token: from `--first-run` (`first-run-receipt.json` emitted by [`tools/first_run_check.py`](../tools/first_run_check.py)).
6. Multi-turn agent trace: from `--agent-trace` (`agent-trace-receipt.json` emitted by [`tools/bench_agent_traces.py`](../tools/bench_agent_traces.py)).

## Usage

Render a Markdown report to disk and a canonical JSON summary alongside it:

```bash
python3 tools/v150_proof_report.py \
  --first-run out/first-run/first-run-receipt.json \
  --agent-trace out/trace/agent-trace-receipt.json \
  --session-proof out/state-proof/proof-bundle.json \
  --energy out/energy/energy-receipt.json \
  --out out/v150-proof-report.md \
  --json-out out/v150-proof-report.json
```

Print canonical JSON to stdout from a partial bundle:

```bash
python3 tools/v150_proof_report.py \
  --first-run out/first-run/first-run-receipt.json \
  --json
```

Partial bundles succeed only for the receipts you supply. Any missing proof dimension prints `NOT_SUPPLIED` in both Markdown and JSON instead of filling in placeholder numbers.

## Fail-closed checks

`tools/v150_proof_report.py` exits with status `1` and writes no report when any of the following conditions occurs:

- No receipt path is passed, a path is missing, or a file is not valid UTF-8 JSON with unique keys and nesting depth `<= 32`.
- Any supplied receipt omits `model` or `commit_sha` / `code_rev`, or carries a `status` or `verdict` other than `PASS`.
- Any exactness flag (`exact_match`, `exact`, `all_exact_match`, `parity_match`, `ed25519_verified`, `within_ten_min_budget`) is not `true`, or any paired hash (`control_hash` vs `continuation_hash`, `fresh_hash` vs `resumed_hash`, `plain_hash` vs `drafted_hash`, `solo_hash` vs `concurrent_hash`) differs.
- Any timing, rate, memory, or energy field contains `NaN`, `Inf`, a boolean, or a negative value, or `joules_per_task` disagrees with `total_joules / completed_tasks`.
- Any input string or rendered output names an external inference engine, a local home directory path, or a non-loopback IPv4 address.

## Output provenance

Both output formats record `inputs_sha256` (the SHA-256 of the sorted `(role, sha256)` manifest across all supplied receipt files) and a per-receipt table listing role, filename, model, commit, and 64-character SHA-256 digest. Re-running the tool on the same receipt files produces byte-for-byte identical Markdown and JSON across Linux, macOS, and Windows.

Related tools and guides:

- [First-10-minute local readiness self-check](first-run-check.md)
- [Multi-turn coding-agent trace benchmark](agent-trace-benchmark.md)
- [Reproducible benchmarks (`tensorfold bench`)](benchmarks/README.md)
