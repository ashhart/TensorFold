# Multi-Turn Coding-Agent Trace Benchmark (`v1.5.0`)

[`tools/bench_agent_traces.py`](../tools/bench_agent_traces.py) replays deterministic multi-turn coding-agent sessions (48 turns by default, with tool-call interleaving and immutable shared prefixes) against any live OpenAI-compatible TensorFold server and emits a privacy-checked JSON and Markdown receipt.

Every metric in the emitted receipt is measured live during the run against the local TensorFold endpoint. No static numbers or external comparisons are embedded.

## Quick start (built-in 48-turn coding-agent trace)

Start a TensorFold server, then replay the 48-turn coding-agent trace with greedy repeat exactness verification:

```bash
python3 tools/bench_agent_traces.py \
  --url http://127.0.0.1:8080 \
  --model served \
  --turns 48 \
  --verify-repeat \
  --out-dir ./agent-trace-receipt-out \
  --rev v1.5.0
```

Add `--check-session-freeze` (and optionally `--resume-url http://127.0.0.1:8081` pointing to a restarted server) to also run a turn-boundary `/v1/sessions/freeze` -> `/v1/sessions/thaw` parity check and verify greedy token-hash invariance across restart boundaries.

## Replaying custom JSONL traces

Supply `--trace-file path/to/trace.jsonl` with one JSON object per line:

```json
{"type": "session", "system": "Deterministic coding agent system prompt.", "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]}
{"turn": 1, "user": "Inspect the KV cache bounds in module 01.", "expect_tool_call": true, "max_tokens": 64}
{"turn": 2, "user": "Summarize the audit before pausing.", "expect_tool_call": false, "pause_boundary": true}
```

Each turn line accepts either incremental fields (`user`, optional `tool_results`) appended onto the session history or an explicit `messages` list, plus optional `tools`, `max_tokens`, `expect_tool_call`, and `pause_boundary`.

## Measured metrics & fail-closed guarantees

- **Per-turn TTFT & warm speedup:** Records Turn-1 cold TTFT alongside warm Turn `2..N` p50/p95/mean TTFT from real SSE stream delivery.
- **Prefix reuse ratio:** Computes `cached_tokens / prompt_tokens` per turn, overall, and across warm turns `2..N`, failing closed if `cached_tokens > prompt_tokens`.
- **Decode throughput & session wall time:** Measures streaming decode tok/s from observed first-to-last token delivery span and full end-to-end session wall time.
- **Tool-call structural integrity (0 silent drops):** Validates every returned `tool_calls` entry (`id`, `type`, declared `function.name`, strict JSON object `arguments`) and fails closed on silent drops (`expect_tool_call: true` or `finish_reason: "tool_calls"` with 0 tool calls).
- **Greedy token-hash invariance:** Computes per-turn SHA-256 witnesses over `token_ids` (or canonical output when token IDs are unavailable) and fails closed on any turn divergence under `--verify-repeat` or `--resume-url`.
- **Public privacy hygiene:** Sends `X-TensorFold-Session-Id` directly over loopback bypassing ambient `HTTP_PROXY`, refuses HTTP redirects, redacts opt-in Bearer keys (`--api-key-env`), cleans up temporary `.tfsnap` files unconditionally, and fails closed if any local home path, non-loopback IPv4 address, or non-finite JSON value appears in `agent-trace-receipt.json` or `agent-trace-receipt.md`.

## Related documentation

- [Reproducible Benchmarks (`tensorfold bench`)](benchmarks/README.md): standard prefill, decode, concurrency, and cache benchmarks.
- [Agent Hibernation (`tensorfold session`)](agent-hibernation.md): `.tfsnap` freeze/thaw CLI and HTTP `/v1/sessions/*` endpoints.
- [Claude Code](claude-code.md): connecting coding-agent clients with cacheable prefixes.
