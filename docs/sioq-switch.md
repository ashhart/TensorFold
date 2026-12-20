# SiOQ-Switch server extension

SiOQ-Switch extends `--allow-switch` with an opt-in, default-off single-slot multi-model scheduler for `.sioq`
checkpoints and bounded read-ahead prefetching. When `TF_SIOQ_SWITCH` is unset or `0`, the scheduler stays off and
`model_switch*` keeps `main`'s existing behavior unchanged.

## Environment variables

The setting is validated through `zig/src/platform/environment_sioq_rules.zig` (scope `.model_switch`). Malformed
values are refused by name.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TF_SIOQ_SWITCH` | `0` | Set `1` with `--allow-switch` to activate the SiOQ-Switch scheduler when the startup model and at least one allowlisted target are `.sioq` containers. |

## HTTP routes and scopes

All `/v1/sioq/switch/*` and `/v1/switch/prefetch` routes enforce `--api-key` / `--api-key-file` scopes
([`auth_scope.zig`](../zig/src/server/auth_scope.zig)) and keyless loopback-only checks
([`keyless_local.zig`](../zig/src/server/keyless_local.zig)).

| Method & Route | Key Scope | Keyless Policy | Purpose |
| --- | --- | --- | --- |
| `GET /v1/sioq/switch/cost` | `[read]`, `[admin]`, or unscoped | Allowed | Zero-side-effect routing quote with resident model, queue depth, switch ETA, and epoch. |
| `GET /v1/sioq/switch/stats` | `[read]`, `[admin]`, or unscoped | Allowed | Scheduler counters and circular ring buffer of recent switches. |
| `POST /v1/switch/prefetch` | Explicit `[switch]` or `[admin]` | Loopback only | Bounded background read-ahead over allowlisted `.sioq` shards (active only when scheduler is enabled). |
| `POST /v1/sioq/switch/config` | Explicit `[switch]` or `[admin]` | Loopback only | Update scheduler policy (`bw_umb`, `sticky`, `fifo`), dwell multiplier `kappa`, `fail_fast_503`, `evict_ratio_guard`, or pin. |

## Behavior and invariants

- While the scheduler is active, manual `POST /v1/switch` is refused with HTTP `409` (`scheduler_active`).
- `/v1/messages/count_tokens` bypasses the scheduler and uses the standard route handler.
- `POST /v1/responses` requests with `"background": true` are refused with HTTP `400` (`param: "background"`) while
  the scheduler is active so execution lanes are never released early.
- `POST /v1/switch/prefetch` resolves targets through `model_switch_stage.candidate`, checks absolute paths before
  opening directories, and joins its worker thread on scheduler shutdown.
- After a post-unload switch failure, `current_idx` clears to `null`, queued waiters for the failed target are woken
  with `503`, and inference requests do not spin waiting on `.switching`.
- All policies (`bw_umb`, `sticky`, `fifo`) honor `pin_model`, and queued waiters expire with `503`
  (`wait_deadline_exceeded`) once their SLA deadline passes.
- `GET /v1/models` duplicates scheduler model IDs under the scheduler lock and includes startup `--name` / `--alias` IDs.
- Unset `TF_SIOQ_SWITCH` leaves `srv.switch_sched` null, keeps `POST /v1/switch/prefetch` returning `404`, and preserves
  every existing route and wire format unchanged.
