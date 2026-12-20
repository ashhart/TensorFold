# Fail-Closed Auth Scope & Benchmark Evidence Verification (AnTT + Rattle)

Machine-checked formal specification and executable Rattle-ARM64 verifier for TensorFold's fail-closed security and evidence boundaries:

- `zig/src/server/auth_scope.zig`: 5-bit `Scopes` bitmask route gating (`allows`), explicit switch authorization (`maySwitch`), WebSocket upgrade gating (`allowsUpgrade`), stateless/confidential Responses enforcement (`responseDenial`), and read-scoped execution witness gating (`witnessDenial`).
- `tools/bench_evidence.py`: fail-closed `cache_state` classification (`"unverified"`, `"cold"`, `"reused"`) and JSON nesting depth guard.

## Proved Theorems (AnTT, dual kernel, 0 axioms)

### `src/AuthScope.antt` (8 theorems)

1. `empty_scope_default_deny`: the empty scope mask (`0`) denies every method (`< 5`) on every route class (`< 8`).
2. `unscoped_full_cannot_switch`: unscoped `full` (`admin=true, listed=false`) can never switch on any method.
3. `unlisted_never_switches`: across all 32 5-bit scope masks, any unlisted key (`listed=false`) is denied switching.
4. `switch_only_isolated`: `[switch]`-only keys (`mask=24`) reach only `POST /v1/switch` and cannot open WebSocket upgrades.
5. `read_only_no_writes`: `[read]`-only keys (`mask=18`) cannot `POST`, `DELETE`, or `PUT` on any route class, nor upgrade WebSockets.
6. `infer_only_non_escalation`: `[inference]`-only keys (`mask=17`) cannot read telemetry, `DELETE` image jobs, switch models, reach private routes, or request `execution_witness`.
7. `confidential_dominates_all_masks`: across all 32 scope masks (including `admin`), `--confidential` denies stateful Responses (both `previous_response_id` and missing/`true` `store`).
8. `non_admin_requires_stateless`: across all 32 scope masks, non-admin keys are denied stateful Responses.

### `src/BenchEvidence.antt` (7 theorems)

1. `incomplete_is_unverified`: incomplete streams are unconditionally `"unverified"` (`0`).
2. `missing_prompt_is_unverified`: missing `prompt_tokens` is unconditionally `"unverified"` (`0`).
3. `missing_cached_is_unverified`: missing `cached_tokens` is unconditionally `"unverified"` (`0`).
4. `cached_gt_prompt_is_unverified`: impossible `cached_tokens > prompt_tokens` is unconditionally `"unverified"` (`0`), never `"reused"`.
5. `cold_sound`: `"cold"` (`1`) implies complete stream, both counts present, and `cached_tokens == 0`.
6. `reused_sound`: `"reused"` (`2`) implies complete stream, both counts present, and `0 < cached_tokens <= prompt_tokens`.
7. `depth_over_limit_rejected`: JSON depth strictly greater than the configured limit is always rejected.

## Verification

- Always-on CI (no extra tools required):
  - `python3 -m unittest tools/tests/test_formal_fail_closed.py -v`
  - `zig build -Dfixed-cpu test-server-security`
- Optional full replay with local AnTT + Rattle-ARM64 binaries:
  - Set `ANTT_BIN`, `ANTT_CORE_BIN`, `ANTT_STD`, and `RATTLE_VALIDATE` when invoking `tools/tests/test_formal_fail_closed.py`.
