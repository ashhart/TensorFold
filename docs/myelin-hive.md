# Myelin Hive

Myelin Hive is TensorFold's **100% opt-in**, **strict zero-logs** collective 0-ULP kernel schedule exchange. When one opted-in machine discovers a faster bit-exact kernel schedule for a given chip and quantization, other opted-in machines on the same chip can pull that declarative schedule descriptor, re-compile it locally, and activate it only after passing local **0-ULP bit-exact** and **A-B-B-A timing** verification.

## 100% Off by Default

Both **fetching** and **pushing** are completely off out of the box. TensorFold makes **zero** Myelin Hive network requests unless you explicitly opt in with `tensorfold settings`.

Hive traffic is also **hard-disabled** (forced to `off`, regardless of saved settings) whenever:

- `tensorfold serve` runs with `--confidential`, or
- `HF_HUB_OFFLINE` is set to a truthy value (for example `HF_HUB_OFFLINE=1`).

Settings live in `$XDG_CONFIG_HOME/tensorfold/settings.json` (or `~/.config/tensorfold/settings.json`) with owner-only permissions (`0700` directory, `0600` file on POSIX), atomic writes, symlink refusal, and a 16 KiB cap. Any missing, malformed, oversized, or symlinked settings file fails closed to `off`.

## Strict Zero-Logs Privacy Contract

Myelin Hive retains **no logs**:

- **Never logged or stored:** IP addresses, HTTP request logs, `User-Agent` strings, cookies, referers, hostnames, accounts, prompts, model names, file paths, or weights.
- **Only stored fields:** chip SKU (`chip_sku`), quantization identifier (`quantization`), codegen revision (`codegen_rev`), anonymous op kind (`op_kind`), shape key (`shape_key`), declarative integer/boolean `schedule_dna` parameters, measured microsecond timings, 0-ULP witness digest, and quorum confirmation counts.
- **Transport hardening:** outbound Hive requests enforce direct HTTPS, omit `User-Agent`, cookies, referers, and authorization headers, refuse HTTP redirects, enforce bounded timeouts, and cap manifest responses at 512 KiB.

## Zero Untrusted GPU Code & Local 0-ULP Verification

Myelin Hive **never** distributes raw Metal, CUDA, HIP, or PTX source code.

1. **Declarative parameters only:** `schedule_dna` accepts only a strict allowlist of bounded integers, booleans, and epilogue enum tags (`template_id`, tile sizes, warps/simdgroups, unroll, vector width, pipeline stages, swizzle, and epilogue tag). Extra fields or free-form strings are rejected.
2. **Ed25519 manifest signatures & anti-rollback:** Every chip manifest is signed with Ed25519 over canonical sorted-key JSON (`tensorfold.myelin.hive.v1`). Clients verify signatures against the pinned `tensorfold.dev` 32-byte Ed25519 public key (`e6392310476288f450e2072ae7ba9b725a62ca54e93831211264db2b204fa11e`), refuse `signed: false` downgrades, refuse unconfigured zero keys, and refuse revision rollbacks (`revision < last_seen_revision`).
3. **Zero-trust local activation gate:** A verified remote winner never overwrites a local kernel directly. Every candidate must first compile locally, pass **0-ULP bit-exact** verification against the local baseline kernel, and prove a real local **A-B-B-A** speedup before promotion into the local `day0-<chip>.myelin` cache.
4. **Opt-in contribution threshold:** In `contribute` mode only, TensorFold pushes locally proven 0-ULP schedules only when they beat the current Hive best for `(chip_sku, quantization, op_kind, shape_key)` by at least **2.0%**, sending strictly allowlisted fields (`<= 8 KiB`).

## CLI Commands

```bash
# Inspect current mode, effective state, interval, endpoint, and privacy policy
tensorfold settings hive status

# Opt in to fetch-only (polls every 30m by default; never pushes)
tensorfold settings hive fetch

# Opt in to fetch + contribute locally proven >=2% 0-ULP wins
tensorfold settings hive contribute

# Adjust polling interval in minutes (default 30, allowed range 5..1440)
tensorfold settings hive interval 60

# Trigger an immediate Hive check now (refuses cleanly when mode is off)
tensorfold settings hive sync

# Turn completely off again (default; zero Hive network traffic)
tensorfold settings hive off
```

Every subcommand also supports `--json` and `--config PATH`.

## Server HTTP Endpoints

When `tensorfold serve --myelin` is active:

- `GET /v1/myelin/status` includes a read-only `hive` object (`mode`, `effective_mode`, `interval_minutes`, `last_revision`, `zero_logs: true`).
- `POST /v1/myelin/hive/sync` triggers an explicit sync when opted in (requires an admin API key when API keys are configured, or a direct loopback peer on keyless servers). It returns `501` when `--myelin` is not enabled, and `409` when Hive mode is `off`, `--confidential` is active, or `HF_HUB_OFFLINE` is set.
