# SoloSpec self-drafting quickstart & bit-exactness verification

SoloSpec is TensorFold's one-pass self-speculative drafting contract: a lightweight PEFT LoRA adapter (optionally paired with a 17-tensor `litetree` tree head) drafts speculative tokens using the target model's own weights in a single forward pass, while the target model verifies every drafted token strictly bit-exact under TensorFold's [exactness contract](README.md#the-contract).

This quickstart documents the SoloSpec adapter contract on `main`, its host verification gates, and the live `tensorfold verify` exactness-seal and greedy parity workflow that qualifies any served drafter (`--drafter`).

## Status on `main`

- **Core SoloSpec contracts & folder detection are on `main`:** `zig/src/core/solospec/` parses PEFT LoRA adapters (`adapter_config.json` + `adapter_model.safetensors`), optional `litetree/` tree heads (`litetree/config.json` + `litetree/head.safetensors`), PEFT `target_modules` lists and regexes, one-pass self-drafting schedules, and drafter folder auto-detection. `zig/src/server/drafter.zig` detects SoloSpec adapter directories and refuses serving an adapter directly as a model, directing users to pass `--drafter <dir>` beside the base model.
- **SoloSpec adapter forge planner & publication gate are on `main`:** `zig/src/core/solospec_forge/` sizes `TFQSOLO1` adapters (`tfq.solospec.plan.v1`), verifies bit-exact target logit traces (`tfq.solospec.logits.v1`), and enforces canonical SHA-256 publication receipts (`tfq.solospec.receipt.v2`).
- **Live bit-exactness seal CLI is on `main`:** `tensorfold verify` runs automated repeat, drafted-vs-plain, resumed-vs-fresh, and concurrent-vs-solo verification against any running TensorFold server, writes a self-digested SHA-256 seal (`--out PATH`), and validates saved seals locally (`--check-seal FILE.json`).
- **Pending backend execution:** GPU LoRA self-drafting execution for SoloSpec adapters is not yet wired into the Metal/CUDA/HIP/Vulkan serving engines on `main`. Until backend kernels land, use `zig build test-solospec-host` and `zig build test-solospec-forge-host` for SoloSpec contract checks, and use `tensorfold verify` with qualified native drafters (MTP, DFlash2, DSpark) and once SoloSpec backend execution lands.

## 1. SoloSpec adapter layout

A SoloSpec drafter folder is recognized automatically when it contains the PEFT LoRA pair below (without conflicting DFlash2, DSpine, or MTP manifests in the same folder; ambiguous folders are refused cleanly):

```text
my-solospec-adapter/
├── adapter_config.json         # PEFT LORA config
├── adapter_model.safetensors   # LoRA A/B weights
└── litetree/                   # Optional 17-tensor learned tree head
    ├── config.json
    └── head.safetensors
```

Validated `adapter_config.json` rules (`zig/src/core/solospec/config.zig`):

- `peft_type` must be `"LORA"`.
- `bias` must be `"none"` (if present); `use_dora`, `fan_in_fan_out`, `lora_bias`, `rank_pattern`, `alpha_pattern`, and `modules_to_save` must be absent or disabled.
- `r` (rank) must be an integer in `1..4096` (the forge planner bounds forged adapters to `8..128`), and `lora_alpha` must be finite and non-negative. `use_rslora: true` switches scaling from `lora_alpha / r` to `lora_alpha / sqrt(r)`.
- `target_modules` must be a non-empty list of projection suffixes or a validated PEFT regex pattern (the wildcard string `"all-linear"` is refused). Supported target slots are `q_proj`, `k_proj`, `v_proj`, `o_proj`, `out_proj`, `gate_proj`, `up_proj`, and `down_proj`.

Passing a SoloSpec adapter directory as the model to `tensorfold serve` is refused before loading weights:

```text
<dir> is a SoloSpec adapter drafter, not a model: serve the base model with --drafter <dir>
```

## 2. Run the SoloSpec host verification gates

From the repository root (using the Zig version in `.zig-version`, no GPU required):

```sh
# Adapter schema, PEFT regex matching, one-pass schedule, mask, and LiteTree contracts
zig build test-solospec-host

# Forge planner (TFQSOLO1 layout, VRAM budget, distillation schedule) and exactness receipt gate
zig build test-solospec-forge-host
```

Both suites run in host CI and validate positive contracts as well as negative controls (malformed adapters, ambiguous drafter folders, 1-ULP or `+0`/`-0` logit divergences, and tampered receipt digests).

## 3. Serve with `--drafter` and verify bit-exactness

Start a native TensorFold server with your model and drafter (for example a qualified DFlash2 drafter today, or a SoloSpec adapter directory once backend execution lands):

```sh
tensorfold serve <model-repo-or-dir> \
  --drafter <drafter-repo-or-dir> \
  --host 127.0.0.1 \
  --port 8080 \
  --name verify-target
```

To verify against a plain baseline without drafting on a single server, `tensorfold verify` sends `"draft": false` and `"draft": true` on the same endpoint automatically (no server restart required). If your server uses API authentication, export `TENSORFOLD_API_KEY` or pass `--api-key KEY`.

### Emit a SHA-256 exactness seal (`tensorfold verify`)

`tensorfold verify` runs four deterministic greedy (`temperature=0.0`, `ignore_eos=true`, `return_token_ids=true`) checks and computes a domain-separated canonical SHA-256 seal (`tensorfold-exactness-seal-v1`) covering every check result, token digest, content digest, and optional logprob digest:

```sh
tensorfold verify \
  --model verify-target \
  --url http://127.0.0.1:8080 \
  --checks repeat,drafted,resumed,concurrent \
  --max-tokens 64 \
  --concurrency 4 \
  --out exactness-seal.json
```

Add `--logprobs` to require top-5 logprobs for every emitted token and bind their SHA-256 digest into the seal:

```sh
tensorfold verify \
  --model verify-target \
  --url http://127.0.0.1:8080 \
  --checks repeat,drafted \
  --max-tokens 64 \
  --logprobs \
  --out exactness-seal-logprobs.json
```

Verified `tensorfold verify` flags (`zig/src/cli/verify_args.zig`):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model MODEL` | *(required for run)* | Served model ID (matching `--name` or `/v1/models`). |
| `--url URL` | `http://127.0.0.1:8080` | Base URL of the running TensorFold server. |
| `--cold-url URL` | *(none)* | Optional separate uncached server URL for `resumed_equals_fresh`. |
| `--api-key KEY` | `$TENSORFOLD_API_KEY` | Optional Bearer key (falls back to the first entry of `TENSORFOLD_API_KEY`). |
| `--prompt TEXT` | built-in SHA-256 prompt | Deterministic prompt text to verify. |
| `--max-tokens N` | `64` (`1..4096`) | Completion token count per check. |
| `--concurrency N` | `4` (`2..32`) | Concurrent lanes for `concurrent_equals_solo`. |
| `--logprobs` | off | Require top-5 logprobs on every token and bind their digest into the seal. |
| `--timeout SECONDS` | `120` (`1..3600`) | End-to-end deadline per HTTP request. |
| `--checks LIST` | all 4 (`all`) | Comma-separated subset: `repeat`, `drafted`, `resumed`, `concurrent`. |
| `--out PATH` | *(stdout summary)* | Write the self-digested exactness seal JSON to `PATH`. |
| `--json` | off | Emit the full exactness seal JSON (or `--check-seal` result) to stdout. |
| `--check-seal PATH` | *(standalone mode)* | Verify a saved exactness seal JSON file locally without a running server. |

### What each check proves (fail-closed)

1. **`repeat_deterministic` (`repeat`):** Two plain greedy runs (`"draft": false`) produce byte-identical token IDs, `token_sha256`, content bytes, and (with `--logprobs`) `logit_sha256`.
2. **`drafted_equals_plain` (`drafted`):** Compares `"draft": false` against `"draft": true` on the same prompt. Fails closed if drafting is disabled, `speculative.drafted` telemetry is missing, `speculative.drafted == 0`, or the plain baseline unexpectedly drafted tokens.
3. **`resumed_equals_fresh` (`resumed`):** Primes a multi-turn prefix and verifies that a warm resumed turn matches a cold uncached run (using distinct `cache_salt` or `--cold-url`).
4. **`concurrent_equals_solo` (`concurrent`):** Launches `--concurrency N` lanes simultaneously and verifies every lane's token stream equals its solo run, reporting exact `lane` and `first_diff_index` on any divergence.

`tensorfold verify` exits `0` only when `verdict` is `PASS` (`0` failed checks and `0` token diffs).

### Verify a saved seal locally (`--check-seal`)

Validate the integrity and verdict consistency of any saved exactness seal without contacting a server:

```sh
tensorfold verify --check-seal exactness-seal.json
# Machine-readable output:
tensorfold verify --check-seal exactness-seal.json --json
```

Expected output on an unmodified passing seal:

```text
Seal: VALID (verdict: PASS)  SHA-256: <64-hex-digest>
```

Any edit to the verdict, token digest, prompt hash, or diff counts causes `--check-seal` to exit `1` with `Seal: INVALID (seal_mismatch)` or `verdict_inconsistent`.

## 4. Direct greedy parity check (`curl` & concurrent tool)

If you want to inspect raw token IDs, canonical hashes, and speculative telemetry directly over HTTP:

```sh
python3 - <<'EOF'
import json, urllib.request

url = "http://127.0.0.1:8080/v1/chat/completions"
base = {
    "model": "verify-target",
    "messages": [{"role": "user", "content": "Explain binary search invariants in three short bullet points."}],
    "max_tokens": 64,
    "temperature": 0.0,
    "ignore_eos": True,
    "return_token_ids": True,
}

def call(draft: bool):
    body = json.dumps({**base, "draft": draft}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)

plain = call(False)
drafted = call(True)

p_sha = plain["tensorfold"]["token_sha256"]
d_sha = drafted["tensorfold"]["token_sha256"]
d_stats = drafted.get("speculative", {})

assert d_stats.get("drafted", 0) > 0, f"drafting did not fire: {d_stats}"
assert p_sha == d_sha, f"MISMATCH plain={p_sha} drafted={d_sha}"
assert plain["choices"][0]["message"]["content"] == drafted["choices"][0]["message"]["content"]
print(f"PASS bit-exact greedy parity | sha256={d_sha[:12]} | drafted={d_stats['drafted']} accepted={d_stats['accepted']}")
EOF
```

For multi-stream concurrent + drafted parity checks on an active server, run:

```sh
python3 tools/bench_concurrent.py http://127.0.0.1:8080 verify-target --alone --serial
```

## 5. SoloSpec forge publication gate (`solospec_forge`)

When forging a self-distilled SoloSpec adapter for publication, `zig/src/core/solospec_forge/` enforces a fail-closed contract before any adapter can receive a `tfq.solospec.receipt.v2` seal:

- **Bound plan (`tfq.solospec.plan.v1`):** Sizes `TFQSOLO1` adapter bytes (128-byte header, 48-byte tensor entries, 256-byte aligned payloads, 32-byte SHA-256 trailer) and training peak VRAM (frozen weights, adapter, 16 B/param FP32 Adam state, activations, 3 chunked FP32 logit buffers, 1 GiB reserve) with checked `u64` arithmetic; refuses overflow, oversized artifacts (> 512 MiB default), or VRAM shortfalls.
- **Bit-exact target logits (`tfq.solospec.logits.v1`):** Compares baseline and candidate target logits element-for-element (`f32`, `bf16`, or `f16`) with zero NaNs and exact bit patterns (even 1 ULP or `+0`/`-0` fails with `ExactnessDivergence`).
- **Acceptance & speedup floors:** Requires zero divergent tokens, valid round counts, mean accepted length meeting `min_accept_len_milli` (default `1500`, i.e. 1.50 tokens/round), and strictly positive net wall-clock speedup over the undrafted baseline.

## Troubleshooting

- **`drafted_equals_plain` fails with `zero tokens drafted; drafting was inactive`:** Confirm the server was started without `--no-drafts`, that `--drafter` resolved to a valid drafter for this checkpoint family, and that the server log reports the drafter active at startup.
- **`missing_evidence` (`token evidence does not cover every token`):** The target endpoint did not return `token_ids` or a canonical `tensorfold.token_sha256` matching `completion_tokens`. Confirm you are pointing `--url` at a native TensorFold server.
- **`tensorfold verify` fails with `request_error` (`ConnectFailed` or timeout):** Increase `--timeout` for large cold prefills or verify `GET http://127.0.0.1:8080/health` returns HTTP 200 first.
- **`tensorfold serve` refuses the SoloSpec folder as a model:** Pass the base model as the positional `MODEL` argument and the adapter folder via `--drafter <adapter-dir>`.
