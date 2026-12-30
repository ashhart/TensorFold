# Session receipts

A session receipt records a multi-turn inference session as a hash chain. One JSON document holds a session id, a `head` digest and an ordered `turns` list. Each turn commits to its request, response, state digest and engine, and links to the receipt digest and state digest of the turn before it. An edit to any committed field breaks a link, the head, or a recomputed digest.

The v0 format domain is `tensorfold-session-receipt-v0`, a distinct family from performance and exactness receipts and from the hibernation receipt family `tensorfold-hibernation-receipt-v1` (issue #11720), which signs one freeze, thaw or fork event. A turn that ends in a `.tfsnap` (currently CPU dense-GGUF only in `v1.4.10`) links the families through `state.state_sha256` and `tfsnap_sha256`; `kv_fork_id` binds to the internal `kv_fork` cache primitive (no HTTP `/v1/kv/fork` route is served yet in `v1.4.10`). It reuses their conventions: `canonical_json` from [tools/perf_receipt.py](../tools/perf_receipt.py) and `token_sha256` from [tools/exact_receipt.py](../tools/exact_receipt.py). [tools/session_receipt_chain.py](../tools/session_receipt_chain.py) is the stdlib checker.

## Format (v0)

The chain document has strict keys; an unknown or missing key is refused.

```json
{"chain_version": "0", "session_id": "sess-0000-0000-0001", "head": "<hex64>", "turns": [<turn>, ...]}
```

`session_id` is 8 to 128 characters of `[A-Za-z0-9._:-]`. `turns` is a non-empty list. Each turn has strict keys, all listed keys are required, and `null` is allowed only where shown.

```json
{
  "version": "0",
  "session_id": "sess-0000-0000-0001",
  "turn_index": 0,
  "parent_receipt_sha256": null,
  "request": {"prompt_sha256": "<hex64>", "tokens_in": 0, "seed": null, "temperature": null},
  "response": {
    "tokens_sha256": "<hex64>",
    "tokens": null,
    "finish_reason": "stop",
    "tool_calls": [{"name": "lookup", "args_sha256": "<hex64>", "args": null}]
  },
  "state": {
    "state_sha256": "<hex64>",
    "parent_state_sha256": null,
    "tfsnap_sha256": null,
    "kv_fork_id": null,
    "descriptor": null
  },
  "engine": {"version": "1.0.0", "backend": "cpu", "tp_ranks": 1, "model": "Example-Model", "adapter_sha256": null},
  "signature": null,
  "notes": null
}
```

- `turn_index` is the turn's zero-based position in `turns`.
- `request` holds `prompt_sha256` (64-char lowercase hex), `tokens_in` (non-negative integer), `seed` (null or integer) and `temperature` (null or a finite number at least 0).
- `response` holds `tokens_sha256` (64-char lowercase hex), `tokens` (null or a list of integers), `finish_reason` (1 to 32 printable ASCII token characters, code points 0x21-0x7E, with no whitespace or control characters) and `tool_calls` (a list). Each tool call has a non-empty `name`, a 64-char lowercase `args_sha256` and `args` (null, an object or a list).
- `state` holds `state_sha256` (64-char lowercase hex), `parent_state_sha256` and `tfsnap_sha256` (null or 64-char lowercase hex; `.tfsnap` freeze/thaw is currently CPU dense-GGUF only in `v1.4.10`), `kv_fork_id` (null or `kvf_` plus 32 lowercase hex digits, as in the [kv_fork README](../zig/src/core/kv_fork/README.md); currently an internal cache primitive with no HTTP `/v1/kv/fork` route yet in `v1.4.10`) and `descriptor` (null or an object).
- `engine` holds non-empty `version`, `backend` and `model` strings, `tp_ranks` (integer at least 1) and `adapter_sha256` (null or 64-char lowercase hex).
- `signature` is null or an object with strict keys `alg`, `domain`, `public_key` (64-char lowercase hex) and `signature` (128-char lowercase hex).
- `notes` is null or an object of free-form annotations.

## Rules

The checker enforces each rule and names the failed check.

| Rule | Check |
| --- | --- |
| R1 | `chain_version` and every turn `version` equal `"0"`; anything else fails `version`. |
| R2 | 64-char lowercase SHA-256 hex fields are `[0-9a-f]{64}`, and `signature.signature` is `[0-9a-f]{128}`. Uppercase, short, long or non-hex values fail `hex` with the field in `where`, except signature fields, which fail `signature.format`. |
| R3 | `receipt_sha256(turn) = sha256(canonical_json(turn minus "notes" and "signature"))`. `canonical_json` sorts keys, uses compact separators `(",", ":")`, escapes non-ASCII and refuses non-finite numbers; `tokens_sha256` is `token_sha256(tokens)` as `sha256(json.dumps(tokens, separators=(",",":")))`. |
| R4 | `turns[i].turn_index == i` fails `turn_index`; `turns[i].session_id == chain.session_id` fails `session_id`. |
| R5 | `turns[0].parent_receipt_sha256` is null; for `i > 0` it is required and equals `receipt_sha256(turns[i-1])`. Missing and mismatched values fail `parent_receipt_sha256`; a mismatch names both `turn[i]` and `turn[i-1] receipt`. |
| R6 | `turns[0].state.parent_state_sha256` is null; for `i > 0` it is required and equals `turns[i-1].state.state_sha256`. Failures are `parent_state_sha256`; a mismatch names both `turn[i]` and `turn[i-1] state`. |
| R7 | `chain.head == receipt_sha256(last turn)`; a mismatch fails `head`. |
| R8 | Recomputation runs when the preimage is present: a `response.tokens` list must satisfy `token_sha256(tokens) == tokens_sha256`, a non-null `tool_calls[j].args` must satisfy `sha256(canonical_json(args)) == args_sha256`, and a non-null `state.descriptor` must satisfy `sha256(canonical_json(descriptor)) == state_sha256`. Failures are named `tokens_sha256`, `args_sha256` and `state_sha256`. A null preimage is not recomputed and is not a pass claim for that digest. |
| R9 | A non-null `signature` must have `alg == "ed25519"`, `domain == "tensorfold-session-receipt-v0"` and the field shapes above; failures are `signature.format` (or `keys` for wrong keys). The signature value itself is not verified. |
| R10 | `notes` and `signature` are excluded from receipt bytes. Changing `notes`, or replacing a `signature` with another shape-valid value, keeps the chain passing; changing any committed field fails a recomputed hash, a link, or the head. |

The documented signing rule matches the [performance receipt](../tools/perf_receipt.py) prefix convention: Ed25519 over `b"tensorfold-session-receipt-v0\n"` followed by the ASCII `receipt_sha256`. The checker records whether signatures are present and does not verify them.

Malformed JSON, duplicate object keys at any level, non-finite numbers (the non-standard `NaN`, `Infinity` and `-Infinity` constants and overflowing floats such as `1e309`), and container nesting deeper than 256 levels (reported as `JSON nesting too deep`) are refused at parse time as `FAIL document json`, with exit code 1 and no traceback.

## What a check establishes and cannot

A passing check establishes that the document has the strict v0 shape, that every hex, session, index and scalar field has a valid form, that receipt links, state links and the head agree with recomputed turn hashes, and that every available preimage matches its declared digest. It also establishes that `notes` and `signature` did not contribute to any hash.

A passing check cannot establish that a turn ran, that a server produced the tokens, or that a state digest names real state. The hash chain is an integrity check over the document, not an origin proof: a fabricated but self-consistent chain passes. `canonical_json` and `token_sha256` are deterministic, so any party can recompute them. Ed25519 verification is outside the stdlib checker, so a signature field with valid shape proves nothing about who signed it, and a public key is not matched to any trust anchor (the Zig verifier's `--pubkey` mode is the exception: it verifies the key and fails closed). Absent preimages (`tokens`, `args` or `descriptor` null) leave their digests unchecked, and `notes` is deliberately outside the receipt bytes.

## CLI

```sh
python3 tools/session_receipt_chain.py --check FILE
python3 tools/session_receipt_chain.py --head FILE
```

`--check` and `--head` are mutually exclusive and one is required. `--check` prints the file path, the session id, one line per turn, every failed check, a summary and a result:

```text
file: chain.json
session: sess-0000-0000-0001
turn 0: parent=- receipt=<hex64> state=<12-hex> finish_reason=stop
FAIL turn[1].parent_receipt_sha256 parent_receipt_sha256 declared ... does not match turn[0] receipt ...
checks: N run, M failed; turns: K; signatures_present: S (Ed25519 not verified)
RESULT: PASS  head=<hex64>
```

The turn line shows the first 12 characters of `parent_receipt_sha256` (or `-` when null), the full `receipt_sha256`, the first 12 characters of `state_sha256` (or `-`), and `finish_reason`; a value that fails validation is shown as `-` instead of echo. Each failed check prints as `FAIL <where> <name> <detail>`; a passing run prints `RESULT: PASS  head=<hex>`, and a failing run prints `RESULT: FAIL (M failed checks)`. Exit code is 0 for a pass and 1 for a failure.

`--head` runs the same checks. On a pass it prints only the computed head hex on stdout and exits 0; the declared head is accepted only through R7. On a failure it prints the `FAIL` lines and exits 1. A missing or unreadable file prints an `ERROR:` line on stderr and exits 2. Output contains no timestamps and is deterministic.

Failure names are `json`, `schema`, `keys`, `version`, `session_id`, `turn_index`, `hex`, `parent_receipt_sha256`, `parent_state_sha256`, `head`, `tokens_sha256`, `args_sha256`, `state_sha256`, `signature.format`, `field`, `finish_reason` and `kv_fork_id`. Generic scalar type or range failures use `field`; non-object or wrong-container failures use `schema`; unknown or missing keys use `keys`. The Zig verifier also reports `signature.value` when Ed25519 verification under `--pubkey` fails or the head turn is unsigned.

```sh
tensorfold-native session verify --chain FILE.json [--pubkey HEX]
```

The Zig verifier (`zig/src/core/agent_hibernate/session_chain.zig`, wired through `zig/src/core/agent_hibernate/root.zig`) runs the same R1–R10 checks and prints the same `file:`, `session:`, turn, `FAIL`, `checks:` and `RESULT:` lines with the same exit codes: 0 pass, 1 fail, 2 for an unreadable file or usage error. With `--pubkey HEX` it fails closed: the head turn (`turns[turns.len-1]`) must carry a non-null `signature` that verifies as Ed25519 over `tensorfold-session-receipt-v0\n` followed by the ASCII `receipt_sha256` under that 32-byte key, and every other non-null `signature` must verify too; a missing head signature fails `signature.value` with detail `signed head turn is required when a public key is given`, and any other verification failure is reported as `signature.value`. The summary line shows `(Ed25519 verified)` only when `--pubkey` was given, signatures were present and every check passed; otherwise it shows `(Ed25519 not verified)`. Without `--pubkey`, signatures are shape-checked only and an all-unsigned chain still passes. Container nesting deeper than 256 levels is refused as `FAIL document json` (`JSON nesting too deep`). The existing `--receipt` and `--tfsnap` verification behaviour is unchanged.

## Emitter

The host CLI (`tensorfold-native`, wired through `zig/src/cli/session_cmd.zig` and `zig/src/core/agent_hibernate/session_chain_emit.zig`) emits chains from the existing CPU dense-GGUF freeze and thaw paths:

```sh
tensorfold-native session freeze --model FILE.gguf (--prompt TEXT | --tokens CSV) --steps N \
    --out FILE.tfsnap --chain FILE.json --session-id ID [--key FILE]
tensorfold-native session thaw --model FILE.gguf --in FILE.tfsnap --steps M \
    --out FILE.tfsnap [--branch-id N] [--extra-prompt TEXT | --extra-tokens CSV] \
    --chain FILE.json [--session-id ID] [--key FILE]
```

Conventions the emitter pins:

- `freeze --chain` starts turn 0 and refuses when the chain file already exists (no clobber); `--session-id` is required and must be 8 to 64 characters of `[A-Za-z0-9._-]`. `thaw --chain` appends the next turn, requires `--out` (the new saved branch snapshot that the turn names), refuses when the chain file does not exist, and inherits the chain's session id when `--session-id` is omitted (a mismatching id is refused).
- `chain_version` and every turn `version` are `"0"`. `engine.version` is the repository release version (for example `"1.4.10"`), `engine.backend` is `"cpu"` and `engine.model` is the basename of the `--model` path with no directory or host information.
- `state.kv_fork_id` is emitted as `null` on every emitted turn: freeze and thaw states have no `kvf_` fork id (the snapshot header carries only the numeric `branch_id`), and the format permits `null`. `state.descriptor`, `request.seed`, `request.temperature`, `response.tool_calls` and `notes` follow the host runner: greedy turns have `null` seed and temperature, seeded turns carry the runner's seed and temperature, and `notes` is `null`.
- On a thaw turn `request.prompt_sha256` is the digest of the full input token sequence of that turn (the snapshot prompt tokens followed by any `--extra-*` tokens) and `request.tokens_in` is that sequence's length; a freeze turn uses the prompt digest and prompt length. `response.finish_reason` is `"length"` because the host runner takes exactly `--steps` forward steps with no EOS test, and `response.tool_calls` is `[]`.
- `thaw --chain` first verifies the existing chain (R1-R10) and refuses unless the input snapshot's `state.state_sha256` equals the last turn's `state.state_sha256` (R6). The emitter then verifies its own canonical bytes before returning.
- `--key FILE` signs every emitted turn with Ed25519 over the binary signing prefix above and self-verifies with that public key before writing; without `--key` every turn is unsigned (`signature: null`) and the stdout JSON carries `"chain_signed": false`.
- Writes are atomic: a temporary file in the chain's directory plus rename, after verification. A refused emit or append leaves the chain file byte-identical. One appender per chain file is assumed; no multi-writer locking is provided. When `--chain` is given, freeze and thaw stdout JSON gains additive `chain_path`, `chain_head`, `chain_turn` and `chain_signed` keys.
- The chain file is written atomically with mode 0600 (owner-only), including when rewriting an existing file previously created with looser permissions; no temp files are left behind.
- Destination paths (`--out`, `--receipt`, `--chain`) must be distinct: freeze and thaw refuse before any model load, chain read or file write when two destinations name the same file.
- Freeze never overwrites an existing chain: the new chain is published with an atomic no-replace create (0600), so an existing chain path is refused.
- A symlinked `--chain` path is refused on thaw: the CLI refuses before writing `--out` or `--receipt` and leaves the link and its target untouched.
- One 16 MiB serialized chain size cap (`chain_max_bytes`) applies to freeze output, the thaw append, and the thaw chain read; oversized chains are refused with `ChainTooLarge`.
- New key files are created 0600 (owner-only); existing key files are read as they are.
- A thaw whose `--control-hash` does not match (`exact_match` false) still writes `--out` and `--receipt` but does not append to the chain: the chain file is left untouched and the JSON result carries `"chain_skipped": true` (with `chain_head`/`chain_turn`/`chain_signed` omitted).
- `--branch-id` is optional; omitting it leaves the branch at its default.
- Mixed signing is refused with `MixedSigning`: appending a signed turn to an unsigned chain or an unsigned turn to a signed chain returns `error.MixedSigning` and leaves the chain bytes untouched; the CLI surfaces `MixedSigning` on stderr.

## What stays out

HTTP routes (`/v1/sessions/{freeze,thaw,fork}`) stay receipt-less in v0, and `fork` and `control` do not emit chain turns; fork emission and multi-writer locking are follow-up work. Tool-call capture is out of scope (`tool_calls` is `[]`), and EOS-aware `finish_reason` values are follow-up. Ed25519 verification is performed only by the Zig verifier with `--pubkey`, which fails closed by requiring a valid head-turn signature and a valid signature on every other signed turn; the stdlib checker checks signature shape only. Other chain or turn versions are refused rather than interpreted; a new version needs its own document and domain.
