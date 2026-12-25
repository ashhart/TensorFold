# Agent-State Proof Suite (`v1.5.0`)

TensorFold ships a reproducible, self-verifying proof runner ([`tools/v150_agent_state_proof.py`](../tools/v150_agent_state_proof.py)) that exercises exact `.tfsnap` hibernation, cross-process thaw, 8-way copy-on-write branch forking, Ed25519 receipt verification, and v0 turn-chained receipt verification against a real TensorFold binary.

Every metric in the generated bundle is measured live during the run on the local machine. No static or external numbers are embedded.

## What the suite proves

1. **Uninterrupted control vs freeze -> separate-process thaw parity (greedy `T=0` and seeded `T>0`):**
   - Runs `tensorfold session control` for an uninterrupted baseline continuation.
   - Runs `tensorfold session freeze` in a separate process to write a lossless `.tfsnap` checkpoint with serialized tool state.
   - Runs `tensorfold session thaw` in a fresh process, asserting the requested generated token counts and identical continuation token IDs and continuation SHA-256 against the uninterrupted control.
   - Independently verifies every Ed25519 receipt with `tensorfold session verify --receipt ... --tfsnap ... --pubkey ...`.
2. **8-way branch fork from one `.tfsnap` snapshot:**
   - Forks 8 independent continuations from the single frozen greedy `.tfsnap` using copy-on-write prefix pages (`tensorfold session fork`).
   - Compares each of the 8 branches bit-for-bit against 8 independent uninterrupted controls.
   - Verifies all 8 branch Ed25519 receipts against the shared `.tfsnap` and public key.
   - Emits and validates v0 turn-chained receipts for greedy thaw, seeded thaw, and all 8 fork branches via [`tools/session_receipt_chain.py`](../tools/session_receipt_chain.py), confirming all 8 branch chains share the same Turn-0 frozen root receipt hash.
3. **Fail-closed tamper checks:**
   - Mutates `continuation_hash` and `signature` on a signed Ed25519 receipt (keeping `exact_match: true`) and requires `InvalidSignature` from `tensorfold session verify` with the same snapshot and public key as the positive control.
   - Mutates a token in a fork v0 receipt chain and asserts `tools/session_receipt_chain.py` fails verification.
4. **Measured runtime telemetry & public hygiene:**
   - Records CLI startup/help latency (wall time through `session --help` exit, not model readiness) and, with `--with-http`, server PID1/PID2 health readiness latency, snapshot byte sizes, lossless compression ratio, freeze/thaw/fork latencies, OS peak child RSS (`ru_maxrss`), and Linux RAPL energy delta when readable on the host (`unavailable` otherwise).
   - Stores the ephemeral Ed25519 private key in a private temporary directory, removes it unconditionally on exit (including error paths), and fails closed if any local home-directory path, non-loopback IPv4 address, or non-finite value appears in public JSON or Markdown, including signed receipts and turn chains. Binary `.tfsnap` checkpoints are not inspected by the text privacy guard.
   - Rejects duplicate JSON object keys at every nesting level before converting objects to dictionaries, so a later member cannot hide an earlier invalid value.

## Quick start (zero-download synthetic GGUF fixture)

Run the full 8-way proof against any built `tensorfold` or `tensorfold-native` binary without downloading weights:

```bash
python3 tools/v150_agent_state_proof.py \
  --binary ./zig-out/server/tensorfold-native \
  --tiny-gguf-fixture \
  --branches 8 \
  --out-dir ./agent-state-proof-out \
  --rev v1.5.0
```

## Run against a local GGUF checkpoint

Supply any supported local GGUF model (dense GQA Llama / Mistral / Qwen2 / Qwen3):

```bash
python3 tools/v150_agent_state_proof.py \
  --binary ./zig-out/server/tensorfold-native \
  --model /path/to/model.gguf \
  --branches 8 \
  --prefix-tokens 8 \
  --cont-tokens 16 \
  --out-dir ./agent-state-proof-out \
  --rev v1.5.0
```

Add `--with-http --port 18426` when running a binary built with `serve` support to also execute a live server freeze -> `SIGKILL` -> fresh server thaw proof.

## Output bundle layout

`--temperature` must be finite and positive; `--prefix-tokens` and `--cont-tokens` must both be positive. Use an absent or empty `--out-dir` for each run. The finished bundle is published by a directory rename only after all proofs and privacy checks pass.

```text
agent-state-proof-out/
├── proof-bundle.json          # Machine-readable TensorFold-only proof bundle
├── proof-bundle.md            # Human-readable Markdown summary tables
├── snapshots/
│   ├── greedy.tfsnap          # Lossless greedy KV + state checkpoint
│   └── seeded.tfsnap          # Lossless seeded (T>0) KV + RNG checkpoint
└── receipts/
    ├── greedy-receipt.json    # Ed25519-signed greedy thaw receipt
    ├── greedy-chain.json      # v0 turn-chained receipt (freeze -> thaw)
    ├── seeded-receipt.json    # Ed25519-signed seeded thaw receipt
    ├── seeded-chain.json      # v0 turn-chained receipt (freeze -> thaw)
    ├── fork-receipt-1..8.json # 8 independent Ed25519 branch receipts
    └── fork-chain-1..8.json   # 8 v0 turn-chained branch receipts sharing Turn 0
```

Re-verify any emitted turn chain independently at any time:

```bash
for f in ./agent-state-proof-out/receipts/*-chain*.json; do
  python3 tools/session_receipt_chain.py --check "$f"
done
```

## Related documentation

- [Agent Hibernation (`tensorfold session`)](agent-hibernation.md): `.tfsnap` binary format, CLI flags, and HTTP `/v1/sessions/*` endpoints.
- [Session Receipts (`v0`)](session-receipts.md): turn-chained receipt schema and validation rules (`R1`–`R10`).
