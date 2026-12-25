# 5-Minute Exact Agent Hibernation & Continuation Receipt Demo

This walkthrough reproduces TensorFold's lossless agent hibernation (`.tfsnap`), cross-process `SIGKILL` recovery,
4-way `O(1)` copy-on-write (COW) branch forking, and Ed25519 continuation receipt verification in one runnable script.

For format internals, container layout, and HTTP endpoint schemas, see
[Exact Agent Hibernation Reference](agent-hibernation.md).

## Quick start (two modes)

First build the CPU server and CLI binary:

```sh
zig build native-cpu
```

### Option A: Zero-download deterministic synthetic GGUF (CI / fast check)

Generates a deterministic ~80 KiB 2-layer dense Llama GQA GGUF with a printable-ASCII GPT-2 tokenizer using
[make_tiny_gguf.py](../examples/agent-hibernation/make_tiny_gguf.py), then runs all five proof stages via
[demo.sh](../examples/agent-hibernation/demo.sh):

```sh
./examples/agent-hibernation/demo.sh --synthetic
```

### Option B: Real dense GQA GGUF checkpoint

Run the exact same proof against any local dense GQA GGUF checkpoint (`llama`, `mistral`, `qwen2`, or `qwen3`):

```sh
./examples/agent-hibernation/demo.sh \
  --model /path/to/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prefix-tokens 16 \
  --cont-tokens 24
```

To keep the generated `.tfsnap` snapshots, Ed25519 receipts, and `summary.json` after the run, pass `--out-dir DIR`.
To run only the CLI stages (skipping the loopback HTTP server `SIGKILL` stage), pass `--skip-http`.
A standalone Python driver with the same stages is also available at
[demo_agent_hibernation.py](../tools/demo_agent_hibernation.py).

## What the demo proves

Every stage compares thawed output bit-for-bit against an uninterrupted single-process `tensorfold session control` run:

1. **Greedy (`T=0`) freeze -> process exit -> fresh-process thaw -> verify:** Process 1 prefills the prompt, generates
   prefix tokens, writes `greedy.tfsnap` + serialized `--tool-state` JSON, and exits completely. Process 2 loads
   `greedy.tfsnap`, restores KV + last-step logits losslessly (0 ULP), continues decoding, and verifies both
   continuation SHA-256 parity and the Ed25519 signature over the receipt and `.tfsnap` digest.
2. **Seeded (`T=0.8`, `seed=20261225`) cross-process parity:** Repeats stage 1 with stochastic sampling, proving exact
   sampler RNG cursor restoration across processes.
3. **4-way `O(1)` COW fork + 4x Ed25519 receipts:** Thaws `greedy.tfsnap` once into a shared page pool, forks four
   independent branches with distinct follow-up prompts, asserts every branch matches its own uninterrupted control
   SHA-256 bit-for-bit, and verifies all four Ed25519 receipts against the root `.tfsnap`.
4. **Live HTTP server `SIGKILL` (`PID1 -> kill -9 -> PID2`):** Starts `tensorfold-native serve`, calls
   `POST /v1/sessions/freeze`, hard-kills server `PID1` with `SIGKILL` (`kill -9`), launches a fresh server `PID2`,
   and calls `POST /v1/sessions/thaw` + `POST /v1/sessions/verify`, confirming `PID1 != PID2` and exact SHA-256 parity.
5. **Fail-closed tamper rejection:** Mutates one field (`exact_match`) in a signed receipt and confirms
   `tensorfold session verify` exits non-zero under `Ed25519.Signature.verifyStrict`.

## Measured output metrics

`demo.sh` prints live measured values parsed directly from each `tensorfold-native session` JSON response:
`.tfsnap` uncompressed bytes, compressed bytes, lossless compression ratio, freeze latency (`ms`), restore latency
(`ms`), shared COW prefix pages, per-branch fork latency (`ms`), and exact SHA-256 continuation digests.

Measured synthetic proof run (`./examples/agent-hibernation/demo.sh --synthetic`, 77,952 B deterministic 2-layer
dense Llama GQA GGUF, `model_digest=cedec345056ea698...`, 8 prefix tokens + 16 continuation tokens):

| Stage | Uncompressed | `.tfsnap` Size | Ratio | Latency | Continuation SHA-256 / Verification |
| --- | ---: | ---: | ---: | ---: | --- |
| Greedy (`T=0`, CLI cross-process) | 17,342 B | 15,024 B | 1.154x | 1.412 ms freeze / 0.664 ms thaw | `086565452f235fd1...` (exact, Ed25519 valid) |
| Seeded (`T=0.8`, `seed=20261225`) | 17,342 B | 15,024 B | 1.154x | cross-process exact | `5935ad8f18ed9b52...` (exact, Ed25519 valid) |
| 4-way `O(1)` COW fork | 17,342 B | 15,024 B | 1.154x | 7.940 ms root / 0.000-0.002 ms fork | 4/4 branches exact, 4/4 Ed25519 valid |
| Live HTTP `SIGKILL` (`PID1 -> PID2`) | 17,342 B | 15,024 B | 1.154x | 1.489 ms freeze / 0.804 ms thaw | `086565452f235fd1...` (exact, Ed25519 valid) |
| Tampered receipt (`exact_match` flip) | — | — | — | fail-closed | Rejected (non-zero exit, Ed25519 strict) |

For reference numbers measured on a real 139 MiB dense checkpoint (`SmolLM2-135M-Instruct-Q8_0.gguf`, CPU FP32 KV with
`f32_split16` lossless compression: `1,256,601 B -> 1,059,728 B`, `1.186x` ratio, `47.35 ms` CLI thaw, `25.44 ms`
live HTTP `SIGKILL` thaw, `0.10-0.12 ms` per COW fork across 17 shared 64 KiB pages), see
[Measured Reference Results](agent-hibernation.md#measured-reference-results-smollm2-135m-instruct-q8_0gguf-cpu-fp32).

## Honest current scope and v1.5.0 GPU path

- **Supported live today (CPU dense-GQA GGUF):** End-to-end CLI (`tensorfold-native session`) and live HTTP
  (`/v1/sessions/*`) hibernation currently execute on the host CPU dense-GQA GGUF engine (`llama`, `mistral`, `qwen2`,
  `qwen3` with FP32 KV stored losslessly via `f32_split16` `TFKV` frames). Every check is strictly lossless (0 ULP).
- **Live GPU engine path (planned for `v1.5.0`):** The `.tfsnap` v1 wire container and `LaneHibernateVTable` contract
  (`evict_lane`, `restore_lane`, `fork_lane`, and `contract_digest` for `BackendKind.metal_bf16` and
  `BackendKind.cuda_bf16` in `zig/src/core/agent_hibernate/cow_fork.zig`) are already specified and unit-tested for
  BF16/FP16/SSM payloads, but live Metal and CUDA device-buffer staging is not wired yet. `v1.5.0` targets wiring
  pinned host staging directly from live Metal and CUDA KV/recurrent device buffers into the same `.tfsnap` v1
  container, keeping fail-closed `contract_digest` checks across hosts.
