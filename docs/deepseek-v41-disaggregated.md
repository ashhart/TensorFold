# DeepSeek-V4.1 3-Node Disaggregated Serving (CUDA Front + Metal Tail over MCDMA RoCEv2)

DeepSeek-V4.1 (40 layers, EXL3) can be split across three machines so a 2-node CUDA TP=2 front stage runs layers `0..31` and an Apple Silicon Metal tail node runs layers `32..39`, the final norm, LM head, and DSpark speculative drafter:

```
   client ──HTTP──▶  host-c (Metal tail, layers 32..39 + head + DSpark):
                       `TF_DSV41_STAGE_LINK=link-tail.json tensorfold-dsv41 serve ...`
                         │  100G MCDMA RoCEv2 RPC (`front_rpc.zig` / `stage_wire.zig`)
                         │  • prefill / window / keep / reset
                         │  • 4-stream BF16 residual + premix + layer-20 KV & index rows
                         ▼
   host-a (CUDA TP rank 0, layers 0..31 headless): `tf-dsv41 front-serve PACK ASSETS link-front.json`
   host-b (CUDA TP rank 1, layers 0..31 headless): `TF_DSV41_FRONT_STAGE=1 tf-dsv41 follow ...`
```

All three nodes read the same EXL3 checkpoint directory (the CUDA front loads only layers `0..31` plus embeddings and skips the LM head and DSpark; the Metal tail maps only shards needed by layers `32..39`, the output head, and optional DSpark).

See [deepseek-v41-handoff.md](deepseek-v41-handoff.md) for the CUDA/Metal KV record formats, and [disaggregated-tcp.md](disaggregated-tcp.md) for the caller-bound TCP handover library and control transport without MCDMA hardware; native GPU executor/sink bindings remain unimplemented.

## Stage Split and Boundary Geometry

| Stage | Node role | Layers | Loaded weights | KV caches allocated |
| --- | --- | --- | --- | --- |
| Front (`front_stage = true`) | CUDA TP=2 (`host-a`, `host-b`) | `0..31` | Embeddings + layers `0..31` (headless: no `"head"`, no DSpark) | Layers `0..31` (replicated KV on rank 0) |
| Tail (`TF_DSV41_STAGE_LINK`) | Metal (`host-c`) | `32..39` + head | Layers `32..39` + `final_norm` + `head` (+ optional DSpark) | Window buffers for layers `32..39`; pool & index keys for layer `20` only |

Per token crossing the layer-31 → layer-32 boundary:

- **4-stream residual**: `4 × 5120` BF16 values (`40,960 B` / row).
- **Premix**: `4` FP32 scalars (`16 B` / row).
- **Layer-20 compressed KV pool row**: `584 B` CUDA FP8+BF16 record decoded into native Metal `[512]bf16` pool format.
- **Layer-20 index key row**: `132 B` CUDA FP8 record packed into native Metal `68 B` FP4 (`E2M1 + UE8M0`).
- **Sparse candidates (context > 16,384)**: `2048 × i32` (`8,192 B` / row) block indices when the context exceeds the direct Metal indexer limit.

## Lockstep KV Synchronization and Speculative Verification

During speculative decoding, the Metal tail proposes `K` draft tokens and runs `window(rows = 1 + K)` on the CUDA front before executing layers `32..39` and verifying drafts on Metal:

- **100% draft acceptance (`kept >= rows`)**: when all drafts are accepted (`kept == rows`), the Metal tail still commits `front.keep(rows - 1)` so the front stage's KV cursor advances over every accepted token instead of rolling back or desynchronizing on the next round.
- **Defensive flush**: if a previous decode round did not invoke `keep()` before the next `window()`, the tail flushes the pending front-stage commit before sending the next window.
- **Prefix reuse & release**: sequential requests that share a prompt prefix reuse the front and tail KV states up to the common prefix (clamped so at least one new token runs); `release()` resets pending state cleanly.
- **Piggybacked keeps**: `front_rpc.Client` piggybacks pending `keep(n)` counts onto the next `window` RPC header to avoid an extra RDMA round-trip per decode round.

## Idle RoCE Liveness and Automatic Reconnect

`tf-dsv41 front-serve` serves long-lived tail connections across arbitrary idle stretches without tripping the 5-minute (`300 s`) RPC timeout:

- **5-second health-checked poll**: while idle waiting for the next RPC header, `front-serve` polls `peer.receive` with a `5 s` timeout and checks `ep.peerStatus(peer, &buf)` on each timeout. While the link is healthy (`peerStatus == null`), it keeps waiting cleanly past 5+ minutes of idleness.
- **Immediate drop detection**: if `peerStatus` reports an unhealthy link or the peer disconnects/closes, `front-serve` resets the active front state and returns to `accept_loop`.
- **Automatic reconnect**: unless `TF_DSV41_FRONT_ONCE=1` is set, `accept_loop` retries `error.Timeout` and `error.ConnectFailed` indefinitely so the Metal tail can restart independently without restarting the CUDA TP=2 front pair.

## Link Descriptor JSON

Each endpoint of the 100G MCDMA RoCEv2 link reads a JSON descriptor naming the MCDMA shared library, local rank, and peer link entries:

```json
{
  "library": "/path/to/libmcdma.so",
  "rank": 0,
  "ranks": 2,
  "links": [
    {
      "peer": 1,
      "name": "front-to-mac",
      "device": "mlx5_0",
      "via": "eth0/fe80::200:5eff:fe00:5302",
      "port": 18620,
      "peer_port": 18620,
      "gid": 3,
      "mtu": 4096,
      "kind": "cx5"
    }
  ]
}
```

On macOS (`host-c`), point `library` to `libmcdma.dylib`, set `"rank": 1`, `"peer": 0`, `"device": "rdma_mcrdma0"`, and `"via": "en0/fe80::200:5eff:fe00:5301"`. If a descriptor lists multiple links, `TF_DSV41_STAGE_PEER=<rank>` selects a specific peer explicitly; otherwise a link whose name contains `"mac"` is preferred, falling back to `links[0]`.

## Launch Recipe

Start order: CUDA follower (`host-b`), then CUDA front server (`host-a`), then Metal tail server (`host-c`).

### 1. CUDA TP=2 Follower (`host-b`, rank 1)

```sh
export TF_TP_WORLD=2 TF_TP_RANK=1 TF_TP_HOST=host-a TF_TP_PORT=29500
export TF_DSV41_FRONT_STAGE=1
export TF_DSV41_POOL_TOKENS=65536
tf-dsv41 follow $MODEL $ASSETS
```

### 2. CUDA TP=2 Front Server (`host-a`, rank 0)

```sh
export TF_TP_WORLD=2 TF_TP_RANK=0 TF_TP_HOST=host-a TF_TP_PORT=29500
export TF_DSV41_FRONT_STAGE=1
export TF_DSV41_POOL_TOKENS=65536
# Optional: TF_DSV41_FRONT_TIMING=1 for per-RPC timings, TF_DSV41_FRONT_ONCE=1 to exit after one client
tf-dsv41 front-serve $MODEL $ASSETS /path/to/link-front.json
```

### 3. Metal Tail Server (`host-c`, layers 32..39 + head + DSpark)

```sh
export TF_EXPERIMENTAL=deepseek
export TF_DSV41_STAGE_LINK=/path/to/link-tail.json
# Optional: TF_DSV41_3NODE_TIMING=1 for per-round RDMA + Metal GPU timings
tensorfold-dsv41 serve $MODEL --host 127.0.0.1 --port 8000 --context 16384
```

Pin NCCL on `host-a` and `host-b` to the inter-CUDA RoCE devices (`NCCL_IB_HCA==PAIR_DEV_A,PAIR_DEV_B`) so NCCL does not probe the Mac-facing RoCE port.

## Verification

Run the disaggregated stage, C1 KV synchronization, C2 idle reconnect, A3 headless prefill, and Metal tail checks (Linux and macOS; on macOS this also verifies native Metal buffer installation):

```sh
zig build test-deepseek-v41-tail
```
