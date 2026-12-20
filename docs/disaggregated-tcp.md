# Real-Host Disaggregated Prefill/Decode over Authenticated TCP

The TCP handover library carries prefill state between caller-supplied PrefillExecutor and DecodeSink bindings. It validates matching fingerprints, stages privately and commits after verification. Native GPU executor/sink bindings are not installed by the cluster CLI in this patch.

| Entry point | Implemented scope | Qualification |
| --- | --- | --- |
| cluster CLI with TCP | Authenticated control membership, rank/role/port validation, peer launch | Control plane only; no native inference serving claim |
| bringup.onHostTcp with Host.prefill | Starts the prefill handover listener on kv_port and stops it with the control lifetime | Requires a caller-supplied executor and prefill role |
| disagg_handover.pullPrefill | Pulls into a caller-supplied staged DecodeSink, verifies and commits | Library route; sink owns atomic publication and failed staging abort |
| HTTP tcp_handoff | Admitted only by an explicitly TCP-bound LaneHost exporter | An MCDMA exporter refuses TCP and vice versa; unbound transport returns HTTP 400 |
| Native GPU Prefill -> Decode | Executor/sink integration and device parity qualification | Unimplemented/unrun here; matching fingerprints alone do not prove numerical equivalence |

The standard host suite includes toy single-node versus two-node greedy/seeded bit comparisons and hybrid recurrent-state transfer. These fixtures specify the expected order and bytes; they are not real checkpoint or cross-device qualification. Converged real-host TP/EP remains refused without real backend.Shard bindings.

## Security Model (Fail-Closed by Default)

Every TCP control link (`Purpose.disagg_control`) and KV/recurrent handover stream (`Purpose.disagg_kv`) reuses TensorFold's mutual rank-secret authentication (`zig/src/platform/rank_auth.zig`) and ChaCha20-Poly1305 AEAD record sealing (`zig/src/platform/rank_seal.zig`):

1. **Non-loopback fail-closed gate:** Binding to or connecting to any non-loopback host (wildcard, LAN IP, DNS name, or Tailscale host) refuses immediately with `RankAuthKeyRequired` unless a shared secret is provided via `--rank-secret FILE`, top-level `rank_secret` in `cluster.json`, or `TF_RANK_SECRET_FILE`.
2. **Owner-only secret file (`chmod 600`):** Secret files must be regular files with at least 32 bytes and no group/world read or write permissions (`head -c 32 /dev/urandom | base64 > /path/to/rank.secret && chmod 600 /path/to/rank.secret`).
3. **Domain-separated mutual HMAC-SHA256 handshake:** Both ends prove the shared secret using distinct `Purpose` tags (`disagg_control = 6`, `disagg_kv = 7`), preventing cross-link replay attacks (`RankAuthBadClaim`).
4. **AEAD record sealing + binary framing:** Every post-handshake byte is sealed with ChaCha20-Poly1305 using the ephemeral per-session key (`RankSealBroken` on wire tampering). Inside the sealed stream, every binary frame (`TFTF` v1) enforces:
   - explicit monotonic connect and I/O deadlines (`Timeout`),
   - strict frame payload bounds checked **before** heap allocation (`FrameTooLarge`),
   - strictly monotonic frame sequence numbers (`SeqMismatch`),
   - per-frame CRC-32 verification (`ChecksumMismatch`).
5. **Per-chunk and whole-state SHA-256 verification:** Every `StateChunk` carries a domain-separated SHA-256 over `(handoff_id, chunk_index, layer_index, kind, row_start, rows, payload)`, verified in constant time before staging. The decode node stages all chunks privately, verifies the MKVH manifest geometry and whole-state SHA-256, and commits atomically — any truncation, timeout, disconnect, or checksum fault aborts the staging slot so zero slots leak and decode caches are never corrupted.

## Strict Compatibility Fingerprinting

Before the prefill node executes a prompt, `disagg_handover.PrefillServer` validates the decode node's `Fingerprint` (`zig/src/cluster/disagg_wire.zig`) and fails closed on any mismatch:

- `model_id` (`ModelMismatch`)
- `revision_sha256` (`RevisionMismatch`)
- `quant_tag` (`QuantMismatch`)
- `backend` (`BackendMismatch`)
- `kv_layout_tag` (`KvLayoutMismatch`)
- `num_layers`, `num_kv_heads`, `head_dim`, `recurrent_layers`, `recurrent_state_bytes`, `block_size`, `vocab_size` (`GeometryMismatch`)
- `kv_dtype` (`DtypeMismatch`)

Both MKVH protocol-1 (standard attention KV pages) and MKVH protocol-2 (hybrid linear-recurrent `[recurrence fp32, conv bf16]` + attention KV pages via `fabric.hybrid_export`) are carried over the same authenticated TCP stream.

## Example `cluster.json` (2-Host TCP Disaggregated Control)

```json
{
  "schema": "tensorfold-cluster/1",
  "cluster": "lan-disagg",
  "transport": "tcp",
  "rank_secret": "/etc/tensorfold/rank.secret",
  "nodes": [
    {
      "name": "prefill-0",
      "address": "prefill-0.example",
      "backend": "cuda",
      "memory_gb": 128,
      "data_port": 7490,
      "kv_port": 7495
    },
    {
      "name": "decode-0",
      "address": "decode-0.example",
      "backend": "cuda",
      "memory_gb": 128,
      "data_port": 7490,
      "kv_port": 7495
    }
  ],
  "models": {
    "qwen3-27b": {
      "path": "/models/qwen3-27b",
      "mode": "disaggregated",
      "prefill": ["prefill-0"],
      "decode": ["decode-0"]
    }
  }
}
```

Defaults when omitted on a node: `data_port = 7490` (control/membership mesh) and `kv_port = 7495` (Prefill -> Decode KV/recurrent handover server). On a single machine loopback test, give each node distinct `data_port` and `kv_port` values; on separate hosts, every node may reuse the defaults.

### Commands

```sh
# 1. Create a shared 32-byte owner-only rank secret and copy it to every node
head -c 32 /dev/urandom | base64 > /etc/tensorfold/rank.secret
chmod 600 /etc/tensorfold/rank.secret

# 2. Validate config and inspect the disaggregated topology (no MCDMA library needed)
tensorfold config validate cluster.json
tensorfold cluster check --cluster cluster.json --model qwen3-27b

# 3. Preview TCP ranks, ports, auth mode, and plan digest without opening sockets
tensorfold serve qwen3-27b --cluster cluster.json --leader decode-0 --dry-run

# 4. Bring up TCP control membership (native execution bindings are not supplied)
tensorfold serve qwen3-27b --cluster cluster.json --leader decode-0 --rank-secret /etc/tensorfold/rank.secret --hold 60
```

With a caller-bound TCP exporter, HTTP completion requests use `kv_transfer_params.tcp_handoff` (parallel to `kv_transfer_params.mcdma_handoff`; passing both simultaneously is refused):

```json
{
  "kv_transfer_params": {
    "tcp_handoff": {
      "id": "00112233445566778899aabbccddeeff",
      "export_from": 0
    }
  }
}
```

## Verification

Run the host test suite covering rank-secret auth, non-loopback refusal, cross-purpose replay refusal, wire-level AEAD bit-flip detection, chunk checksum tamper refusal, fingerprint mismatch gates, timeout/disconnect slot cleanup, live 2-node TCP `bringup.onHostTcp`, CLI admission, 2-node bit-exact Prefill -> TCP-Handover -> Decode (greedy and seeded sampling), and MKVH protocol-2 hybrid attention+recurrent round-trips:

```sh
zig build test-cluster-disagg-tcp-host
```

Worker admission is bounded before request allocation or thread creation, including authenticated idle and partial clients. Shutdown aborts registered streams and joins through worker completion. An in-progress frame uses the configured I/O deadline, separate from idle polling; any failed read closes the stream so partial progress cannot be reinterpreted as another header.

Each side reuses a per-chunk allocation region and the sender plans frames lazily. Temporary serialized chunk storage is proportional to the negotiated chunk cap; executor snapshots and the decoder staging image remain proportional to total state. Rank-secret overrides forward only the validated, shell-quoted path to peers; provision that same path and owner-only secret separately on each host.
