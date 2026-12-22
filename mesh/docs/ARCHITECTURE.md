# Architecture

`tensorfold-mesh` separates wire framing, cryptographic privacy, distributed pipeline scheduling, edge HTTP serving, marketplace adapters, and verifiable batch compute into six TypeScript workspace packages plus a native Swift package in `macos-eco/` and Base USDC escrow contracts in `contracts/forge/`. Every TypeScript package targets Node 24 built-in modules (including `node:crypto`, `node:http`, and `node:sqlite`) with zero external runtime npm dependencies.

## Shared primitives (@tensorfold/core)

`@tensorfold/core` supplies the low-level codecs, transport guards, and security primitives shared across all sibling packages:

- `json-strict.ts`: `parseJsonStrict` (default max nesting depth 64), `FORBIDDEN_JSON_KEYS` (`__proto__`, `constructor`, `prototype`), `isForbiddenKey`, and `JsonStrictError`.
- `net-utils.ts`: IPv4/IPv6 parsers (`parseIpv4Uint32`, `parseIpv6Groups`), host normalization (`normalizeHost`, `stripHostBrackets`, `extractHostHeaderHostname`), loopback detection (`isLoopbackHost`, `isLoopbackLocalAddr`), and DNS-pinned socket lookup (`createPinnedLookup`).
- `address-guard.ts`: SSRF blocking (`isForbiddenIp`, `isBlockedHost`, `assertPublicAddress`, `createGuardedLookup`, `BlockedAddressError`).
- `unix-socket.ts`: atomic `0600` owner-only Unix domain socket binding via a `0700` staging directory (`bindPrivateUnixSocket`, `removeStaleSocket`, `UnixSocketError`).
- `x25519.ts`: raw 32-byte X25519 key generation, DER import/export, ECDH (`computeX25519SharedSecret`), and low-order curve point rejection (`X25519_LOW_ORDER_POINTS`, `isLowOrderX25519PublicKey`).
- `zero-log.ts`: `ZeroLogLogger`, canonical 90-key `FORBIDDEN_LOG_KEYS`, `sanitizeErrorMessage`, `sanitizeChildEnv`, `safeHeaders`, and `zeroize` / `secureZero`.
- `ipc-client.ts` and `ipc-sse.ts`: `TensorFoldEngineClient` (`agent: false` on every request, `verifyOwnerOnlySocket` for Unix sockets, bounded JSON and SSE streaming).

## Wire protocols

### TF-ACT/v1 activation framing

Swarm pipeline hops exchange hidden-state activations as binary `TF-ACT/v1` frames defined in `packages/core/src/tf-act-v1.ts` and `packages/core/src/tf-act-v1-quant.ts`. Each frame begins with a fixed 78-byte header (`TF_ACT_HEADER_BYTES = 78`), followed by an optional speculative tree mask and the quantized tensor payload. Total frame size is capped at 16 MiB (`TF_ACT_MAX_FRAME_BYTES`).

| Byte offset | Length | Encoding | Field |
|---|---|---|---|
| `0..3` | 4 | ASCII | Magic `TFAC` (`0x54 0x46 0x41 0x43`) |
| `4` | 1 | `u8` | Protocol version (`1`) |
| `5` | 1 | `u8` | Dtype code (`1` = `INT8_BLK64`, `2` = `BF16`) |
| `6..7` | 2 | `u16` BE | `stageFrom` |
| `8..9` | 2 | `u16` BE | `stageTo` |
| `10..25` | 16 | Raw bytes | `circuitId` |
| `26..29` | 4 | `u32` BE | `posOffset` |
| `30..33` | 4 | `u32` BE | `seqLen` |
| `34..37` | 4 | `u32` BE | `dModel` |
| `38..41` | 4 | `u32` BE | `treeMaskLen` (max 65,536 bytes) |
| `42..45` | 4 | `u32` BE | `payloadLen` |
| `46..77` | 32 | SHA-256 | `frameSha256` over header bytes `0..45` + `treeMask` + `payload` |

`decodeActivationFrame` verifies magic, version, dtype, exact payload length for `(seqLen, dModel, dtype)`, absence of trailing bytes, and `frameSha256` with `timingSafeEqual` before exposing any payload bytes.

Two wire dtypes are selected automatically per hop by `selectHopDtype`:

- `BF16` (`dtype = 2`) runs on LAN hops where estimated RTT is under 15 ms (`WAN_RTT_THRESHOLD_MS = 15`). Each float32 element rounds to nearest-even bfloat16 (overflow clamped to max finite bfloat16) and packs as 2 little-endian bytes (`2 * seqLen * dModel` bytes total).
- `INT8_BLK64` (`dtype = 1`) runs on WAN hops where estimated RTT is 15 ms or higher. Elements group into 64-value blocks (`TF_ACT_INT8_BLK64_BLOCK_SIZE = 64`), each encoded as 68 bytes: one little-endian float32 scale (`maxAbs / 127`) followed by up to 64 signed `int8` integers rounded half-away-from-zero to `[-127, 127]`, reducing wire bandwidth to 1.0625 bytes per element.

Both codecs reject `NaN` and `Infinity` on encode and decode. `HttpStageTransport` posts raw frames to `POST /v1/swarm/hop` (`application/octet-stream`, `agent: false` with DNS-pinned lookup), returning the next frame alongside base64url JSON metadata headers (`x-tf-emitted-tokens`, `x-tf-topk-logits`) and witness receipt headers (`x-tf-witness-receipt`, `x-tf-witness-digest`, `x-tf-witness-instance`, `x-tf-witness-epoch`, `x-tf-prompt-tokens`, `x-tf-completion-tokens`, `x-tf-stage-state`).

### E2EE v4 payload encryption

`packages/core/src/e2e-v4.ts` and `packages/core/src/e2e-v4-key.ts` encrypt inference payloads end to end between client and inference engine so intermediate gateways or relays never observe plaintext prompts or completions.

1. Engine key announcement: the engine serves `GET /v1/e2e/key` containing `version: 4`, a 32-byte X25519 public key (`e2e_pubkey`, 64 lowercase hex chars), `witness`, `instance`, `epoch`, `expires_at` (default TTL 3600 seconds; capped at `E2E_V4_MAX_KEY_HORIZON_S` = 365 days), uncompressed SEC1 P-256 `signing_pubkey` (130 hex chars starting with `04`), and a 64-byte IEEE-P1363 ECDSA-P256-SHA256 `signature` over a 245-byte length-prefixed transcript with domain `'tensorfold e2e key v4'`.
2. Key agreement: the client verifies the P-256 signature against the engine's `/v1/execution/witness` signing key and witness digest, checks expiry and max horizon, rejects low-order X25519 points (`isLowOrderX25519PublicKey`), and performs X25519 ECDH with a fresh ephemeral key pair (`buyerEpk`). All-zero shared secrets are rejected.
3. Session key derivation: `HKDF-SHA256` runs over the 32-byte shared secret with 64-byte salt `buyerEpk || enginePub` and info `${protocolPrefix}|${model}|${witnessHex}` (default prefix `tensorfold-e2e/v4`; bridge prefix `antseed-worker-e2e/v4` when talking to compatible workers), producing 32-byte `reqKey` and 32-byte `respKey`. For responses, `deriveResponseSessionKey` derives a 32-byte `respSessionKey` from `respKey` and a 16-byte `respSalt` with info `${protocolPrefix}|resp-key`.
4. AEAD framing: AES-256-GCM with 16-byte tags and deterministic 12-byte nonces (`0x00000000 || u64_be(seq)`). Requests encrypt with `reqKey`, `seq = 0`, and AAD `${protocolPrefix}|req|${reqRoute}|${model}|${witnessHex}`. Streaming response chunks encrypt with `respSessionKey`, incrementing `seq`, and AAD `${protocolPrefix}|resp|${status}|${seq}` (with `|end` appended on the final frame).

`SessionKeys.zeroize()` and `E2eKeyPair.zeroize()` wipe key material in place. `@tensorfold/serve` forwards E2EE request headers (`x-tensorfold-e2e-v4`, `x-tensorfold-buyer-epk`, `x-tensorfold-response-salt`, `x-tensorfold-model`) and response headers (`x-tensorfold-e2e-v4`, `x-tensorfold-response-salt`, `x-tensorfold-receipt`, `x-tensorfold-receipt-sig`) verbatim without decrypting bodies, routing opaque binary or JSON E2EE payloads by `x-tensorfold-model` (or `?model=`) and pinning ciphertext to the exact key-exchange backend via `x-tensorfold-backend-id` and `x-tensorfold-witness`.

### Execution witness and P-256 witness receipts

Each TensorFold engine exposes `GET /v1/execution/witness` describing the running binary, model weights, backend, and execution identity. `verifyWitnessDocument` enforces:

- `files_changed === false` and `state === 'known'` (when present)
- `confidential` enabled when required by policy
- valid 64-hex `witness` and `content` SHA-256 digests, 32-hex `instance`, and non-negative integer `epoch`
- a 5-segment canonical `path` (`<model>/<backend>/<tp_or_pp>/<quant>/<modality>`) with no traversal segments
- a valid 130-hex uncompressed SEC1 P-256 `signing_pubkey`
- valid 64-hex component SHA-256 hashes (`engine`, `binary`, `text`, `preparation`, `environment`) when included

For individual inference requests and swarm stage hops, the engine signs a deterministic 341-byte transcript (`encodeReceiptMessage`) using ECDSA P-256 with SHA-256 in 64-byte IEEE-P1363 format (`signWitnessReceipt` / `verifyWitnessReceipt`). Every field carries an 8-byte little-endian length prefix:

1. Domain string `'tensorfold witness receipt v1'`
2. `witnessHex` (64 hex chars)
3. `bindingHex` (64 hex chars; for swarm hops, the decoded `frameSha256`)
4. `promptTokens` (`u64` little-endian)
5. `completionTokens` (`u64` little-endian)
6. `topkLogitSha256` (64 hex chars from `hashTopkLogits` using domain `'tensorfold topk logits v1'` over token-ID-sorted float32 logits, or 64 zeros when omitted)
7. `instanceHex` (32 hex chars)
8. `epoch` (`u64` little-endian)

### Capability discovery via /v1/capabilities

`parseCapabilities` (`packages/core/src/capabilities.ts`) validates engine capability payloads with prototype-pollution filtering. Each worker advertises:

- `backend` (`mlx_tf`, `cuda`, `vulkan_tf`, or `cpu`)
- `max_parallel`, `context_tokens`, `free_mem_mib`
- feature booleans: `thinking_supported`, `session_kv_cache`, `confidential`, `execution_witness`, `e2e_v4`, `e2e_v4_key_exchange`, `tf_act_v1`, `tf_act_v1_codec`
- `device` and `version`

`@tensorfold/serve` probes configured backends every `probeIntervalMs` (default 15 seconds, coalescing concurrent probes and applying exponential backoff up to 60 seconds on failure) and exposes an aggregated `/v1/capabilities` summary plus the current `x-tensorfold-stage-state` header (`STAGE_ACTIVE`, `STAGE_DRAINING`, or `STAGE_PAUSED`).

## Heterogeneous swarm design (@tensorfold/swarm)

`@tensorfold/swarm` coordinates pipeline-parallel inference across mixed hardware (`mlx_tf` Mac Studios, `cuda` RTX or datacenter GPUs, and `vulkan_tf` AMD or Intel GPUs) without requiring uniform vendor stacks.

### Deterministic manifests and magnet URIs

`SwarmManifest` (`packages/swarm/src/manifest.ts`) binds a model ID, 40-char lowercase hex `modelCommitSha`, `totalLayers` (1 to 4096), `dModel` (up to 1,048,576), and 1 to 64 contiguous `SwarmStageSpec` stages covering layers `0` through `totalLayers - 1`. Each stage declares `minVramMib`, `requiredDtypeLan: 'bf16'`, `requiredDtypeWan: 'int8_blk64'`, a 64-hex `weightShardSha256`, and optional `preferredBackends`.

`computeManifestHash` computes SHA-256 over `'tensorfold-swarm-manifest-v1\n'` followed by canonical sorted-key JSON. `formatSwarmMagnet` produces a shareable URI:

```text
tensorfold://swarm/<64-hex-manifest-sha256>?model=<modelId>&stages=<count>
```

`parseSwarmMagnet` and `verifyManifestMatchesMagnet` reject extra query parameters, path traversal, or mismatched stage counts.

### Signed peer discovery, placement, and routing

- `SwarmPeerDirectory` (`packages/swarm/src/peer-directory.ts`, `peer-ad.ts`): accepts P-256-signed `SwarmPeerAdvertisement` records (`signPeerAdvertisement` / `verifyPeerAdvertisement`, domain `'tensorfold-swarm-peer-ad-v1\n'`). Enforces `publicKeyPem` match against `peer.signingPubkeyHex`, optional `allowedPublicKeys` pinning, expiry and future-skew bounds (`DEFAULT_PEER_AD_MAX_CLOCK_SKEW_MS = 30_000`), monotonic `issuedAtMs`, key-binding continuity for active `peerId`s, and `maxPeers` capacity (default 1024). `syncToRouter(router)` registers active peers and unregisters expired ones.
- `selectRarestStage` (`packages/swarm/src/placement.ts`): counts active, witness-verified, non-stale replicas per stage (`countActiveReplicasByStage`), multiplies `minVramMib` by `DEFAULT_ECO_MEM_MULTIPLIER = 1.25` in Eco Mode, filters out stages exceeding `candidateFreeMemMib`, and sorts by lowest active replica count, `preferredBackends` rank, and `stageIndex`.
- `SwarmRouter` (`packages/swarm/src/router.ts`, `router-score.ts`, `router-types.ts`): scores every unchoked, active, witness-verified peer per stage using EWMA telemetry (`DEFAULT_EWMA_ALPHA = 0.25`):

```text
score = reliability * failPenalty * (1 + tpsFactor) * latencyFactor * regionBonus
```

With probability `DEFAULT_PROBE_RATE = 0.05` (5%), `selectRoute` picks one multi-peer stage for optimistic unchoking, routing that hop to a non-top peer and favoring newcomers with fewer than 3 recorded samples (`NEWCOMER_SAMPLE_THRESHOLD = 3`).

### Speculative waves, RAM activation ring, failover, and 3-way Byzantine shadow tie-breaking

`SwarmPipelineCoordinator` (`packages/swarm/src/pipeline.ts`, `pipeline-hop.ts`, `pipeline-failover.ts`, `pipeline-shadow.ts`) drives multi-stage generation in waves:

- Wave 0 processes the full `promptTokens` prefill. Subsequent decode waves batch `waveSize` tokens (default `DEFAULT_WAVE_SIZE = 4`) and optionally attach a `treeMask` for speculative multi-token verification.
- `ActivationRing` (`packages/swarm/src/activation-ring.ts`) holds recent encoded stage-input frames in RAM only (defaults: `64` frames and `8 MiB`). Evicted frames are overwritten with zeros immediately, and `ring.zeroize()` wipes all remaining buffers in a `finally` block when the circuit ends or aborts.
- Each hop runs under `hopTimeoutMs` (default `500 ms`). If a peer times out, errors, returns HTTP 503 with `x-tf-stage-state: draining`, or fails witness receipt verification, the coordinator adds that peer to `excludedPeers`, calls `selectReplacementPeer`, replays only the missing wave frames for that stage from `ActivationRing` (re-encoding between `BF16` and `INT8_BLK64` if hop RTT crosses 15 ms), and completes the wave (up to `DEFAULT_MAX_FAILOVERS_PER_CIRCUIT = 3` failovers per circuit).
- Probabilistic shadow verification (`DEFAULT_SHADOW_SAMPLE_RATE = 0.1`, synchronous or bounded `asyncShadowVerification` with `DEFAULT_MAX_IN_FLIGHT_SHADOWS`) launches a parallel shadow hop on an alternate peer and compares outputs with `compareHopOutputs` (`DEFAULT_SHADOW_MIN_COSINE = 0.995`, `DEFAULT_SHADOW_MAX_ABS_DIFF = 0.15`):
  - On divergence, `resolveShadowComparison` runs a 3rd tie-breaker replica (`tryRunTieBreaker`, replaying missing history from `ActivationRing`).
  - If shadow and tie-breaker agree (`primary_faulty`), `SwarmRouter` permanently chokes the primary; the coordinator either aborts (`abortOnShadowViolation: true`, the default) or promotes the shadow.
  - If primary and tie-breaker agree (`shadow_faulty`), `SwarmRouter` permanently chokes the malicious shadow and keeps the honest primary.
  - If all three diverge (`three_way_divergence`) or no 3rd replica exists (`two_party_standoff`), the coordinator fails closed with `SwarmPipelineError('ShadowVerificationFailed')` without choking the honest primary (unless `allowUnverifiedTwoPartyFailover: true` and `abortOnShadowViolation: false` are explicitly configured).

### Swarm HTTP runtime bridges (`/v1/swarm/hop` and OpenAI chat bridge)

- `createSwarmHopHandler` (`packages/swarm/src/hop-server.ts`): exposes `POST /v1/swarm/hop` (`application/octet-stream`) for stage workers or mounted `TensorFoldServe` `adapterHandlers`. Enforces `Host` allowlists, optional Bearer auth, `ComputeWindowScheduler` / live `stageState` draining (`503` + `x-tf-stage-state`), bounded `TF-ACT/v1` decoding, stage-index checks, P-256 `witness_receipt` signing, and zeroization of request, activation, and response buffers. Ships `createReferenceStageExecutor` for deterministic integration testing.
- `createSwarmChatBridge` (`packages/swarm/src/chat-bridge.ts`): wraps `SwarmPipelineCoordinator` behind an OpenAI-compatible `POST /v1/chat/completions` endpoint supporting both buffered JSON and streaming SSE (`text/event-stream` + `data: [DONE]`), strict JSON parsing, `AbortController` disconnect propagation, and prompt/activation buffer zeroization.

## Edge gateway (@tensorfold/serve)

`@tensorfold/serve` runs as a single container (`deploy/serve/Dockerfile`, `deploy/serve/docker-compose.yml`) or standalone Node 24 CLI (`pnpm --filter @tensorfold/serve exec tensorfold-serve --config <path> [--quiet]`).

- Supported backends per target: local `unix` (`0600` owner-only Unix domain socket verified via `verifyOwnerOnlySocket`), `http` (HTTP/HTTPS with `agent: false` SSRF protection unless `allowPrivateAddresses: true` for private VLANs), and `swarm` (delegated to a `SwarmInferenceHandler`).
- Built-in endpoints:
  - `GET /healthz`: returns 200 when active backends exist, or 503 during `STAGE_DRAINING` / `STAGE_PAUSED`.
  - `GET /v1/models`: lists models served by healthy active backends along with backend types and swarm manifest hashes.
  - `GET /v1/capabilities`: aggregates active backend capabilities and stage state.
  - `GET /v1/execution/witness`: serves the verified witness document for a selected backend (optional `?model=`), returning `x-tensorfold-backend-id` and `x-tensorfold-witness-digest`.
  - `GET /v1/e2e/key`: fetches (coalescing concurrent refreshes) and re-verifies an engine's P-256-signed X25519 key announcement against its witness digest and signing key (supports `?model=` and `?backend_id=` / `X-TensorFold-Backend-Id` affinity; returns 503 during draining/paused).
  - `GET /v1/pow/challenge`: mints a stateless HMAC-signed SHA-256 Hashcash challenge.
  - `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`: rejects requests during `STAGE_DRAINING` / `STAGE_PAUSED` (503) before burning single-use blind vouchers or Hashcash PoW tokens, then performs authenticated streaming pass-through with bounded request/response limits (defaults: 4 MiB request, 16 MiB response; ceilings: 64 MiB request, 256 MiB response), `X-TensorFold-Backend-Id` / `X-TensorFold-Witness` E2EE affinity, and chunk zeroization after write.
- Mountable `adapterHandlers`: `TensorFoldServe` accepts an ordered `adapterHandlers: readonly ServeRouteHandler[]` array evaluated after built-in routes (so adapters cannot shadow auth-protected inference endpoints) and after loopback `Host` header validation (`421` on disallowed `Host`). Operators can mount marketplace adapters (`AntseedAdapter`, `GonkaAdapter`, `ChutesAdapter`, `AkashAdapter`, `OpenAiCompatAdapter`, `AntseedForgeAdapter`) and `createSwarmHopHandler` onto the same listener.
- Persistent replay/voucher storage: `SqliteSpentVoucherStore` (`packages/privacy/src/sqlite-voucher-store.ts`, backed by Node 24's built-in `node:sqlite`) provides `0600` owner-only, `O_NOFOLLOW`, `PRAGMA synchronous = FULL` persistent nullifier tracking for blind vouchers across restarts.
- Graceful shutdown: on `SIGINT` or `SIGTERM`, `TensorFoldServe.stop()` flips immediately to `STAGE_DRAINING` (reflected in `getPoolSnapshot()` and mounted adapters), returns 503 to new inference requests, waits up to `drainTimeoutMs` (default 30 seconds) for active streams, unlinks any bound Unix socket without disturbing live peers on failed startup, and zeroizes auth secrets.

## Verifiable batch compute and disaggregated training (@tensorfold/forge)

`@tensorfold/forge` extends the mesh from online inference to verifiable offline/batch compute (`quant_slice`, `calib_stats`, `disagg_train`, `synthetic_batch`) settled in 6-decimal USDC on Base via `contracts/forge/src/ForgeEscrow.sol`:

- Binary formats: `TF-FORGE/v1` signed artifact containers and `TF-GRAD/v1` compressed pseudo-gradient frames (16 MiB cap).
- Coordination and durability: `ForgeCoordinator` manages slot leases, `ForgeSybilGuard` (Hashcash PoW + per-scope RSA-2048 blind vouchers via `voucherScopedKeys`), `StreamingDiLoCoAggregator` (Trimmed Mean / Multi-Krum + outer Nesterov momentum), `ForgeVerifier` (3-layer verification + EIP-712 quorum attestations), and durable `SqliteForgeReceiptStore` (`packages/forge/src/sqlite-receipt-store.ts`, `node:sqlite`, `0600` owner-only) alongside `InMemoryForgeReceiptStore`.
- Transport, execution, and settlement bridges: `ForgeHttpServer` / `ForgeHttpClient` (direct HTTP, `0600` Unix socket, or 2-hop oblivious relay via `createForgeHop1RelayServer`), `native-executor` Unix-socket bridge to the local TensorFold engine, `ForgeEscrowRelayer` for on-chain `ForgeEscrow.sol` settlement calls, and the `antseed-forge` CLI. See [Forge](FORGE.md) for wire layouts and runtime details.

## macOS Eco Mode governor and daemon supervisor (macos-eco)

`macos-eco/` ships the `TensorFoldEco` Swift library and `tf-eco-governor` executable (`swift-tools-version: 5.10`, Swift 6 `Sendable` concurrency-safe types, macOS 14+) for Apple Silicon (`mlx_tf`) hosts.

`SystemTelemetryReader` reads only anonymous host telemetry using `ProcessInfo.thermalState`, Mach `host_statistics64`, `sysctlbyname("kern.memorystatus_vm_pressure_level")`, `IOPSCopyPowerSourcesInfo`, and IOKit `IOHIDSystem` `HIDIdleTime`. It never queries serial numbers, hardware UUIDs, hostnames, or user accounts.

`ComputeWindowSchedule` (`ComputeWindow` in Swift) shares weekly schedule semantics with `@tensorfold/swarm`'s `ComputeWindowRule` and `evaluateComputeWindows`. Both evaluators accept `"timezone"` values of `"utc"`, `"local"`, and IANA time zone identifiers (such as `"America/New_York"`), support same-day spans, overnight-wrapping spans (such as `22:00` to `06:00`), and full-day 24-hour windows when `start == end`, and resolve overlapping rules by fail-safe capacity rank (`paused` > `eco` > `full`). Both cap `drainLeadSeconds` at `maxDrainLeadSeconds: 3600` (default `120` seconds) and enter `STAGE_DRAINING` using the maximum applicable drain lead across overlapping active rules and upcoming multi-step capacity-lowering boundaries.

`EcoGovernor.evaluate` applies guardrails in strict order:

1. Pause immediately (`STAGE_PAUSED`, `shedMemoryHint: true`) on `.critical` thermal state, `.critical` memory pressure, or `.serious` thermal state when `pauseOnThermalSerious` is true (default `true`).
2. Pause when the active compute window resolves to `.paused` (`window_paused`).
3. Pause on battery discharging unless `allowOnBattery` is true and battery percentage is at or above `minBatteryPercent` (default `80`).
4. Drop to `.eco` mode (`ecoRamCeilingFraction = 0.35`, `ecoMaxParallel = 1`, `shedMemoryHint: true`, and `STAGE_DRAINING` when stepping down from `.full`) if memory pressure is `.warn`, thermal state is `.serious` (with pause disabled), or the owner used keyboard/mouse input within `ownerIdleThresholdSeconds` (default `120` seconds).
5. Otherwise run the scheduled window mode (`fullRamCeilingFraction = 0.75`, `fullMaxParallel = 4` in `.full`; `0.35` and `1` in `.eco`), emitting `STAGE_DRAINING` during the lead window before close so upstream routers migrate circuits cleanly before pause.

`EcoSupervisor` (`EcoSupervisor.swift`, `EcoSupervisorFiles.swift`) powers `tf-eco-governor --daemon`:

- Evaluates live telemetry on a clamped cadence (`--interval-ms`, default `1000`, clamped `100..60000`).
- Atomically writes `0600` JSON snapshots to `--state-file` on directive transitions and removes managed files on exit.
- Toggles an atomic `0600` pause marker file at `--pause-file` whenever `effectiveMode == .paused`, `stageState == .paused`, or `stageState == .draining` so `ForgePreemptionGate` aborts and releases active leases promptly.
- Signals a local same-UID worker PID (`--worker-pid`) with `SIGUSR1` on transition to `STAGE_DRAINING` and `SIGTERM` on transition to `STAGE_PAUSED`.

```bash
swift run --package-path macos-eco tf-eco-governor --once
swift run --package-path macos-eco tf-eco-governor --preflight
swift run --package-path macos-eco tf-eco-governor --daemon \
  --schedule ./compute-windows.json \
  --interval-ms 1000 \
  --state-file /Volumes/TensorFoldRAM/run/eco-state.json \
  --pause-file /Volumes/TensorFoldRAM/run/eco.pause \
  --worker-pid "$WORKER_PID"
```
