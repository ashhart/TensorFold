# Antseed Forge

Antseed Forge distributes offline and batch AI compute across heterogeneous TensorFold workers (`mlx_tf`, `cuda`, and `vulkan_tf`) without central accounts, IP rate-limit tables, or raw payload logs. Sponsors publish P-256-signed `ForgeJobManifest` descriptors addressed by magnet URI (`antseed://forge/<manifestHash>?kind=<workload>&slots=<n>`), workers claim bounded slot leases over direct HTTP, owner-only `0600` Unix sockets, or a 2-hop oblivious relay, and verifiers issue EIP-712 quorum attestations settled in 6-decimal USDC on Base through `ForgeEscrow.sol`.

## Workload types

Forge supports four deterministic workload classes. All four emit `TF-FORGE/v1` binary artifacts signed with a P-256 execution witness receipt.

| Workload kind | Unit of work per slot | Primary tensors | Verification gates | Round model |
|---|---|---|---|---|
| `quant_slice` | Quantize a subset of layers or MoE experts to `targetBitWidths` | `weights` (`f32`), `scales` (`f32`), `qweight` (`i8`) | Gate 1 P-256 witness + replay guard; Gate 2 plain and Hessian proxy error bounds (`maxPlainErr`, `maxProxyErr`); Gate 3 held-out input perturbation check (`maxHeldoutErr`) | Single round, `slotCount` independent slots |
| `calib_stats` | Compute activation second-moment covariance for one calibration shard | `covariance` (`f32`, `[hiddenDim, hiddenDim]`), `calib.mean` (`f32`) | Gate 1 P-256 witness; Gate 2 finite entries, non-negative diagonal, and matrix symmetry within `symmetryTolerance` | Single round, `slotCount` independent slots |
| `disagg_train` | Run `innerSteps` local optimizer steps and submit one compressed pseudo-gradient | `grad_frame` (`u8`, `TF-GRAD/v1` payload) | Gate 1 P-256 witness; Gate 2 `TF-GRAD/v1` checksum, `totalParams`/`innerSteps` match, L2 norm bounds; Gate 3 optional held-out loss probe + Byzantine robust aggregation | Multi-round (`maxRounds`), `targetQuorum + overcommitExtra` slots per round |
| `synthetic_batch` | Generate deterministic token batches for `promptsPerBatch` prompts | `outputs` (`u32`), `seed_commitment` (`u8`, 32 bytes) | Gate 1 P-256 witness; Gate 2 non-zero `topkLogitSha256`, token budget bounds, and `SHA-256("antseed-forge-synth-seed-v1\n" + seedPrefixHex:jobHash:round:slot)` commitment | Single round, `slotCount` independent slots |

## Binary wire layouts

Both container formats stay within the `16 MiB` (`16,777,216` bytes) single-frame ceiling and verify whole-frame SHA-256 digests before parsing JSON headers or allocating tensor buffers.

### TF-FORGE/v1 artifact container (`packages/forge/src/artifact-format.ts`)

| Offset | Size (bytes) | Field | Encoding and validation |
|---|---|---|---|
| `0` | `4` | Magic | ASCII `TFFG` (`0x54 0x46 0x46 0x47`) |
| `4` | `1` | Version | `1` |
| `5` | `3` | Reserved | Must be `0x00 0x00 0x00` (fail-closed `NonZeroReserved`) |
| `8` | `4` | `headerJsonLen` | Unsigned big-endian `u32`, `1..262144` (`256 KiB` cap) |
| `12` | `headerJsonLen` | Canonical JSON header | UTF-8 strict JSON (`parseJsonStrict` from `@tensorfold/core`, rejecting prototype-pollution keys); declares `jobHash`, `slotIndex`, `roundIndex`, `workloadKind`, `workerAnonId`, `workerPayoutAddress`, `backend`, `nonceHex`, `timestampMs`, P-256 witness fields, up to 64 contiguous tensor descriptors (each carrying `name`, `dtype`, `shape`, `offset`, `byteLength`, `sha256`), and up to 64 finite `metrics` |
| `12 + headerJsonLen` | `payloadLen` | Contiguous tensor payload | Zero gaps, zero overlap, zero trailing garbage; every tensor slice matches its declared `sha256` |
| `total - 32` | `32` | Whole-artifact digest | `SHA-256(bytes[0 .. total - 32])`, checked with `timingSafeEqual` prior to JSON parsing |

### TF-GRAD/v1 pseudo-gradient frame (`packages/forge/src/grad-codec.ts`)

| Offset | Size (bytes) | Field | Encoding and validation |
|---|---|---|---|
| `0` | `4` | Magic | ASCII `TFGR` (`0x54 0x46 0x47 0x52`) |
| `4` | `1` | Version | `1` |
| `5` | `1` | Mode | `1` = `DENSE_INT8_BLK64`, `2` = `TOPK_INT8_BLK64` |
| `6` | `4` | `totalParams` | `u32` big-endian, `1..16777216` |
| `10` | `4` | `nonZeroCount` | `u32` big-endian (`== totalParams` in dense mode; `1..totalParams` in Top-K mode) |
| `14` | `4` | `stepIndex` | `u32` big-endian round index |
| `18` | `4` | `innerSteps` | `u32` big-endian local steps (`>= 1`) |
| `22` | `4` | `l2Norm` | IEEE-754 `f32` big-endian finite non-negative gradient L2 norm |
| `26` | `4` | `payloadLen` | `u32` big-endian exact payload byte count |
| `30` | `6` | Reserved | Must be all zero bytes |
| `36` | `32` | Frame SHA-256 | `SHA-256(header[0..36] || payload)`, verified before decoding |
| `68` | `payloadLen` | Payload | Dense mode: `INT8_BLK64` quantized blocks (`ceil(n/64)*4 + n` bytes). Top-K mode: `nonZeroCount` strictly ascending `u32` little-endian indices followed by `INT8_BLK64` quantized values |

## Three-layer verification and Byzantine-resilient Streaming-DiLoCo

### Verification pipeline and quorum settlement (`packages/forge/src/verifier.ts`, `runtime.ts`)

`ForgeVerifier` requires an explicit sponsor-derived `escrowJobIdBytes32` (or manifest `escrowSponsorAddress` + `escrowSaltHex` matching `ForgeEscrow.computeJobId`) and computes a deterministic manifest-derived receipt `expiry` (`manifest.expiresAtUnix + 86_400`, matching `ForgeEscrow.CLAIM_GRACE_PERIOD`) so independent verifiers processing the same artifact at different arrival times sign the identical EIP-712 digest. Before issuing a `ForgePayoutAttestation`, each verifier runs three fail-closed stages:

1. Gate 1 (cryptographic provenance and replay protection): Unpacks `TF-FORGE/v1`, checks `jobHash`, `slotIndex`, `backend`, `timestampMs` skew (`DEFAULT_MAX_SKEW_MS = 60_000`), and canonical witness path (`<model>/<backend>/<tp_or_pp>/<quant>/<modality>`). Computes `bindingHex = SHA-256("antseed-forge-witness-binding-v1\n" + canonicalJson(unsignedHeader))` and verifies the worker's IEEE-P1363 P-256 `witnessReceiptSigHex` before inserting the nonce into `BoundedNonceCache`.
2. Gate 2 (deterministic mathematical checks): Validates workload invariants directly on the unpacked tensors (verifier-reconstructed `qweight * scales` quantization error for `quant_slice`, symmetric PSD covariance with quadratic-form probes for `calib_stats`, `TF-GRAD/v1` checksum and L2 norm range for `disagg_train`, seed commitment and token bounds for `synthetic_batch`). Wire-format and settlement feasibility bounds (`hiddenDim <= 2047` for `calib_stats`, `totalParams <= 4_194_261` (`FORGE_MAX_CHECKPOINT_PARAMS`, 16 MiB `TFCP` frame limit) for `disagg_train`, `minQuorumVerifiers <= 32` (`FORGE_MAX_VERIFIERS`, matching `ForgeEscrow.sol`), and bounded `synthetic_batch` payloads) are enforced upfront at manifest validation.
3. Gate 3 (held-out challenge): Evaluates secret sponsor-held inputs (`heldoutInputs` for `quant_slice`, `evaluateHeldoutLoss` probe step for `disagg_train`, or `customHeldoutCheck`). Rejections reopen the slot immediately and choke Byzantine workers in `ForgeCoordinator`.

`createForgeSubmissionEvaluator` supports multi-verifier pipelines (`verifiers[]`), merges quorum attestations with `mergeQuorumAttestations` (sorting EVM signatures in strictly ascending signer address order for `ForgeEscrow.sol`), distinguishes compute completion from on-chain `payoutReady`, passes durable `ForgeAttestedSlotMetadata` (never mutable raw artifact buffers) to `onSlotAttested`, and isolates observer callbacks (`onSlotAttested`, `onRoundCompleted`) behind a post-commit retryable notification queue (`retryFailedNotifications()`).

### Streaming-DiLoCo aggregation, round checkpoints, and durable receipt storage

For `disagg_train` jobs, `ForgeCoordinator` requires an `onEvaluateSubmission` evaluator by default (`EvaluatorRequired` otherwise; pass `allowSchedulingOnlyMode: true` only for scheduling-only tests) and opens `targetQuorum + overcommitExtra` slots per round so slow or preempted Eco workers do not stall synchronization. As soon as `targetQuorum` verified gradients arrive, the round prepares the checkpoint and persists the full receipt batch before committing the aggregator or advancing the round (rolling back cleanly without worker penalty on transient receipt-store write errors), cancels remaining straggler leases (causing workers to abort immediately upon receiving a terminal `LeaseClosed` heartbeat response), publishes round `r + 1`'s `TFCP` binary checkpoint at `GET /v1/forge/checkpoints/:jobHash/:roundIndex`, and exposes every participating worker's final receipt via worker-scoped `GET /v1/forge/receipts/:leaseId`.

Receipt durability (`packages/forge/src/coordinator-receipt-store.ts`, `packages/forge/src/sqlite-receipt-store.ts`):

- Receipt `status: 'attested'` is reserved strictly for accepted outcomes carrying a valid attestation; accepted outcomes without an attestation record `status: 'accepted_unattested'` (`payoutReady: false`).
- `InMemoryForgeReceiptStore` isolates unexpired `'attested'` receipts from `'pending'` and non-attested traffic, reserves protected capacity before issuing new paid leases (`ReceiptStoreFull` / HTTP `503`) unless a durable `overflowStore` fallback is configured, and never silently evicts unexpired attested receipts.
- `SqliteForgeReceiptStore` (`packages/forge/src/sqlite-receipt-store.ts`) persists Forge lease receipts across coordinator restarts using Node 24's built-in `node:sqlite` (`0600` owner-only database file and sibling checks, `O_NOFOLLOW`, owner-only non-group/world-writable parent directory checks, strict JSON + BigInt revival) implementing the `ForgeReceiptStore` interface directly or as an `overflowStore`.

`StreamingDiLoCoAggregator` (`packages/forge/src/aggregator.ts`, `aggregator-math.ts`) filters and merges accepted worker pseudo-gradients before updating outer weights:

- Coordinate-wise Trimmed Mean (`byzantineMode: 'trimmed_mean'`): Drops the highest and lowest `floor(maxByzantineFraction * n)` values per coordinate and averages the interior.
- Multi-Krum + coordinate-wise median (`byzantineMode: 'krum_median'`): Scores each worker by summed squared distance to its nearest `n - f - 2` peers and excludes high-score outliers.
- Cosine and norm-ratio outlier rejection: Flags workers whose cosine similarity to the robust direction drops below `DEFAULT_COSINE_THRESHOLD` or whose norm exceeds `DEFAULT_NORM_RATIO_LIMIT` times or falls below `DEFAULT_MIN_NORM_RATIO` times the robust reference norm, returning `rejectedByzantineWorkers` so `ForgeCoordinator` permanently chokes them.
- Outer Nesterov momentum update: Updates `v_{r+1} = outerMomentum * v_r + delta_agg` and `w_{r+1} = w_r - outerLr * (outerMomentum * v_{r+1} + delta_agg)`, then commits `checkpointSha256` over domain `antseed-forge-checkpoint-v1\n`.

## Base USDC escrow settlement, relayer, and native executor

### ForgeEscrow.sol (`contracts/forge/src/ForgeEscrow.sol`)

`ForgeEscrow.sol` holds sponsor budgets in integer 6-decimal USDC base units (no floating-point accounting) with per-job custody isolation and `nonReentrant` guards on every state-mutating external call:

- Deterministic sponsor-bound `jobId`: `createJob` derives `jobId = computeJobId(msg.sender, jobSpecHash, salt) = keccak256(abi.encode(msg.sender, jobSpecHash, salt))`, preventing front-running or squatting of job IDs before sponsor funding.
- EIP-712 domain (`packages/forge/src/eip712.ts`, `eip712-encoding.ts`, and `ForgeEscrow.sol`): `name = "AntseedForgeEscrow"`, `version = "1"`, bound to `block.chainid` and `address(this)`.
- Typed structs:
  - `VerifySlot(bytes32 jobId,bytes32 slotHash,bytes32 artifactHash,address payoutRecipient,uint256 amountUsdc,uint64 expiry)`
  - `SlashWorker(bytes32 jobId,bytes32 workerKeyHash,bytes32 evidenceHash,uint64 expiry)`
- Quorum enforcement: `claimSlotPayout` requires at least `quorumM` distinct authorized verifier signatures sorted in strictly ascending signer address order, enforces canonical low-s secp256k1 signatures (`s <= SECP256K1N_HALF`), rejects sponsor self-verification (`SponsorCannotBeVerifier`), and marks `claimedSlots[jobId][slotHash] = true` before transferring USDC.
- Permissionless self-claim and slash grace window: Any relayer or the worker's stealth payout address can submit a valid quorum receipt directly on-chain without coordinator participation. Worker unstaking (`unstakeAfterJob`) and sponsor reclaims (`reclaimExpiredBudget`) unlock only after `deadline + 24 hours` (`CLAIM_GRACE_PERIOD`), preventing last-second slash evasion; slashed stakes transfer directly to the immutable non-sponsor `slashSink` rather than back to the sponsor.
- Pause symmetry: `setNewJobsPaused(true)` blocks only `createJob`. Worker payouts (`claimSlotPayout`), post-grace unstaking (`unstakeAfterJob`), slashing (`slashByzantineWorker`), and post-grace sponsor budget reclaims (`reclaimExpiredBudget`) stay permanently open.

### ForgeEscrowRelayer and native-executor bridge

- `ForgeEscrowRelayer`: encodes ABI calldata and submits verified EIP-712 quorum payout attestations (`claimSlotPayout`) and reads job/slot/ERC-20 state (`getChainId`, `getJob`, `isSlotClaimed`, `isReceiptClaimed`, `getErc20Balance`) against `ForgeEscrow.sol` over JSON-RPC with pure-JS secp256k1 raw transaction signing, SSRF-guarded HTTP (`agent: false`), and zero-log error sanitization, keeping private signing keys out of logs and worker hosts.
- `native-executor` Unix-socket bridge: connects `ForgeWorkerDaemon` to a local TensorFold engine over an owner-only `0600` Unix domain socket (`verifyOwnerOnlySocket`), executing real `quant_slice`, `calib_stats`, `disagg_train`, and `synthetic_batch` slots against local GPU/Apple Silicon hardware and attaching engine-signed P-256 execution witnesses. `ForgeWorkerDaemon` fails closed unless a real executor is wired or `allowSimulatedExecutor: true` is explicitly passed for tests (whether `executor` is omitted or `createReferenceForgeExecutor` is passed).

## Privacy model, Sybil defense, and Eco cooperative preemption

### Zero-log, per-scope Sybil guard, and 2-hop oblivious relay

- Identity separation: `ForgeWorkerDaemon` generates an ephemeral P-256 `witnessKeyPair` and derives `workerAnonId = SHA-256(pubkey).slice(0, 32)`. Claim requests send only `workerAnonId`; the stealth EVM `payoutAddress` appears only inside the signed `TF-FORGE/v1` artifact for EIP-712 escrow settlement.
- Zero-IP Sybil protection (`ForgeSybilGuard`, `packages/forge/src/coordinator-sybil.ts`): `ForgeCoordinator` never accepts, logs, or stores client IP addresses. Anonymous claim gating supports:
  - Stateless HMAC-signed SHA-256 Hashcash PoW (`GET /v1/forge/pow/challenge`).
  - RSA-2048 FDH blind vouchers configured via per-scope `voucherScopedKeys` (using `assertDistinctScopedKeys` from `@tensorfold/privacy` to reject duplicate RSA moduli across `(tierId, epoch)` scopes; single-key legacy `voucherIssuerPubKey` requires one explicit `voucherExpectedTierId` and one pinned epoch). Spent nullifiers can be persisted across restarts via `SqliteSpentVoucherStore` (`SpentVoucherStoreLike`).
- 2-hop oblivious relay (`POST /v1/forge/relay` and `createForgeHop1RelayServer`): `ForgeHttpClient` wraps every request (`manifests`, `claims`, `heartbeat`, `release`, binary `submit`, `checkpoints`, `receipts`, and `status`) in two nested X25519 + HKDF-SHA256 + AES-256-GCM v2 onion layers with 58-byte AAD-timestamped headers (`tensorfold-oblivious-hop1/v1` and `tensorfold-oblivious-hop2/v1`, enforcing `maxEnvelopeAgeMs + maxFutureSkewMs < nonceCache.ttlMs`). Hop 1 sees only the worker IP and Hop 2's URL; the coordinator (Hop 2) sees only Hop 1's IP, dispatches the inner request, and seals the reply under a per-request 32-byte `replyKey` (`tensorfold-oblivious-reply/v1`). Both hops enforce SSRF guards (`assertPublicAddress`, `agent: false` pinned DNS lookup, `redirect: 'error'`) and verify replay nonces before mutating state.
- Stage-aware health reporting: `GET /v1/forge/health` reflects live coordinator `stageState` (`STAGE_ACTIVE`, `STAGE_DRAINING`, or `STAGE_PAUSED`), returning HTTP `503` with `X-TensorFold-Stage-State` when draining or paused so upstream load balancers and adapters stop routing new claims cleanly.
- Memory hygiene: `ZeroLogLogger` redacts or throws on the canonical 90-key `FORBIDDEN_LOG_KEYS` set from `@tensorfold/core`, `sanitizeChildEnv` strips secret env vars, default Forge loggers use a silent no-op sink (`sink: () => {}`), and `secureZero` wipes transient `Float32Array`, `Uint8Array`, HTTP chunk, and reply key buffers in `finally` blocks.

### Enforced 4-tier privacy boundaries (`packages/forge/src/privacy-tier.ts`)

Software zero-log flags, read-only root filesystems, RAM `tmpfs`/`ram://`, `RLIMIT_CORE=0`, owner-only `0600` Unix sockets, macOS SIP, and 2-hop oblivious relays protect disk hygiene and network metadata — they do **not** encrypt live host RAM or GPU VRAM against a root-privileged or physical host owner. Never claim hardware TEE protection where software zero-log controls are used. Every `ForgeJobManifest` enforces an explicit `requiredPrivacyTier` across both `ForgeCoordinator.claimSlot` and `ForgeVerifier.verifyArtifact` with fail-closed downgrade prevention:

| Privacy tier | Allowed workers | Trust boundary |
|---|---|---|
| `public_open` | Any backend (`mlx_tf`, `cuda`, `vulkan_tf`) | Public weights and public corpora only. |
| `zero_log_ephemeral` | Hardened zero-log workers (`zero_log_ephemeral`, `federated_local_data`, `hardware_tee`) | Software defense-in-depth only: zero disk logs, zero IP storage, zero telemetry, `secureZero` RAM hygiene, 2-hop blind relay. Protects against disk forensics and network correlation, **not** a hostile root host operator inspecting live RAM/VRAM. |
| `federated_local_data` | Strictly `federated_local_data` workers | Raw private training data never leaves the data owner's device; only bounded/DP-noised weight deltas (`TF-GRAD/v1`) traverse the wire. |
| `hardware_tee` | Strictly `hardware_tee` (`nvidia_cc_tdx`, `nvidia_cc_sev_snp`, `intel_tdx`, `amd_sev_snp`) | Hardware-encrypted guest RAM, GPU HBM, and PCIe traffic against host `root`. Fails closed unless a configured `verifyTeeQuote` verifier validates the non-expired hardware quote (`quoteHashHex` matches `quoteBase64`, optional `challengeNonceHex`), `measurementSha256` matches `requiredTeeMeasurements`, and the submitted `TF-FORGE/v1` artifact header commits the matching `teeMeasurementSha256` and enclave key binding under the witness P-256 signature. |

### Eco cooperative preemption (`packages/forge/src/preemption.ts`, `worker.ts`)

`ForgePreemptionGate` evaluates pause file presence (`pauseFilePath`, toggled atomically by `tf-eco-governor --daemon --pause-file`), local inference count, thermal state (`serious`/`critical`), battery level, blocked foreground creative or inference processes, RAM headroom, GPU utilization, hourly duty cycle, and compute windows. Any probe error fails closed to `STAGE_PAUSED`.

During active slot execution, `ForgeWorkerDaemon` polls `ForgePreemptionGate` every `pollIntervalMs` (default `100 ms`). When `shouldAbortActive` fires, the daemon aborts the executor's `AbortSignal` and calls `releaseLease` immediately, returning the slot to `open` in under `500 ms` so another peer can finish it without waiting for lease expiry. `AntseedForgeAdapter` mirrors `STAGE_DRAINING` and `STAGE_PAUSED` as HTTP `503` with `Retry-After` on `/v1/adapter/antseed/forge/descriptor`, `/v1/adapter/antseed/forge/jobs`, and `/v1/adapter/antseed/forge/jobs/:jobHash`, and exposes post-completion status and `payoutReady` via `GET /v1/adapter/antseed/forge/jobs?includeCompleted=true` and `GET /v1/adapter/antseed/forge/jobs/:jobHash`.

## Quickstart

### 1. CLI inspection and daemon commands (`antseed-forge`)

`antseed-forge` (`pnpm --filter @tensorfold/forge exec antseed-forge` or `node packages/forge/dist/src/cli.js`) provides inspection utilities and long-running daemon subcommands:

- `preflight`: print the anonymous hardware/security readiness checklist JSON (checking `RLIMIT_CORE=0`, `TF_ZERO_LOG=1`, telemetry/cache disable flags, and privacy boundary notice).
- `verify-magnet <uri>`: parse and validate an `antseed://forge/<hash>` magnet URI.
- `inspect-artifact <file> [--show-payout]`: unpack and verify a `TF-FORGE/v1` binary artifact file (`O_NOFOLLOW`, 16 MiB cap).
- `serve-coordinator`: run a `ForgeCoordinator` + `ForgeHttpServer` daemon (HTTP and/or `0600` Unix socket, optional `SqliteForgeReceiptStore` persistence via `--receipt-db`, optional Hop 2 oblivious relay endpoint; programmatic `ForgeCoordinator` also accepts `SqliteSpentVoucherStore` for persistent blind-voucher nullifiers).
- `serve-relay --hop <1|2>`: run a standalone ephemeral X25519 Hop 1 or Hop 2 oblivious relay (`createForgeObliviousRelayServer`) forwarding encrypted onion envelopes without logging client IPs or inner payloads.
- `run-worker`: run a `ForgeWorkerDaemon` connected to a coordinator (directly or via 2-hop relay) and a local `0600` Unix-socket TensorFold backend via `native-executor` with `ForgePreemptionGate` Eco controls.

```bash
export TF_ZERO_LOG=1 RLIMIT_CORE=0 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 CUDA_CACHE_DISABLE=1
ulimit -c 0

pnpm --filter @tensorfold/forge exec antseed-forge preflight
pnpm --filter @tensorfold/forge exec antseed-forge verify-magnet "antseed://forge/<64-hex-hash>?kind=quant_slice&slots=16"
pnpm --filter @tensorfold/forge exec antseed-forge inspect-artifact /path/to/slot0.tffg
```

### 2. Apple Silicon (`mlx_tf`) Eco worker

```bash
# Mount a 4 GiB RAM-backed tmpfs volume on macOS so zero scratch touches SSD
RAM_DEV=$(hdiutil attach -nomount ram://8388608 | awk '{print $1}')
diskutil erasevolume APFS TensorFoldRAM "$RAM_DEV"
chmod 0700 /Volumes/TensorFoldRAM

export TENSORFOLD_BIN="/usr/local/bin/tensorfold"
export TENSORFOLD_SHA256="<64-hex-sha256-of-tensorfold-binary>"
export TENSORFOLD_MODEL="org/repo@<40-char-lowercase-hex-commit-sha>"
export TENSORFOLD_RUNTIME_DIR="/Volumes/TensorFoldRAM/forge"
export TF_ECO_MODE=1
bash deploy/forge/mlx/start-forge-worker.sh
```

### 3. Linux GPU workers (`cuda` and `vulkan_tf`) via hardened Docker Compose

```bash
export TENSORFOLD_SHA256="<64-hex-sha256-of-tensorfold-binary>"
export TENSORFOLD_MODEL="org/repo@<40-char-lowercase-hex-commit-sha>"

# NVIDIA CUDA worker
docker compose -f deploy/forge/docker-compose.yml --profile cuda up -d

# AMD RDNA / Intel Arc Vulkan worker
docker compose -f deploy/forge/docker-compose.yml --profile vulkan up -d
```

### 4. Build and run TypeScript, E2E, smoke, and Solidity test suites

```bash
# TypeScript packages (Node 24)
pnpm --filter @tensorfold/forge build
pnpm --filter @tensorfold/forge typecheck
pnpm --filter @tensorfold/forge test
pnpm --filter @tensorfold/adapters build
pnpm --filter @tensorfold/adapters test
node --test tests/e2e/forge-e2e.test.mjs

# Forge zero-log & launcher smoke verifier
bash deploy/forge/smoke-verify.sh --self-test

# ForgeEscrow Solidity tests
pnpm run test:contracts
```
