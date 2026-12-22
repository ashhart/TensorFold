# tensorfold-mesh

Apache-2.0 network-agnostic heterogeneous distributed inference, zero-log privacy, edge serving, marketplace adapter, and verifiable batch-compute layer for TensorFold across `mlx_tf`, `cuda`, and `vulkan_tf`.

All six workspace packages run on Node 24 built-in modules (including `node:crypto`, `node:http`, and `node:sqlite`) and sibling workspace imports with zero external runtime npm dependencies. The macOS Eco Mode governor and supervisor in `macos-eco/` build with Swift Package Manager on macOS 14+ using only `Foundation`, `Darwin`, and `IOKit`.

## System overview

```mermaid
flowchart LR
    subgraph Client["Client privacy layer (@tensorfold/privacy)"]
        PII["PiiVaultSession (randomized session tags)"]
        E2E["E2EE v4 (X25519 + AES-256-GCM)"]
        OR["Two-hop oblivious relay (58-byte AAD v2)"]
        PII --> E2E --> OR
    end

    subgraph Edge["Edge gateway (@tensorfold/serve)"]
        AUTH["Zero-IP auth (Bearer / Hashcash / Scoped BlindVouchers)"]
        GW["TensorFoldServe (zero-log pass-through + adapterHandlers)"]
        AUTH --> GW
    end

    subgraph Swarm["Swarm coordinator (@tensorfold/swarm)"]
        DIR["SwarmPeerDirectory + createSwarmChatBridge"]
        COORD["SwarmPipelineCoordinator (TF-ACT/v1 + 3-way shadow)"]
        HOP["createSwarmHopHandler (/v1/swarm/hop)"]
        MAC["Mac Studio (mlx_tf + tf-eco-governor --daemon)"]
        NV["NVIDIA RTX / H100 (cuda)"]
        AMD["AMD / Intel GPU (vulkan_tf)"]
        DIR --> COORD --> HOP
        HOP --> MAC
        HOP --> NV
        HOP --> AMD
    end

    subgraph Forge["Verifiable batch compute (@tensorfold/forge)"]
        FC["ForgeCoordinator + SqliteForgeReceiptStore"]
        FV["ForgeVerifier + StreamingDiLoCoAggregator"]
        FW["ForgeWorkerDaemon + native-executor (0600 Unix IPC)"]
        FR["ForgeEscrowRelayer -> ForgeEscrow.sol (Base USDC)"]
        FC --> FV --> FR
        FC --> FW
    end

    subgraph Adapters["Marketplace adapters (@tensorfold/adapters)"]
        REG["AdapterRegistry"]
        CH["ChutesAdapter (SN64)"]
        AK["AkashAdapter (SDL v2.0)"]
        GK["GonkaAdapter (PoC)"]
        AS["AntseedAdapter (HTTP/IPC bridge)"]
        AF["AntseedForgeAdapter (multi-escrow)"]
        OA["OpenAiCompatAdapter (Venice / Hyperbolic / private)"]
        REG --> CH
        REG --> AK
        REG --> GK
        REG --> AS
        REG --> OA
    end

    OR --> AUTH
    GW --> COORD
    GW --> REG
    GW --> AF
    AF --> FC
```

## Package and directory layout

| Path | Package or target | Responsibility |
|---|---|---|
| `packages/core` | `@tensorfold/core` | `TF-ACT/v1` binary framing (`BF16` and `INT8_BLK64`), `E2EE v4` crypto and P-256 key announcements, `witness_receipt` signing and verification, `/v1/capabilities` parsing, SSRF address guard (`address-guard.ts`), shared primitives (`json-strict.ts`, `net-utils.ts`, `unix-socket.ts`, `x25519.ts`), `TensorFoldEngineClient` (`agent: false` HTTP/Unix IPC), canonical 90-key `ZeroLogLogger` |
| `packages/privacy` | `@tensorfold/privacy` | `PiiVaultSession` with randomized 6-hex per-session placeholder tags and streaming rehydration, 2-hop oblivious relay v2 (`wrapTwoHopEnvelope`, `openHop1Envelope`, `openHop2Envelope`, `sealRelayReply`, `openRelayReply`), RSA-2048 FDH blind vouchers (`assertDistinctScopedKeys`, `SpentVoucherStore`, durable `0600` `SqliteSpentVoucherStore`), stateless SHA-256 Hashcash PoW, `BoundedNonceCache` |
| `packages/swarm` | `@tensorfold/swarm` | Deterministic `tensorfold://swarm/<sha256>` manifests, rarest-shard-first placement with Eco Mode RAM multiplier, `SwarmRouter` peer scoring with 5% optimistic unchoking, `ComputeWindowRule` and `evaluateComputeWindows` scheduler, `ActivationRing`, `SwarmPipelineCoordinator` with 3-way Byzantine shadow tie-breaking, signed `SwarmPeerDirectory`, `createSwarmHopHandler` (`/v1/swarm/hop`), `createSwarmChatBridge` (OpenAI JSON/SSE bridge) |
| `packages/serve` | `@tensorfold/serve` | `TensorFoldServe` OpenAI-compatible HTTP and `0600` Unix-socket gateway (`tensorfold-serve` CLI), mountable `adapterHandlers`, loopback `Host` header DNS-rebinding guard (`421`), multi-backend `/v1/e2e/key` -> `X-TensorFold-Backend-Id` affinity, `BackendPool`, `ServeAuthenticator`, `evaluateOperatorPreflight`, zero-decryption `E2EE v4` pass-through |
| `packages/adapters` | `@tensorfold/adapters` | `AdapterRegistry`, loopback `Host`-guarded HTTP handlers (`http-guard.ts`), `ChutesAdapter`, `AkashAdapter` and `generateAkashSdl`, `GonkaAdapter`, `AntseedAdapter`, `AntseedForgeAdapter`, `OpenAiCompatAdapter` |
| `packages/forge` | `@tensorfold/forge` | Antseed Forge verifiable batch compute & disaggregated training (`TF-FORGE/v1`, `TF-GRAD/v1`, `MerkleSegmentStore`, 3-layer `ForgeVerifier`, `StreamingDiLoCoAggregator`, `ForgeCoordinator`, per-scope `ForgeSybilGuard`, durable `0600` `SqliteForgeReceiptStore`, Eco-preemptible `ForgeWorkerDaemon`, `native-executor` Unix-socket bridge, `ForgeEscrowRelayer`, 2-hop oblivious relay transport, `antseed-forge` CLI) |
| `contracts/forge` | `ForgeEscrow.sol` | Self-contained Foundry Base USDC escrow contract with EIP-712 multi-verifier quorum, permissionless self-claim escape hatch, pause symmetry, and optional Byzantine stake slashing |
| `macos-eco` | `TensorFoldEco` / `tf-eco-governor` | Swift library, continuous `EcoSupervisor` daemon (`--daemon`, `--state-file`, `--pause-file`, `--worker-pid`), and CLI for macOS 14+ monitoring thermal state, memory pressure, battery state, HID idle time, and scheduled `ComputeWindow` policies |
| `deploy` | Deployment recipes | Digest-pinned Dockerfiles, local-build Docker Compose stacks (`serve`, `cuda`, `cuda` CC-On with mandatory `cc-preflight.sh` + CVM/attestation gates, `vulkan`, `gonka`, `forge`), Akash SDL manifests, Bittensor Chutes chute script, RunPod template, macOS `launchd` and RAM-verified MLX launchers, `verify_deploy_recipes.sh`, `verify_zero_log.sh`, and `deploy/forge/smoke-verify.sh` smoke verifiers |
| `tests/e2e` | End-to-end suite | Cross-package inference, privacy, negative security, and Forge integration tests run via `node --test` |

## Marketplace compatibility

| Network or target | Adapter export (`@tensorfold/adapters`) | Deployment recipe | Integration boundary |
|---|---|---|---|
| Bittensor Subnet 64 (Chutes) | `ChutesAdapter` | `deploy/chutes/tensorfold_chute.py` | Local `0600` Unix-socket TensorFold backend (`cuda` or `vulkan_tf`) verified on startup before serving Chutes cords |
| Akash Network | `AkashAdapter`, `generateAkashSdl` | `deploy/akash/tensorfold-cuda.sdl.yaml`, `deploy/akash/tensorfold-vulkan.sdl.yaml` | Ephemeral RAM-backed SDL v2.0 deployments (`TENSORFOLD_IPC_MODE=tcp`, HTTP port `8000` exposed `as: 80` for Akash HTTPS ingress or TLS proxy/WireGuard termination), pinned binary SHA-256, and pinned model commit SHA |
| Gonka | `GonkaAdapter` | `deploy/gonka/docker-compose.yml` | Two-container compose sharing a RAM-only `tmpfs` `0600` Unix socket, attaching deterministic P-256 `witness_receipt` signatures to Proof-of-Compute submissions |
| Antseed Inference | `AntseedAdapter` | External HTTP or `0600` Unix-socket IPC (`adapterHandlers`) | Clean-room Apache-2.0 bridge communicating strictly over network HTTP or Unix-socket IPC with zero GPL library linkage |
| Antseed Forge | `AntseedForgeAdapter` | `deploy/forge/docker-compose.yml`, `deploy/forge/mlx/start-forge-worker.sh`, `contracts/forge/src/ForgeEscrow.sol` | Multi-escrow `/v1/adapter/antseed/forge/descriptor` and job status endpoints settled in 6-decimal USDC on Base via EIP-712 verifier quorum |
| Venice, Hyperbolic, and private meshes | `OpenAiCompatAdapter` | `deploy/serve/`, `deploy/cuda/`, `deploy/vulkan/`, `deploy/mlx/`, `macos-eco/` | OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, and `/v1/responses` routing with optional `E2EE v4` pass-through, mounted `adapterHandlers`, and multi-timezone compute windows |

## Quickstart

Requires Node 24 or newer and `pnpm` (Corepack enabled). Running `test:swift` requires macOS 14+ with Swift 5.10+; running `test:contracts` requires Foundry (`forge`).

```bash
pnpm install
pnpm run build
pnpm run typecheck
pnpm test
pnpm run test:e2e
pnpm run test:contracts
pnpm run test:swift
bash deploy/smoke/verify_deploy_recipes.sh
bash deploy/smoke/verify_zero_log.sh --self-test
bash deploy/forge/smoke-verify.sh --self-test
```

Start the edge gateway with a validated JSON configuration file:

```bash
export TENSORFOLD_API_KEY="$(openssl rand -hex 32)"
pnpm --filter @tensorfold/serve exec tensorfold-serve --config ./serve.config.json
# Or directly after pnpm run build:
node packages/serve/dist/src/cli.js --config ./serve.config.json
```

Run Antseed Forge preflight, manifest verification, artifact inspection, or daemon services:

```bash
pnpm --filter @tensorfold/forge exec antseed-forge preflight
# Or directly after pnpm run build:
node packages/forge/dist/src/cli.js preflight
```

Run the continuous Apple Silicon Eco Mode supervisor (`macos-eco`):

```bash
swift run --package-path macos-eco tf-eco-governor --daemon \
  --schedule ./compute-windows.json \
  --state-file /Volumes/TensorFoldRAM/run/eco-state.json \
  --pause-file /Volumes/TensorFoldRAM/run/eco.pause \
  --worker-pid "$WORKER_PID"
```

Verify any live HTTP/HTTPS or `0600` Unix-socket TensorFold endpoint for capabilities, execution witness integrity, E2EE key binding, and zero disk writes (pass Bearer tokens strictly via `TENSORFOLD_API_KEY` or `--api-key-file <0600-path>`, never CLI argv; use `docker exec` or a shared `tensorfold_run` volume when inspecting a container-private `/run/tensorfold/worker.sock`):

```bash
# Host macOS MLX worker (RAM disk socket):
bash deploy/smoke/verify_zero_log.sh \
  --unix-socket /Volumes/TensorFoldRAM/run/worker.sock \
  --watch-dir /tmp

# Authenticated HTTPS endpoint using a 0600 key file:
# bash deploy/smoke/verify_zero_log.sh \
#   --url https://127.0.0.1:8443 \
#   --api-key-file ~/.config/tensorfold/api.key \
#   --watch-dir /tmp
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): shared core primitives, wire protocols (`TF-ACT/v1`, `E2EE v4`, P-256 `witness_receipt`, `/v1/capabilities`), heterogeneous swarm routing and HTTP bridges, `@tensorfold/serve`, `@tensorfold/forge`, and `macos-eco`.
- [Security](docs/SECURITY.md): zero-log code and container invariants, cryptographic privacy stack, Wave 1–3 hardening guarantees, operator defense-in-depth checklist, and hardware trust boundaries.
- [Forge](docs/FORGE.md): Antseed Forge verifiable batch compute & Byzantine-resilient Streaming-DiLoCo protocol, `TF-FORGE/v1` and `TF-GRAD/v1` wire formats, SQLite durability, `native-executor`, `ForgeEscrowRelayer`, `ForgeEscrow.sol` EIP-712 settlement, and 4-tier privacy boundaries.
- [Networks](docs/NETWORKS.md): operator deployment guides and adapter wiring for Chutes, Akash, Gonka, Antseed Inference, Antseed Forge, and OpenAI-compatible or private homelab meshes.

## License

Apache-2.0. See [LICENSE](LICENSE).
