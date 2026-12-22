# Network and marketplace deployment guides

`tensorfold-mesh` decouples inference and batch-compute execution from marketplace protocols. Every network adapter lives in `@tensorfold/adapters` (behind `AdapterRegistry` for inference networks, plus `AntseedForgeAdapter` for Antseed Forge), and each target pairs with a hardened recipe under `deploy/`.

All deployment entrypoints fail closed on two supply-chain pins:

- `TENSORFOLD_MODEL` must match `org/repo@<40-char-lowercase-hex-commit-sha>`. Mutable refs such as `main` or `latest` are refused.
- `TENSORFOLD_SHA256` (or `TENSORFOLD_EXPECTED_BIN_SHA256`) must match a non-zero 64-character hex SHA-256 digest of the TensorFold release binary.

## Mounting marketplace adapters on TensorFoldServe

All six adapters (`ChutesAdapter`, `AkashAdapter`, `GonkaAdapter`, `AntseedAdapter`, `AntseedForgeAdapter`, and `OpenAiCompatAdapter`) wrap their HTTP endpoints with `createGuardedAdapterHandler` (`packages/adapters/src/http-guard.ts`), enforcing loopback `Host` header DNS-rebinding checks (`421` on disallowed `Host`) and sanitized error responses.

You can mount one or more adapters (and optional `createSwarmHopHandler` routes) directly onto a single `TensorFoldServe` listener via `adapterHandlers` (`ServeRouteHandler[]`):

- `TensorFoldServe` validates the loopback `Host` header (`421`) before any route runs.
- Built-in routes (`/healthz`, `/v1/models`, `/v1/capabilities`, `/v1/execution/witness`, `/v1/e2e/key`, `/v1/pow/challenge`, and auth-gated `/v1/chat/completions`, `/v1/completions`, `/v1/responses`) execute first, so adapters cannot shadow inference authentication.
- Mounted adapters read live state from `serve.getPoolSnapshot()`, automatically mirroring `STAGE_DRAINING` and `STAGE_PAUSED` as HTTP `503` with `Retry-After` on status endpoints during compute-window transitions or graceful shutdown.

## Bittensor subnet 64 (Chutes)

Adapter class: `ChutesAdapter` (`@tensorfold/adapters`)
Routes: `GET /metrics` (zero-PII Prometheus gauges), `GET /health`, `GET /v1/adapter/chutes/descriptor`
Recipe: `deploy/chutes/tensorfold_chute.py`

### How it runs

`deploy/chutes/tensorfold_chute.py` launches the TensorFold binary (`cuda` or `vulkan_tf`) as a child process bound solely to an owner-only `0600` Unix domain socket inside a RAM-verified `tmpfs`/`ramfs` runtime directory (default `/run/tensorfold/worker.sock`; set `TENSORFOLD_RUNTIME_DIR=/dev/shm/tensorfold` on Chutes nodes where `/dev/shm` is the `tmpfs` mount). `_verify_ram_backed_path()` checks Linux `/proc/mounts` fail-closed before creating directories (unless `TF_ALLOW_NON_RAM_SCRATCH=1` is set for local dev) and places `HF_HOME`, `HOME`, `TMPDIR`, and `XDG_CACHE_HOME` under the verified RAM directory instead of container disk `/tmp/hf-cache`. Before accepting Chutes cord requests, `start_tensorfold_backend()` verifies:

1. `TENSORFOLD_BIN` SHA-256 matches `TENSORFOLD_SHA256`.
2. `TENSORFOLD_MODEL` is a 40-char commit SHA pin.
3. `GET /v1/capabilities` over the Unix socket reports the configured backend plus `confidential: true`, `execution_witness: true`, and `e2e_v4_key_exchange: true`.
4. `GET /v1/execution/witness` reports `files_changed: false`, a 64-hex witness digest, and a 130-hex uncompressed P-256 `signing_pubkey`.

Python logging is disabled globally (`logging.disable(logging.CRITICAL)`), `umask(0o077)` and `RLIMIT_CORE = 0` are set on both parent and worker, and child environment variables are stripped to a minimal allowlist. Because Chutes manages container rootfs and log drivers itself (rather than Docker Compose `read_only: true` + `logging.driver: none`), keep `TENSORFOLD_RUNTIME_DIR` / `TENSORFOLD_RAM_DIR` on `tmpfs` and verify `files_changed: false` via `/v1/execution/witness`.

### Required environment variables

| Variable | Example or default | Purpose |
|---|---|---|
| `TENSORFOLD_BACKEND` | `cuda` or `vulkan_tf` | Target TensorFold backend |
| `TENSORFOLD_MODEL` | `org/repo@<40-hex-sha>` | Pinned Hugging Face commit SHA |
| `TENSORFOLD_SHA256` | `<64-hex-sha256>` | Verified TensorFold binary digest |
| `TENSORFOLD_BASE_IMAGE` | `ghcr.io/tensorfold/tensorfold-cuda@sha256:...` | Pinned base image digest built from `deploy/cuda/Dockerfile` or `deploy/vulkan/Dockerfile` |
| `TENSORFOLD_RUNTIME_DIR` / `TENSORFOLD_RAM_DIR` | `/run/tensorfold` (or `/dev/shm/tensorfold`) | RAM-backed `tmpfs`/`ramfs` directories verified via `/proc/mounts` for the `0600` socket, scratch, and `HF_HOME` |
| `CHUTES_USERNAME` | `tensorfold` | Chutes account namespace |
| `CHUTE_NAME` | `tensorfold-zero-log-inference` | Chute identifier |
| `CHUTES_GPU_COUNT` / `CHUTES_MIN_VRAM_GB` / `CHUTES_CONCURRENCY` | `1` / `24` / `16` | Chutes `NodeSelector` and cord concurrency |

Exposed cords: `POST /v1/chat/completions`, `GET /v1/models`, `GET /v1/capabilities`, `GET /v1/execution/witness`, `GET /v1/e2e/key`, and `GET /health`. Register `ChutesAdapter` in `AdapterRegistry` or mount it via `TensorFoldServe`'s `adapterHandlers`.

## Akash network

Adapter exports: `AkashAdapter` and `generateAkashSdl` (`@tensorfold/adapters`)
Routes: `GET /v1/adapter/akash/descriptor`, `GET /healthz/akash`
Recipes: `deploy/akash/tensorfold-cuda.sdl.yaml` (NVIDIA `cuda`) and `deploy/akash/tensorfold-vulkan.sdl.yaml` (AMD `vulkan_tf`)

### How it runs

Both Akash SDL v2.0 manifests and `generateAkashSdl` provision ephemeral RAM-backed storage (`class: ram`, `persistent: false`) for `/tmp` (up to 32 GiB for model cache and scratch) and `/run/tensorfold` (16 MiB). `generateAkashSdl` emits:

- `TENSORFOLD_IPC_MODE=tcp` and `TENSORFOLD_BIND_HOST=0.0.0.0` (paired with `TENSORFOLD_PORT` and `TENSORFOLD_REQUIRE_API_KEY=1` so the container refuses to start unless `TENSORFOLD_API_KEY` or `TENSORFOLD_API_KEY_FILE` is supplied)
- `TENSORFOLD_ZERO_LOG=1`, `TENSORFOLD_PRIVACY_MODE=strict`, `TENSORFOLD_ULIMIT_CORE=0`, `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`
- Pinned `@sha256:<64-hex>` image digest, 40-char commit SHA `TENSORFOLD_MODEL`, and 64-hex `TENSORFOLD_BINARY_SHA256` / `TENSORFOLD_EXPECTED_BIN_SHA256`
- `--no-request-log --no-journal --no-saved-conversations --no-vision-urls --confidential --execution-witness`

Backend-specific defaults:

- `cuda`: NVIDIA GPUs (`rtx5090`, `rtx4090`, `a100`, `h100`, `h200`) with `CUDA_CACHE_DISABLE=1`.
- `vulkan_tf`: AMD GPUs (`mi300x`, `mi250`, `mi210`, `rx7900xtx`, `w7900`) with `MESA_SHADER_CACHE_DISABLE=true` and `VK_LOADER_DEBUG=none`.

### Deployment steps

`TENSORFOLD_IPC_MODE=tcp` serves plain HTTP on container port `8000` (TensorFold does not terminate TLS itself; `E2EE v4` encrypts prompt/response payloads end-to-end, while transport TLS protects `Authorization: Bearer` headers and metadata):

- The checked-in SDL manifests (`deploy/akash/tensorfold-cuda.sdl.yaml` and `deploy/akash/tensorfold-vulkan.sdl.yaml`) expose container port `8000` with `as: 80` so Akash provider HTTP/HTTPS ingress (or a TLS reverse proxy sidecar / WireGuard tunnel) terminates HTTPS.
- `generateAkashSdl` emits a raw `proto: tcp` expose on the configured port (e.g. `8000`). Do **not** point `https://` directly at raw `proto: tcp` port `8000` — terminate TLS with Akash `as: 80` HTTPS ingress, an external TLS reverse proxy, or a WireGuard tunnel first.

1. Build and push a digest-pinned image from `deploy/cuda/Dockerfile` or `deploy/vulkan/Dockerfile` passing `--build-arg TENSORFOLD_SHA256=<64-hex>`.
2. Edit `deploy/akash/tensorfold-{cuda,vulkan}.sdl.yaml` (or generate an SDL via `generateAkashSdl` in `@tensorfold/adapters` and add TLS ingress/proxy termination), setting the image `@sha256:...` digest, `TENSORFOLD_MODEL`, `TENSORFOLD_EXPECTED_BIN_SHA256`, and `TENSORFOLD_API_KEY`.
3. Submit the SDL to Akash and verify the TLS-terminated endpoint before sending user traffic (passing the API key via `TENSORFOLD_API_KEY` or `--api-key-file <0600-path>`, never CLI argv):

```bash
# Point at your Akash HTTPS ingress URL or external TLS proxy / WireGuard endpoint
# (never point https:// directly at raw proto: tcp port 8000 without TLS termination).
export TENSORFOLD_API_KEY="<your-lease-api-key>"
bash deploy/smoke/verify_zero_log.sh --url "https://<akash-tls-ingress-or-proxy-host>"
# Or read the key from an owner-only 0600 file:
# bash deploy/smoke/verify_zero_log.sh --url "https://<akash-tls-ingress-or-proxy-host>" --api-key-file ~/.config/tensorfold/akash.key
```

Standard Akash GPU providers execute in unencrypted RAM and manage container rootfs/log drivers at the provider layer. See [Security](SECURITY.md#hardware-trust-boundaries) for hardware TEE requirements.

## Gonka proof-of-compute

Adapter class: `GonkaAdapter` (`@tensorfold/adapters`)
Routes: `GET /v1/adapter/gonka/descriptor`, `GET /v1/adapter/gonka/witness`
Recipe: `deploy/gonka/docker-compose.yml`

### How it runs

`deploy/gonka/docker-compose.yml` isolates inference and network egress across read-only UID `65532` containers:

- `gonka-image-preflight` validates that `GONKA_POC_IMAGE` is pinned to a non-zero `@sha256:<64-lowercase-hex>` digest (refusing mutable tags such as `:latest`) before `gonka-poc-worker` is allowed to start.
- `tensorfold-worker` builds locally (`pull_policy: build`, `localhost/tensorfold-cuda`) from `deploy/cuda/Dockerfile` (swap the build context to `../vulkan` for AMD/Intel GPUs), verifies `TENSORFOLD_EXPECTED_BIN_SHA256` at runtime, joins only the `internal: true` `gonka_internal` network, and binds strictly to `/run/tensorfold/worker.sock` on a shared RAM-backed `tmpfs` volume (`tensorfold_ipc`, mode `0700`).
- `gonka-poc-worker` waits for `tensorfold-worker` to pass `/v1/capabilities` and `/v1/execution/witness` healthchecks, communicates over the `0600` Unix socket, rejects any witness with `files_changed != false`, and attaches TensorFold's deterministic P-256 `witness_receipt` signatures (`TENSORFOLD_WITNESS_RECEIPT_SIGNING=deterministic-p256`) to Gonka Proof-of-Compute submissions. `GonkaAdapter` also supports key-pinned witness verification (`expectedPublicKeyPem` / `expectedPublicKeyHex` / `expectedWitnessDigestHex` / `requirePinnedKey`) and preserves opaque E2EE envelopes without mutating sampling parameters (`isOpaqueE2eEnvelope`).

### Launch commands

```bash
export TENSORFOLD_SHA256="<verified-64-hex-sha256>"
export TENSORFOLD_MODEL="org/repo@<40-char-lowercase-hex-commit-sha>"
export TENSORFOLD_WEIGHTS_DIR="/srv/tensorfold/models"
export GONKA_POC_IMAGE="ghcr.io/tensorfold/gonka-poc-worker@sha256:<64-hex-digest>"
export GONKA_NODE_URL="https://gonka-node.example"
export GONKA_OPERATOR_ACCOUNT="<operator-account>"
docker compose -f deploy/gonka/docker-compose.yml up -d
```

## Antseed inference bridge

Adapter class: `AntseedAdapter` (`@tensorfold/adapters`)
Routes: `GET /v1/adapter/antseed/descriptor`, `GET /v1/adapter/antseed/status`
Integration boundary: external HTTP or owner-only `0600` Unix-socket IPC only

`AntseedAdapter` is a clean-room Apache-2.0 adapter that talks to external Antseed nodes strictly across process and network boundaries (HTTP/HTTPS or `0600` Unix domain socket) with zero GPL code linkage. `@tensorfold/core` exports `ANTSEED_E2E_V4_PREFIX` (`'antseed-worker-e2e/v4'`) for `deriveSessionKeys`, `sealRequest`, and `openRequest` so clients and TensorFold workers can interoperate over `E2EE v4` framing and P-256 `witness_receipt` verification while keeping repositories and licenses completely separate.

Mount `AntseedAdapter` onto `TensorFoldServe` via `adapterHandlers` (or wire through `AdapterRegistry`) bound to `/run/tensorfold/serve.sock` or `http://127.0.0.1:8080`, never binding backend workers directly to `0.0.0.0`. During `STAGE_DRAINING` or `STAGE_PAUSED`, `GET /v1/adapter/antseed/status` flips from `200` (`ready`) to `503` with `X-TensorFold-Stage-State: draining|paused` and `Retry-After`.

## Antseed Forge (verifiable batch compute and disaggregated training)

Adapter class: `AntseedForgeAdapter` (`@tensorfold/adapters`)
Routes:
- `GET /v1/adapter/antseed/forge/descriptor` (supports `?escrowContract=0x...` and `?chainId=...` query filters; returns `AntseedForgeAdvertisement` for a single escrow/chain pair or `AntseedForgeMultiAdvertisement` with `multiEscrow: true` and per-escrow `descriptors[]` when a coordinator serves jobs across multiple `ForgeEscrow.sol` deployments)
- `GET /v1/adapter/antseed/forge/jobs` (append `?includeCompleted=true` or `?includeInactive=true` to inspect finished jobs and `payoutReady` status)
- `GET /v1/adapter/antseed/forge/jobs/:jobHash`
Recipes: `deploy/forge/docker-compose.yml` (`cuda` and `vulkan` profiles), `deploy/forge/mlx/start-forge-worker.sh`, `deploy/forge/smoke-verify.sh`
Settlement contract: `contracts/forge/src/ForgeEscrow.sol` (6-decimal USDC on Base, default chain ID `8453`, EIP-712 quorum verification)

`AntseedForgeAdapter` mirrors coordinator or worker `STAGE_DRAINING` and `STAGE_PAUSED` states as HTTP `503` with `Retry-After` and `X-Antseed-Forge-Protocol: antseed-forge/v1` across all Forge routes. Mount `adapter.createForgeHttpHandler(coordinator)` onto `TensorFoldServe`'s `adapterHandlers` or an isolated loopback HTTP server. See [Forge](FORGE.md) for coordinator, relay, worker, and escrow operations.

## Venice, Hyperbolic, and private OpenAI-compatible meshes

Adapter class: `OpenAiCompatAdapter` (`@tensorfold/adapters`, presets: `'venice'`, `'hyperbolic'`, `'private-mesh'`)
Routes: `GET /v1/adapter/openai/descriptor`, `GET /v1/adapter/openai/models`
Recipes:
- Edge gateway: `deploy/serve/Dockerfile`, `deploy/serve/docker-compose.yml`, `deploy/serve/config.example.json`
- CUDA workers (standard and Confidential Computing): `deploy/cuda/Dockerfile`, `deploy/cuda/docker-compose.yml`, `deploy/cuda/cc-compose.yml`, `deploy/cuda/runpod.template.json`
- Vulkan workers (AMD RDNA/CDNA and Intel Arc/XPU): `deploy/vulkan/Dockerfile`, `deploy/vulkan/docker-compose.yml`
- Apple Silicon (`mlx_tf`) workers: `deploy/mlx/start-mlx-worker.sh`, `deploy/mlx/com.tensorfold.mesh-worker.plist`, `macos-eco/`

`OpenAiCompatAdapter` targets OpenAI-compatible inference marketplaces (including Venice and Hyperbolic) or private multi-timezone homelab meshes serving `/v1/chat/completions`, `/v1/completions`, and `/v1/responses` with `Cache-Control: no-store`, `X-TensorFold-Zero-Log: 1`, and optional `E2EE v4` pass-through.

### Single-container homelab and Proxmox edge router

`@tensorfold/serve` routes requests across local same-host Unix-socket workers and remote private-VLAN CUDA, Apple Silicon, and Vulkan backends from one read-only container (`deploy/serve/docker-compose.yml`, built locally via `pull_policy: build` as `localhost/tensorfold-serve:0.1.0`):

- **Local same-host workers**: share the RAM-backed `0700` `tensorfold_run` `tmpfs` volume at `/run/tensorfold` so co-located workers expose owner-only `0600` Unix sockets (for example `/run/tensorfold/mlx-local.sock` in `deploy/serve/config.example.json`).
- **Remote VLAN workers**: `deploy/serve/docker-compose.yml` uses a standard bridge network (`edge_ingress`, **not** `internal: true` and not shadowing `10.42.10.0/24`) so `@tensorfold/serve` can reach remote VLAN hosts over normal host routing, macvlan, or a WireGuard overlay. Run each remote worker with `TENSORFOLD_IPC_MODE=tcp`, `TENSORFOLD_BIND_HOST=127.0.0.1` (port `8000`), `TENSORFOLD_REQUIRE_API_KEY=1`, and `TENSORFOLD_API_KEY_FILE=/run/secrets/tensorfold_api_key` (mounted read-only, mode `0400`/`0600`), fronted by a local TLS reverse proxy (Caddy, nginx, or Envoy) listening on `https://<vlan-ip>:8443` and forwarding to `http://127.0.0.1:8000`. For containerized CUDA/Vulkan workers, attach the TLS reverse proxy sidecar to the same loopback network namespace (for example `network_mode: "service:tls-proxy"` on the worker while the proxy publishes `<vlan-ip>:8443:8443`) — never expect a host proxy to reach inside a container-private `tmpfs` Unix socket, and never expose unauthenticated workers on the VLAN. Configure the matching per-backend `"apiKey"` on every remote `kind: "http"` entry in `config.json` so `@tensorfold/serve` authenticates both probes and inference requests with `Authorization: Bearer <apiKey>`.

1. Start each backend on your host or private VLAN:
   - **Local same-host workers**: mount the shared `tensorfold_run` `0700` `tmpfs` volume at `/run/tensorfold` (default `TENSORFOLD_IPC_MODE=unix`).
   - **Remote VLAN NVIDIA Linux or aarch64 DGX Spark host**: start `deploy/cuda/docker-compose.yml` (or `deploy/cuda/cc-compose.yml` on NVIDIA H100/H200/B200 CC-On confidential VMs, where `TENSORFOLD_CC_ATTESTATION_BIN`, `TENSORFOLD_CC_ATTESTATION_SHA256`, and a CVM guest device `/dev/sev-guest` or `/dev/tdx_guest` are all mandatory) with a remote-VLAN override setting `TENSORFOLD_IPC_MODE=tcp`, `TENSORFOLD_BIND_HOST=127.0.0.1`, `TENSORFOLD_REQUIRE_API_KEY=1`, and `TENSORFOLD_API_KEY_FILE=/run/secrets/tensorfold_api_key`, fronted by a local TLS reverse proxy (`https://<vlan-ip>:8443` -> `http://127.0.0.1:8000`).
   - **Remote VLAN AMD or Intel Linux host**: export `DRI_VIDEO_GID` and `DRI_RENDER_GID`, then run `deploy/vulkan/docker-compose.yml` with the same authenticated loopback TCP settings (`TENSORFOLD_IPC_MODE=tcp`, `TENSORFOLD_BIND_HOST=127.0.0.1`, `TENSORFOLD_REQUIRE_API_KEY=1`, `TENSORFOLD_API_KEY_FILE=/run/secrets/tensorfold_api_key`) behind a local TLS reverse proxy (`https://<vlan-ip>:8443` -> `http://127.0.0.1:8000`).
   - **Apple Silicon Mac Studio or MacBook**: create a RAM disk (`hdiutil attach` + `diskutil erasevolume APFS TensorFoldRAM`), run `tf-eco-governor --daemon --schedule <path> --state-file <path> --pause-file <path> --worker-pid <pid>` from `macos-eco/` for thermal/battery/idle-preemption guardrails, and either run local `deploy/mlx/start-mlx-worker.sh` + `deploy/mlx/com.tensorfold.mesh-worker.plist` on the RAM-disk Unix socket (`/Volumes/TensorFoldRAM/run/worker.sock`) for same-host access, or run the remote VLAN `mlx_tf` worker with `TENSORFOLD_IPC_MODE=tcp`, `TENSORFOLD_BIND_HOST=127.0.0.1`, `TENSORFOLD_REQUIRE_API_KEY=1`, and `TENSORFOLD_API_KEY_FILE=/run/secrets/tensorfold_api_key` behind a local TLS reverse proxy (`https://<vlan-ip>:8443` -> `http://127.0.0.1:8000`).
2. Copy `deploy/serve/config.example.json` to `deploy/serve/config.json` and fill in your remote TLS proxy URLs, pinned 40-char model commit SHAs, and per-backend `"apiKey"` values matching each remote worker's `/run/secrets/tensorfold_api_key` (remember `parseServeConfig` and `deploy/serve/Dockerfile` reject placeholder strings such as `change-me*`, `REPLACE_WITH_*`, or `placeholder*`). Example `serve.config.json`:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "unixSocketPath": "/run/tensorfold/serve.sock",
  "e2ePassThrough": true,
  "zeroLog": true,
  "defaultComputeMode": "paused",
  "computeWindows": [
    {
      "days": [0, 1, 2, 3, 4, 5, 6],
      "start": "22:00",
      "end": "07:00",
      "mode": "full",
      "timezone": "utc",
      "drainLeadSeconds": 120
    },
    {
      "days": [1, 2, 3, 4, 5],
      "start": "07:00",
      "end": "22:00",
      "mode": "eco",
      "timezone": "utc",
      "drainLeadSeconds": 120
    }
  ],
  "backends": [
    {
      "id": "local-mlx-unix",
      "kind": "unix",
      "socketPath": "/run/tensorfold/mlx-local.sock",
      "backendHint": "mlx_tf",
      "models": ["tensorfold-org/example-32b-tfq5@2222222222222222222222222222222222222222"],
      "maxInflight": 4,
      "requireConfidential": true,
      "requireWitness": true
    },
    {
      "id": "rtx-vlan-01",
      "kind": "http",
      "baseUrl": "https://10.42.10.11:8443",
      "allowPrivateAddresses": true,
      "apiKey": "<64-hex-secret-matching-rtx-vlan-01-api-key-file>",
      "backendHint": "cuda",
      "models": ["tensorfold-org/example-70b-tfq4@1111111111111111111111111111111111111111"],
      "maxInflight": 8,
      "requireConfidential": true,
      "requireWitness": true
    },
    {
      "id": "mac-vlan-01",
      "kind": "http",
      "baseUrl": "https://10.42.10.21:8443",
      "allowPrivateAddresses": true,
      "apiKey": "<64-hex-secret-matching-mac-vlan-01-api-key-file>",
      "backendHint": "mlx_tf",
      "models": ["tensorfold-org/example-70b-tfq4@1111111111111111111111111111111111111111"],
      "maxInflight": 4,
      "requireConfidential": true,
      "requireWitness": true
    }
  ]
}
```

3. Mount the read-only config into `deploy/serve/docker-compose.yml`, set `TENSORFOLD_API_KEY` (or configure `hashcash` / `blindVouchers` in `auth`), and start the gateway:

```bash
export TENSORFOLD_API_KEY="$(openssl rand -hex 32)"
docker compose -f deploy/serve/docker-compose.yml up -d
```

4. Terminate external TLS and residential ingress behind WireGuard or a loopback reverse proxy. Run `verify_zero_log.sh` against each TensorFold backend worker (for container-private `/run/tensorfold/worker.sock`, run via `docker exec` inside the worker container namespace; on macOS MLX, target `/Volumes/TensorFoldRAM/run/worker.sock`; for remote TLS-proxied VLAN URLs, pass `TENSORFOLD_API_KEY` or `--api-key-file <0600-path>`) and confirm gateway readiness via `/healthz` and `/v1/capabilities`:

```bash
# Host macOS MLX worker (RAM disk socket):
bash deploy/smoke/verify_zero_log.sh --unix-socket /Volumes/TensorFoldRAM/run/worker.sock --watch-dir /tmp
# Container-private CUDA/Vulkan worker socket (run inside container namespace or mounted tensorfold_run volume):
# docker exec tensorfold-cuda /usr/local/bin/healthcheck.sh
# Remote TLS-proxied VLAN worker:
# bash deploy/smoke/verify_zero_log.sh --url https://10.42.10.11:8443 --api-key-file ~/.config/tensorfold/backend.key
curl -fsS http://127.0.0.1:8080/healthz
curl -fsS http://127.0.0.1:8080/v1/capabilities
```

### RunPod serverless and pod deployments

`deploy/cuda/runpod.template.json` configures a digest-pinned `deploy/cuda/Dockerfile` container for RunPod:

- `TENSORFOLD_RAM_DIR`, `HF_HOME`, and `XDG_CACHE_HOME` point to `/dev/shm/tensorfold-scratch`, `/dev/shm/tensorfold-hf-cache`, and `/dev/shm/tensorfold-cache` so `verify_ram_backed_path` uses RunPod's RAM-backed `/dev/shm` `tmpfs` cleanly (size pod shared memory for your pinned model cache).
- `TENSORFOLD_API_KEY` uses RunPod Secret syntax (`{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}`). If that RunPod Secret is not configured, `/usr/local/bin/entrypoint.sh` rejects the unexpanded `{{ ... }}` string fail-closed rather than accepting a literal placeholder key.
- **Platform security boundary**: RunPod's template API does not enforce Docker Compose `read_only: true` rootfs, `cap_drop: [ALL]`, or `logging.driver: none`; container rootfs is writable overlayfs and stdout/stderr are platform-managed. Software hardening inside the image enforces non-root UID/GID `65532`, `ulimit -c 0`, `/dev/shm` RAM-only scratch, unconditional zero-log engine flags, and `/v1/execution/witness` (`files_changed: false`). Standard RunPod GPUs use unencrypted RAM and are not a hardware TEE.

### Multi-timezone residential meshes

In a private mesh spanning multiple time zones, assign each regional worker its own `computeWindows` schedule with `drainLeadSeconds: 120` (and run `tf-eco-governor --daemon` on macOS nodes). Two minutes before a worker's overnight window closes, it advertises `STAGE_DRAINING`, letting `BackendPool`, mounted marketplace adapters, and `SwarmPipelineCoordinator` shift new requests and active circuits to peers in the next active time zone without dropping in-flight streams.
