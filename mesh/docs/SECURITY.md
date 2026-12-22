# Security and privacy model

`tensorfold-mesh` enforces zero-log persistence, end-to-end payload encryption, metadata decoupling, SSRF and DNS-rebinding defense, and fail-closed verification across application code and deployment manifests. This document states each enforced control, the operator deployment checklist, and the exact boundary between software hardening and hardware confidential computing.

## Zero-log invariants

### Application-level enforcement

`ZeroLogLogger` (`packages/core/src/zero-log.ts`) emits structured JSON events containing only operational metadata (`ts`, `level`, `service`, `event`, counters, latency, stage state). Every field key is normalized to lowercase alphanumeric characters and checked against the canonical 90-key `FORBIDDEN_LOG_KEYS` set (shared across `@tensorfold/core`, `@tensorfold/forge`, and the smoke verifiers) covering prompts, completions, messages, deltas, reasoning text, activations, tensors, logits, responses, authorization headers, API keys, bearer tokens, cookies, blind vouchers, Hashcash headers, secrets, passwords, passphrases, mnemonics, private/signing keys, wallet and payout addresses, client/peer/remote/worker/source/destination IP addresses, `X-Forwarded-For`, `Forwarded`, `CF-Connecting-IP`, hostnames, hardware serials, device/product UUIDs, machine IDs, MAC addresses, usernames, emails, user agents, request/response/error bodies, and stack traces.

- `onForbiddenKey` supports `'redact'` (default, replaces values with `'[REDACTED]'`), `'drop'`, and `'throw'` (raises `ZeroLogViolationError`, used in strict tests and Forge handlers).
- `sanitizeErrorMessage` strips newlines, `Bearer` credentials, common API key prefixes (`sk`, `pk`, `tf`, `ghp`, `gho`, `xoxb`, `AIza`), IPv4/IPv6 literals, email addresses, and quoted substrings, truncating error text to 96 characters.
- `sanitizeChildEnv` strips environment variables matching secret/credential/key/token/wallet/PEM patterns and forwards only an explicit safe allowlist plus non-secret `TF_*` / `TENSORFOLD_*` settings.
- `safeHeaders` (`packages/core/src/zero-log.ts`) rejects invalid header names, control characters (`\x00-\x1f`, `\x7f`), and prototype-pollution keys.
- `parseJsonStrict` (`packages/core/src/json-strict.ts`) enforces strict UTF-8 decoding, rejects prototype-pollution keys (`__proto__`, `constructor`, `prototype`), and bounds JSON nesting depth (default `maxDepth = 64`).
- `zeroize` / `secureZero` (`packages/core/src/zero-log.ts`) overwrites transient secret, activation, frame, request body, and stream chunk buffers in place inside `finally` blocks and write callbacks.

### Container and OS hardening

Hardening controls differ by runtime boundary and are explicitly separated between Docker Compose-managed stacks, macOS `launchd` hosts, and platform-managed cloud containers:

#### Docker Compose-enforced stacks (`deploy/forge`, `deploy/serve`, `deploy/cuda/docker-compose.yml`, `deploy/cuda/cc-compose.yml`, `deploy/vulkan`, `deploy/gonka`)

- Immutable `@sha256:<64-hex>` base image digest pins validated at image build time (rejecting mutable tags, newlines, and all-zero digests).
- `pull_policy: build` with local-only image names (`localhost/tensorfold-serve:0.1.0`, `localhost/tensorfold-cuda:0.1.0`, `localhost/tensorfold-vulkan:0.1.0`, `localhost/tensorfold-forge-cuda:0.1.0`, `localhost/tensorfold-forge-vulkan:0.1.0`), runtime binary verification via `TENSORFOLD_EXPECTED_BIN_SHA256`, and a fail-closed `gonka-image-preflight` digest check rejecting unpinned `GONKA_POC_IMAGE` references (including `:latest` and all-zero digests) before `gonka-poc-worker` starts.
- Non-root execution (`user: "65532:65532"`), `read_only: true` root filesystem, `cap_drop: [ALL]`, `security_opt: [no-new-privileges:true]`, `ulimits.core: 0`, and `logging.driver: "none"` (Docker never writes container stdout/stderr to disk).
- RAM-backed `tmpfs` mounts for `/tmp` and `/run/tensorfold` (`noexec,nosuid,nodev,mode=0700,uid=65532,gid=65532`), including shared RAM-backed `tmpfs` volumes (`tensorfold_run` in `deploy/serve`, `tensorfold_ipc` in `deploy/gonka`) so co-located containers share owner-only `0600` Unix sockets cleanly.
- Container entrypoints (`verify_ram_backed_path` / `prepare_ram_dir`) refuse symlinks, dangling symlinks, wrong ownership, wrong mode, or non-RAM storage before creating directories or launching the engine (requiring an explicit dev override flag to bypass).

#### macOS `launchd` workers (`deploy/mlx/start-mlx-worker.sh`, `deploy/mlx/com.tensorfold.mesh-worker.plist`, `deploy/forge/mlx/start-forge-worker.sh`)

- `StandardOutPath` and `StandardErrorPath` both point to `/dev/null`; `SoftResourceLimits`/`HardResourceLimits` set `Core = 0`; `Umask = 63` (`0077`).
- `start-mlx-worker.sh` and `start-forge-worker.sh` verify `hdiutil info` + `diskutil info` `ram://` RAM-disk backing, canonical binary SHA-256, 40-char Hugging Face commit SHA pins, strict `SAFE_EXTRA_ARGS` allowlists, and `env -i` stripping `DYLD_*` and host secrets before spawning the engine.

#### Platform-managed containers (`deploy/chutes/tensorfold_chute.py`, `deploy/cuda/runpod.template.json`, `deploy/akash/*.sdl.yaml`)

- Chutes (Bittensor Subnet 64), RunPod, and Akash manage the container runtime directly and do **not** enforce Docker Compose `read_only: true` rootfs, `cap_drop: [ALL]`, or `logging.driver: "none"` in platform templates or SDLs.
- Inside these runtimes, software defense-in-depth is enforced by: non-root `USER 65532:65532` in the Dockerfiles, `ulimit -c 0` / `RLIMIT_CORE=(0, 0)`, `umask 077`, unconditional zero-log engine flags (`--no-request-log --no-journal --no-saved-conversations --no-vision-urls --confidential --execution-witness`), fail-closed Linux `/proc/mounts` `tmpfs`/`ramfs` verification (`verify_ram_backed_path` in container entrypoints using `/dev/shm` on RunPod or Akash `class: ram` ephemeral volumes, and `_verify_ram_backed_path` in `deploy/chutes/tensorfold_chute.py` placing `HF_HOME`, `HOME`, `TMPDIR`, and `XDG_CACHE_HOME` strictly under the verified RAM directory instead of container disk `/tmp/hf-cache`), Python `logging.disable(logging.CRITICAL)` in `tensorfold_chute.py`, and fail-closed startup/runtime checks on `/v1/execution/witness` (`files_changed: false`).

#### Shared entrypoint, IPC, and NVIDIA Confidential Computing controls

- Strict `SAFE_EXTRA_ARGS` allowlists in worker entrypoints and launchers block arbitrary flag injection; `env -i` strips host secrets and loader variables before spawning the engine.
- Fail-closed placeholder and unexpanded-template secret rejection in both `@tensorfold/serve` (`isPlaceholderSecret`) and container entrypoints (`deploy/{serve,cuda,vulkan}/Dockerfile`), rejecting `{{ ... }}` (such as unexpanded `{{ RUNPOD_SECRET_... }}`), `REPLACE_WITH_*`, `change-me*`, and `placeholder*` values.
- `umask 077` so local Unix domain sockets are created mode `0600`. `bindPrivateUnixSocket` (`packages/core/src/unix-socket.ts`) stages new sockets inside a `0700` temp directory before atomic rename and refuses to overwrite live sockets or regular files; `verifyOwnerOnlySocket` (`packages/core/src/ipc-sse.ts`) verifies real parent directory ownership, `lstat().isSocket()`, `(mode & 0o077) === 0`, and matching process UID before every IPC request.
- Unconditional TensorFold engine flags: `--no-request-log --no-journal --no-saved-conversations --no-vision-urls --confidential --execution-witness`, plus `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, `CUDA_CACHE_DISABLE=1`, and `MESA_SHADER_CACHE_DISABLE=true`.
- NVIDIA Confidential Computing (`deploy/cuda/cc-compose.yml`) enforces three mandatory fail-closed gates via baked image scripts (`/usr/local/bin/cc-preflight.sh` in `nvidia-cc-preflight`, `/usr/local/bin/entrypoint.sh` in `tensorfold-cuda-cc`, and `/usr/local/bin/cc-healthcheck.sh` — zero inline YAML shell scripts):
  1. `nvidia-smi conf-compute -f` must report `CC status: ON` (rejecting `OFF` and `DEVTOOLS`).
  2. A non-symlink Confidential VM guest character device (`/dev/sev-guest`, `/dev/tdx_guest`, or `/dev/tdx-guest`) must exist inside the container (unless non-production `TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV=1` is explicitly set — never set in `cc-compose.yml`).
  3. **Both** `TENSORFOLD_CC_ATTESTATION_BIN` (mounted read-only into both services) and `TENSORFOLD_CC_ATTESTATION_SHA256` (non-zero 64-hex SHA-256) are required, verified as an absolute non-symlink regular executable file matching direct single-line `sha256sum`, and executed under `env -i` exiting `0` before the worker launches.

### Automated disk-leak and recipe verification

`deploy/smoke/verify_zero_log.sh` validates a live HTTP or `0600` Unix-socket endpoint before production traffic is routed to it. Pass credentials strictly via `TENSORFOLD_API_KEY` or `--api-key-file <0600-path>` (`--api-key` on argv is intentionally disabled to prevent credential exposure in `ps`). When verifying a container-private socket (`/run/tensorfold/worker.sock`), run inside the container namespace via `docker exec` (or against a shared `tensorfold_run` volume / host MLX RAM-disk socket). It verifies `/v1/capabilities`, `/v1/execution/witness` (`files_changed === false`, 64-hex digest, 130-hex P-256 key), `/v1/e2e/key` (64-hex X25519 key, P-256 signature, key continuity with witness), Unix socket `0600` permissions, and sends a random canary prompt (`tf-zero-log-canary-<32-hex>`). With `--watch-dir`, it snapshots SHA-256 hashes and sizes before and after the canary request and fails closed if any file is created, modified, grown, or contains the canary bytes. Run `bash deploy/smoke/verify_deploy_recipes.sh`, `bash deploy/smoke/verify_zero_log.sh --self-test`, and `bash deploy/forge/smoke-verify.sh --self-test` to validate all deployment recipes, positive checks, and negative leak detection.

## Network, SSRF, and DNS-rebinding invariants

### SSRF protection and `agent: false` DNS pinning

All outbound HTTP/HTTPS clients — `TensorFoldEngineClient` (`packages/core/src/ipc-client.ts`), `HttpStageTransport` (`packages/swarm/src/transport.ts`), `forwardInferenceStream` (`packages/serve/src/proxy-stream.ts`), and `ObliviousRelay` (`createPinnedRelayLookup` / `createPinnedRelayRequestOptions` in `packages/privacy/src/oblivious-target.ts`) — enforce two layered defenses unless private VLAN access is explicitly opted in (`allowPrivateAddresses: true` or `allowLocalTargets: true`):

1. `isBlockedHost` and `assertPublicAddress` (`packages/core/src/address-guard.ts`) reject loopback (`127.0.0.0/8`, `::1`), RFC 1918, CGNAT (`100.64.0.0/10`), link-local / cloud metadata (`169.254.0.0/16`, `fe80::/10`), multicast, IPv6 ULA (`fc00::/7`), IPv4-mapped/translated, NAT64 (`64:ff9b::/96` with forbidden embedded IPv4 and `64:ff9b:1::/48`), 6to4 (`2002::/16` with forbidden IPv4), Teredo, non-HTTP(S) schemes, URL credentials, HTTP redirects (`3xx` rejected), `.local` / `.internal` / `.localhost` / `.home.arpa` suffixes, and DNS records resolving to forbidden IPs.
2. Every request sets `agent: false` with a guarded or DNS-pinned `lookup` (`createGuardedLookup` / `createPinnedLookup` in `packages/core/src/net-utils.ts`), disabling Node's keep-alive connection pool so a rebound DNS record cannot bypass IP validation on repeated requests.

### Loopback `Host` header DNS-rebinding protection and fail-closed binding

- `TensorFoldServe` (`packages/serve/src/server-net.ts`) validates the `Host` header on loopback TCP listeners before routing either built-in routes or mounted `adapterHandlers`, returning HTTP `421` (`invalid_host`) for any non-loopback hostname not listed in `allowedHosts`.
- All six marketplace adapters (`ChutesAdapter`, `AkashAdapter`, `GonkaAdapter`, `AntseedAdapter`, `AntseedForgeAdapter`, `OpenAiCompatAdapter`) share `createGuardedAdapterHandler` / `enforceLoopbackHostGuard` (`packages/adapters/src/http-guard.ts`), rejecting missing, malformed, duplicate, or disallowed `Host` headers with HTTP `421` on loopback listeners.
- `TensorFoldServe` fails closed (`ServeConfigError('AuthRequiredForPublicBind')`) if bound to a non-loopback TCP interface without configured authentication (`bearerKeys`, `hashcash`, or `blindVouchers`), unless `allowUnauthenticated: true` is explicitly set.
- `TensorFoldServe` checks shutdown and `STAGE_DRAINING` / `STAGE_PAUSED` status (`503`) before authenticating inference requests so single-use blind vouchers and Hashcash PoW solutions are never burned during compute-window drains or restarts.

## Cryptographic privacy stack

### Client-side PII redaction with randomized session tags (PiiVaultSession)

`PiiVaultSession` (`packages/privacy/src/pii-vault.ts`, `pii-patterns.ts`) redacts sensitive strings on the client before prompts leave the device and restores them in RAM as tokens stream back:

- Covers 11 categories: `PRIVATE_KEY`, `JWT`, `API_KEY` (including `Bearer` tokens), `LOCAL_PATH` (POSIX and Windows user paths), `EMAIL`, `IBAN`, `CARD`, `SSN`, `IPV6`, `IPV4`, and `PHONE`, with Luhn (`isValidLuhn`), ISO 7064 Mod-97 (`isValidIban`), SSN range, and digit-count checks.
- Generates a random 6-hex per-session `placeholderTag` (3 random bytes wiped immediately after encoding; optional caller override matching `^[a-zA-Z0-9]{4,16}$`) alongside a random 32-byte per-session HMAC-SHA256 key. Placeholders take the form `[EMAIL_<6-hex>_1]`, `[CARD_<6-hex>_1]`, `[API_KEY_<6-hex>_1]`. Literal user or model text such as `[EMAIL_1]` cannot collide with vault entries or trick the rehydration stream into leaking stored secrets.
- `createRehydrationStream()` rehydrates session-tagged placeholders across arbitrary token chunk boundaries while bounding lookahead to `maxPendingBuffer` (default 64, range `max(24, 15 + tag.length + 2)..256`).
- `destroy()` zeroizes the 32-byte HMAC key, every secret byte array, and all active stream buffers, clearing maps and rejecting subsequent calls with `PiiVaultError('VaultDestroyed')`.

### E2EE v4 payload encryption and backend affinity

Clients encrypt prompts directly to a worker's P-256-authenticated X25519 key (`GET /v1/e2e/key`) using X25519 + HKDF-SHA256 + AES-256-GCM (`packages/core/src/e2e-v4.ts`, `e2e-v4-key.ts`, `x25519.ts`). Low-order X25519 public keys (`X25519_LOW_ORDER_POINTS`), all-zero shared secrets, expired announcements, and announcements exceeding `E2E_V4_MAX_KEY_HORIZON_S` (365 days) are rejected.

In multi-backend gateways, `GET /v1/e2e/key` returns `X-TensorFold-Backend-Id` and `X-TensorFold-Witness` (and accepts `?backend_id=`), letting clients pin subsequent encrypted `POST /v1/chat/completions` calls to the exact backend holding the matching X25519 private key. If that pinned backend is missing (`404`) or unhealthy/mismatched (`503`), `@tensorfold/serve` fails closed rather than forwarding ciphertext to a different backend.

### Two-hop oblivious relay onion routing (v2 58-byte AAD-timestamped envelopes)

`packages/privacy/src/oblivious-relay.ts`, `oblivious-crypto.ts`, `oblivious-reply.ts`, and `oblivious-target.ts` decouple client network identity from worker selection:

- `wrapTwoHopEnvelope` wraps an E2EE-encrypted worker payload inside two nested X25519 + HKDF-SHA256 + AES-256-GCM onion layers (`tensorfold-oblivious-hop1/v1` and `tensorfold-oblivious-hop2/v1`), each with a 58-byte header (`OBLIVIOUS_RELAY_VERSION = 2`, `OBLIVIOUS_HEADER_BYTES = 58`): `version` (1 byte), `layer` (1 byte), `createdAtMs` (`u64` big-endian, 8 bytes), 32-byte ephemeral X25519 pubkey, and 16-byte random salt. The entire 58-byte header is authenticated in AES-GCM AAD alongside the domain string and recipient public key.
- Freshness and replay invariant: `openHop1Envelope` and `openHop2Envelope` enforce `DEFAULT_MAX_ENVELOPE_AGE_MS = 60_000` and `DEFAULT_MAX_FUTURE_SKEW_MS = 5_000`, and fail closed with `ObliviousRelayError('InvalidConfig')` unless `maxEnvelopeAgeMs + maxFutureSkewMs < nonceCache.ttlMs`. This guarantees that once a replay nonce ages out of `BoundedNonceCache` (default 10,000 entries, 5-minute TTL), the envelope's AAD-authenticated timestamp is already expired and cannot be replayed.
- Verify-before-insert and rollback on target block: both hops verify AEAD authentication, timestamp freshness, syntax, and SSRF checks (`validateRelayTarget`) before finalizing replay insertion; if a target fails SSRF checks, any provisional cache entry is deleted.
- Hop 1 sees only client IP and `hop2Target`; Hop 2 sees only Hop 1's IP, `workerTarget`, and a 32-byte `replyKey` for sealing streaming replies (`sealRelayReply` / `openRelayReply`, domain `tensorfold-oblivious-reply/v1`).

### Mandatory per-scope RSA-2048 FDH blind vouchers and SQLite nullifier durability

`packages/privacy/src/blind-vouchers.ts`, `voucher-store.ts`, and `sqlite-voucher-store.ts` implement unlinkable paid/tiered credentials enforced identically in both `ServeAuthenticator` (`@tensorfold/serve`) and `ForgeSybilGuard` (`@tensorfold/forge`):

- Issuer keys require 2048 to 4096-bit RSA (`MIN_VOUCHER_RSA_BITS = 2048`, `MAX_VOUCHER_RSA_BITS = 4096`, `e <= 65537`).
- Mandatory key-per-scope invariant (`assertDistinctScopedKeys`): each RSA issuer modulus MUST map to at most one `(tierId, epoch)` scope via `scopedKeys` (in `ServeAuthenticator`) or `voucherScopedKeys` (in `ForgeSybilGuard`). Single-key configs require one explicit tier and one pinned epoch. Because blind signing operates on a blinded element without seeing plaintext `tierId` or `epoch`, forbidding modulus reuse across scopes prevents cross-tier or cross-epoch forgery.
- `signBlindedVoucher` uses native `node:crypto` `privateEncrypt` (`RSA_NO_PADDING`) and self-verifies `blindSig^e == blinded` against CRT signing faults; `verifyVoucher` checks the signature with `timingSafeEqual` and records `nullifier = SHA-256(token)`.
- `SqliteSpentVoucherStore` (`packages/privacy/src/sqlite-voucher-store.ts`) persists spent nullifiers across restarts using Node 24's built-in `node:sqlite` (`O_NOFOLLOW`, owner-only non-group/world-writable parent check, `0600` file and sibling permissions, `PRAGMA journal_mode = DELETE`, `PRAGMA synchronous = FULL`, `BEGIN IMMEDIATE` atomic capacity/prune/insert).

### Stateless zero-IP SHA-256 Hashcash PoW

`packages/privacy/src/hashcash.ts` throttles anonymous traffic without IP tables:

- `GET /v1/pow/challenge` (or `GET /v1/forge/pow/challenge`) mints `{ nonce, resource, difficultyBits, expiresAt, mac }` signed with server HMAC-SHA256 (`tensorfold-pow-challenge/v1`), allocating zero server memory and reading zero client IP headers.
- Clients solve `SHA-256("tensorfold-pow/v1|nonce|resource|counter")` to `difficultyBits` (1..32) leading zero bits and attach `X-TensorFold-PoW` (or `pow` in Forge claim requests).
- `verifySolution` checks resource, minimum difficulty, HMAC (`timingSafeEqual`), expiry, and work before recording `nonce:counter` in `BoundedNonceCache`.

### 3-way Byzantine shadow verification in heterogeneous swarms

`SwarmPipelineCoordinator` (`packages/swarm/src/pipeline-shadow.ts`) verifies probabilistic shadow hops without allowing a single malicious shadow to grieve or permanently choke an honest primary:

- When primary and shadow outputs diverge beyond `shadowMinCosine` (`0.995`) or `shadowMaxAbsDiff` (`0.15`), the coordinator runs a 3rd tie-breaker replica for the same stage (replaying missing history from `ActivationRing`).
- Only a 2-of-3 quorum permanently chokes a peer in `SwarmRouter` (`primary_faulty` chokes primary; `shadow_faulty` chokes the malicious shadow and keeps primary).
- Without a 3rd tie-breaker (`two_party_standoff`) or on `three_way_divergence`, execution fails closed with `SwarmPipelineError('ShadowVerificationFailed')` and leaves the primary unchoked (unless both `abortOnShadowViolation: false` and `allowUnverifiedTwoPartyFailover: true` are explicitly opted into).

## Operator defense-in-depth checklist

`evaluateOperatorPreflight` (`packages/serve/src/preflight.ts`, printed on startup by `tensorfold-serve`), `buildForgePreflightChecklist` (`packages/forge/src/cli.ts`), and `PreflightNotice` (`macos-eco/Sources/TensorFoldEco/PreflightNotice.swift`, printed by `tf-eco-governor --preflight`) check and report:

1. Terminate residential or edge ingress over a VPN or WireGuard tunnel (or an authenticated TLS reverse proxy on loopback) so the operator home IP is never exposed directly.
2. Isolate all GPU and Apple Silicon inference hosts on a dedicated private backend VLAN or WireGuard mesh with zero direct internet exposure. For **local same-host workers**, share the RAM-backed `0700` `tensorfold_run` `tmpfs` volume at `/run/tensorfold` (for example `/run/tensorfold/mlx-local.sock`). For **remote VLAN workers**, run each worker with `TENSORFOLD_IPC_MODE=tcp`, `TENSORFOLD_BIND_HOST=127.0.0.1`, `TENSORFOLD_REQUIRE_API_KEY=1`, and `TENSORFOLD_API_KEY_FILE=/run/secrets/tensorfold_api_key`, fronted by a local TLS reverse proxy (Caddy, nginx, or Envoy) listening on `https://<vlan-ip>:8443` and forwarding to `http://127.0.0.1:8000` (sharing the worker's loopback network namespace for containerized workers; never expecting a host proxy to reach inside a container-private `tmpfs` Unix socket and never exposing unauthenticated workers on the VLAN), and set the matching per-backend `"apiKey"` on each remote `kind: "http"` target in `@tensorfold/serve`'s `config.json`. Reserve Docker `internal: true` bridges for air-gapped same-host container stacks such as `deploy/gonka/docker-compose.yml`.
3. Run inference backends on dedicated hosts or VMs with zero personal files, personal accounts, browser state, or credentials.
4. Prefer owner-only `0600` Unix domain sockets inside RAM-backed `0700` directories for local engine IPC. Keep `tensorfold-serve` fail-closed on non-loopback binds (`bearerKeys`, `hashcash`, or `blindVouchers` required).
5. Enforce scheduled compute windows (`ComputeWindowRule` / `ComputeWindowSchedule`) and macOS Eco Mode (`tf-eco-governor --daemon`) thermal/battery/owner-preemption limits on shared or residential machines.
6. Pin every model to an immutable 40-character lowercase hex Hugging Face commit SHA (`org/repo@<sha40>`), every container base image to `@sha256:<64-hex>`, and every TensorFold release binary to its verified 64-character hex SHA-256 (`TENSORFOLD_SHA256` / `TENSORFOLD_EXPECTED_BIN_SHA256`).
7. Keep `zeroLog: true`, `e2ePassThrough: true`, `requireConfidential: true`, and `requireWitness: true` enabled, and run `deploy/smoke/verify_zero_log.sh` (and `deploy/forge/smoke-verify.sh` for Forge) after every deploy.

## Hardware trust boundaries

Software hardening and hardware confidential computing defend against different threat models. Operators and integrators must state this boundary accurately:

| Threat | Hardened consumer Mac (`mlx_tf`) or standard Linux GPU (`cuda`, `vulkan_tf`) | NVIDIA Confidential Computing (`deploy/cuda/cc-compose.yml`: H100/H200/B200 CC-On + AMD SEV-SNP or Intel TDX + preflight/attestation) |
|---|---|---|
| Prompts or outputs written to local disk, logs, journals, or core dumps | Mitigated by zero-log flags, `logging.driver: none` (Docker Compose) or `/dev/null` (`launchd`), read-only rootfs (Docker Compose), RAM `tmpfs`/`ram://`, `ulimit -c 0`, and `verify_zero_log.sh`. Platform-managed Chutes/RunPod/Akash containers rely on software zero-log flags, RAM-verified `/dev/shm` or `class: ram` scratch, and witness verification | Mitigated by the same Docker Compose software controls plus encrypted guest VM storage |
| Eavesdropping on network links or edge gateway inspecting prompts | Mitigated by `E2EE v4` payload encryption and `PiiVaultSession` client redaction | Mitigated by `E2EE v4` terminated inside the attested TEE |
| Linking client IP to worker identity or account billing | Mitigated by 2-hop oblivious relay (58-byte AAD v2), per-scope RSA blind vouchers, Hashcash PoW, and operator VPN/VLAN isolation | Mitigated by the same network and auth layers |
| Tampered binaries, unpinned weights, or Byzantine stage/training outputs | Mitigated by fail-closed binary SHA-256 checks, 40-char commit SHA pins, P-256 execution witness, 3-way shadow tie-breaking, and Forge 3-layer verification | Mitigated by hardware-measured boot/attestation plus execution witness |
| Root-privileged host operator or physical attacker reading live host RAM or GPU VRAM | **Not protected.** Standard Apple Silicon unified memory and non-CC PCIe/GPU RAM are unencrypted in live process memory | **Protected** within the hardware TEE boundary (SEV-SNP/TDX encrypted guest RAM, PCIe bounce-buffer encryption, and GPU CC-On memory encryption verified via remote attestation) |

Hardened Mac Studio, RTX, and AMD Vulkan workers are suitable for private homelabs, zero-log edge serving, and decentralized meshes where transit encryption, disk hygiene, and cryptographic verification meet the deployment threat model. Workloads that must resist a root-privileged cloud host inspecting active GPU or host memory require verified hardware Confidential Computing (`deploy/cuda/cc-compose.yml` or Forge `requiredPrivacyTier: 'hardware_tee'`).
