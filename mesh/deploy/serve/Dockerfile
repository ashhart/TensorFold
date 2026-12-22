# SPDX-License-Identifier: Apache-2.0
#
# Hardened multi-stage Node 24 Alpine image for @tensorfold/serve
# (Single-container homelab / Proxmox heterogeneous edge router).
#
# Security posture:
# - Immutable @sha256 base image digest pin (verified at build time)
# - Non-root UID/GID 65532 (distroless-compatible nobody/nonroot convention)
# - Read-only root filesystem compatible (zero persistent writes)
# - Core dumps disabled (ulimit -c 0) and restrictive umask (077)
# - Zero-log defaults (never writes request bodies or transcripts to disk)
# - Sanitized child environment (env -i) and strict entrypoint argument validation
#
# Note: Standard container RAM is NOT a hardware TEE. For hardware-encrypted
# GPU and host memory, deploy CUDA backends in NVIDIA Confidential Computing
# mode (see deploy/cuda/cc-compose.yml).

ARG NODE_BASE_IMAGE=node:24-alpine@sha256:deb5d6677935319519001805859a80efb24b45a7e9e291f574809f3b938eba6f

# ---------------------------------------------------------------------------
# Stage 1: Build @tensorfold/serve and its workspace dependencies
# ---------------------------------------------------------------------------
FROM ${NODE_BASE_IMAGE} AS builder

ARG NODE_BASE_IMAGE

RUN set -eux; \
    NL="$(printf '\n_')"; NL="${NL%_}"; \
    case "${NODE_BASE_IMAGE}" in *"${NL}"*) echo "FATAL: NODE_BASE_IMAGE cannot contain newlines" >&2; exit 1 ;; esac; \
    if ! printf '%s' "${NODE_BASE_IMAGE}" | grep -Eq '^[^[:space:]]+@sha256:[0-9a-f]{64}$' \
       || printf '%s' "${NODE_BASE_IMAGE}" | grep -Eq '@sha256:0{64}$'; then \
      echo "FATAL: NODE_BASE_IMAGE must be pinned to a non-zero @sha256:<64-hex> digest" >&2; \
      exit 1; \
    fi

WORKDIR /workspace

# Enable corepack so the pinned pnpm version from package.json is used.
RUN corepack enable

# Copy root manifests and ALL 6 workspace package manifests so frozen-lockfile install succeeds cleanly.
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml tsconfig*.json ./
COPY packages/core/package.json packages/core/tsconfig.json ./packages/core/
COPY packages/privacy/package.json packages/privacy/tsconfig.json ./packages/privacy/
COPY packages/swarm/package.json packages/swarm/tsconfig.json ./packages/swarm/
COPY packages/serve/package.json packages/serve/tsconfig.json ./packages/serve/
COPY packages/adapters/package.json packages/adapters/tsconfig.json ./packages/adapters/
COPY packages/forge/package.json packages/forge/tsconfig.json ./packages/forge/

RUN pnpm install --frozen-lockfile --ignore-scripts

COPY packages/core/src ./packages/core/src
COPY packages/privacy/src ./packages/privacy/src
COPY packages/swarm/src ./packages/swarm/src
COPY packages/serve/src ./packages/serve/src

# Build @tensorfold/serve and all transitive workspace packages.
RUN pnpm --filter @tensorfold/serve... run build

# Stage a clean, read-only runtime tree with production dependencies only.
RUN mkdir -p /out/node_modules/@tensorfold && \
    for pkg in core privacy swarm serve; do \
      mkdir -p "/out/node_modules/@tensorfold/${pkg}"; \
      cp "packages/${pkg}/package.json" "/out/node_modules/@tensorfold/${pkg}/package.json"; \
      cp -R "packages/${pkg}/dist" "/out/node_modules/@tensorfold/${pkg}/dist"; \
    done && \
    cp package.json /out/package.json

# ---------------------------------------------------------------------------
# Stage 2: Minimal non-root, read-only runtime image
# ---------------------------------------------------------------------------
FROM ${NODE_BASE_IMAGE} AS runtime

ARG NODE_BASE_IMAGE

LABEL org.opencontainers.image.title="tensorfold-serve" \
      org.opencontainers.image.description="Hardened read-only heterogeneous edge router for TensorFold (mlx_tf, cuda, vulkan_tf)" \
      org.opencontainers.image.licenses="Apache-2.0"

# Create fixed non-root UID/GID 65532 user and owner-only ephemeral mountpoints.
RUN set -eux; \
    NL="$(printf '\n_')"; NL="${NL%_}"; \
    case "${NODE_BASE_IMAGE}" in *"${NL}"*) echo "FATAL: NODE_BASE_IMAGE cannot contain newlines" >&2; exit 1 ;; esac; \
    if ! printf '%s' "${NODE_BASE_IMAGE}" | grep -Eq '^[^[:space:]]+@sha256:[0-9a-f]{64}$' \
       || printf '%s' "${NODE_BASE_IMAGE}" | grep -Eq '@sha256:0{64}$'; then \
      echo "FATAL: NODE_BASE_IMAGE must be pinned to a non-zero @sha256:<64-hex> digest" >&2; \
      exit 1; \
    fi; \
    addgroup -g 65532 -S tensorfold && \
    adduser -u 65532 -G tensorfold -S -D -H -s /sbin/nologin tensorfold && \
    mkdir -p /app /etc/tensorfold /tmp /run/tensorfold && \
    chown 65532:65532 /tmp /run/tensorfold && \
    chmod 0700 /tmp /run/tensorfold

COPY --from=builder --chown=0:0 /out /app

# Bake an immutable entrypoint that enforces zero core dumps, umask 077,
# fail-closed secret validation, strict argument filtering, and sanitized env.
RUN cat <<'EOF' > /usr/local/bin/entrypoint.sh
#!/bin/sh
set -eu

# Defense-in-depth process hardening: zero core dumps, owner-only file mode.
ulimit -c 0
umask 077

die() {
  echo "tensorfold-serve: FATAL: $1" >&2
  exit 1
}

NL="$(printf '\n_')"
NL="${NL%_}"
CR="$(printf '\r')"

reject_placeholder_secret() {
  val="$1"
  label="$2"
  case "${val}" in
    *"${NL}"*|*"${CR}"*) die "${label} cannot contain CR/LF control characters" ;;
    ""|*"{{"*|*"}}"*|REPLACE_WITH_*|REPLACE_ME*|change-me*|CHANGE_ME*|placeholder*|PLACEHOLDER*)
      die "${label} cannot be empty or use an unexpanded/placeholder value"
      ;;
  esac
}

if [ $# -gt 0 ]; then
  die "refusing extra runtime arguments (configure @tensorfold/serve via config file and allowlisted env)"
fi

MAX_OLD_SPACE="${TENSORFOLD_NODE_MAX_OLD_SPACE_MB:-512}"
case "${MAX_OLD_SPACE}" in
  *"${NL}"*|""|*[!0-9]*|0*) die "TENSORFOLD_NODE_MAX_OLD_SPACE_MB must be a positive integer" ;;
esac

# Never allow unauthenticated wildcard binds or unexpanded/placeholder secrets.
REQUIRE_API_KEY="${TENSORFOLD_REQUIRE_API_KEY:-1}"
if [ "${REQUIRE_API_KEY}" != "0" ] && [ "${REQUIRE_API_KEY}" != "1" ]; then
  die "TENSORFOLD_REQUIRE_API_KEY must be 0 or 1"
fi
if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
  reject_placeholder_secret "${TENSORFOLD_API_KEY}" "TENSORFOLD_API_KEY"
fi
if [ -n "${TENSORFOLD_API_KEY_FILE:-}" ]; then
  case "${TENSORFOLD_API_KEY_FILE}" in
    *"${NL}"*|*"${CR}"*) die "TENSORFOLD_API_KEY_FILE cannot contain CR/LF control characters" ;;
    /*) ;;
    *) die "TENSORFOLD_API_KEY_FILE must be an absolute path" ;;
  esac
  case "/${TENSORFOLD_API_KEY_FILE}/" in
    */../*) die "TENSORFOLD_API_KEY_FILE (${TENSORFOLD_API_KEY_FILE}) must not contain '..' segments" ;;
  esac
  if [ -L "${TENSORFOLD_API_KEY_FILE}" ] || [ ! -f "${TENSORFOLD_API_KEY_FILE}" ] || [ ! -r "${TENSORFOLD_API_KEY_FILE}" ]; then
    die "TENSORFOLD_API_KEY_FILE (${TENSORFOLD_API_KEY_FILE}) must be a readable non-symlink file"
  fi
  KEY_FILE_VAL="$(tr -d '\r\n' < "${TENSORFOLD_API_KEY_FILE}")"
  reject_placeholder_secret "${KEY_FILE_VAL}" "TENSORFOLD_API_KEY_FILE"
  unset KEY_FILE_VAL
fi
if [ "${REQUIRE_API_KEY}" = "1" ]; then
  if [ -z "${TENSORFOLD_API_KEY:-}" ] && [ -z "${TENSORFOLD_API_KEY_FILE:-}" ]; then
    die "TENSORFOLD_API_KEY or TENSORFOLD_API_KEY_FILE is required"
  fi
fi

if [ -n "${TENSORFOLD_HASHCASH_SECRET:-}" ]; then
  reject_placeholder_secret "${TENSORFOLD_HASHCASH_SECRET}" "TENSORFOLD_HASHCASH_SECRET"
fi

CONFIG_PATH="${TENSORFOLD_SERVE_CONFIG:-/etc/tensorfold/config.json}"
case "${CONFIG_PATH}" in
  *"${NL}"*|*"${CR}"*) die "TENSORFOLD_SERVE_CONFIG cannot contain CR/LF control characters" ;;
  /*) ;;
  *) die "TENSORFOLD_SERVE_CONFIG must be an absolute path" ;;
esac
if [ -L "${CONFIG_PATH}" ] || [ ! -f "${CONFIG_PATH}" ] || [ ! -r "${CONFIG_PATH}" ]; then
  die "unreadable, missing, or symlinked config at ${CONFIG_PATH}"
fi

# Reject unexpanded template placeholders (e.g. {{ ... }}) or placeholder secrets inside config.json.
node -e '
const fs = require("node:fs");
const cfg = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const bad = (v) => typeof v === "string" && (
  v.trim().length === 0 ||
  /\{\{|\}\}/.test(v) ||
  /^(?:REPLACE_WITH_|REPLACE_ME|change[-_]?me|placeholder)/i.test(v.trim())
);
if (cfg && typeof cfg === "object") {
  if (cfg.auth && Array.isArray(cfg.auth.bearerKeys)) {
    for (const k of cfg.auth.bearerKeys) { if (bad(k)) process.exit(2); }
  }
  if (cfg.auth && cfg.auth.hashcash && bad(cfg.auth.hashcash.secret)) process.exit(2);
  if (Array.isArray(cfg.backends)) {
    for (const b of cfg.backends) { if (b && bad(b.apiKey)) process.exit(2); }
  }
}
' "${CONFIG_PATH}" || die "config at ${CONFIG_PATH} is invalid JSON or contains unexpanded/placeholder secrets"

mkdir -m 0700 -p /tmp/cache

set -- \
  PATH="/usr/local/bin:/usr/bin:/bin" \
  NODE_ENV="production" \
  HOME="/tmp" \
  TMPDIR="/tmp" \
  XDG_CACHE_HOME="/tmp/cache" \
  RLIMIT_CORE="0" \
  DO_NOT_TRACK="1" \
  HF_HUB_DISABLE_TELEMETRY="1" \
  TENSORFOLD_SERVE_CONFIG="${CONFIG_PATH}" \
  TENSORFOLD_ZERO_LOG="1" \
  TENSORFOLD_NO_REQUEST_LOG="1" \
  TENSORFOLD_NO_JOURNAL="1" \
  TENSORFOLD_NO_SAVED_CONVERSATIONS="1" \
  TENSORFOLD_NO_VISION_URLS="1" \
  TENSORFOLD_REQUIRE_API_KEY="${REQUIRE_API_KEY}" \
  TENSORFOLD_E2EE_PASSTHROUGH="1"

if [ -n "${TENSORFOLD_BIND_HOST:-}" ]; then
  set -- "$@" TENSORFOLD_BIND_HOST="${TENSORFOLD_BIND_HOST}"
fi
if [ -n "${TENSORFOLD_BIND_PORT:-}" ]; then
  set -- "$@" TENSORFOLD_BIND_PORT="${TENSORFOLD_BIND_PORT}"
fi
if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
  set -- "$@" TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY}"
fi
if [ -n "${TENSORFOLD_API_KEY_FILE:-}" ]; then
  set -- "$@" TENSORFOLD_API_KEY_FILE="${TENSORFOLD_API_KEY_FILE}"
fi
if [ -n "${TENSORFOLD_HASHCASH_SECRET:-}" ]; then
  set -- "$@" TENSORFOLD_HASHCASH_SECRET="${TENSORFOLD_HASHCASH_SECRET}"
fi

exec env -i "$@" \
  node \
  --disable-proto=throw \
  --max-old-space-size="${MAX_OLD_SPACE}" \
  /app/node_modules/@tensorfold/serve/dist/src/cli.js \
  --config "${CONFIG_PATH}"
EOF

RUN chmod 0555 /usr/local/bin/entrypoint.sh && \
    chmod -R a-w /app

ENV NODE_ENV=production \
    HOME=/tmp \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/cache \
    RLIMIT_CORE=0 \
    DO_NOT_TRACK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TENSORFOLD_SERVE_CONFIG=/etc/tensorfold/config.json \
    TENSORFOLD_ZERO_LOG=1 \
    TENSORFOLD_NO_REQUEST_LOG=1 \
    TENSORFOLD_NO_JOURNAL=1 \
    TENSORFOLD_NO_SAVED_CONVERSATIONS=1 \
    TENSORFOLD_NO_VISION_URLS=1 \
    TENSORFOLD_REQUIRE_API_KEY=1 \
    TENSORFOLD_E2EE_PASSTHROUGH=1

EXPOSE 8080

WORKDIR /app
USER 65532:65532

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD node -e 'const port = process.env.TENSORFOLD_BIND_PORT || "8080"; const u = process.env.TENSORFOLD_HEALTH_URL || ("http://127.0.0.1:" + port + "/v1/capabilities"); fetch(u).then(r => { if (!r.ok) process.exit(1); return r.json(); }).then(d => process.exit(d && d.confidential === true && d.execution_witness === true ? 0 : 1)).catch(() => process.exit(1));'

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
