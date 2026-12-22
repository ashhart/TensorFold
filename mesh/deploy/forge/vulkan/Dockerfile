# SPDX-License-Identifier: Apache-2.0
#
# Hardened read-only, zero-log Vulkan Forge worker image (TF_BACKEND=vulkan_tf).
# Targets AMD RDNA/CDNA (RADV) and Intel Arc/XPU (ANV) GPUs via minimal Mesa Vulkan ICDs.
#
# Security boundary:
#   Standard Vulkan containers execute in unencrypted host/GPU RAM (software defense-in-depth, NOT
#   a hardware TEE). Hardware-encrypted GPU/host memory requires NVIDIA Confidential Computing.

ARG VULKAN_BASE_IMAGE=ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18
FROM ${VULKAN_BASE_IMAGE}

ARG VULKAN_BASE_IMAGE
ARG TARGETARCH
ARG TENSORFOLD_VERSION=0.1.0
ARG TENSORFOLD_BASE_URL=https://github.com/tensorfold/tensorfold/releases/download
ARG TENSORFOLD_SHA256=""

LABEL org.opencontainers.image.title="tensorfold-forge-vulkan-worker" \
      org.opencontainers.image.description="Hardened read-only zero-log Vulkan Forge worker (TF_BACKEND=vulkan_tf)" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN set -eux; \
    NL="$(printf '\n_')"; NL="${NL%_}"; \
    case "${VULKAN_BASE_IMAGE}" in *"${NL}"*) echo "FATAL: VULKAN_BASE_IMAGE cannot contain newlines" >&2; exit 1 ;; esac; \
    if ! printf '%s' "${VULKAN_BASE_IMAGE}" | grep -Eq '^[^[:space:]]+@sha256:[0-9a-f]{64}$' \
       || printf '%s' "${VULKAN_BASE_IMAGE}" | grep -Eq '@sha256:0{64}$'; then \
      echo "FATAL: VULKAN_BASE_IMAGE must be pinned to a non-zero @sha256:<64-hex> digest" >&2; \
      exit 1; \
    fi; \
    apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      libvulkan1 \
      mesa-vulkan-drivers && \
    rm -rf /var/lib/apt/lists/*

# Fail-closed binary fetch and SHA-256 verification.
RUN set -eux; \
    NL="$(printf '\n_')"; NL="${NL%_}"; \
    case "${TARGETARCH}" in \
      amd64) TF_ARCH="x86_64" ;; \
      arm64) TF_ARCH="aarch64" ;; \
      *) echo "FATAL: unsupported TARGETARCH=${TARGETARCH} (expected amd64 or arm64)" >&2; exit 1 ;; \
    esac; \
    case "${TENSORFOLD_SHA256}" in *"${NL}"*) echo "FATAL: TENSORFOLD_SHA256 cannot contain newlines" >&2; exit 1 ;; esac; \
    if ! printf '%s' "${TENSORFOLD_SHA256}" | grep -Eq '^[0-9a-fA-F]{64}$'; then \
      echo "FATAL: TENSORFOLD_SHA256 build-arg must be a 64-character hex SHA-256 digest" >&2; \
      exit 1; \
    fi; \
    if printf '%s' "${TENSORFOLD_SHA256}" | grep -Eq '^0{64}$'; then \
      echo "FATAL: TENSORFOLD_SHA256 cannot be an all-zero placeholder" >&2; \
      exit 1; \
    fi; \
    ASSET_NAME="tensorfold-v${TENSORFOLD_VERSION}-linux-${TF_ARCH}-vulkan"; \
    DOWNLOAD_URL="${TENSORFOLD_BASE_URL}/v${TENSORFOLD_VERSION}/${ASSET_NAME}"; \
    curl --fail --show-error --silent --location --proto '=https' --proto-redir '=https' --tlsv1.2 \
      -o /tmp/tensorfold "${DOWNLOAD_URL}"; \
    ACTUAL_SHA="$(sha256sum /tmp/tensorfold | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"; \
    EXPECTED_SHA="$(printf '%s' "${TENSORFOLD_SHA256}" | tr '[:upper:]' '[:lower:]')"; \
    [ "${ACTUAL_SHA}" = "${EXPECTED_SHA}" ] || { echo "FATAL: SHA-256 mismatch for /tmp/tensorfold" >&2; exit 1; }; \
    install -o 0 -g 0 -m 0555 /tmp/tensorfold /usr/local/bin/tensorfold; \
    rm -f /tmp/tensorfold

# Non-root UID/GID 65532 user and read-only-compatible tmpfs mountpoints.
RUN groupadd --gid 65532 --system tensorfold && \
    useradd --uid 65532 --gid 65532 --system --no-create-home --shell /usr/sbin/nologin tensorfold && \
    mkdir -p /run/tensorfold /tmp/hf-cache /tmp/cache /tmp/forge-scratch && \
    chown -R 65532:65532 /run/tensorfold /tmp/hf-cache /tmp/cache /tmp/forge-scratch && \
    chmod 0700 /run/tensorfold /tmp/forge-scratch

RUN cat <<'EOF' > /usr/local/bin/forge-entrypoint.sh
#!/usr/bin/env bash
set -euo pipefail

ulimit -c 0
umask 077

die() {
  echo "forge-vulkan: FATAL: $1" >&2
  exit 1
}

validate_pos_int() {
  [[ "$1" != *$'\n'* && "$1" =~ ^[1-9][0-9]*$ ]]
}

validate_nonneg_int() {
  [[ "$1" != *$'\n'* && "$1" =~ ^[0-9]+$ ]]
}

validate_unit_float() {
  [[ "$1" != *$'\n'* && "$1" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]]
}

validate_safe_token() {
  [[ "$1" != *$'\n'* && "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$ ]]
}

# Strict allowlist of safe inference tuning flags; rejects all security/IO overrides and all short flags.
SAFE_EXTRA_ARGS=()
while [ $# -gt 0 ]; do
  arg="$1"
  shift
  case "${arg}" in
    --max-tokens|--max-context|--context-length|--max-batch-size|--max-concurrency|--threads|--tensor-parallel|--pipeline-parallel|--memory-ceiling-mib)
      [ $# -ge 1 ] || die "flag ${arg} requires a positive integer value"
      val="$1"
      shift
      validate_pos_int "${val}" || die "flag ${arg} requires a positive integer (got: ${val})"
      SAFE_EXTRA_ARGS+=("${arg}" "${val}")
      ;;
    --max-tokens=*|--max-context=*|--context-length=*|--max-batch-size=*|--max-concurrency=*|--threads=*|--tensor-parallel=*|--pipeline-parallel=*|--memory-ceiling-mib=*)
      val="${arg#*=}"
      validate_pos_int "${val}" || die "flag ${arg%%=*} requires a positive integer (got: ${val})"
      SAFE_EXTRA_ARGS+=("${arg}")
      ;;
    --seed)
      [ $# -ge 1 ] || die "flag ${arg} requires a non-negative integer value"
      val="$1"
      shift
      validate_nonneg_int "${val}" || die "flag ${arg} requires a non-negative integer (got: ${val})"
      SAFE_EXTRA_ARGS+=("${arg}" "${val}")
      ;;
    --seed=*)
      val="${arg#*=}"
      validate_nonneg_int "${val}" || die "flag ${arg%%=*} requires a non-negative integer (got: ${val})"
      SAFE_EXTRA_ARGS+=("${arg}")
      ;;
    --gpu-memory-utilization)
      [ $# -ge 1 ] || die "flag ${arg} requires a decimal value in [0, 1]"
      val="$1"
      shift
      validate_unit_float "${val}" || die "flag ${arg} requires a decimal in [0, 1] (got: ${val})"
      SAFE_EXTRA_ARGS+=("${arg}" "${val}")
      ;;
    --gpu-memory-utilization=*)
      val="${arg#*=}"
      validate_unit_float "${val}" || die "flag ${arg%%=*} requires a decimal in [0, 1] (got: ${val})"
      SAFE_EXTRA_ARGS+=("${arg}")
      ;;
    --quant|--kv-cache-dtype|--dtype)
      [ $# -ge 1 ] || die "flag ${arg} requires an alphanumeric value"
      val="$1"
      shift
      validate_safe_token "${val}" || die "flag ${arg} requires an alphanumeric token (got: ${val})"
      SAFE_EXTRA_ARGS+=("${arg}" "${val}")
      ;;
    --quant=*|--kv-cache-dtype=*|--dtype=*)
      val="${arg#*=}"
      validate_safe_token "${val}" || die "flag ${arg%%=*} requires an alphanumeric token (got: ${val})"
      SAFE_EXTRA_ARGS+=("${arg}")
      ;;
    *)
      die "refusing disallowed argument (strict allowlist): ${arg}"
      ;;
  esac
done

SOCKET_WAIT_SEC="${TENSORFOLD_SOCKET_WAIT_SEC:-120}"
if ! validate_pos_int "${SOCKET_WAIT_SEC}"; then
  die "TENSORFOLD_SOCKET_WAIT_SEC must be a positive integer"
fi

MODEL_REF="${TENSORFOLD_MODEL:-}"
if [ -z "${MODEL_REF}" ]; then
  die "TENSORFOLD_MODEL must be set to org/repo@<40-char-commit-sha>"
fi

if [[ "${MODEL_REF}" == *$'\n'* ]] \
   || [[ ! "${MODEL_REF}" =~ ^[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?/[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?@[0-9a-f]{40}$ ]] \
   || [[ "${MODEL_REF#*@}" =~ ^0{40}$ ]] \
   || [[ "${MODEL_REF}" == *".."* ]]; then
  die "TENSORFOLD_MODEL must be pinned to org/repo@<non-zero-40-char-lowercase-hex-sha>"
fi

if [ -n "${TENSORFOLD_EXPECTED_BIN_SHA256:-}" ]; then
  if [[ "${TENSORFOLD_EXPECTED_BIN_SHA256}" == *$'\n'* ]] \
     || [[ ! "${TENSORFOLD_EXPECTED_BIN_SHA256}" =~ ^[0-9a-fA-F]{64}$ ]] \
     || [[ "${TENSORFOLD_EXPECTED_BIN_SHA256}" =~ ^0{64}$ ]]; then
    die "TENSORFOLD_EXPECTED_BIN_SHA256 must be a non-zero 64-character hex SHA-256 digest"
  fi
  ACTUAL_BIN_SHA="$(sha256sum /usr/local/bin/tensorfold | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
  EXPECTED_BIN_SHA="$(printf '%s' "${TENSORFOLD_EXPECTED_BIN_SHA256}" | tr '[:upper:]' '[:lower:]')"
  if [[ ! "${ACTUAL_BIN_SHA}" =~ ^[0-9a-f]{64}$ ]] || [ "${ACTUAL_BIN_SHA}" != "${EXPECTED_BIN_SHA}" ]; then
    die "SHA-256 verification failed for /usr/local/bin/tensorfold"
  fi
fi

if [ ! -d /dev/dri ]; then
  die "/dev/dri is not mounted into the container"
fi

SOCKET_PATH="${TENSORFOLD_UNIX_SOCKET:-/run/tensorfold/forge-worker.sock}"
case "${SOCKET_PATH}" in
  /*) ;;
  *) die "TENSORFOLD_UNIX_SOCKET (${SOCKET_PATH}) must be an absolute path" ;;
esac
case "${SOCKET_PATH}" in
  */) die "TENSORFOLD_UNIX_SOCKET (${SOCKET_PATH}) must not end with /" ;;
esac
SOCKET_DIR="$(dirname "${SOCKET_PATH}")"
SOCKET_BASE="$(basename "${SOCKET_PATH}")"
if [ -z "${SOCKET_BASE}" ] || [ "${SOCKET_BASE}" = "." ] || [ "${SOCKET_BASE}" = ".." ] \
   || [[ "${SOCKET_BASE}" == *$'\n'* ]] \
   || [[ ! "${SOCKET_BASE}" =~ ^[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?$ ]] \
   || [[ "${SOCKET_BASE}" == *".."* ]]; then
  die "invalid Unix socket filename in ${SOCKET_PATH}"
fi
if [ ! -d "${SOCKET_DIR}" ] || [ -L "${SOCKET_DIR}" ]; then
  die "Unix socket directory ${SOCKET_DIR} must be an existing non-symlink directory"
fi
SOCKET_DIR="$(cd "${SOCKET_DIR}" && pwd -P)"
if [ "${SOCKET_DIR}" = "/tmp" ] || [ "${SOCKET_DIR}" = "/private/tmp" ] || [ "${SOCKET_DIR}" = "/" ]; then
  die "refusing to use ${SOCKET_DIR} as Unix socket directory"
fi
SOCKET_PATH="${SOCKET_DIR}/${SOCKET_BASE}"
chmod 0700 "${SOCKET_DIR}"
if [ -L "${SOCKET_PATH}" ]; then
  die "refusing to overwrite symlink at ${SOCKET_PATH}"
fi
if [ -e "${SOCKET_PATH}" ] && [ ! -S "${SOCKET_PATH}" ]; then
  die "refusing to overwrite non-socket file at ${SOCKET_PATH}"
fi
rm -f "${SOCKET_PATH}"

mkdir -m 0700 -p /tmp/hf-cache /tmp/cache /tmp/forge-scratch

CHILD_PID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "${CHILD_PID}" ] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
  fi
  rm -f "${SOCKET_PATH}" 2>/dev/null || true
  for d in /tmp/forge-scratch /tmp/hf-cache /tmp/cache; do
    if [ -d "${d}" ]; then
      chmod -R u+w "${d}" 2>/dev/null || true
      find "${d}" -mindepth 1 -delete 2>/dev/null || true
    fi
  done
  exit "${rc}"
}
trap cleanup EXIT INT TERM

ENV_ARGS=(
  PATH="/usr/local/bin:/usr/bin:/bin"
  HOME="/tmp/forge-scratch"
  TMPDIR="/tmp/forge-scratch"
  HF_HOME="/tmp/hf-cache"
  XDG_CACHE_HOME="/tmp/cache"
  HF_HUB_DISABLE_TELEMETRY="1"
  DO_NOT_TRACK="1"
  MESA_SHADER_CACHE_DISABLE="true"
  VK_LOADER_DEBUG="none"
  RLIMIT_CORE="0"
  TF_BACKEND="vulkan_tf"
  TF_ZERO_LOG="1"
  TF_FORGE_ROLE="worker"
)
if [ -n "${VK_ICD_FILENAMES:-}" ]; then
  ENV_ARGS+=(VK_ICD_FILENAMES="${VK_ICD_FILENAMES}")
fi

env -i "${ENV_ARGS[@]}" \
  /usr/local/bin/tensorfold serve \
    --backend vulkan_tf \
    --model "${MODEL_REF}" \
    --unix-socket "${SOCKET_PATH}" \
    --no-request-log \
    --no-journal \
    --no-saved-conversations \
    --no-vision-urls \
    --confidential \
    --execution-witness \
    ${SAFE_EXTRA_ARGS[@]+"${SAFE_EXTRA_ARGS[@]}"} &
CHILD_PID=$!

SOCKET_WAIT_TICKS=$((SOCKET_WAIT_SEC * 10))
TICK=0
SOCKET_READY=0
while [ "${TICK}" -lt "${SOCKET_WAIT_TICKS}" ]; do
  if [ -L "${SOCKET_PATH}" ]; then
    echo "forge-vulkan: FATAL: symlink detected at ${SOCKET_PATH}" >&2
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
    exit 1
  fi
  if [ -S "${SOCKET_PATH}" ]; then
    chmod 0600 "${SOCKET_PATH}"
    SOCKET_READY=1
    break
  fi
  if ! kill -0 "${CHILD_PID}" 2>/dev/null; then
    break
  fi
  sleep 0.1
  TICK=$((TICK + 1))
done

if [ "${SOCKET_READY}" -ne 1 ] && { [ "${TICK}" -ge "${SOCKET_WAIT_TICKS}" ] || kill -0 "${CHILD_PID}" 2>/dev/null; }; then
  echo "forge-vulkan: FATAL: timed out after ${SOCKET_WAIT_SEC}s waiting for Unix socket ${SOCKET_PATH}" >&2
  kill -TERM "${CHILD_PID}" 2>/dev/null || true
  wait "${CHILD_PID}" 2>/dev/null || true
  exit 1
fi

wait "${CHILD_PID}"
EOF

RUN chmod 0555 /usr/local/bin/forge-entrypoint.sh

ENV HOME=/tmp/forge-scratch \
    TMPDIR=/tmp/forge-scratch \
    HF_HOME=/tmp/hf-cache \
    XDG_CACHE_HOME=/tmp/cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    MESA_SHADER_CACHE_DISABLE=true \
    VK_LOADER_DEBUG=none \
    RLIMIT_CORE=0 \
    TF_BACKEND=vulkan_tf \
    TF_ZERO_LOG=1 \
    TENSORFOLD_UNIX_SOCKET=/run/tensorfold/forge-worker.sock

USER 65532:65532
WORKDIR /tmp

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD CAP="$(curl -fsS --unix-socket "${TENSORFOLD_UNIX_SOCKET:-/run/tensorfold/forge-worker.sock}" http://localhost/v1/capabilities)" \
   && printf '%s' "${CAP}" | grep -Eq '"backend"[[:space:]]*:[[:space:]]*"vulkan_tf"' \
   && printf '%s' "${CAP}" | grep -Eq '"confidential"[[:space:]]*:[[:space:]]*true' \
   && printf '%s' "${CAP}" | grep -Eq '"execution_witness"[[:space:]]*:[[:space:]]*true' \
   && curl -fsS --unix-socket "${TENSORFOLD_UNIX_SOCKET:-/run/tensorfold/forge-worker.sock}" http://localhost/v1/execution/witness | grep -Eq '"files_changed"[[:space:]]*:[[:space:]]*false'

ENTRYPOINT ["/usr/local/bin/forge-entrypoint.sh"]
