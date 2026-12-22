# SPDX-License-Identifier: Apache-2.0
#
# Hardened read-only Vulkan (vulkan_tf) worker image for TensorFold.
# Targets AMD RDNA/CDNA (RADV) and Intel Arc/XPU (ANV) GPUs via minimal
# Mesa Vulkan ICD + Khronos Vulkan loader without bloated SDK tooling.
#
# Build example (REQUIRED: pass the verified release SHA-256 for TARGETARCH):
#   docker buildx build \
#     --platform linux/amd64 \
#     --build-arg TENSORFOLD_VERSION=0.1.0 \
#     --build-arg TENSORFOLD_SHA256=<64-hex-sha256> \
#     -f deploy/vulkan/Dockerfile -t localhost/tensorfold-vulkan:0.1.0 .
#
# Security notice:
#   Standard Vulkan containers execute in unencrypted host/GPU RAM, which is
#   software defense-in-depth and NOT a hardware TEE. Hardware-encrypted GPU
#   and host memory requires NVIDIA Confidential Computing (deploy/cuda/cc-compose.yml).

ARG VULKAN_BASE_IMAGE=ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18
FROM ${VULKAN_BASE_IMAGE}

ARG VULKAN_BASE_IMAGE
ARG TARGETARCH
ARG TENSORFOLD_VERSION=0.1.0
ARG TENSORFOLD_BASE_URL=https://github.com/tensorfold/tensorfold/releases/download
ARG TENSORFOLD_SHA256=""

LABEL org.opencontainers.image.title="tensorfold-vulkan-worker" \
      org.opencontainers.image.description="Hardened read-only zero-log Vulkan (vulkan_tf) TensorFold worker for AMD RDNA/CDNA and Intel Arc/XPU" \
      org.opencontainers.image.licenses="Apache-2.0"

# Validate pinned base digest and install minimal Vulkan loader + Mesa ICDs + TLS roots + curl.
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

# Fail-closed binary fetch and direct SHA-256 verification (no sha256sum -c bypass).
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

# Create non-root UID/GID 65532 user and owner-only read-only-compatible tmpfs mountpoints.
RUN groupadd --gid 65532 --system tensorfold && \
    useradd --uid 65532 --gid 65532 --system --no-create-home --shell /usr/sbin/nologin tensorfold && \
    mkdir -p /run/tensorfold /tmp/hf-cache /tmp/cache /tmp/scratch && \
    chown -R 65532:65532 /run/tensorfold /tmp/hf-cache /tmp/cache /tmp/scratch && \
    chmod 0700 /run/tensorfold /tmp/hf-cache /tmp/cache /tmp/scratch

# Bake immutable fail-closed launcher for vulkan_tf with Forge-grade hardening.
RUN cat <<'EOF' > /usr/local/bin/entrypoint.sh
#!/usr/bin/env bash
set -euo pipefail

ulimit -c 0
umask 077

die() {
  echo "tensorfold-vulkan: FATAL: $1" >&2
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

validate_port() {
  validate_pos_int "$1" && [ "$1" -ge 1 ] && [ "$1" -le 65535 ]
}

validate_bind_host() {
  [[ "$1" != *$'\n'* && "$1" =~ ^[A-Za-z0-9.:_-]{1,128}$ ]]
}

verify_sha256_file() {
  local expected="$1"
  local target="$2"
  local label="$3"
  local actual_sha expected_sha
  if [[ "${expected}" == *$'\n'* ]] \
     || [[ "${expected}" == *$'\r'* ]] \
     || [[ ! "${expected}" =~ ^[0-9a-fA-F]{64}$ ]] \
     || [[ "${expected}" =~ ^0{64}$ ]]; then
    die "${label} must be a non-zero single-line 64-character hex SHA-256 digest"
  fi
  actual_sha="$(sha256sum "${target}" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
  expected_sha="$(printf '%s' "${expected}" | tr '[:upper:]' '[:lower:]')"
  if [[ ! "${actual_sha}" =~ ^[0-9a-f]{64}$ ]] || [ "${actual_sha}" != "${expected_sha}" ]; then
    die "SHA-256 verification failed for ${target}"
  fi
}

reject_placeholder_secret() {
  local val="$1"
  local label="$2"
  if [ -z "${val}" ] \
     || [[ "${val}" == *$'\n'* ]] \
     || [[ "${val}" == *$'\r'* ]] \
     || [[ "${val}" == *"{{"* ]] \
     || [[ "${val}" == *"}}"* ]] \
     || [[ "${val}" == REPLACE_WITH_* ]] \
     || [[ "${val}" == REPLACE_ME* ]] \
     || [[ "${val}" == change-me* ]] \
     || [[ "${val}" == CHANGE_ME* ]] \
     || [[ "${val}" == placeholder* ]] \
     || [[ "${val}" == PLACEHOLDER* ]]; then
    die "${label} cannot be empty, contain CR/LF, or use an unexpanded/placeholder value"
  fi
}

verify_ram_backed_path() {
  local target_path="$1"
  local label="$2"
  local fs_type="" mount_fs=""
  if stat -f -c '%T' "${target_path}" >/dev/null 2>&1; then
    fs_type="$(stat -f -c '%T' "${target_path}")"
  fi
  if [ -z "${fs_type}" ] || [ "${fs_type}" = "UNKNOWN" ]; then
    fs_type="$(df -PT "${target_path}" 2>/dev/null | awk 'NR==2 {print $2}')"
  fi
  if [ "${fs_type}" != "tmpfs" ] && [ "${fs_type}" != "ramfs" ]; then
    die "${label} (${target_path}) must be on tmpfs/ramfs (got: ${fs_type:-unknown}; set TF_ALLOW_NON_RAM_SCRATCH=1 only for dev)"
  fi
  if [ -r /proc/mounts ]; then
    mount_fs="$(df -P "${target_path}" 2>/dev/null | awk 'NR==2 {print $6}')"
    if [ -n "${mount_fs}" ] && ! awk -v mp="${mount_fs}" '$2 == mp && ($3 == "tmpfs" || $3 == "ramfs") { found = 1 } END { exit(found ? 0 : 1) }' /proc/mounts; then
      die "${label} (${target_path}) mountpoint ${mount_fs} is not tmpfs/ramfs in /proc/mounts"
    fi
  fi
}

prepare_ram_dir() {
  local raw_dir="$1"
  local label="$2"
  local allow_non_ram="$3"
  local current_uid ancestor next_parent real_ancestor dir_uid dir_mode

  if [ -z "${raw_dir}" ] || [[ "${raw_dir}" == *$'\n'* ]]; then
    die "${label} must be a non-empty single-line absolute path"
  fi
  case "${raw_dir}" in
    /*) ;;
    *) die "${label} (${raw_dir}) must be an absolute path" ;;
  esac
  while [ "${raw_dir}" != "/" ] && [ "${raw_dir%/}" != "${raw_dir}" ]; do
    raw_dir="${raw_dir%/}"
  done
  case "/${raw_dir}/" in
    */../*) die "${label} (${raw_dir}) must not contain '..' segments" ;;
  esac
  if [ -L "${raw_dir}" ]; then
    die "${label} (${raw_dir}) must not be a symlink"
  fi

  ancestor="${raw_dir}"
  while [ ! -e "${ancestor}" ]; do
    if [ -L "${ancestor}" ]; then
      die "${label} (${raw_dir}) contains a dangling symlink at ${ancestor}"
    fi
    next_parent="$(dirname "${ancestor}")"
    [ "${next_parent}" != "${ancestor}" ] || break
    ancestor="${next_parent}"
  done
  if [ ! -d "${ancestor}" ] || [ -L "${ancestor}" ]; then
    die "existing ancestor (${ancestor}) of ${label} is not a real directory"
  fi
  real_ancestor="$(cd "${ancestor}" && pwd -P)"
  if [ "${allow_non_ram}" != "1" ]; then
    verify_ram_backed_path "${real_ancestor}" "${label}"
  fi

  if [ -e "${raw_dir}" ]; then
    if [ ! -d "${raw_dir}" ] || [ -L "${raw_dir}" ]; then
      die "${label} (${raw_dir}) must be a real non-symlink directory"
    fi
  else
    mkdir -m 0700 -p "${raw_dir}"
  fi

  if [ -L "${raw_dir}" ] || [ ! -d "${raw_dir}" ]; then
    die "${label} (${raw_dir}) failed post-create non-symlink check"
  fi
  raw_dir="$(cd "${raw_dir}" && pwd -P)"
  if [ "${raw_dir}" = "/" ] || [ "${raw_dir}" = "/tmp" ]; then
    die "${label} (${raw_dir}) must be a dedicated subdirectory, not / or /tmp"
  fi
  if [ "${allow_non_ram}" != "1" ]; then
    verify_ram_backed_path "${raw_dir}" "${label}"
  fi

  current_uid="$(id -u)"
  dir_uid="$(stat -c '%u' "${raw_dir}")"
  if [ "${dir_uid}" != "${current_uid}" ]; then
    die "${label} (${raw_dir}) must be owned by UID ${current_uid} (got UID ${dir_uid})"
  fi
  chmod 0700 "${raw_dir}"
  dir_mode="$(stat -c '%a' "${raw_dir}")"
  if [ "${dir_mode}" != "700" ]; then
    die "${label} (${raw_dir}) must have mode 700 (got ${dir_mode})"
  fi
  printf '%s' "${raw_dir}"
}

# Strict allowlist of safe inference tuning flags; rejects all security/IO overrides and short flags.
SAFE_EXTRA_ARGS=()
while [ $# -gt 0 ]; do
  arg="$1"
  shift
  case "${arg}" in
    --no-request-log|--no-journal|--no-saved-conversations|--no-vision-urls|--confidential|--execution-witness)
      # Already enforced unconditionally below; accept as idempotent no-op for manifest compatibility.
      ;;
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

ALLOW_NON_RAM="${TF_ALLOW_NON_RAM_SCRATCH:-0}"
if [ "${ALLOW_NON_RAM}" != "0" ] && [ "${ALLOW_NON_RAM}" != "1" ]; then
  die "TF_ALLOW_NON_RAM_SCRATCH must be 0 or 1"
fi

SOCKET_WAIT_SEC="${TENSORFOLD_SOCKET_WAIT_SEC:-120}"
validate_pos_int "${SOCKET_WAIT_SEC}" || die "TENSORFOLD_SOCKET_WAIT_SEC must be a positive integer"

MODEL_REF="${TENSORFOLD_MODEL:-}"
if [ -z "${MODEL_REF}" ]; then
  die "TENSORFOLD_MODEL must be set to org/repo@<40-char-commit-sha>"
fi
if [[ "${MODEL_REF}" == *$'\n'* ]] \
   || [[ ! "${MODEL_REF}" =~ ^[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?/[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?@[0-9a-f]{40}$ ]] \
   || [[ "${MODEL_REF#*@}" =~ ^0{40}$ ]] \
   || [[ "${MODEL_REF}" == *".."* ]]; then
  die "TENSORFOLD_MODEL must be pinned to a safe org/repo@<non-zero-40-char-lowercase-hex-sha> without traversal segments"
fi

IPC_MODE="${TENSORFOLD_IPC_MODE:-unix}"
if [ "${IPC_MODE}" != "unix" ] && [ "${IPC_MODE}" != "tcp" ]; then
  die "unsupported TENSORFOLD_IPC_MODE=${IPC_MODE} (expected unix or tcp)"
fi

if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
  reject_placeholder_secret "${TENSORFOLD_API_KEY}" "TENSORFOLD_API_KEY"
fi
if [ "${IPC_MODE}" = "tcp" ]; then
  if [ -z "${TENSORFOLD_API_KEY:-}" ] && [ -z "${TENSORFOLD_API_KEY_FILE:-}" ]; then
    die "tcp mode requires TENSORFOLD_API_KEY or TENSORFOLD_API_KEY_FILE (never unauthenticated 0.0.0.0)"
  fi
  if [ -n "${TENSORFOLD_API_KEY_FILE:-}" ]; then
    if [[ "${TENSORFOLD_API_KEY_FILE}" == *$'\n'* ]] || [[ "${TENSORFOLD_API_KEY_FILE}" == *$'\r'* ]]; then
      die "TENSORFOLD_API_KEY_FILE cannot contain CR/LF control characters"
    fi
    case "${TENSORFOLD_API_KEY_FILE}" in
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
  BIND_HOST="${TENSORFOLD_BIND_HOST:-127.0.0.1}"
  BIND_PORT="${TENSORFOLD_PORT:-8000}"
  validate_bind_host "${BIND_HOST}" || die "invalid TENSORFOLD_BIND_HOST: ${BIND_HOST}"
  validate_port "${BIND_PORT}" || die "invalid TENSORFOLD_PORT: ${BIND_PORT}"
fi

if [ -n "${TENSORFOLD_EXPECTED_BIN_SHA256:-}" ]; then
  verify_sha256_file "${TENSORFOLD_EXPECTED_BIN_SHA256}" "/usr/local/bin/tensorfold" "TENSORFOLD_EXPECTED_BIN_SHA256"
fi

if [ ! -d /dev/dri ]; then
  die "/dev/dri is not mounted into the container"
fi

# Verify RAM-backed scratch and cache paths before writing anything.
RAM_DIR="$(prepare_ram_dir "${TENSORFOLD_RAM_DIR:-/tmp/scratch}" "TENSORFOLD_RAM_DIR" "${ALLOW_NON_RAM}")"
HF_HOME_DIR="$(prepare_ram_dir "${HF_HOME:-/tmp/hf-cache}" "HF_HOME" "${ALLOW_NON_RAM}")"
XDG_CACHE_DIR="$(prepare_ram_dir "${XDG_CACHE_HOME:-/tmp/cache}" "XDG_CACHE_HOME" "${ALLOW_NON_RAM}")"

SOCKET_PATH=""
ARGS=(
  serve
  --backend vulkan_tf
  --model "${MODEL_REF}"
  --no-request-log
  --no-journal
  --no-saved-conversations
  --no-vision-urls
  --confidential
  --execution-witness
)

ENV_ARGS=(
  PATH="/usr/local/bin:/usr/bin:/bin"
  HOME="${RAM_DIR}"
  TMPDIR="${RAM_DIR}"
  HF_HOME="${HF_HOME_DIR}"
  XDG_CACHE_HOME="${XDG_CACHE_DIR}"
  HF_HUB_DISABLE_TELEMETRY="1"
  DO_NOT_TRACK="1"
  MESA_SHADER_CACHE_DISABLE="true"
  VK_LOADER_DEBUG="none"
  RLIMIT_CORE="0"
  TF_BACKEND="vulkan_tf"
  TF_ZERO_LOG="1"
)

if [ -n "${VK_ICD_FILENAMES:-}" ]; then
  if [[ "${VK_ICD_FILENAMES}" == *$'\n'* ]]; then
    die "VK_ICD_FILENAMES cannot contain newlines"
  fi
  ENV_ARGS+=(VK_ICD_FILENAMES="${VK_ICD_FILENAMES}")
fi
if [ "${HF_HUB_OFFLINE:-0}" = "1" ]; then
  ENV_ARGS+=(HF_HUB_OFFLINE="1")
fi
if [ -n "${TENSORFOLD_WEIGHTS_DIR:-}" ]; then
  if [[ "${TENSORFOLD_WEIGHTS_DIR}" == *$'\n'* ]] || [[ "${TENSORFOLD_WEIGHTS_DIR}" == *$'\r'* ]]; then
    die "TENSORFOLD_WEIGHTS_DIR cannot contain CR/LF control characters"
  fi
  case "${TENSORFOLD_WEIGHTS_DIR}" in
    /*) ;;
    *) die "TENSORFOLD_WEIGHTS_DIR must be an absolute path" ;;
  esac
  case "/${TENSORFOLD_WEIGHTS_DIR}/" in
    */../*) die "TENSORFOLD_WEIGHTS_DIR (${TENSORFOLD_WEIGHTS_DIR}) must not contain '..' segments" ;;
  esac
  if [ -L "${TENSORFOLD_WEIGHTS_DIR}" ] || [ ! -d "${TENSORFOLD_WEIGHTS_DIR}" ]; then
    die "TENSORFOLD_WEIGHTS_DIR (${TENSORFOLD_WEIGHTS_DIR}) must be an existing non-symlink directory"
  fi
  ENV_ARGS+=(TENSORFOLD_WEIGHTS_DIR="${TENSORFOLD_WEIGHTS_DIR}")
fi

if [ "${IPC_MODE}" = "unix" ]; then
  RAW_SOCKET="${TENSORFOLD_UNIX_SOCKET:-/run/tensorfold/worker.sock}"
  case "${RAW_SOCKET}" in
    /*) ;;
    *) die "TENSORFOLD_UNIX_SOCKET (${RAW_SOCKET}) must be an absolute path" ;;
  esac
  case "${RAW_SOCKET}" in
    */) die "TENSORFOLD_UNIX_SOCKET (${RAW_SOCKET}) must not end with /" ;;
  esac
  SOCKET_BASE="$(basename "${RAW_SOCKET}")"
  if [ -z "${SOCKET_BASE}" ] || [ "${SOCKET_BASE}" = "." ] || [ "${SOCKET_BASE}" = ".." ] \
     || [[ "${SOCKET_BASE}" == *$'\n'* ]] \
     || [[ ! "${SOCKET_BASE}" =~ ^[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?$ ]] \
     || [[ "${SOCKET_BASE}" == *".."* ]]; then
    die "invalid Unix socket filename in ${RAW_SOCKET}"
  fi
  SOCKET_DIR="$(prepare_ram_dir "$(dirname "${RAW_SOCKET}")" "TENSORFOLD_UNIX_SOCKET directory" "${ALLOW_NON_RAM}")"
  SOCKET_PATH="${SOCKET_DIR}/${SOCKET_BASE}"
  if [ -L "${SOCKET_PATH}" ]; then
    die "refusing to overwrite symlink at ${SOCKET_PATH}"
  fi
  if [ -e "${SOCKET_PATH}" ] && [ ! -S "${SOCKET_PATH}" ]; then
    die "refusing to overwrite non-socket file at ${SOCKET_PATH}"
  fi
  rm -f "${SOCKET_PATH}"
  ARGS+=(--unix-socket "${SOCKET_PATH}")
elif [ "${IPC_MODE}" = "tcp" ]; then
  if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
    ENV_ARGS+=(TENSORFOLD_API_KEY="${TENSORFOLD_API_KEY}")
  fi
  ARGS+=(--host "${BIND_HOST}" --port "${BIND_PORT}" --require-api-key)
  if [ -n "${TENSORFOLD_API_KEY_FILE:-}" ]; then
    ARGS+=(--api-key-file "${TENSORFOLD_API_KEY_FILE}")
  fi
fi

CHILD_PID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "${CHILD_PID}" ] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
  fi
  if [ "${IPC_MODE}" = "unix" ] && [ -n "${SOCKET_PATH}" ]; then
    rm -f "${SOCKET_PATH}" 2>/dev/null || true
  fi
  for d in "${RAM_DIR}" "${HF_HOME_DIR}" "${XDG_CACHE_DIR}"; do
    if [ -d "${d}" ]; then
      chmod -R u+w "${d}" 2>/dev/null || true
      find "${d}" -mindepth 1 -delete 2>/dev/null || true
    fi
  done
  exit "${rc}"
}
trap cleanup EXIT INT TERM

env -i "${ENV_ARGS[@]}" \
  /usr/local/bin/tensorfold "${ARGS[@]}" ${SAFE_EXTRA_ARGS[@]+"${SAFE_EXTRA_ARGS[@]}"} &
CHILD_PID=$!

if [ "${IPC_MODE}" = "unix" ]; then
  SOCKET_WAIT_TICKS=$((SOCKET_WAIT_SEC * 10))
  TICK=0
  SOCKET_READY=0
  while [ "${TICK}" -lt "${SOCKET_WAIT_TICKS}" ]; do
    if [ -L "${SOCKET_PATH}" ]; then
      echo "tensorfold-vulkan: FATAL: symlink detected at ${SOCKET_PATH}" >&2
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
    echo "tensorfold-vulkan: FATAL: timed out after ${SOCKET_WAIT_SEC}s waiting for Unix socket ${SOCKET_PATH}" >&2
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
    exit 1
  fi
fi

wait "${CHILD_PID}"
EOF

# Mode-aware healthcheck supporting BOTH unix socket and authenticated tcp modes.
RUN cat <<'EOF' > /usr/local/bin/healthcheck.sh
#!/usr/bin/env bash
set -euo pipefail

IPC_MODE="${TENSORFOLD_IPC_MODE:-unix}"
CURL_ARGS=(-fsS --max-time 5 --proto '=http,https' --proto-redir '=http,https')
CURL_CFG=""

if [ "${IPC_MODE}" = "unix" ]; then
  SOCK="${TENSORFOLD_UNIX_SOCKET:-/run/tensorfold/worker.sock}"
  [ -S "${SOCK}" ] && [ ! -L "${SOCK}" ] || exit 1
  CURL_ARGS+=(--unix-socket "${SOCK}")
  BASE_URL="http://localhost"
elif [ "${IPC_MODE}" = "tcp" ]; then
  HOST="${TENSORFOLD_BIND_HOST:-127.0.0.1}"
  PORT="${TENSORFOLD_PORT:-8000}"
  case "${HOST}" in
    0.0.0.0|"") HOST="127.0.0.1" ;;
    "::"|"[::]") HOST="[::1]" ;;
    \[*\]) ;;
    *:*) HOST="[${HOST}]" ;;
  esac
  BASE_URL="http://${HOST}:${PORT}"
  KEY=""
  if [ -n "${TENSORFOLD_API_KEY:-}" ]; then
    KEY="${TENSORFOLD_API_KEY}"
  elif [ -n "${TENSORFOLD_API_KEY_FILE:-}" ]; then
    case "${TENSORFOLD_API_KEY_FILE}" in
      *$'\n'*|*$'\r'*) exit 1 ;;
      /*) ;;
      *) exit 1 ;;
    esac
    case "/${TENSORFOLD_API_KEY_FILE}/" in
      */../*) exit 1 ;;
    esac
    if [ -r "${TENSORFOLD_API_KEY_FILE}" ] && [ -f "${TENSORFOLD_API_KEY_FILE}" ] && [ ! -L "${TENSORFOLD_API_KEY_FILE}" ]; then
      KEY="$(tr -d '\r\n' < "${TENSORFOLD_API_KEY_FILE}")"
    else
      exit 1
    fi
  fi
  if [ -n "${KEY}" ]; then
    case "${KEY}" in
      *$'\n'*|*$'\r'*|*"{{"*|*"}}"*) exit 1 ;;
    esac
    ESC_KEY="${KEY//\\/\\\\}"
    ESC_KEY="${ESC_KEY//\"/\\\"}"
    CURL_CFG="header = \"Authorization: Bearer ${ESC_KEY}\""
  fi
else
  exit 1
fi

curl_get() {
  local url="$1"
  if [ -n "${CURL_CFG}" ]; then
    printf '%s\n' "${CURL_CFG}" | curl -K - "${CURL_ARGS[@]}" "${url}"
  else
    curl "${CURL_ARGS[@]}" "${url}"
  fi
}

CAP="$(curl_get "${BASE_URL}/v1/capabilities")"
printf '%s' "${CAP}" | grep -Eq '"backend"[[:space:]]*:[[:space:]]*"vulkan_tf"'
printf '%s' "${CAP}" | grep -Eq '"confidential"[[:space:]]*:[[:space:]]*true'
printf '%s' "${CAP}" | grep -Eq '"execution_witness"[[:space:]]*:[[:space:]]*true'

WIT="$(curl_get "${BASE_URL}/v1/execution/witness")"
printf '%s' "${WIT}" | grep -Eq '"files_changed"[[:space:]]*:[[:space:]]*false'
EOF

RUN chmod 0555 /usr/local/bin/entrypoint.sh /usr/local/bin/healthcheck.sh

# Disable Mesa on-disk shader cache for strict zero-log / read-only rootfs.
ENV HOME=/tmp/scratch \
    TMPDIR=/tmp/scratch \
    TENSORFOLD_RAM_DIR=/tmp/scratch \
    HF_HOME=/tmp/hf-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    XDG_CACHE_HOME=/tmp/cache \
    MESA_SHADER_CACHE_DISABLE=true \
    VK_LOADER_DEBUG=none \
    RLIMIT_CORE=0 \
    TF_BACKEND=vulkan_tf \
    TF_ZERO_LOG=1 \
    TENSORFOLD_IPC_MODE=unix \
    TENSORFOLD_UNIX_SOCKET=/run/tensorfold/worker.sock

USER 65532:65532
WORKDIR /tmp

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["/usr/local/bin/healthcheck.sh"]

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
