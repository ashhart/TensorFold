#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Hardened Apple Silicon (TF_BACKEND=mlx_tf) Forge worker launcher.
#
# Security boundary:
#   Apple Silicon unified memory and macOS RAM disks are software defense-in-depth and NOT a
#   hardware TEE. Hardware-encrypted GPU/host memory requires NVIDIA Confidential Computing.

set -euo pipefail

umask 077
ulimit -c 0

TENSORFOLD_BIN="${TENSORFOLD_BIN:-/usr/local/bin/tensorfold}"
TENSORFOLD_SHA256="${TENSORFOLD_SHA256:-}"
TENSORFOLD_MODEL="${TENSORFOLD_MODEL:-}"
TENSORFOLD_RUNTIME_DIR="${TENSORFOLD_RUNTIME_DIR:-/Volumes/TensorFoldRAM/forge}"
TENSORFOLD_SOCKET_NAME="${TENSORFOLD_SOCKET_NAME:-forge-worker.sock}"
TENSORFOLD_SOCKET_WAIT_SEC="${TENSORFOLD_SOCKET_WAIT_SEC:-120}"
TF_ALLOW_NON_RAM_RUNTIME_DIR="${TF_ALLOW_NON_RAM_RUNTIME_DIR:-0}"
TF_ECO_MODE="${TF_ECO_MODE:-1}"
TF_ECO_REQUIRED="${TF_ECO_REQUIRED:-0}"
TF_ECO_GOVERNOR_BIN_EXPLICIT="${TF_ECO_GOVERNOR_BIN:+1}"
TF_ECO_GOVERNOR_BIN="${TF_ECO_GOVERNOR_BIN:-}"
TF_ECO_GOVERNOR_SHA256="${TF_ECO_GOVERNOR_SHA256:-}"
TF_ECO_SCHEDULE="${TF_ECO_SCHEDULE:-}"
TF_ECO_POLICY="${TF_ECO_POLICY:-}"

die() {
  printf 'forge-mlx: FATAL: %s\n' "$1" >&2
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

canonicalize_path() {
  local raw="$1"
  local label="$2"
  local resolved=""
  if command -v python3 >/dev/null 2>&1; then
    resolved="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${raw}")"
  elif command -v realpath >/dev/null 2>&1; then
    resolved="$(realpath "${raw}")"
  else
    die "python3 or realpath is required to canonicalize ${label}"
  fi
  case "${resolved}" in
    /*) ;;
    *) die "${label} canonicalization failed (${raw} -> ${resolved})" ;;
  esac
  printf '%s' "${resolved}"
}

canonicalize_existing_bin() {
  local raw="$1"
  local label="$2"
  case "${raw}" in
    /*) ;;
    *) die "${label} (${raw}) must be an absolute path starting with /" ;;
  esac
  local resolved
  resolved="$(canonicalize_path "${raw}" "${label}")"
  if [ ! -f "${resolved}" ] || [ ! -x "${resolved}" ]; then
    die "${label} (${resolved}) is missing or not executable"
  fi
  printf '%s' "${resolved}"
}

verify_sha256() {
  local expected="$1"
  local target="$2"
  local label="$3"
  local actual="" expected_lower="" actual_lower=""

  if [[ "${expected}" == *$'\n'* ]] || [[ ! "${expected}" =~ ^[0-9a-fA-F]{64}$ ]]; then
    die "${label} must be a single-line 64-character hex SHA-256 digest"
  fi
  if [[ "${expected}" =~ ^0{64}$ ]]; then
    die "${label} cannot be an all-zero placeholder"
  fi

  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "${target}" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "${target}" | awk '{print $1}')"
  else
    die "neither sha256sum nor shasum is available to verify ${target}"
  fi
  expected_lower="$(printf '%s' "${expected}" | tr '[:upper:]' '[:lower:]')"
  actual_lower="$(printf '%s' "${actual}" | tr '[:upper:]' '[:lower:]')"
  if [[ ! "${actual_lower}" =~ ^[0-9a-f]{64}$ ]] || [ "${actual_lower}" != "${expected_lower}" ]; then
    die "SHA-256 verification failed for ${target}"
  fi
}

verify_ram_backed_path() {
  local target_path="$1"
  if [ "$(uname -s)" = "Darwin" ]; then
    local mount_dev disk_info whole_disk phys_store phys_whole hdi_info
    mount_dev="$(df -P "${target_path}" | awk 'NR==2 {print $1}')"
    [ -n "${mount_dev}" ] || die "unable to determine backing device for ${target_path}"
    if [ "${mount_dev}" != "tmpfs" ] && [ "${mount_dev}" != "ramfs" ]; then
      disk_info="$(diskutil info "${mount_dev}" 2>/dev/null || true)"
      if ! printf '%s\n' "${disk_info}" | grep -Eiq 'Protocol:[[:space:]]*(Disk Image|Virtual|RAM)|Device / Media Name:[[:space:]]*.*RAM'; then
        die "TENSORFOLD_RUNTIME_DIR (${target_path} on ${mount_dev}) is not RAM-backed; mount a macOS RAM disk or set TF_ALLOW_NON_RAM_RUNTIME_DIR=1 for self-tests"
      fi
      if printf '%s\n' "${disk_info}" | grep -Eiq 'Device Location:[[:space:]]*Internal'; then
        die "TENSORFOLD_RUNTIME_DIR (${target_path} on ${mount_dev}) resides on internal storage, not a RAM disk"
      fi
      if ! command -v hdiutil >/dev/null 2>&1; then
        die "hdiutil is required on macOS to verify ram:// backing for ${target_path}"
      fi
      whole_disk="$(printf '%s\n' "${disk_info}" | awk -F: '/Part of Whole:/{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2; exit}')"
      phys_store="$(printf '%s\n' "${disk_info}" | awk -F: '/APFS Physical Store:/{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2; exit}')"
      whole_disk="${whole_disk#/dev/}"
      phys_store="${phys_store#/dev/}"
      if [ -z "${phys_store}" ] && [ -n "${whole_disk}" ]; then
        phys_store="$(diskutil info "/dev/${whole_disk}" 2>/dev/null | awk -F: '/APFS Physical Store:/{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2; exit}' || true)"
        phys_store="${phys_store#/dev/}"
      fi
      phys_whole=""
      if [ -n "${phys_store}" ]; then
        phys_whole="$(printf '%s' "${phys_store}" | sed -E 's/^(disk[0-9]+)s[0-9]+.*$/\1/')"
      fi
      hdi_info="$(hdiutil info 2>/dev/null || true)"
      if [ -z "${hdi_info}" ]; then
        die "hdiutil info returned empty output; refusing to accept ${target_path} (${mount_dev}) as RAM-backed"
      fi
      if ! printf '%s\n' "${hdi_info}" | awk \
        -v d1="${mount_dev}" \
        -v d2="${whole_disk:+/dev/${whole_disk}}" \
        -v d3="${phys_store:+/dev/${phys_store}}" \
        -v d4="${phys_whole:+/dev/${phys_whole}}" '
        BEGIN { img = ""; found_ram = 0; bad_img = 0 }
        /^================================================/ { img = "" }
        /^image-path[[:space:]]*:/ {
          sub(/^image-path[[:space:]]*:[[:space:]]*/, "", $0);
          img = $0;
        }
        /^\/dev\// {
          if ($1 == d1 || (d2 != "" && $1 == d2) || (d3 != "" && $1 == d3) || (d4 != "" && $1 == d4)) {
            if (img ~ /^ram:\/\//) {
              found_ram = 1
            } else {
              bad_img = 1
              exit 10
            }
          }
        }
        END {
          if (bad_img) exit 10
          if (!found_ram) exit 11
        }
      '; then
        die "TENSORFOLD_RUNTIME_DIR (${target_path} on ${mount_dev}) could not be verified as a ram:// disk image"
      fi
    fi
  else
    local fs_type
    fs_type="$(df -PT "${target_path}" 2>/dev/null | awk 'NR==2 {print $2}')"
    if [ "${fs_type}" != "tmpfs" ] && [ "${fs_type}" != "ramfs" ]; then
      die "TENSORFOLD_RUNTIME_DIR (${target_path}) must be on tmpfs/ramfs (got: ${fs_type:-unknown})"
    fi
  fi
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

if [ "${TF_ECO_MODE}" != "0" ] && [ "${TF_ECO_MODE}" != "1" ]; then
  die "TF_ECO_MODE must be strictly 0 or 1 (got: ${TF_ECO_MODE})"
fi
if [ "${TF_ECO_REQUIRED}" != "0" ] && [ "${TF_ECO_REQUIRED}" != "1" ]; then
  die "TF_ECO_REQUIRED must be strictly 0 or 1 (got: ${TF_ECO_REQUIRED})"
fi
if [ "${TF_ALLOW_NON_RAM_RUNTIME_DIR}" != "0" ] && [ "${TF_ALLOW_NON_RAM_RUNTIME_DIR}" != "1" ]; then
  die "TF_ALLOW_NON_RAM_RUNTIME_DIR must be strictly 0 or 1 (got: ${TF_ALLOW_NON_RAM_RUNTIME_DIR})"
fi

if ! validate_pos_int "${TENSORFOLD_SOCKET_WAIT_SEC}"; then
  die "TENSORFOLD_SOCKET_WAIT_SEC must be a positive integer"
fi

# 1. Canonicalize TensorFold binary to an absolute real path BEFORE existence, SHA-256, and exec.
TENSORFOLD_BIN="$(canonicalize_existing_bin "${TENSORFOLD_BIN}" "TENSORFOLD_BIN")"
verify_sha256 "${TENSORFOLD_SHA256}" "${TENSORFOLD_BIN}" "TENSORFOLD_SHA256"

# 2. Verify Hugging Face model reference is strictly pinned to a 40-char commit SHA.
if [ -z "${TENSORFOLD_MODEL}" ]; then
  die "TENSORFOLD_MODEL must be set to org/repo@<40-char-commit-sha>"
fi

if [[ "${TENSORFOLD_MODEL}" == *$'\n'* ]] \
   || [[ ! "${TENSORFOLD_MODEL}" =~ ^[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?/[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?@[0-9a-f]{40}$ ]] \
   || [[ "${TENSORFOLD_MODEL#*@}" =~ ^0{40}$ ]] \
   || [[ "${TENSORFOLD_MODEL}" == *".."* ]]; then
  die "TENSORFOLD_MODEL must match org/repo@<non-zero-40-char-lowercase-hex-sha> without traversal segments"
fi

# 3. Validate socket filename and RAM-backed ancestor BEFORE any mkdir/chmod (zero SSD writes).
if [[ "${TENSORFOLD_SOCKET_NAME}" == *$'\n'* ]] \
   || [[ ! "${TENSORFOLD_SOCKET_NAME}" =~ ^[A-Za-z0-9_-]([A-Za-z0-9._-]*[A-Za-z0-9_-])?$ ]] \
   || [[ "${TENSORFOLD_SOCKET_NAME}" == *".."* ]]; then
  die "TENSORFOLD_SOCKET_NAME must be a plain filename without slashes or traversal segments"
fi

if [ -z "${TENSORFOLD_RUNTIME_DIR}" ]; then
  die "TENSORFOLD_RUNTIME_DIR must be a non-empty, non-symlink path"
fi
while [ "${TENSORFOLD_RUNTIME_DIR}" != "/" ] && [ "${TENSORFOLD_RUNTIME_DIR%/}" != "${TENSORFOLD_RUNTIME_DIR}" ]; do
  TENSORFOLD_RUNTIME_DIR="${TENSORFOLD_RUNTIME_DIR%/}"
done
if [ -L "${TENSORFOLD_RUNTIME_DIR}" ]; then
  die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must be a non-empty, non-symlink path"
fi
case "${TENSORFOLD_RUNTIME_DIR}" in
  /*) ;;
  *) die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must be an absolute path" ;;
esac
case "/${TENSORFOLD_RUNTIME_DIR}/" in
  */../*) die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must not contain '..' segments" ;;
esac

ANCESTOR="${TENSORFOLD_RUNTIME_DIR%/}"
[ -n "${ANCESTOR}" ] || ANCESTOR="/"
while [ ! -e "${ANCESTOR}" ]; do
  if [ -L "${ANCESTOR}" ]; then
    die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) contains a dangling symlink at ${ANCESTOR}"
  fi
  NEXT_PARENT="$(dirname "${ANCESTOR}")"
  if [ "${NEXT_PARENT}" = "${ANCESTOR}" ]; then
    break
  fi
  ANCESTOR="${NEXT_PARENT}"
done
if [ ! -d "${ANCESTOR}" ]; then
  die "Existing ancestor (${ANCESTOR}) of TENSORFOLD_RUNTIME_DIR is not a directory"
fi

REAL_ANCESTOR="$(canonicalize_path "${ANCESTOR}" "TENSORFOLD_RUNTIME_DIR ancestor")"
if [ "${ANCESTOR}" = "${TENSORFOLD_RUNTIME_DIR%/}" ] || [ "${TENSORFOLD_RUNTIME_DIR}" = "/" ]; then
  INTENDED_TARGET="${REAL_ANCESTOR}"
else
  REL_SUFFIX="${TENSORFOLD_RUNTIME_DIR#${ANCESTOR}}"
  INTENDED_TARGET="${REAL_ANCESTOR%/}/${REL_SUFFIX#/}"
  INTENDED_TARGET="${INTENDED_TARGET%/}"
fi
if command -v python3 >/dev/null 2>&1; then
  INTENDED_TARGET="$(python3 -c 'import os, sys; print(os.path.normpath(sys.argv[1]))' "${INTENDED_TARGET}")"
fi
if [ "${INTENDED_TARGET}" = "/" ] || [ "${INTENDED_TARGET}" = "/tmp" ] || [ "${INTENDED_TARGET}" = "/private/tmp" ]; then
  die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must be a dedicated directory, not / or /tmp"
fi

# Verify mount backing BEFORE mkdir -p so unmounted RAM disk paths never touch SSD.
if [ "${TF_ALLOW_NON_RAM_RUNTIME_DIR}" != "1" ]; then
  verify_ram_backed_path "${REAL_ANCESTOR}"
fi

if [ -e "${TENSORFOLD_RUNTIME_DIR}" ]; then
  if [ ! -d "${TENSORFOLD_RUNTIME_DIR}" ] || [ -L "${TENSORFOLD_RUNTIME_DIR}" ]; then
    die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must be a real non-symlink directory"
  fi
else
  mkdir -m 0700 -p "${TENSORFOLD_RUNTIME_DIR}"
  if [ ! -d "${TENSORFOLD_RUNTIME_DIR}" ] || [ -L "${TENSORFOLD_RUNTIME_DIR}" ]; then
    die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must be a real directory"
  fi
fi

TENSORFOLD_RUNTIME_DIR="$(canonicalize_path "${TENSORFOLD_RUNTIME_DIR}" "TENSORFOLD_RUNTIME_DIR")"
if [ "${TENSORFOLD_RUNTIME_DIR}" = "/" ] || [ "${TENSORFOLD_RUNTIME_DIR}" = "/tmp" ] || [ "${TENSORFOLD_RUNTIME_DIR}" = "/private/tmp" ]; then
  die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must be a dedicated directory, not / or /tmp"
fi

if [ "${TF_ALLOW_NON_RAM_RUNTIME_DIR}" != "1" ]; then
  verify_ram_backed_path "${TENSORFOLD_RUNTIME_DIR}"
fi

# Verify directory owner BEFORE running chmod 0700.
CURRENT_UID="$(id -u)"
if stat -f '%u' "${TENSORFOLD_RUNTIME_DIR}" >/dev/null 2>&1; then
  DIR_UID="$(stat -f '%u' "${TENSORFOLD_RUNTIME_DIR}")"
else
  DIR_UID="$(stat -c '%u' "${TENSORFOLD_RUNTIME_DIR}")"
fi
if [ "${DIR_UID}" != "${CURRENT_UID}" ]; then
  die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must be owned by UID ${CURRENT_UID} (got UID ${DIR_UID})"
fi

chmod 0700 "${TENSORFOLD_RUNTIME_DIR}"

if stat -f '%u %Lp' "${TENSORFOLD_RUNTIME_DIR}" >/dev/null 2>&1; then
  DIR_META="$(stat -f '%u %Lp' "${TENSORFOLD_RUNTIME_DIR}")"
else
  DIR_META="$(stat -c '%u %a' "${TENSORFOLD_RUNTIME_DIR}")"
fi

if [ "${DIR_META}" != "${CURRENT_UID} 700" ]; then
  die "TENSORFOLD_RUNTIME_DIR (${TENSORFOLD_RUNTIME_DIR}) must be owned by UID ${CURRENT_UID} with mode 700 (got: ${DIR_META})"
fi

# 4. Optional Apple Silicon Eco governor integration (tf-eco-governor).
ECO_MAX_CONCURRENCY=""
ECO_MEM_CEILING_MIB=""
if [ "${TF_ECO_MODE}" = "1" ]; then
  if [ -n "${TF_ECO_GOVERNOR_BIN_EXPLICIT}" ]; then
    TF_ECO_GOVERNOR_BIN="$(canonicalize_existing_bin "${TF_ECO_GOVERNOR_BIN}" "TF_ECO_GOVERNOR_BIN")"
  else
    SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
    REPO_ECO_BIN="${SCRIPT_DIR}/../../../macos-eco/.build/release/tf-eco-governor"
    if [ -x "${REPO_ECO_BIN}" ]; then
      TF_ECO_GOVERNOR_BIN="$(canonicalize_existing_bin "${REPO_ECO_BIN}" "TF_ECO_GOVERNOR_BIN")"
    elif command -v tf-eco-governor >/dev/null 2>&1; then
      FOUND_ECO_BIN="$(command -v tf-eco-governor)"
      TF_ECO_GOVERNOR_BIN="$(canonicalize_existing_bin "${FOUND_ECO_BIN}" "TF_ECO_GOVERNOR_BIN")"
    fi
  fi

  if [ -n "${TF_ECO_GOVERNOR_BIN}" ]; then
    if [ -n "${TF_ECO_GOVERNOR_SHA256}" ]; then
      verify_sha256 "${TF_ECO_GOVERNOR_SHA256}" "${TF_ECO_GOVERNOR_BIN}" "TF_ECO_GOVERNOR_SHA256"
    fi

    ECO_ARGS=(--once)
    [ -n "${TF_ECO_SCHEDULE}" ] && ECO_ARGS+=(--schedule "${TF_ECO_SCHEDULE}")
    [ -n "${TF_ECO_POLICY}" ] && ECO_ARGS+=(--policy "${TF_ECO_POLICY}")

    ECO_JSON="$(env -i PATH="/usr/bin:/bin" "${TF_ECO_GOVERNOR_BIN}" "${ECO_ARGS[@]}")" \
      || die "tf-eco-governor evaluation failed"

    if ! command -v python3 >/dev/null 2>&1; then
      die "python3 is required to parse tf-eco-governor directive when TF_ECO_MODE=1"
    fi

    ECO_EVAL="$(printf '%s\n' "${ECO_JSON}" | python3 -B -c '
import json, sys

try:
    d = json.loads(sys.stdin.read())
except Exception as exc:
    sys.stderr.write(f"invalid EcoDirective JSON: {exc}\n")
    sys.exit(2)

if not isinstance(d, dict):
    sys.stderr.write("EcoDirective must be a JSON object\n")
    sys.exit(2)

recognized = {"effectiveMode", "stageState", "maxParallel", "ramCeilingMib", "shouldPause"}
if not any(k in d for k in recognized):
    sys.stderr.write("EcoDirective missing recognized fields\n")
    sys.exit(2)

effective_mode = d.get("effectiveMode")
if effective_mode is not None:
    if not isinstance(effective_mode, str) or effective_mode not in {"full", "eco", "paused"}:
        sys.stderr.write(f"invalid effectiveMode: {effective_mode!r}\n")
        sys.exit(2)

stage_state = d.get("stageState")
if stage_state is not None:
    if not isinstance(stage_state, str) or stage_state not in {"STAGE_ACTIVE", "STAGE_DRAINING", "STAGE_PAUSED"}:
        sys.stderr.write(f"invalid stageState: {stage_state!r}\n")
        sys.exit(2)

max_parallel = d.get("maxParallel")
if max_parallel is not None:
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int) or max_parallel < 0:
        sys.stderr.write(f"invalid maxParallel: {max_parallel!r}\n")
        sys.exit(2)

ram_ceiling_mib = d.get("ramCeilingMib")
if ram_ceiling_mib is not None:
    if isinstance(ram_ceiling_mib, bool) or not isinstance(ram_ceiling_mib, int) or ram_ceiling_mib < 0:
        sys.stderr.write(f"invalid ramCeilingMib: {ram_ceiling_mib!r}\n")
        sys.exit(2)

legacy_pause = d.get("shouldPause")
if legacy_pause is not None and not isinstance(legacy_pause, bool):
    sys.stderr.write(f"invalid shouldPause: {legacy_pause!r}\n")
    sys.exit(2)

paused = (
    effective_mode == "paused"
    or stage_state in {"STAGE_PAUSED", "STAGE_DRAINING"}
    or max_parallel == 0
    or ram_ceiling_mib == 0
    or legacy_pause is True
)
max_out = "" if max_parallel is None else str(max_parallel)
ram_out = "" if ram_ceiling_mib is None else str(ram_ceiling_mib)
print(f"{1 if paused else 0}|{max_out}|{ram_out}")
')" || die "failed to parse tf-eco-governor directive"

    ECO_PAUSED="$(printf '%s\n' "${ECO_EVAL}" | cut -d'|' -f1)"
    ECO_MAX_CONCURRENCY="$(printf '%s\n' "${ECO_EVAL}" | cut -d'|' -f2)"
    ECO_MEM_CEILING_MIB="$(printf '%s\n' "${ECO_EVAL}" | cut -d'|' -f3)"
    if [ "${ECO_PAUSED}" = "1" ]; then
      printf 'forge-mlx: Eco governor directed pause/drain; exiting cleanly without starting worker\n' >&2
      exit 0
    fi
  elif [ "${TF_ECO_REQUIRED}" = "1" ] || [ -n "${TF_ECO_GOVERNOR_SHA256}" ]; then
    die "tf-eco-governor binary was not found or is not executable"
  fi
fi

# 5. Ephemeral RAM-only scratch and 0600 Unix socket setup.
SOCKET_PATH="${TENSORFOLD_RUNTIME_DIR}/${TENSORFOLD_SOCKET_NAME}"
if [ -L "${SOCKET_PATH}" ]; then
  die "refusing to overwrite symlink at ${SOCKET_PATH}"
fi
if [ -e "${SOCKET_PATH}" ] && [ ! -S "${SOCKET_PATH}" ]; then
  die "refusing to overwrite non-socket file at ${SOCKET_PATH}"
fi
rm -f "${SOCKET_PATH}"

CHILD_PID=""
SCRATCH_DIR=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "${CHILD_PID}" ] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
  fi
  rm -f "${SOCKET_PATH}" 2>/dev/null || true
  if [ -n "${SCRATCH_DIR:-}" ] && [ -d "${SCRATCH_DIR}" ]; then
    chmod -R u+w "${SCRATCH_DIR}" 2>/dev/null || true
    find "${SCRATCH_DIR}" -mindepth 1 -delete 2>/dev/null || true
    rmdir "${SCRATCH_DIR}" 2>/dev/null || rm -rf "${SCRATCH_DIR}" 2>/dev/null || true
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

SCRATCH_DIR="$(mktemp -d "${TENSORFOLD_RUNTIME_DIR}/scratch.XXXXXX")"
chmod 0700 "${SCRATCH_DIR}"
mkdir -m 0700 -p "${SCRATCH_DIR}/hf-cache" "${SCRATCH_DIR}/cache"

# 6. Build sanitized allowlisted child environment (never leaks host secrets or DYLD_*).
CLEAN_ENV=(
  PATH="/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
  HOME="${SCRATCH_DIR}"
  TMPDIR="${SCRATCH_DIR}"
  HF_HOME="${SCRATCH_DIR}/hf-cache"
  XDG_CACHE_HOME="${SCRATCH_DIR}/cache"
  HF_HUB_DISABLE_TELEMETRY="1"
  DO_NOT_TRACK="1"
  RLIMIT_CORE="0"
  TF_BACKEND="mlx_tf"
  TF_ZERO_LOG="1"
  TF_FORGE_ROLE="worker"
  TF_ECO_MODE="${TF_ECO_MODE}"
)

if [ -n "${ECO_MAX_CONCURRENCY}" ]; then
  CLEAN_ENV+=(TF_ECO_MAX_CONCURRENCY="${ECO_MAX_CONCURRENCY}")
fi
if [ -n "${ECO_MEM_CEILING_MIB}" ]; then
  CLEAN_ENV+=(TF_ECO_MEMORY_CEILING_MIB="${ECO_MEM_CEILING_MIB}")
fi
if [ -n "${FORGE_ESCROW_ADDRESS:-}" ]; then
  if [[ "${FORGE_ESCROW_ADDRESS}" == *$'\n'* ]] \
     || [[ ! "${FORGE_ESCROW_ADDRESS}" =~ ^0x[0-9a-fA-F]{40}$ ]] \
     || [[ "${FORGE_ESCROW_ADDRESS}" =~ ^0x0{40}$ ]]; then
    die "FORGE_ESCROW_ADDRESS must be a valid non-zero 20-byte hex EVM address"
  fi
  CLEAN_ENV+=(FORGE_ESCROW_ADDRESS="${FORGE_ESCROW_ADDRESS}")
fi

env -i "${CLEAN_ENV[@]}" \
  "${TENSORFOLD_BIN}" serve \
    --backend mlx_tf \
    --model "${TENSORFOLD_MODEL}" \
    --unix-socket "${SOCKET_PATH}" \
    --no-request-log \
    --no-journal \
    --no-saved-conversations \
    --no-vision-urls \
    --confidential \
    --execution-witness \
    ${SAFE_EXTRA_ARGS[@]+"${SAFE_EXTRA_ARGS[@]}"} &
CHILD_PID=$!

SOCKET_WAIT_TICKS=$((TENSORFOLD_SOCKET_WAIT_SEC * 10))
TICK=0
SOCKET_READY=0
while [ "${TICK}" -lt "${SOCKET_WAIT_TICKS}" ]; do
  if [ -L "${SOCKET_PATH}" ]; then
    printf 'forge-mlx: FATAL: symlink detected at %s\n' "${SOCKET_PATH}" >&2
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
  printf 'forge-mlx: FATAL: timed out after %ss waiting for Unix socket %s\n' "${TENSORFOLD_SOCKET_WAIT_SEC}" "${SOCKET_PATH}" >&2
  kill -TERM "${CHILD_PID}" 2>/dev/null || true
  wait "${CHILD_PID}" 2>/dev/null || true
  exit 1
fi

wait "${CHILD_PID}"
