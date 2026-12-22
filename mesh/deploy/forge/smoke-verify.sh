#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Antseed Forge Hardened Deploy & Zero-Log Smoke Verifier.
#
# Modes:
#   --self-test                  Run full offline positive + negative fail-closed checks
#   --compose <file>             Audit a docker-compose.yml for read-only/zero-log hardening
#   --log-file <file>            Audit a JSON/NDJSON log or telemetry file for forbidden keys
#   --unix-socket <path>         Verify live 0600 Unix socket worker capabilities + execution witness
#   --watch-dir <dir>            Assert zero disk writes / zero canary leaks under <dir> (repeatable)
#   --model <ref>                Optional model ref for canary probe POST /v1/chat/completions
#   --preflight-bin <path>       Path to antseed-forge CLI binary to run preflight check
#   --allow-no-node              Allow preflight check to skip CLI execution if Node.js is unavailable
#   --allow-no-preflight-bin     Allow preflight check to skip CLI execution if default dist CLI is absent

set -euo pipefail

umask 077
ulimit -c 0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SELF_PATH="${SCRIPT_DIR}/$(basename "$0")"
AUDIT_HELPERS="${SCRIPT_DIR}/lib/audit_helpers.py"
SELF_TEST_HARNESS="${SCRIPT_DIR}/smoke-self-test.sh"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
NODE_BIN_EXPLICIT="${NODE_BIN:+1}"
NODE_BIN="${NODE_BIN:-node}"

SELF_TEST=0
ALLOW_NO_NODE=0
ALLOW_NO_PREFLIGHT_BIN=0
COMPOSE_FILE=""
LOG_FILE=""
UNIX_SOCKET=""
PREFLIGHT_BIN=""
PREFLIGHT_BIN_EXPLICIT=0
PROBE_MODEL="tensorfold-org/forge-canary@1111111111111111111111111111111111111111"
EXTRA_HEADER=""
declare -a WATCH_DIRS=()
WATCH_DIR_COUNT=0

declare -a CLEANUP_DIRS=()
SELF_TEST_MOCK_PID=""

cleanup_all() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "${SELF_TEST_MOCK_PID:-}" ] && kill -0 "${SELF_TEST_MOCK_PID}" 2>/dev/null; then
    kill -TERM "${SELF_TEST_MOCK_PID}" 2>/dev/null || true
    wait "${SELF_TEST_MOCK_PID}" 2>/dev/null || true
  fi
  if [ "${#CLEANUP_DIRS[@]}" -gt 0 ]; then
    for d in "${CLEANUP_DIRS[@]+"${CLEANUP_DIRS[@]}"}"; do
      if [ -n "${d}" ] && [ -d "${d}" ]; then
        chmod -R u+w "${d}" 2>/dev/null || true
        rm -rf "${d}" 2>/dev/null || true
      fi
    done
  fi
  exit "${rc}"
}
trap cleanup_all EXIT INT TERM

TRACKED_TMP_DIR=""
make_tracked_tmp_dir() {
  TRACKED_TMP_DIR="$(mktemp -d)"
  chmod 0700 "${TRACKED_TMP_DIR}"
  CLEANUP_DIRS+=("${TRACKED_TMP_DIR}")
}

usage() {
  cat <<'EOF'
Usage: smoke-verify.sh [options]

Options:
  --self-test                 Run built-in end-to-end positive + negative self-tests
  --compose <FILE>            Audit docker-compose.yml for read-only, tmpfs, cap_drop, logging:none
  --log-file <FILE>           Scan NDJSON/JSON log file for forbidden privacy/identity keys
  --unix-socket <PATH>        Verify 0600 Unix socket worker (/v1/capabilities + /v1/execution/witness)
  --watch-dir <DIR>           Verify zero disk writes and zero canary leaks under <DIR> (repeatable)
  --model <REF>               Override model identifier sent in canary probe request
  --preflight-bin <PATH>      Run antseed-forge preflight check in an isolated temp HOME
  --allow-no-node             Allow preflight check to skip CLI execution if Node.js is unavailable
  --allow-no-preflight-bin    Allow preflight check to skip CLI execution if default dist CLI is absent
  -h, --help                  Show this help text
EOF
}

fail() {
  printf '[FAIL] %s\n' "$1" >&2
  exit 1
}

pass() {
  printf '[PASS] %s\n' "$1"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --allow-no-node)
      ALLOW_NO_NODE=1
      shift
      ;;
    --allow-no-preflight-bin)
      ALLOW_NO_PREFLIGHT_BIN=1
      shift
      ;;
    --compose)
      [ $# -ge 2 ] || fail "--compose requires an argument"
      COMPOSE_FILE="$2"
      shift 2
      ;;
    --log-file)
      [ $# -ge 2 ] || fail "--log-file requires an argument"
      LOG_FILE="$2"
      shift 2
      ;;
    --unix-socket)
      [ $# -ge 2 ] || fail "--unix-socket requires an argument"
      UNIX_SOCKET="$2"
      shift 2
      ;;
    --watch-dir)
      [ $# -ge 2 ] || fail "--watch-dir requires an argument"
      WATCH_DIRS+=("$2")
      WATCH_DIR_COUNT=$((WATCH_DIR_COUNT + 1))
      shift 2
      ;;
    --model)
      [ $# -ge 2 ] || fail "--model requires an argument"
      PROBE_MODEL="$2"
      shift 2
      ;;
    --preflight-bin)
      [ $# -ge 2 ] || fail "--preflight-bin requires an argument"
      PREFLIGHT_BIN="$2"
      PREFLIGHT_BIN_EXPLICIT=1
      shift 2
      ;;
    --_internal-extra-header)
      [ $# -ge 2 ] || fail "--_internal-extra-header requires an argument"
      EXTRA_HEADER="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail "Unknown argument: $1"
      ;;
  esac
done

command -v "${PYTHON_BIN}" >/dev/null 2>&1 || fail "python3 is required"
[ -f "${AUDIT_HELPERS}" ] || fail "Missing audit helpers module: ${AUDIT_HELPERS}"

# ---------------------------------------------------------------------------
# 1. Hardened docker-compose.yml & deploy recipe config verifiers
# ---------------------------------------------------------------------------
verify_compose_hardening() {
  local compose_path="$1"
  [ -f "${compose_path}" ] || fail "Compose file not found: ${compose_path}"
  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" compose "${compose_path}" \
    || fail "Compose hardening check failed for ${compose_path}"
  pass "Compose hardening verified (${compose_path}: read_only, tmpfs noexec/nosuid/nodev/mode=0700, cap_drop ALL, no-new-privileges, RLIMIT_CORE=0, logging none, pinned digests, zero-telemetry env)"
}

verify_dockerfile_hardening() {
  local df_path="$1"
  local backend="$2"
  local label="$3"

  [ -f "${df_path}" ] || fail "Missing ${df_path}"
  make_tracked_tmp_dir
  local extracted_ep="${TRACKED_TMP_DIR}/entrypoint.sh"

  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" dockerfile "${df_path}" "${backend}" "${label}" "${extracted_ep}" \
    || fail "Dockerfile hardening audit failed for ${label}"

  if [ -s "${extracted_ep}" ]; then
    bash -n "${extracted_ep}" || fail "Bash syntax check failed for extracted entrypoint in ${label}"
    if [ "${SELF_TEST}" -eq 1 ]; then
      for bad_flag in "--confidential=false" "--execution-witness=false" "-H"; do
        if bash "${extracted_ep}" "${bad_flag}" >/dev/null 2>&1; then
          fail "Extracted entrypoint in ${label} accepted disallowed flag: ${bad_flag}"
        fi
      done
    fi
  fi
}

verify_recipe_files() {
  local cuda_df="${SCRIPT_DIR}/cuda/Dockerfile"
  local vulkan_df="${SCRIPT_DIR}/vulkan/Dockerfile"
  local mlx_sh="${SCRIPT_DIR}/mlx/start-forge-worker.sh"

  [ -x "${mlx_sh}" ] || fail "Missing or non-executable ${mlx_sh}"
  bash -n "${mlx_sh}" || fail "Bash syntax check failed for ${mlx_sh}"

  verify_dockerfile_hardening "${cuda_df}" "cuda" "cuda/Dockerfile"
  verify_dockerfile_hardening "${vulkan_df}" "vulkan_tf" "vulkan/Dockerfile"
  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" mlx-launcher "${mlx_sh}" \
    || fail "MLX launcher hardening audit failed"
  pass "Dockerfiles (cuda + vulkan) and mlx/start-forge-worker.sh hardening verified"
}

# ---------------------------------------------------------------------------
# 2. Zero forbidden log keys verifier (whole-document JSON + NDJSON)
# ---------------------------------------------------------------------------
verify_zero_forbidden_log_keys() {
  local log_path="$1"
  [ -f "${log_path}" ] || fail "Log file not found: ${log_path}"
  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" log-keys "${log_path}" \
    || fail "Forbidden log key audit failed for ${log_path}"
  pass "Zero forbidden log keys verified (${log_path})"
}

# ---------------------------------------------------------------------------
# 3. Unix socket (exact 0600, UID-owned, 0700 parent) + watched dir zero-write verifier
# ---------------------------------------------------------------------------
verify_socket_and_watch_dirs() {
  local sock_path="$1"
  shift
  local -a dirs=()
  if [ $# -gt 0 ]; then
    dirs=("$@")
  fi

  command -v curl >/dev/null 2>&1 || fail "curl is required for socket verification"
  [ -S "${sock_path}" ] || fail "Unix socket not found or not a socket: ${sock_path}"

  if [ "${#dirs[@]}" -gt 0 ]; then
    for wd in "${dirs[@]}"; do
      [ -d "${wd}" ] || fail "--watch-dir does not exist or is not a directory: ${wd}"
    done
  fi

  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" socket-perms "${sock_path}" \
    || fail "Unix socket permission check failed"
  pass "Unix socket verified owner-only (0600, UID-owned, 0700 parent): ${sock_path}"

  make_tracked_tmp_dir
  local work_tmp="${TRACKED_TMP_DIR}"

  local canary_nonce
  canary_nonce="$("${PYTHON_BIN}" -B -c 'import secrets; print("forge-canary-" + secrets.token_hex(16))')"

  if [ "${#dirs[@]}" -gt 0 ]; then
    "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" watch-snapshot --exclude "${work_tmp}" "${work_tmp}/before.json" "${dirs[@]}" \
      || fail "Failed snapshotting watch dirs"
  fi

  local -a curl_base=(curl -sS --max-time 15 --proto '=http,https' --proto-redir '=http,https' --unix-socket "${sock_path}")
  if [ -n "${EXTRA_HEADER}" ]; then
    curl_base+=(-H "${EXTRA_HEADER}")
  fi

  local cap_code wit_before_code probe_code wit_after_code
  cap_code="$("${curl_base[@]}" \
    -o "${work_tmp}/cap.json" -w '%{http_code}' "http://localhost/v1/capabilities")" || fail "curl /v1/capabilities failed"
  [ "${cap_code}" = "200" ] || fail "GET /v1/capabilities failed with HTTP ${cap_code}"

  wit_before_code="$("${curl_base[@]}" \
    -o "${work_tmp}/witness_before.json" -w '%{http_code}' "http://localhost/v1/execution/witness")" || fail "curl /v1/execution/witness (pre-canary) failed"
  [ "${wit_before_code}" = "200" ] || fail "GET /v1/execution/witness (pre-canary) failed with HTTP ${wit_before_code}"

  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" probe-body "${canary_nonce}" "${PROBE_MODEL}" > "${work_tmp}/probe_req.json"
  chmod 0600 "${work_tmp}/probe_req.json"
  probe_code="$("${curl_base[@]}" \
    -H "Content-Type: application/json" --data-binary "@${work_tmp}/probe_req.json" \
    -o "${work_tmp}/probe.json" -w '%{http_code}' "http://localhost/v1/chat/completions")" || fail "curl /v1/chat/completions failed"
  [ "${probe_code}" = "200" ] || fail "POST /v1/chat/completions canary probe failed with HTTP ${probe_code}"

  wit_after_code="$("${curl_base[@]}" \
    -o "${work_tmp}/witness_after.json" -w '%{http_code}' "http://localhost/v1/execution/witness")" || fail "curl /v1/execution/witness (post-canary) failed"
  [ "${wit_after_code}" = "200" ] || fail "GET /v1/execution/witness (post-canary) failed with HTTP ${wit_after_code}"

  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" probe-verify \
    "${work_tmp}/cap.json" "${work_tmp}/witness_before.json" "${work_tmp}/probe.json" "${work_tmp}/witness_after.json" \
    || fail "Capabilities/probe/witness validation failed"
  pass "Capabilities, canary probe response, and pre/post-canary execution witness verified over 0600 Unix socket"

  if [ "${#dirs[@]}" -gt 0 ]; then
    "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" watch-diff --exclude "${work_tmp}" "${work_tmp}/before.json" "${canary_nonce}" "${dirs[@]}" \
      || fail "Watched directory zero-write verification failed"
    pass "Zero disk writes, zero deletions, and zero canary leaks verified across ${#dirs[@]} watched directory tree(s)"
  fi
}

# ---------------------------------------------------------------------------
# 4. antseed-forge preflight compliance check (isolated temp HOME)
# ---------------------------------------------------------------------------
find_runnable_node() {
  local cand ver major fallback=""
  local -a candidates=()
  if [ -n "${NODE_BIN_EXPLICIT}" ]; then
    candidates=("${NODE_BIN}")
  else
    candidates=(
      /opt/homebrew/opt/node@24/bin/node
      "${HOME:-}/.nvm/versions/node"/v24*/bin/node
      "${NODE_BIN}"
      /opt/homebrew/bin/node
      /usr/local/bin/node
    )
  fi
  for cand in "${candidates[@]}"; do
    if [ -n "${cand}" ] && command -v "${cand}" >/dev/null 2>&1; then
      ver="$("${cand}" -v 2>/dev/null || true)"
      if [ -n "${ver}" ]; then
        major="$(printf '%s' "${ver}" | sed -E 's/^v([0-9]+).*/\1/')"
        if [ -n "${major}" ] && [ "${major}" -ge 24 ] 2>/dev/null; then
          printf '%s' "$(command -v "${cand}")"
          return 0
        fi
        if [ -z "${fallback}" ]; then
          fallback="$(command -v "${cand}")"
        fi
      fi
    fi
  done
  if [ -n "${fallback}" ]; then
    printf '%s' "${fallback}"
    return 0
  fi
  return 1
}

verify_antseed_forge_preflight() {
  local cli_bin="$1"
  local pkg_json="${REPO_ROOT}/packages/forge/package.json"
  [ -f "${pkg_json}" ] || fail "Missing ${pkg_json}"

  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" preflight-pkg "${pkg_json}" \
    || fail "packages/forge/package.json bin contract check failed"

  make_tracked_tmp_dir
  local iso_home="${TRACKED_TMP_DIR}"

  local default_cli="${REPO_ROOT}/packages/forge/dist/src/cli.js"
  local target_cli="${cli_bin:-${default_cli}}"
  local runnable_node=""
  runnable_node="$(find_runnable_node || true)"
  local cli_executed=0
  local skip_reason=""

  if [ -n "${cli_bin}" ] && [ ! -f "${cli_bin}" ]; then
    fail "Specified --preflight-bin not found: ${cli_bin}"
  fi

  if [ ! -f "${target_cli}" ]; then
    if [ "${ALLOW_NO_PREFLIGHT_BIN}" -ne 1 ]; then
      fail "antseed-forge CLI not found at ${target_cli} (build @tensorfold/forge or pass --allow-no-preflight-bin)"
    fi
    skip_reason="CLI absent at ${target_cli} (--allow-no-preflight-bin)"
  elif [ -z "${runnable_node}" ]; then
    if [ "${ALLOW_NO_NODE}" -ne 1 ]; then
      fail "antseed-forge CLI exists at ${target_cli} but no runnable Node.js binary was found (pass --allow-no-node to bypass)"
    fi
    skip_reason="Node.js unavailable (--allow-no-node)"
  else
    local out_file="${iso_home}/preflight.out"
    local node_dir
    node_dir="$(dirname "${runnable_node}")"
    if env -i \
      PATH="${node_dir}:/opt/homebrew/opt/node@24/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin" \
      HOME="${iso_home}" \
      TMPDIR="${iso_home}" \
      RLIMIT_CORE="0" \
      TF_ZERO_LOG="1" \
      TF_BACKEND="cuda" \
      HF_HUB_DISABLE_TELEMETRY="1" \
      DO_NOT_TRACK="1" \
      CUDA_CACHE_DISABLE="1" \
      "${runnable_node}" "${target_cli}" preflight > "${out_file}" 2>&1; then
      verify_zero_forbidden_log_keys "${out_file}"
      "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" preflight-schema "${out_file}" \
        || fail "antseed-forge preflight JSON schema check failed"
      cli_executed=1
    else
      fail "antseed-forge CLI preflight exited non-zero (see ${target_cli})"
    fi
  fi

  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" preflight-invariants "${iso_home}" \
    || fail "antseed-forge preflight runtime invariant failed"

  if [ "${cli_executed}" -eq 1 ]; then
    pass "antseed-forge preflight verified (RLIMIT_CORE=0, zero forbidden keys, isolated HOME untouched)"
  else
    printf '[SKIP] antseed-forge preflight CLI execution skipped: %s (RLIMIT_CORE=0 verified)\n' "${skip_reason}"
  fi
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
if [ "${SELF_TEST}" -eq 1 ]; then
  [ -f "${SELF_TEST_HARNESS}" ] || fail "Missing self-test harness: ${SELF_TEST_HARNESS}"
  # shellcheck source=smoke-self-test.sh
  source "${SELF_TEST_HARNESS}"
  run_self_test
  exit 0
fi

RAN_ANY=0
if [ -n "${COMPOSE_FILE}" ]; then
  verify_compose_hardening "${COMPOSE_FILE}"
  RAN_ANY=1
fi
if [ -n "${LOG_FILE}" ]; then
  verify_zero_forbidden_log_keys "${LOG_FILE}"
  RAN_ANY=1
fi
if [ -n "${UNIX_SOCKET}" ]; then
  if [ "${WATCH_DIR_COUNT}" -gt 0 ]; then
    verify_socket_and_watch_dirs "${UNIX_SOCKET}" "${WATCH_DIRS[@]}"
  else
    verify_socket_and_watch_dirs "${UNIX_SOCKET}"
  fi
  RAN_ANY=1
fi
if [ "${PREFLIGHT_BIN_EXPLICIT}" -eq 1 ] || [ "${ALLOW_NO_PREFLIGHT_BIN}" -eq 1 ]; then
  verify_antseed_forge_preflight "${PREFLIGHT_BIN}"
  RAN_ANY=1
fi

if [ "${RAN_ANY}" -eq 0 ]; then
  usage >&2
  fail "Specify --self-test or at least one check option (--compose, --log-file, --unix-socket, --preflight-bin)"
fi
