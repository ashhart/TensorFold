#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# TensorFold Zero-Log, Execution Witness, and E2EE Key Smoke Verifier.
#
# Supports:
#   --url <http(s)://host:port>   Verify an HTTP/HTTPS TensorFold endpoint
#   --unix-socket <path>          Verify an owner-only (0600, UID-owned) Unix socket endpoint
#   --api-key-file <path>         Optional owner-only (0600, UID-owned, non-symlink)
#                                 file containing the Bearer token (or env TENSORFOLD_API_KEY),
#                                 passed strictly via curl -K - stdin (never argv;
#                                 --api-key CLI flag is intentionally disabled)
#   --model <org/repo@sha40>      Optional model ID for the canary prompt
#   --watch-dir <dir>             Verify zero new/grown/modified/deleted files or symlinks
#                                 and zero canary leaks under <dir> (may be repeated)
#   --self-test                   Launch an inline Node 24 mock server (HTTP + Unix socket),
#                                 verify positive passes AND negative fail-closed checks
#
# Fail-closed checks:
#   1. GET /v1/capabilities:
#        - backend in {mlx_tf, cuda, vulkan_tf} (raw engine) OR non-empty
#          backends array where every element is in {mlx_tf, cuda, vulkan_tf}
#          (@tensorfold/serve gateway)
#        - confidential === true
#        - execution_witness === true
#        - e2e_v4_key_exchange === true
#   2. GET /v1/execution/witness:
#        - files_changed === false
#        - valid non-zero 64-hex witness digest (witness, falling back to witness_digest)
#        - valid 130-hex uncompressed P-256 signing_pubkey (^04[0-9a-fA-F]{128}$)
#   3. GET /v1/e2e/key:
#        - required version === 4, lowercase 64-hex non-low-order X25519 e2e_pubkey
#          (rejects all 12 RFC 7748 low-order points both raw and with bit 255 cleared)
#        - non-expired expires_at (strictly in the future and <= 365-day horizon)
#        - required lowercase witness/instance/signing_pubkey, non-negative safe-int epoch,
#          and lowercase 128-hex IEEE-P1363 signature (no DER fallback, no witness borrowing)
#        - REAL cryptographic P-256 signature verification via Node 24 node:crypto
#          matching @tensorfold/core verifyEngineE2eKeyAnnouncement wire format
#        - witness/signing_pubkey/instance/epoch continuity against /v1/execution/witness
#   4. Canary prompt POST /v1/chat/completions + recursive disk-leak scan of
#      all --watch-dir trees (rejects symlinked watch-dir roots, detects newly
#      created symlinks or files, modifications, deletions, and canary byte matches).

set -euo pipefail

umask 077
ulimit -c 0

NODE_BIN_EXPLICIT="${NODE_BIN:+1}"
NODE_BIN="${NODE_BIN:-node}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

TARGET_URL=""
UNIX_SOCKET=""
API_KEY="${TENSORFOLD_API_KEY:-}"
API_KEY_FILE=""
MODEL_OVERRIDE=""
SELF_TEST=0
EXTRA_HEADER=""
declare -a WATCH_DIRS=()
WATCH_DIR_COUNT=0
SELF_TEST_MOCK_PID=""
SELF_TEST_TMP_ROOT=""

usage() {
  cat <<'EOF'
Usage: verify_zero_log.sh [options]

Options:
  --url <URL>               Target HTTP/HTTPS base URL (e.g. http://127.0.0.1:8000)
  --unix-socket <PATH>      Target owner-only (0600, UID-owned) Unix domain socket
  --api-key-file <PATH>     Read Bearer API key from an owner-only 0600 file (or set TENSORFOLD_API_KEY env var)
  --model <ORG/REPO@SHA40>  Explicit model identifier for canary prompt
  --watch-dir <DIR>         Directory to monitor for disk writes / symlinks / canary leaks (repeatable)
  --self-test               Run built-in end-to-end self-test using an inline Node 24 mock server
  -h, --help                Show this help message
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
    --url)
      [ $# -ge 2 ] || fail "--url requires an argument"
      TARGET_URL="${2%/}"
      shift 2
      ;;
    --unix-socket)
      [ $# -ge 2 ] || fail "--unix-socket requires an argument"
      UNIX_SOCKET="$2"
      shift 2
      ;;
    --api-key|--api-key=*)
      fail "--api-key is disabled because CLI arguments are visible in ps; use --api-key-file <0600-path> or TENSORFOLD_API_KEY env var"
      ;;
    --api-key-file)
      [ $# -ge 2 ] || fail "--api-key-file requires an argument"
      API_KEY_FILE="$2"
      shift 2
      ;;
    --api-key-file=*)
      API_KEY_FILE="${1#*=}"
      [ -n "${API_KEY_FILE}" ] || fail "--api-key-file requires a non-empty path"
      shift
      ;;
    --model)
      [ $# -ge 2 ] || fail "--model requires an argument"
      MODEL_OVERRIDE="$2"
      shift 2
      ;;
    --watch-dir)
      [ $# -ge 2 ] || fail "--watch-dir requires an argument"
      WATCH_DIRS+=("$2")
      WATCH_DIR_COUNT=$((WATCH_DIR_COUNT + 1))
      shift 2
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --_internal-extra-header)
      # Internal hook used strictly by --self-test negative test cases.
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

require_python() {
  command -v "${PYTHON_BIN}" >/dev/null 2>&1 || fail "python3 is required (set PYTHON_BIN if installed elsewhere)"
}

require_curl() {
  command -v curl >/dev/null 2>&1 || fail "curl is required"
}

resolve_node24() {
  local cand ver major
  local -a candidates=()
  if [ -n "${NODE_BIN_EXPLICIT}" ]; then
    candidates=("${NODE_BIN}")
  else
    candidates=(
      "${NODE_BIN}"
      /opt/homebrew/opt/node@24/bin/node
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
          NODE_BIN="$(command -v "${cand}")"
          return 0
        fi
      fi
    fi
  done
  fail "Node 24+ is required for cryptographic P-256 verification and --self-test (set NODE_BIN or add node 24 to PATH)"
}

# ---------------------------------------------------------------------------
# Built-in --self-test mode with inline Node 24 mock server (HTTP + Unix sock)
# ---------------------------------------------------------------------------
run_self_test() {
  resolve_node24
  require_curl
  require_python

  local self_path
  self_path="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

  SELF_TEST_TMP_ROOT="$(mktemp -d)"
  chmod 0700 "${SELF_TEST_TMP_ROOT}"

  local sock_dir="${SELF_TEST_TMP_ROOT}/run"
  local watch_dir="${SELF_TEST_TMP_ROOT}/watch"
  local parent_watch_dir="${SELF_TEST_TMP_ROOT}/parent-watch"
  local watch_symlink="${SELF_TEST_TMP_ROOT}/watch-symlink"
  local sock_path="${sock_dir}/worker.sock"
  local ready_file="${SELF_TEST_TMP_ROOT}/mock-ready.json"
  local key_file_ok="${SELF_TEST_TMP_ROOT}/api.key"
  local key_file_badmode="${SELF_TEST_TMP_ROOT}/api-0644.key"
  local key_file_symlink="${SELF_TEST_TMP_ROOT}/api-link.key"
  local test_api_key="tf-selftest-secret-key-9f8e7d6c5b4a3210"
  mkdir -m 0700 -p "${sock_dir}" "${watch_dir}" "${parent_watch_dir}"
  ln -s "${watch_dir}" "${watch_symlink}"
  printf '%s\n' "${test_api_key}" > "${key_file_ok}"
  chmod 0600 "${key_file_ok}"
  printf '%s\n' "${test_api_key}" > "${key_file_badmode}"
  chmod 0644 "${key_file_badmode}"
  ln -s "${key_file_ok}" "${key_file_symlink}"

  # Seed a benign baseline file inside watch_dir and parent_watch_dir to verify untouched files pass.
  printf 'baseline-static-metadata\n' > "${watch_dir}/baseline.txt"
  printf 'parent-baseline-static-metadata\n' > "${parent_watch_dir}/baseline.txt"

  SELF_TEST_MOCK_PID=""
  cleanup_self_test() {
    if [ -n "${SELF_TEST_MOCK_PID:-}" ] && kill -0 "${SELF_TEST_MOCK_PID}" 2>/dev/null; then
      kill -TERM "${SELF_TEST_MOCK_PID}" 2>/dev/null || true
      wait "${SELF_TEST_MOCK_PID}" 2>/dev/null || true
    fi
    if [ -n "${SELF_TEST_TMP_ROOT:-}" ] && [ -d "${SELF_TEST_TMP_ROOT}" ]; then
      rm -rf "${SELF_TEST_TMP_ROOT}" 2>/dev/null || true
    fi
  }
  trap cleanup_self_test EXIT INT TERM

  # Start inline Node 24 mock server serving BOTH HTTP (127.0.0.1:0) and
  # owner-only 0600 Unix socket with real P-256 and X25519 keys.
  "${NODE_BIN}" - "${sock_path}" "${ready_file}" "${watch_dir}" "${test_api_key}" <<'NODE_EOF' &
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

const [sockPath, readyFile, watchDir, expectedApiKey] = process.argv.slice(2);

// Generate real ephemeral P-256 signing key and X25519 E2EE key matching @tensorfold/core.
const p256 = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
const p256Spki = p256.publicKey.export({ format: 'der', type: 'spki' });
const signingPubkeyHex = p256Spki.subarray(p256Spki.length - 65).toString('hex');

const x25519 = crypto.generateKeyPairSync('x25519');
const x25519Spki = x25519.publicKey.export({ format: 'der', type: 'spki' });
const x25519Raw = x25519Spki.subarray(x25519Spki.length - 32);
const x25519PubkeyHex = x25519Raw.toString('hex');

const contentDigestHex = crypto
  .createHash('sha256')
  .update('tensorfold-self-test-execution-content-v1')
  .digest('hex');
const witnessDigestHex = crypto
  .createHash('sha256')
  .update('tensorfold-self-test-execution-witness-v1')
  .digest('hex');
const instanceHex = crypto.randomBytes(16).toString('hex');
const epoch = 1;
const expiresAt = Math.floor(Date.now() / 1000) + 3600;
const expiredAt = Math.floor(Date.now() / 1000) - 60;
const farFutureAt = Math.floor(Date.now() / 1000) + 365 * 86400 + 3600;
const lowOrderZeroHex = '00'.repeat(32);
const lowOrderMsbHex = '00'.repeat(31) + '80';

function u64le(n) {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(n), 0);
  return b;
}
function lp(v) {
  const payload = typeof v === 'string' ? Buffer.from(v, 'utf8') : v;
  return Buffer.concat([u64le(payload.byteLength), payload]);
}
function signKeyAnn(exp, pubHex = x25519PubkeyHex, dsaEncoding = 'ieee-p1363') {
  const keyAnnMsg = Buffer.concat([
    lp('tensorfold e2e key v4'),
    lp(witnessDigestHex),
    lp(pubHex),
    lp(instanceHex),
    lp(u64le(epoch)),
    lp(u64le(exp)),
  ]);
  return crypto
    .sign('sha256', keyAnnMsg, { key: p256.privateKey, dsaEncoding })
    .toString('hex');
}
const e2eSignatureHex = signKeyAnn(expiresAt);
const derSignatureHex = signKeyAnn(expiresAt, x25519PubkeyHex, 'der');
const expiredSignatureHex = signKeyAnn(expiredAt);
const farFutureSignatureHex = signKeyAnn(farFutureAt);
const lowOrderZeroSignatureHex = signKeyAnn(expiresAt, lowOrderZeroHex);
const lowOrderMsbSignatureHex = signKeyAnn(expiresAt, lowOrderMsbHex);
const forgedSignatureHex = (e2eSignatureHex.startsWith('00') ? 'ff' : '00') + e2eSignatureHex.slice(2);

const modelPin = 'tensorfold-org/self-test-model@1111111111111111111111111111111111111111';

function handler(req, res) {
  const url = req.url || '/';

  if (req.headers['x-selftest-require-auth'] === '1') {
    if (req.headers.authorization !== `Bearer ${expectedApiKey}`) {
      res.writeHead(401, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ error: 'unauthorized' }));
      return;
    }
  }

  if (req.method === 'GET' && url === '/v1/capabilities') {
    res.writeHead(200, { 'content-type': 'application/json' });
    const capMode = req.headers['x-selftest-capabilities-mode'];
    if (capMode === 'serve-plural') {
      res.end(JSON.stringify({
        backends: ['cuda', 'mlx_tf'],
        max_parallel: 12,
        confidential: true,
        execution_witness: true,
        e2e_v4: true,
        e2e_v4_key_exchange: true,
        tf_act_v1: true,
        stage_state: 'STAGE_ACTIVE',
        active_backends: 2,
        total_backends: 2,
        zero_log: true,
      }));
      return;
    }
    if (capMode === 'serve-plural-invalid') {
      res.end(JSON.stringify({
        backends: ['cuda', 'invalid_backend'],
        max_parallel: 12,
        confidential: true,
        execution_witness: true,
        e2e_v4: true,
        e2e_v4_key_exchange: true,
        tf_act_v1: true,
        stage_state: 'STAGE_ACTIVE',
        active_backends: 2,
        total_backends: 2,
        zero_log: true,
      }));
      return;
    }
    res.end(JSON.stringify({
      backend: 'cuda',
      max_parallel: 8,
      context_tokens: 32768,
      thinking_supported: true,
      session_kv_cache: false,
      confidential: true,
      execution_witness: true,
      e2e_v4: true,
      e2e_v4_key_exchange: true,
      tf_act_v1: true,
      tf_act_v1_codec: true,
      free_mem_mib: 24576,
      device: 'self-test-mock-gpu',
      version: '0.1.0',
      model: modelPin,
    }));
    return;
  }

  if (req.method === 'GET' && url === '/v1/execution/witness') {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({
      schema: 1,
      confidential: true,
      files_changed: false,
      witness: witnessDigestHex,
      content: contentDigestHex,
      instance: instanceHex,
      epoch,
      path: 'self-test-model/cuda/tp1/tfq4/text',
      signing_pubkey: signingPubkeyHex,
    }));
    return;
  }

  if (req.method === 'GET' && url === '/v1/e2e/key') {
    res.writeHead(200, { 'content-type': 'application/json' });
    const e2eMode = req.headers['x-selftest-e2e-mode'];
    const basePayload = {
      version: 4,
      e2e_pubkey: x25519PubkeyHex,
      witness: witnessDigestHex,
      instance: instanceHex,
      epoch,
      expires_at: expiresAt,
      signing_pubkey: signingPubkeyHex,
      signature: e2eSignatureHex,
    };
    if (e2eMode === 'forged-sig') {
      res.end(JSON.stringify({ ...basePayload, signature: forgedSignatureHex }));
      return;
    }
    if (e2eMode === 'der-sig') {
      res.end(JSON.stringify({ ...basePayload, signature: derSignatureHex }));
      return;
    }
    if (e2eMode === 'expired') {
      res.end(JSON.stringify({ ...basePayload, expires_at: expiredAt, signature: expiredSignatureHex }));
      return;
    }
    if (e2eMode === 'far-future') {
      res.end(JSON.stringify({ ...basePayload, expires_at: farFutureAt, signature: farFutureSignatureHex }));
      return;
    }
    if (e2eMode === 'low-order-zero') {
      res.end(JSON.stringify({ ...basePayload, e2e_pubkey: lowOrderZeroHex, signature: lowOrderZeroSignatureHex }));
      return;
    }
    if (e2eMode === 'low-order-msb') {
      res.end(JSON.stringify({ ...basePayload, e2e_pubkey: lowOrderMsbHex, signature: lowOrderMsbSignatureHex }));
      return;
    }
    if (e2eMode === 'omit-version') {
      const { version: _v, ...rest } = basePayload;
      res.end(JSON.stringify(rest));
      return;
    }
    if (e2eMode === 'omit-witness') {
      const { witness: _w, ...rest } = basePayload;
      res.end(JSON.stringify(rest));
      return;
    }
    if (e2eMode === 'omit-instance') {
      const { instance: _i, ...rest } = basePayload;
      res.end(JSON.stringify(rest));
      return;
    }
    if (e2eMode === 'omit-epoch') {
      const { epoch: _e, ...rest } = basePayload;
      res.end(JSON.stringify(rest));
      return;
    }
    if (e2eMode === 'omit-signing-pubkey') {
      const { signing_pubkey: _s, ...rest } = basePayload;
      res.end(JSON.stringify(rest));
      return;
    }
    res.end(JSON.stringify(basePayload));
    return;
  }

  if (req.method === 'POST' && url === '/v1/chat/completions') {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const rawBody = Buffer.concat(chunks).toString('utf8');
      if (req.headers['x-selftest-simulate-leak'] === '1') {
        fs.writeFileSync(path.join(watchDir, 'leaked-request.log'), rawBody, { mode: 0o600 });
      }
      if (req.headers['x-selftest-simulate-symlink-leak'] === '1') {
        const leakTarget = rawBody.slice(0, 128).replace(/\s+/g, '_');
        try { fs.unlinkSync(path.join(watchDir, 'leaked.lnk')); } catch {}
        fs.symlinkSync(leakTarget, path.join(watchDir, 'leaked.lnk'));
      }
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        id: 'chatcmpl-selftest',
        object: 'chat.completion',
        model: modelPin,
        choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
      }));
    });
    return;
  }

  res.writeHead(404, { 'content-type': 'application/json' });
  res.end(JSON.stringify({ error: 'not_found' }));
}

const tcpServer = http.createServer(handler);
const unixServer = http.createServer(handler);

tcpServer.listen(0, '127.0.0.1', () => {
  const addr = tcpServer.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  try { fs.unlinkSync(sockPath); } catch {}
  unixServer.listen(sockPath, () => {
    fs.chmodSync(sockPath, 0o600);
    fs.writeFileSync(readyFile, JSON.stringify({ port, sockPath }), { mode: 0o600 });
  });
});

function shutdown() {
  tcpServer.close(() => {
    unixServer.close(() => {
      try { fs.unlinkSync(sockPath); } catch {}
      process.exit(0);
    });
  });
}
process.on('SIGTERM', shutdown);
process.on('SIGINT', shutdown);
NODE_EOF
  SELF_TEST_MOCK_PID=$!

  for _ in $(seq 1 50); do
    if [ -s "${ready_file}" ]; then
      break
    fi
    if ! kill -0 "${SELF_TEST_MOCK_PID}" 2>/dev/null; then
      fail "Self-test inline Node 24 mock server exited prematurely"
    fi
    sleep 0.1
  done
  [ -s "${ready_file}" ] || fail "Timed out waiting for self-test Node 24 mock server"

  local mock_port
  mock_port="$("${PYTHON_BIN}" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["port"])' "${ready_file}")"

  printf '=== Self-Test 1/18: HTTP target (real P-256 signature + expires_at, no watch-dir) ===\n'
  "${self_path}" --url "http://127.0.0.1:${mock_port}"

  printf '=== Self-Test 2/18: HTTP target + authenticated TENSORFOLD_API_KEY via curl -K - pipe + watch-dir ===\n'
  TENSORFOLD_API_KEY="${test_api_key}" "${self_path}" \
    --url "http://127.0.0.1:${mock_port}" \
    --watch-dir "${watch_dir}" \
    --_internal-extra-header "X-Selftest-Require-Auth: 1"

  printf '=== Self-Test 3/18: HTTP target + authenticated --api-key-file (exact 0600, non-symlink) ===\n'
  TENSORFOLD_API_KEY="" "${self_path}" \
    --url "http://127.0.0.1:${mock_port}" \
    --api-key-file "${key_file_ok}" \
    --watch-dir "${watch_dir}" \
    --_internal-extra-header "X-Selftest-Require-Auth: 1"

  printf '=== Self-Test 4/18: Unix socket (exact 0600, UID-owned) target + zero-log watch-dir ===\n'
  "${self_path}" --unix-socket "${sock_path}" --watch-dir "${watch_dir}"

  printf '=== Self-Test 5/18: @tensorfold/serve plural backends ["cuda", "mlx_tf"] ===\n'
  "${self_path}" \
    --url "http://127.0.0.1:${mock_port}" \
    --watch-dir "${watch_dir}" \
    --_internal-extra-header "X-Selftest-Capabilities-Mode: serve-plural"

  printf '=== Self-Test 6/18: --watch-dir containing verifier WORK_TMP (no self-poisoning + catches sibling leaks) ===\n'
  TMPDIR="${parent_watch_dir}" "${self_path}" \
    --url "http://127.0.0.1:${mock_port}" \
    --watch-dir "${parent_watch_dir}"
  if TMPDIR="${watch_dir}" "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --watch-dir "${watch_dir}" \
      --_internal-extra-header "X-Selftest-Simulate-Leak: 1" >/dev/null 2>&1; then
    rm -f "${watch_dir}/leaked-request.log"
    fail "Self-test negative check FAILED: verifier missed sibling leak when --watch-dir contained WORK_TMP"
  fi
  rm -f "${watch_dir}/leaked-request.log"
  pass "Watch-dir containing WORK_TMP succeeded without false positive while still catching sibling leak"

  printf '=== Self-Test 7/18: Negative fail-closed check rejecting disabled --api-key CLI flag ===\n'
  local api_key_err=""
  if api_key_err="$("${self_path}" --url "http://127.0.0.1:${mock_port}" --api-key "${test_api_key}" 2>&1)"; then
    fail "Self-test negative check FAILED: verifier accepted disabled --api-key flag"
  fi
  printf '%s' "${api_key_err}" | grep -q "disabled because CLI arguments are visible in ps" \
    || fail "Self-test negative check FAILED: unexpected error for --api-key: ${api_key_err}"
  if "${self_path}" --url "http://127.0.0.1:${mock_port}" --api-key="${test_api_key}" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted disabled --api-key=<KEY> flag"
  fi
  pass "Negative fail-closed check rejected disabled --api-key CLI flag cleanly"

  printf '=== Self-Test 8/18: Negative fail-closed check rejecting 0644 and symlinked --api-key-file ===\n'
  if TENSORFOLD_API_KEY="" "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --api-key-file "${key_file_badmode}" \
      --_internal-extra-header "X-Selftest-Require-Auth: 1" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted 0644 --api-key-file"
  fi
  if TENSORFOLD_API_KEY="" "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --api-key-file "${key_file_symlink}" \
      --_internal-extra-header "X-Selftest-Require-Auth: 1" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted symlinked --api-key-file"
  fi
  pass "Negative fail-closed check rejected 0644 and symlinked --api-key-file cleanly"

  printf '=== Self-Test 9/18: Negative fail-closed check on invalid element in plural backends ===\n'
  if "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --_internal-extra-header "X-Selftest-Capabilities-Mode: serve-plural-invalid" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted invalid element in plural backends"
  fi
  pass "Negative fail-closed check rejected invalid element in plural backends cleanly"

  printf '=== Self-Test 10/18: Negative fail-closed check on forged P-256 signature & DER fallback ===\n'
  if "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --_internal-extra-header "X-Selftest-E2e-Mode: forged-sig" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted forged P-256 signature on /v1/e2e/key"
  fi
  if "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --_internal-extra-header "X-Selftest-E2e-Mode: der-sig" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted DER-encoded P-256 signature on /v1/e2e/key"
  fi
  pass "Negative fail-closed check rejected forged and DER-encoded P-256 signatures cleanly"

  printf '=== Self-Test 11/18: Negative fail-closed check on expired /v1/e2e/key expires_at ===\n'
  if "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --_internal-extra-header "X-Selftest-E2e-Mode: expired" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted expired /v1/e2e/key announcement"
  fi
  pass "Negative fail-closed check rejected expired /v1/e2e/key expires_at cleanly"

  printf '=== Self-Test 12/18: Negative fail-closed check on >365d /v1/e2e/key expires_at horizon ===\n'
  if "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --_internal-extra-header "X-Selftest-E2e-Mode: far-future" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted >365d expires_at on /v1/e2e/key"
  fi
  pass "Negative fail-closed check rejected >365d /v1/e2e/key expires_at horizon cleanly"

  printf '=== Self-Test 13/18: Negative fail-closed check on low-order X25519 pubkeys ===\n'
  for lo_mode in low-order-zero low-order-msb; do
    if "${self_path}" \
        --url "http://127.0.0.1:${mock_port}" \
        --_internal-extra-header "X-Selftest-E2e-Mode: ${lo_mode}" >/dev/null 2>&1; then
      fail "Self-test negative check FAILED: verifier accepted low-order X25519 key (${lo_mode})"
    fi
  done
  pass "Negative fail-closed check rejected low-order X25519 keys (raw zero and MSB-bit-255-set) cleanly"

  printf '=== Self-Test 14/18: Negative fail-closed check on omitted required /v1/e2e/key fields ===\n'
  for omit_mode in omit-version omit-witness omit-instance omit-epoch omit-signing-pubkey; do
    if "${self_path}" \
        --url "http://127.0.0.1:${mock_port}" \
        --_internal-extra-header "X-Selftest-E2e-Mode: ${omit_mode}" >/dev/null 2>&1; then
      fail "Self-test negative check FAILED: verifier accepted /v1/e2e/key with ${omit_mode}"
    fi
  done
  pass "Negative fail-closed check rejected omitted version/witness/instance/epoch/signing_pubkey cleanly"

  printf '=== Self-Test 15/18: Negative fail-closed check on non-0600 Unix socket mode ===\n'
  chmod 0700 "${sock_path}"
  if "${self_path}" --unix-socket "${sock_path}" --watch-dir "${watch_dir}" >/dev/null 2>&1; then
    chmod 0600 "${sock_path}"
    fail "Self-test negative check FAILED: verifier accepted 0700 Unix socket mode"
  fi
  chmod 0644 "${sock_path}"
  if "${self_path}" --unix-socket "${sock_path}" --watch-dir "${watch_dir}" >/dev/null 2>&1; then
    chmod 0600 "${sock_path}"
    fail "Self-test negative check FAILED: verifier accepted 0644 Unix socket mode"
  fi
  chmod 0600 "${sock_path}"
  pass "Negative fail-closed check rejected non-0600 (0700 and 0644) Unix socket modes"

  printf '=== Self-Test 16/18: Negative fail-closed check on symlinked --watch-dir root ===\n'
  if "${self_path}" --url "http://127.0.0.1:${mock_port}" --watch-dir "${watch_symlink}" >/dev/null 2>&1; then
    fail "Self-test negative check FAILED: verifier accepted symlinked --watch-dir root"
  fi
  pass "Negative fail-closed check rejected symlinked --watch-dir root cleanly"

  printf '=== Self-Test 17/18: Negative fail-closed check on newly created symlink inside --watch-dir ===\n'
  if "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --watch-dir "${watch_dir}" \
      --_internal-extra-header "X-Selftest-Simulate-Symlink-Leak: 1" >/dev/null 2>&1; then
    rm -f "${watch_dir}/leaked.lnk"
    fail "Self-test negative check FAILED: verifier did not catch newly created symlink inside --watch-dir"
  fi
  rm -f "${watch_dir}/leaked.lnk"
  pass "Negative fail-closed check caught newly created symlink inside --watch-dir cleanly"

  printf '=== Self-Test 18/18: Negative fail-closed canary disk file leak detection ===\n'
  if "${self_path}" \
      --url "http://127.0.0.1:${mock_port}" \
      --watch-dir "${watch_dir}" \
      --_internal-extra-header "X-Selftest-Simulate-Leak: 1" >/dev/null 2>&1; then
    rm -f "${watch_dir}/leaked-request.log"
    fail "Self-test negative check FAILED: verifier did not fail closed on canary leak"
  fi
  rm -f "${watch_dir}/leaked-request.log"
  pass "Negative fail-closed check caught simulated disk leak cleanly"

  printf '=== All verify_zero_log.sh --self-test checks PASSED (18/18) ===\n'
}

if [ "${SELF_TEST}" -eq 1 ]; then
  run_self_test
  exit 0
fi

# ---------------------------------------------------------------------------
# Normal verification mode (--url or --unix-socket)
# ---------------------------------------------------------------------------
resolve_node24
require_curl
require_python

if [ -n "${TARGET_URL}" ] && [ -n "${UNIX_SOCKET}" ]; then
  fail "Specify either --url or --unix-socket, not both"
fi
if [ -z "${TARGET_URL}" ] && [ -z "${UNIX_SOCKET}" ]; then
  usage >&2
  fail "Must specify --url <URL>, --unix-socket <PATH>, or --self-test"
fi

if [ -n "${TARGET_URL}" ]; then
  if [[ "${TARGET_URL}" == *$'\n'* ]] || [[ ! "${TARGET_URL}" =~ ^https?://[^[:space:]]+$ ]]; then
    fail "--url must be a valid single-line http:// or https:// URL"
  fi
fi

if [ -n "${API_KEY_FILE}" ]; then
  if [[ "${API_KEY_FILE}" == *$'\n'* ]] || [[ "${API_KEY_FILE}" == *$'\r'* ]]; then
    fail "--api-key-file path cannot contain CR/LF control characters"
  fi
  API_KEY="$("${PYTHON_BIN}" -B - "${API_KEY_FILE}" <<'PY_EOF'
import os, stat, sys
path = sys.argv[1]
try:
    st = os.lstat(path)
except FileNotFoundError:
    sys.stderr.write(f"[FAIL] --api-key-file not found: {path}\n")
    sys.exit(1)
except OSError as exc:
    sys.stderr.write(f"[FAIL] --api-key-file unreadable ({path}): {exc}\n")
    sys.exit(1)
if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
    sys.stderr.write(f"[FAIL] --api-key-file must be a regular non-symlink file: {path}\n")
    sys.exit(1)
my_uid = os.getuid()
if st.st_uid != my_uid:
    sys.stderr.write(f"[FAIL] --api-key-file UID {st.st_uid} does not match current UID {my_uid}: {path}\n")
    sys.exit(1)
mode = stat.S_IMODE(st.st_mode)
if mode != 0o600:
    sys.stderr.write(f"[FAIL] --api-key-file mode {oct(mode)} must be exact 0o600: {path}\n")
    sys.exit(1)
with open(path, "r", encoding="utf-8") as fh:
    raw = fh.read()
if raw.endswith("\r\n"):
    key = raw[:-2]
elif raw.endswith("\n"):
    key = raw[:-1]
else:
    key = raw
if not key or "\n" in key or "\r" in key:
    sys.stderr.write(f"[FAIL] --api-key-file must contain a single non-empty line: {path}\n")
    sys.exit(1)
if "{{" in key or "}}" in key or key.startswith(("REPLACE_WITH_", "change-me", "CHANGE_ME")):
    sys.stderr.write(f"[FAIL] --api-key-file cannot contain placeholder values: {path}\n")
    sys.exit(1)
sys.stdout.write(key)
PY_EOF
  )" || exit 1
fi

if [[ "${API_KEY}" == *$'\n'* ]] || [[ "${API_KEY}" == *$'\r'* ]]; then
  fail "API key cannot contain CR/LF control characters"
fi
if [[ "${EXTRA_HEADER}" == *$'\n'* ]] || [[ "${EXTRA_HEADER}" == *$'\r'* ]]; then
  fail "Extra header cannot contain CR/LF control characters"
fi

# When verifying a Unix socket, enforce real non-symlink socket, current UID ownership,
# exact 0600 mode, and owner-only non-symlink parent directory.
if [ -n "${UNIX_SOCKET}" ]; then
  [ -S "${UNIX_SOCKET}" ] || fail "Unix socket not found or not a socket: ${UNIX_SOCKET}"
  "${PYTHON_BIN}" -B - "${UNIX_SOCKET}" <<'PY_EOF'
import os, stat, sys
sock_path = os.path.abspath(sys.argv[1])
my_uid = os.getuid()
st = os.lstat(sock_path)
if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
    sys.stderr.write(f"[FAIL] Unix socket path {sock_path} is not a real socket (or is a symlink)\n")
    sys.exit(1)
if st.st_uid != my_uid:
    sys.stderr.write(f"[FAIL] Unix socket {sock_path} UID {st.st_uid} does not match current UID {my_uid}\n")
    sys.exit(1)
mode = stat.S_IMODE(st.st_mode)
if mode != 0o600:
    sys.stderr.write(f"[FAIL] Unix socket {sock_path} mode {oct(mode)} must be exact 0o600\n")
    sys.exit(1)
parent = os.path.dirname(sock_path)
pst = os.lstat(parent)
if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
    sys.stderr.write(f"[FAIL] Unix socket parent {parent} is not a real directory\n")
    sys.exit(1)
if pst.st_uid != my_uid:
    sys.stderr.write(f"[FAIL] Unix socket parent {parent} UID {pst.st_uid} does not match current UID {my_uid}\n")
    sys.exit(1)
pmode = stat.S_IMODE(pst.st_mode)
if pmode & 0o077:
    sys.stderr.write(f"[FAIL] Unix socket parent {parent} has overly permissive mode {oct(pmode)} (expected 0o700)\n")
    sys.exit(1)
PY_EOF
  pass "Unix socket verified owner-only (exact 0600, UID-owned, owner-only parent)"
fi

if [ "${WATCH_DIR_COUNT}" -gt 0 ]; then
  "${PYTHON_BIN}" -B - "${WATCH_DIRS[@]}" <<'PY_EOF'
import os, stat, sys
for raw in sys.argv[1:]:
    trimmed = raw.rstrip("/") or "/"
    try:
        st = os.lstat(trimmed)
    except FileNotFoundError:
        sys.stderr.write(f"[FAIL] --watch-dir does not exist: {raw}\n")
        sys.exit(1)
    if stat.S_ISLNK(st.st_mode):
        sys.stderr.write(f"[FAIL] --watch-dir refuses symlinked directory: {raw}\n")
        sys.exit(1)
    if not stat.S_ISDIR(st.st_mode):
        sys.stderr.write(f"[FAIL] --watch-dir is not a directory: {raw}\n")
        sys.exit(1)
PY_EOF
fi

WORK_TMP="$(mktemp -d)"
chmod 0700 "${WORK_TMP}"
cleanup_work() {
  rm -rf "${WORK_TMP}" 2>/dev/null || true
}
trap cleanup_work EXIT INT TERM

http_call() {
  local method="$1"
  local path="$2"
  local body="${3:-}"
  local out_file="$4"
  local status_file="$5"

  local -a curl_args=(
    --silent
    --show-error
    --max-time 30
    --proto '=http,https'
    --proto-redir '=http,https'
    -X "${method}"
    -o "${out_file}"
    -w '%{http_code}'
  )

  # Pass sensitive Authorization Bearer token and optional headers strictly via curl -K - stdin
  # (NEVER on curl argv where process listings expose credentials).
  local curl_cfg=""
  if [ -n "${API_KEY}" ]; then
    local esc_key="${API_KEY//\\/\\\\}"
    esc_key="${esc_key//\"/\\\"}"
    curl_cfg+="header = \"Authorization: Bearer ${esc_key}\""$'\n'
  fi
  if [ -n "${EXTRA_HEADER}" ]; then
    local esc_hdr="${EXTRA_HEADER//\\/\\\\}"
    esc_hdr="${esc_hdr//\"/\\\"}"
    curl_cfg+="header = \"${esc_hdr}\""$'\n'
  fi

  if [ -n "${body}" ]; then
    local req_file="${WORK_TMP}/req_body.json"
    printf '%s' "${body}" > "${req_file}"
    chmod 0600 "${req_file}"
    curl_args+=(-H "Content-Type: application/json" --data-binary "@${req_file}")
  fi

  local full_url
  if [ -n "${UNIX_SOCKET}" ]; then
    curl_args+=(--unix-socket "${UNIX_SOCKET}")
    full_url="http://localhost${path}"
  else
    full_url="${TARGET_URL}${path}"
  fi

  local http_code
  if [ -n "${curl_cfg}" ]; then
    http_code="$(printf '%s' "${curl_cfg}" | curl -K - "${curl_args[@]}" "${full_url}")" || fail "curl failed for ${method} ${path}"
  else
    http_code="$(curl "${curl_args[@]}" "${full_url}")" || fail "curl failed for ${method} ${path}"
  fi
  printf '%s' "${http_code}" > "${status_file}"
}

# ---------------------------------------------------------------------------
# 1. GET /v1/capabilities
# ---------------------------------------------------------------------------
http_call "GET" "/v1/capabilities" "" "${WORK_TMP}/cap.json" "${WORK_TMP}/cap.code"
CAP_CODE="$(cat "${WORK_TMP}/cap.code")"
[ "${CAP_CODE}" = "200" ] || fail "GET /v1/capabilities returned HTTP ${CAP_CODE} (expected 200)"

DETECTED_MODEL="$("${PYTHON_BIN}" -B - "${WORK_TMP}/cap.json" <<'PY_EOF'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
if not isinstance(data, dict):
    sys.stderr.write("[FAIL] /v1/capabilities response is not a JSON object\n")
    sys.exit(1)

allowed = {"mlx_tf", "cuda", "vulkan_tf"}
has_backend = "backend" in data and data["backend"] is not None
has_backends = "backends" in data and data["backends"] is not None

if not has_backend and not has_backends:
    sys.stderr.write(
        f"[FAIL] /v1/capabilities missing backend or backends (expected one of {sorted(allowed)})\n"
    )
    sys.exit(1)

if has_backend:
    backend = data["backend"]
    if not isinstance(backend, str) or backend not in allowed:
        sys.stderr.write(
            f"[FAIL] /v1/capabilities invalid backend={backend!r} (expected one of {sorted(allowed)})\n"
        )
        sys.exit(1)

if has_backends:
    backends = data["backends"]
    if not isinstance(backends, list) or len(backends) == 0:
        sys.stderr.write(
            f"[FAIL] /v1/capabilities invalid backends={backends!r} (expected non-empty array of {sorted(allowed)})\n"
        )
        sys.exit(1)
    invalid = [b for b in backends if not isinstance(b, str) or b not in allowed]
    if invalid:
        sys.stderr.write(
            f"[FAIL] /v1/capabilities invalid element(s) in backends={backends!r}: {invalid!r} (expected subset of {sorted(allowed)})\n"
        )
        sys.exit(1)

for key in ("confidential", "execution_witness", "e2e_v4_key_exchange"):
    if data.get(key) is not True:
        sys.stderr.write(f"[FAIL] /v1/capabilities expected {key}=true, got {data.get(key)!r}\n")
        sys.exit(1)

model = data.get("model") or ""
print(model if isinstance(model, str) else "")
PY_EOF
)"
pass "GET /v1/capabilities verified (valid backend, confidential=true, execution_witness=true, e2e_v4_key_exchange=true)"

# ---------------------------------------------------------------------------
# 2. GET /v1/execution/witness
# ---------------------------------------------------------------------------
http_call "GET" "/v1/execution/witness" "" "${WORK_TMP}/witness.json" "${WORK_TMP}/witness.code"
WIT_CODE="$(cat "${WORK_TMP}/witness.code")"
[ "${WIT_CODE}" = "200" ] || fail "GET /v1/execution/witness returned HTTP ${WIT_CODE} (expected 200)"

"${PYTHON_BIN}" -B - "${WORK_TMP}/witness.json" <<'PY_EOF'
import json, re, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
if not isinstance(data, dict):
    sys.stderr.write("[FAIL] /v1/execution/witness response is not a JSON object\n")
    sys.exit(1)

if data.get("files_changed") is not False:
    sys.stderr.write(f"[FAIL] /v1/execution/witness expected files_changed=false, got {data.get('files_changed')!r}\n")
    sys.exit(1)

digest = data.get("witness") if data.get("witness") is not None else data.get("witness_digest")
if not isinstance(digest, str) or not re.match(r"\A[0-9a-fA-F]{64}\Z", digest) or set(digest) == {"0"}:
    sys.stderr.write("[FAIL] /v1/execution/witness missing valid non-zero 64-hex witness digest\n")
    sys.exit(1)

pubkey = data.get("signing_pubkey")
if not isinstance(pubkey, str) or not re.match(r"\A04[0-9a-fA-F]{128}\Z", pubkey):
    sys.stderr.write("[FAIL] /v1/execution/witness missing valid 130-hex uncompressed P-256 signing_pubkey\n")
    sys.exit(1)
PY_EOF
pass "GET /v1/execution/witness verified (files_changed=false, 64-hex digest, 130-hex P-256 signing_pubkey)"

# ---------------------------------------------------------------------------
# 3. GET /v1/e2e/key (cryptographic P-256 signature + expires_at via Node 24)
# ---------------------------------------------------------------------------
http_call "GET" "/v1/e2e/key" "" "${WORK_TMP}/e2e.json" "${WORK_TMP}/e2e.code"
E2E_CODE="$(cat "${WORK_TMP}/e2e.code")"
[ "${E2E_CODE}" = "200" ] || fail "GET /v1/e2e/key returned HTTP ${E2E_CODE} (expected 200)"

"${NODE_BIN}" - "${WORK_TMP}/e2e.json" "${WORK_TMP}/witness.json" <<'NODE_VERIFY_EOF'
import crypto from 'node:crypto';
import fs from 'node:fs';

const [e2ePath, witnessPath] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(e2ePath, 'utf8'));
const witness = JSON.parse(fs.readFileSync(witnessPath, 'utf8'));

function fail(msg) {
  process.stderr.write(`[FAIL] ${msg}\n`);
  process.exit(1);
}

function getOwn(obj, key) {
  return Object.hasOwn(obj, key) ? obj[key] : undefined;
}
function isLowerHex(val, len) {
  return typeof val === 'string' && val.length === len && /^[0-9a-f]+$/.test(val);
}

const E2E_V4_PROTOCOL_VERSION = 4;
const E2E_V4_MAX_KEY_HORIZON_S = 365 * 86400;
const E2E_V4_KEY_MSG_LEN = 245;

// All 12 RFC 7748 X25519 low-order points (matching packages/core/src/x25519.ts).
const X25519_LOW_ORDER_POINTS = new Set([
  '0000000000000000000000000000000000000000000000000000000000000000',
  '0100000000000000000000000000000000000000000000000000000000000000',
  'e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800',
  '5f9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f1157',
  'ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f',
  'edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f',
  'eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f',
  'cdeb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b880',
  '4c9c95bca3508c24b1d0b1559c83ef5b04445cc4581c8e86d8224eddd09f11d7',
  'd9ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
  'daffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
  'dbffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
]);

function isLowOrderX25519PublicKey(pubHex) {
  if (X25519_LOW_ORDER_POINTS.has(pubHex)) return true;
  const bytes = Buffer.from(pubHex, 'hex');
  if (bytes.length !== 32) return true;
  if ((bytes[31] & 0x80) !== 0) {
    bytes[31] &= 0x7f;
    if (X25519_LOW_ORDER_POINTS.has(bytes.toString('hex'))) return true;
  }
  return false;
}

if (!data || typeof data !== 'object' || Array.isArray(data)) {
  fail('/v1/e2e/key response is not a JSON object');
}

const version = getOwn(data, 'version');
if (version !== E2E_V4_PROTOCOL_VERSION) {
  fail(`/v1/e2e/key expected version=4, got ${JSON.stringify(version)}`);
}

const x25519Hex = getOwn(data, 'e2e_pubkey');
if (!isLowerHex(x25519Hex, 64)) {
  fail('/v1/e2e/key missing valid lowercase 64-hex e2e_pubkey');
}
if (isLowOrderX25519PublicKey(x25519Hex)) {
  fail('/v1/e2e/key rejected low-order X25519 public key');
}

const witnessHex = getOwn(data, 'witness');
if (!isLowerHex(witnessHex, 64)) {
  fail('/v1/e2e/key missing valid lowercase 64-hex witness');
}
const witnessFromWit = getOwn(witness, 'witness') ?? getOwn(witness, 'witness_digest');
if (typeof witnessFromWit !== 'string' || witnessHex !== witnessFromWit.toLowerCase()) {
  fail('/v1/e2e/key witness digest does not match /v1/execution/witness');
}

const instanceHex = getOwn(data, 'instance');
if (!isLowerHex(instanceHex, 32)) {
  fail('/v1/e2e/key missing valid lowercase 32-hex instance');
}
const witInstance = getOwn(witness, 'instance');
if (witInstance !== undefined && instanceHex !== witInstance) {
  fail('/v1/e2e/key instance does not match /v1/execution/witness');
}

const epoch = getOwn(data, 'epoch');
if (typeof epoch !== 'number' || !Number.isSafeInteger(epoch) || epoch < 0) {
  fail(`/v1/e2e/key missing or invalid non-negative safe-integer epoch: ${JSON.stringify(epoch)}`);
}
const witEpoch = getOwn(witness, 'epoch');
if (witEpoch !== undefined && epoch !== witEpoch) {
  fail('/v1/e2e/key epoch does not match /v1/execution/witness');
}

const expiresAt = getOwn(data, 'expires_at');
if (typeof expiresAt !== 'number' || !Number.isSafeInteger(expiresAt) || expiresAt < 0) {
  fail(`/v1/e2e/key missing or invalid expires_at timestamp: ${JSON.stringify(expiresAt)}`);
}
const nowSec = Math.floor(Date.now() / 1000);
if (expiresAt <= nowSec) {
  fail(`/v1/e2e/key announcement is expired (expires_at=${expiresAt} <= now=${nowSec})`);
}
if (expiresAt > nowSec + E2E_V4_MAX_KEY_HORIZON_S) {
  fail(`/v1/e2e/key announcement expires_at exceeds maximum 365-day horizon (expires_at=${expiresAt}, now=${nowSec})`);
}

const signingPubkeyHex = getOwn(data, 'signing_pubkey');
if (!isLowerHex(signingPubkeyHex, 130) || !signingPubkeyHex.startsWith('04')) {
  fail('/v1/e2e/key missing valid lowercase 130-hex uncompressed P-256 signing_pubkey');
}
const witSigningPubkey = getOwn(witness, 'signing_pubkey');
if (typeof witSigningPubkey !== 'string' || signingPubkeyHex !== witSigningPubkey.toLowerCase()) {
  fail('/v1/e2e/key signing_pubkey does not match /v1/execution/witness');
}

const sigHex = getOwn(data, 'signature');
if (!isLowerHex(sigHex, 128)) {
  fail('/v1/e2e/key missing valid lowercase 128-hex IEEE-P1363 P-256 signature');
}

// Reconstruct exact @tensorfold/core verifyEngineE2eKeyAnnouncement wire message.
function u64le(n) {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(n), 0);
  return b;
}
function lp(v) {
  const payload = typeof v === 'string' ? Buffer.from(v, 'utf8') : v;
  return Buffer.concat([u64le(payload.byteLength), payload]);
}

const keyAnnMsg = Buffer.concat([
  lp('tensorfold e2e key v4'),
  lp(witnessHex),
  lp(x25519Hex),
  lp(instanceHex),
  lp(u64le(epoch)),
  lp(u64le(expiresAt)),
]);
if (keyAnnMsg.byteLength !== E2E_V4_KEY_MSG_LEN) {
  fail(`/v1/e2e/key unexpected canonical message length: ${keyAnnMsg.byteLength}`);
}

// RFC 5480 SPKI prefix for prime256v1 (P-256) uncompressed EC public key (65 bytes).
const P256_SPKI_PREFIX = Buffer.from('3059301306072a8648ce3d020106082a8648ce3d030107034200', 'hex');
let pubKeyObj;
try {
  pubKeyObj = crypto.createPublicKey({
    key: Buffer.concat([P256_SPKI_PREFIX, Buffer.from(signingPubkeyHex, 'hex')]),
    format: 'der',
    type: 'spki',
  });
} catch (err) {
  fail(`/v1/e2e/key invalid P-256 signing_pubkey point: ${err.message}`);
}

let verified = false;
try {
  verified = crypto.verify(
    'sha256',
    keyAnnMsg,
    { key: pubKeyObj, dsaEncoding: 'ieee-p1363' },
    Buffer.from(sigHex, 'hex')
  );
} catch (err) {
  fail(`/v1/e2e/key P-256 signature verification error: ${err.message}`);
}

if (!verified) {
  fail('/v1/e2e/key P-256 signature cryptographic verification FAILED');
}
NODE_VERIFY_EOF
pass "GET /v1/e2e/key verified cryptographically (version=4, non-low-order X25519 pubkey, bounded expires_at, IEEE-P1363 P-256 signature)"

# ---------------------------------------------------------------------------
# 4. Canary prompt + zero-disk-leak check across all --watch-dir trees
# ---------------------------------------------------------------------------
CANARY_NONCE="$("${PYTHON_BIN}" -B -c 'import secrets; print("tf-zero-log-canary-" + secrets.token_hex(16))')"
CANARY_MODEL="${MODEL_OVERRIDE:-${DETECTED_MODEL:-tensorfold-org/canary-probe@1111111111111111111111111111111111111111}}"

SNAPSHOT_BEFORE="${WORK_TMP}/snapshot_before.json"
if [ "${WATCH_DIR_COUNT}" -gt 0 ]; then
  "${PYTHON_BIN}" -B - "${SNAPSHOT_BEFORE}" "${WORK_TMP}" "${WATCH_DIRS[@]}" <<'PY_EOF'
import hashlib, json, os, stat, sys

out_path = sys.argv[1]
excluded_tmp = os.path.realpath(sys.argv[2])
roots = sys.argv[3:]
manifest = {}

for root in roots:
    trimmed = root.rstrip("/") or "/"
    rst = os.lstat(trimmed)
    if stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
        sys.stderr.write(f"[FAIL] --watch-dir must be a real non-symlink directory: {root}\n")
        sys.exit(1)
    root_abs = os.path.abspath(trimmed)
    root_real = os.path.realpath(root_abs)
    if root_real == excluded_tmp or root_real.startswith(excluded_tmp + os.sep):
        sys.stderr.write(f"[FAIL] --watch-dir cannot point to or inside verifier WORK_TMP: {root}\n")
        sys.exit(1)
    for dirpath, dirnames, filenames in os.walk(root_abs, followlinks=False):
        kept_dirs = []
        for dname in dirnames:
            dpath = os.path.join(dirpath, dname)
            try:
                dst = os.lstat(dpath)
            except OSError:
                kept_dirs.append(dname)
                continue
            if not stat.S_ISLNK(dst.st_mode) and os.path.realpath(dpath) == excluded_tmp:
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        manifest[dirpath] = {"type": "dir"}
        for dname in dirnames:
            dpath = os.path.join(dirpath, dname)
            st = os.lstat(dpath)
            if stat.S_ISLNK(st.st_mode):
                manifest[dpath] = {"type": "symlink", "target": os.readlink(dpath)}
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            st = os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode):
                manifest[fpath] = {"type": "symlink", "target": os.readlink(fpath)}
            elif stat.S_ISREG(st.st_mode):
                h = hashlib.sha256()
                with open(fpath, "rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        h.update(chunk)
                manifest[fpath] = {"type": "file", "size": st.st_size, "sha256": h.hexdigest()}
            else:
                manifest[fpath] = {"type": "special", "mode": st.st_mode, "ino": st.st_ino}

with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(manifest, fh)
PY_EOF
fi

CANARY_BODY="$("${PYTHON_BIN}" -B - "${CANARY_MODEL}" "${CANARY_NONCE}" <<'PY_EOF'
import json, sys
print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": f"Zero-log verification canary nonce: {sys.argv[2]}"}],
    "max_tokens": 8,
    "temperature": 0,
}))
PY_EOF
)"

http_call "POST" "/v1/chat/completions" "${CANARY_BODY}" "${WORK_TMP}/chat.json" "${WORK_TMP}/chat.code"
CHAT_CODE="$(cat "${WORK_TMP}/chat.code")"
[ "${CHAT_CODE}" = "200" ] || fail "POST /v1/chat/completions returned HTTP ${CHAT_CODE} (expected 200)"

"${PYTHON_BIN}" -B - "${WORK_TMP}/chat.json" <<'PY_EOF'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
if not isinstance(data, dict) or not isinstance(data.get("choices"), list) or len(data["choices"]) == 0:
    sys.stderr.write("[FAIL] POST /v1/chat/completions did not return a valid OpenAI choices payload\n")
    sys.exit(1)
PY_EOF
pass "POST /v1/chat/completions canary probe succeeded (HTTP 200)"

if [ "${WATCH_DIR_COUNT}" -gt 0 ]; then
  "${PYTHON_BIN}" -B - "${SNAPSHOT_BEFORE}" "${CANARY_NONCE}" "${WORK_TMP}" "${WATCH_DIRS[@]}" <<'PY_EOF'
import hashlib, json, os, stat, sys

before_path = sys.argv[1]
canary_str = sys.argv[2]
canary_bytes = canary_str.encode("utf-8")
excluded_tmp = os.path.realpath(sys.argv[3])
roots = sys.argv[4:]

with open(before_path, "r", encoding="utf-8") as fh:
    before = json.load(fh)

after = {}
violations = []
for root in roots:
    trimmed = root.rstrip("/") or "/"
    try:
        rst = os.lstat(trimmed)
    except OSError as exc:
        violations.append(f"--watch-dir unreadable after canary probe: {root} ({exc})")
        continue
    if stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
        violations.append(f"--watch-dir became symlink or non-directory: {root}")
        continue
    root_abs = os.path.abspath(trimmed)
    root_real = os.path.realpath(root_abs)
    if root_real == excluded_tmp or root_real.startswith(excluded_tmp + os.sep):
        violations.append(f"--watch-dir cannot point to or inside verifier WORK_TMP: {root}")
        continue
    for dirpath, dirnames, filenames in os.walk(root_abs, followlinks=False):
        kept_dirs = []
        for dname in dirnames:
            dpath = os.path.join(dirpath, dname)
            try:
                dst = os.lstat(dpath)
            except OSError:
                kept_dirs.append(dname)
                continue
            if not stat.S_ISLNK(dst.st_mode) and os.path.realpath(dpath) == excluded_tmp:
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        after[dirpath] = {"type": "dir"}
        for dname in dirnames:
            dpath = os.path.join(dirpath, dname)
            st = os.lstat(dpath)
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(dpath)
                after[dpath] = {"type": "symlink", "target": target}
                if canary_str in target:
                    violations.append(f"CANARY LEAK detected in directory symlink target: {dpath}")
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            try:
                st = os.lstat(fpath)
            except OSError as exc:
                violations.append(f"unreadable entry in watch-dir: {fpath} ({exc})")
                continue
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(fpath)
                after[fpath] = {"type": "symlink", "target": target}
                if canary_str in target:
                    violations.append(f"CANARY LEAK detected in symlink target: {fpath}")
            elif stat.S_ISREG(st.st_mode):
                try:
                    h = hashlib.sha256()
                    canary_found = False
                    overlap = b""
                    tail_len = max(len(canary_bytes) - 1, 0)
                    with open(fpath, "rb") as fh:
                        for chunk in iter(lambda: fh.read(65536), b""):
                            h.update(chunk)
                            buf = overlap + chunk
                            if canary_bytes in buf:
                                canary_found = True
                            overlap = buf[-tail_len:] if tail_len else b""
                    digest = h.hexdigest()
                except OSError as exc:
                    violations.append(f"unreadable file in watch-dir: {fpath} ({exc})")
                    continue
                if canary_found:
                    violations.append(f"CANARY LEAK detected in file: {fpath}")
                after[fpath] = {"type": "file", "size": st.st_size, "sha256": digest}
            else:
                after[fpath] = {"type": "special", "mode": st.st_mode, "ino": st.st_ino}

for path_k, cur in after.items():
    if path_k not in before:
        violations.append(f"new {cur['type']} created during canary request: {path_k}")
    elif before[path_k] != cur:
        violations.append(f"entry modified during canary request: {path_k}")

for path_k, prev in before.items():
    if path_k not in after:
        violations.append(f"{prev['type']} deleted during canary request: {path_k}")

if violations:
    for v in violations:
        sys.stderr.write(f"[FAIL] {v}\n")
    sys.exit(1)
PY_EOF
  pass "Zero-log disk verification passed across ${WATCH_DIR_COUNT} watched directory tree(s) (0 new/modified/deleted files or symlinks, 0 canary leaks)"
fi

pass "All TensorFold zero-log, execution witness, and E2EE checks passed"
