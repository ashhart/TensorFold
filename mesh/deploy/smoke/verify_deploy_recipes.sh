#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Comprehensive automated verification suite for all TensorFold deployment recipes.
#
# Checks:
#   1. PyYAML audit of EVERY deploy/**/*.yml and deploy/**/*.yaml:
#        - Zero unescaped ${VAR} or $VAR shell variables inside entrypoint/command/healthcheck
#        - pull_policy: build + localhost/tensorfold-* local image names across compose stacks
#        - Runtime TENSORFOLD_EXPECTED_BIN_SHA256 in every worker compose service
#        - NVIDIA CC compose uses baked /usr/local/bin/cc-preflight.sh + cc-healthcheck.sh,
#          mandatory TENSORFOLD_CC_ATTESTATION_BIN + SHA256 (:ro), CVM device, no dev bypass
#        - Serve compose removes internal: true 10.42.10.0/24, defines RAM tmpfs tensorfold_run,
#          and aligns Dockerfile/compose /v1/capabilities healthcheck
#        - Gonka compose enforces fail-closed @sha256:<64-hex> pin on GONKA_POC_IMAGE
#        - Akash SDLs honestly expose HTTP port 8000 as: 80 and docs match
#   2. Extracts and runs bash -n (and sh -n for /bin/sh) on EVERY embedded script in
#      deploy/{serve,cuda,vulkan}/Dockerfile (entrypoint.sh, healthcheck.sh,
#      cc-preflight.sh, cc-healthcheck.sh).
#   3. Behavioral tests on extracted scripts:
#        - SAFE_EXTRA_ARGS rejections & extra-arg rejections
#        - Unexpanded {{ ... }} placeholder rejections (env, key files, config.json)
#        - NVIDIA CC fail-closed checks (OFF/DEVTOOLS, missing CVM dev, missing BIN/SHA256,
#          symlink/bad-SHA/failing verifier, and positive cc-preflight pass)
#        - Gonka GONKA_POC_IMAGE digest-pin behavioral tests
#   4. python3 -B in-memory compile + unit tests for deploy/chutes/tensorfold_chute.py
#      (_verify_ram_backed_path, _prepare_ram_scratch, all-zero SHA, \Z regexes, lstat).
#   5. bash -n across all deploy shell scripts + zero <<< herestring check.
#   6. Strict validation of deploy/cuda/runpod.template.json and
#      deploy/serve/config.example.json (including parseServeConfig when built).

set -euo pipefail

umask 077
ulimit -c 0

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
NODE_BIN="${NODE_BIN:-node}"

PASS_COUNT=0

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf '[PASS %02d] %s\n' "${PASS_COUNT}" "$1"
}

fail() {
  printf '[FAIL] %s\n' "$1" >&2
  exit 1
}

command -v "${PYTHON_BIN}" >/dev/null 2>&1 || fail "python3 is required"

WORK_TMP="$(mktemp -d)"
chmod 0700 "${WORK_TMP}"
cleanup() {
  rm -rf "${WORK_TMP}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------
# 1. PyYAML audit of ALL deploy/**/*.yml and deploy/**/*.yaml + compose policies
# ---------------------------------------------------------------------------
"${PYTHON_BIN}" -B - "${REPO_ROOT}" "${WORK_TMP}" <<'PY_EOF'
import os
import re
import sys
import yaml

repo_root = sys.argv[1]
work_tmp = sys.argv[2]
deploy_root = os.path.join(repo_root, "deploy")

yaml_files = []
for dirpath, _, filenames in os.walk(deploy_root):
    for fn in sorted(filenames):
        if fn.endswith((".yml", ".yaml")):
            yaml_files.append(os.path.join(dirpath, fn))

if not yaml_files:
    sys.stderr.write("No YAML files found under deploy/\n")
    sys.exit(1)

# Detect unescaped Compose shell variables (${VAR} or $VAR) inside inline script fields.
UNESCAPED_BRACE_RE = re.compile(r"(?<!\$)\$\{[^}]+\}")
UNESCAPED_PLAIN_RE = re.compile(r"(?<!\$)\$[A-Za-z_][A-Za-z0-9_]*")

errors = []


def check_no_unescaped_vars(rel_path: str, field_path: str, value) -> None:
    if isinstance(value, str):
        m1 = UNESCAPED_BRACE_RE.search(value)
        if m1:
            errors.append(
                f"{rel_path} {field_path}: unescaped Compose variable {m1.group(0)!r} in inline command/script"
            )
        m2 = UNESCAPED_PLAIN_RE.search(value)
        if m2:
            errors.append(
                f"{rel_path} {field_path}: unescaped Compose variable {m2.group(0)!r} in inline command/script"
            )
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            check_no_unescaped_vars(rel_path, f"{field_path}[{idx}]", item)
    elif isinstance(value, dict):
        for k, v in value.items():
            check_no_unescaped_vars(rel_path, f"{field_path}.{k}", v)


parsed_docs = {}
for path in yaml_files:
    rel = os.path.relpath(path, repo_root)
    with open(path, "r", encoding="utf-8") as fh:
        docs = list(yaml.safe_load_all(fh))
    if not docs or all(d is None for d in docs):
        errors.append(f"{rel}: empty YAML document")
        continue
    parsed_docs[rel] = [d for d in docs if d is not None]
    for doc_idx, doc in enumerate(parsed_docs[rel]):
        if not isinstance(doc, dict):
            continue
        services = doc.get("services")
        if isinstance(services, dict):
            for svc_name, svc in services.items():
                if not isinstance(svc, dict):
                    continue
                for key in ("entrypoint", "command", "healthcheck"):
                    if key in svc:
                        check_no_unescaped_vars(rel, f"services.{svc_name}.{key}", svc[key])


def load_single(rel: str) -> dict:
    docs = parsed_docs.get(rel)
    if not docs or len(docs) != 1 or not isinstance(docs[0], dict):
        errors.append(f"{rel}: expected single mapping YAML document")
        return {}
    return docs[0]


# Policy check: pull_policy: build & localhost/tensorfold-* names across all 6 compose files.
compose_build_files = [
    "deploy/serve/docker-compose.yml",
    "deploy/cuda/docker-compose.yml",
    "deploy/cuda/cc-compose.yml",
    "deploy/vulkan/docker-compose.yml",
    "deploy/gonka/docker-compose.yml",
    "deploy/forge/docker-compose.yml",
]
for rel in compose_build_files:
    doc = load_single(rel)
    services = doc.get("services") or {}
    for svc_name, svc in services.items():
        if not isinstance(svc, dict):
            continue
        if "build" in svc:
            if svc.get("pull_policy") != "build":
                errors.append(f"{rel}: services.{svc_name} must set pull_policy: build")
            img = str(svc.get("image", ""))
            if not img.startswith("localhost/tensorfold-"):
                errors.append(
                    f"{rel}: services.{svc_name} image must use localhost/tensorfold-* (got {img!r})"
                )

# Policy check: TENSORFOLD_EXPECTED_BIN_SHA256 in every worker compose service.
worker_sha_targets = [
    ("deploy/cuda/docker-compose.yml", "tensorfold-cuda"),
    ("deploy/cuda/cc-compose.yml", "nvidia-cc-preflight"),
    ("deploy/cuda/cc-compose.yml", "tensorfold-cuda-cc"),
    ("deploy/vulkan/docker-compose.yml", "tensorfold-vulkan"),
    ("deploy/gonka/docker-compose.yml", "tensorfold-worker"),
    ("deploy/forge/docker-compose.yml", "forge-worker-cuda"),
    ("deploy/forge/docker-compose.yml", "forge-worker-vulkan"),
]
for rel, svc_name in worker_sha_targets:
    doc = load_single(rel)
    env = ((doc.get("services") or {}).get(svc_name) or {}).get("environment") or {}
    val = env.get("TENSORFOLD_EXPECTED_BIN_SHA256", "") if isinstance(env, dict) else ""
    if "TENSORFOLD_SHA256:?" not in str(val):
        errors.append(
            f"{rel}: services.{svc_name} missing required TENSORFOLD_EXPECTED_BIN_SHA256 from TENSORFOLD_SHA256:?"
        )

# Policy check: deploy/cuda/cc-compose.yml fail-closed CC/CVM/attestation gates.
cc_doc = load_single("deploy/cuda/cc-compose.yml")
cc_services = cc_doc.get("services") or {}
pre = cc_services.get("nvidia-cc-preflight") or {}
wk = cc_services.get("tensorfold-cuda-cc") or {}
if pre.get("entrypoint") != ["/usr/local/bin/cc-preflight.sh"]:
    errors.append(
        f"deploy/cuda/cc-compose.yml: nvidia-cc-preflight must use baked /usr/local/bin/cc-preflight.sh (got {pre.get('entrypoint')!r})"
    )
if (wk.get("healthcheck") or {}).get("test") != ["CMD", "/usr/local/bin/cc-healthcheck.sh"]:
    errors.append(
        "deploy/cuda/cc-compose.yml: tensorfold-cuda-cc healthcheck must use ['CMD', '/usr/local/bin/cc-healthcheck.sh']"
    )
for svc_name, svc in (("nvidia-cc-preflight", pre), ("tensorfold-cuda-cc", wk)):
    env = svc.get("environment") or {}
    for req_var in ("TENSORFOLD_CC_ATTESTATION_BIN", "TENSORFOLD_CC_ATTESTATION_SHA256"):
        if f"{req_var}:?" not in str(env.get(req_var, "")):
            errors.append(
                f"deploy/cuda/cc-compose.yml: services.{svc_name} must make {req_var} mandatory via ':?'"
            )
    if "TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV" in env:
        errors.append(
            f"deploy/cuda/cc-compose.yml: services.{svc_name} must NEVER set TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV"
        )
    vols = svc.get("volumes") or []
    if not any("TENSORFOLD_CC_ATTESTATION_BIN" in str(v) and str(v).endswith(":ro") for v in vols):
        errors.append(
            f"deploy/cuda/cc-compose.yml: services.{svc_name} must mount TENSORFOLD_CC_ATTESTATION_BIN read-only (:ro)"
        )
    devs = svc.get("devices") or []
    if not any("/dev/sev-guest" in str(d) for d in devs):
        errors.append(
            f"deploy/cuda/cc-compose.yml: services.{svc_name} must expose CVM guest device"
        )

# Policy check: deploy/serve/docker-compose.yml & Dockerfile alignment.
serve_doc = load_single("deploy/serve/docker-compose.yml")
serve_nets = serve_doc.get("networks") or {}
if "backend_vlan" in serve_nets:
    errors.append("deploy/serve/docker-compose.yml must not define broken backend_vlan network")
for net_name, net_cfg in serve_nets.items():
    if isinstance(net_cfg, dict) and net_cfg.get("internal") is True:
        errors.append(f"deploy/serve/docker-compose.yml network {net_name} must not set internal: true")
with open(os.path.join(repo_root, "deploy/serve/docker-compose.yml"), "r", encoding="utf-8") as fh:
    serve_compose_raw = fh.read()
if "subnet: 10.42.10.0/24" in serve_compose_raw:
    errors.append("deploy/serve/docker-compose.yml must not shadow 10.42.10.0/24")

serve_vols = serve_doc.get("volumes") or {}
run_vol = serve_vols.get("tensorfold_run") or {}
run_opts = (run_vol.get("driver_opts") or {}) if isinstance(run_vol, dict) else {}
if run_opts.get("type") != "tmpfs" or run_opts.get("device") != "tmpfs":
    errors.append("deploy/serve/docker-compose.yml must define RAM-backed tmpfs volume tensorfold_run")
o_str = str(run_opts.get("o", ""))
for token in ("noexec", "nosuid", "nodev", "mode=0700", "uid=65532", "gid=65532"):
    if token not in o_str:
        errors.append(f"deploy/serve/docker-compose.yml tensorfold_run missing tmpfs option {token!r}")
serve_svc = (serve_doc.get("services") or {}).get("tensorfold-serve") or {}
if "tensorfold_run:/run/tensorfold" not in (serve_svc.get("volumes") or []):
    errors.append("deploy/serve/docker-compose.yml tensorfold-serve must mount tensorfold_run:/run/tensorfold")
hc_str = " ".join(str(x) for x in ((serve_svc.get("healthcheck") or {}).get("test") or []))
if "confidential===true" not in hc_str or "execution_witness===true" not in hc_str:
    errors.append("deploy/serve/docker-compose.yml healthcheck must verify confidential & execution_witness")

with open(os.path.join(repo_root, "deploy/serve/Dockerfile"), "r", encoding="utf-8") as fh:
    serve_df_raw = fh.read()
hc_line = next((l for l in serve_df_raw.splitlines() if "d.confidential" in l and "d.execution_witness" in l), "")
if not hc_line:
    errors.append("deploy/serve/Dockerfile HEALTHCHECK must verify d.confidential === true && d.execution_witness === true")

# Policy check: deploy/gonka/docker-compose.yml GONKA_POC_IMAGE digest enforcement.
gonka_doc = load_single("deploy/gonka/docker-compose.yml")
gonka_svcs = gonka_doc.get("services") or {}
g_pre = gonka_svcs.get("gonka-image-preflight") or {}
g_poc = gonka_svcs.get("gonka-poc-worker") or {}
if not g_pre:
    errors.append("deploy/gonka/docker-compose.yml missing gonka-image-preflight service")
deps = g_poc.get("depends_on") or {}
if (deps.get("gonka-image-preflight") or {}).get("condition") != "service_completed_successfully":
    errors.append("deploy/gonka/docker-compose.yml gonka-poc-worker must depend_on gonka-image-preflight completion")
g_pre_ep = g_pre.get("entrypoint") or []
if not g_pre_ep:
    errors.append("deploy/gonka/docker-compose.yml gonka-image-preflight missing entrypoint")
else:
    # Unescape Compose $$ -> $ and save for behavioral testing below.
    script_txt = str(g_pre_ep[-1]).replace("$$", "$")
    with open(os.path.join(work_tmp, "gonka_preflight.sh"), "w", encoding="utf-8") as out:
        out.write("#!/usr/bin/env bash\nset -euo pipefail\n" + script_txt + "\n")

# Policy check: Akash SDL manifests & docs/NETWORKS.md honesty.
for rel in ("deploy/akash/tensorfold-cuda.sdl.yaml", "deploy/akash/tensorfold-vulkan.sdl.yaml"):
    sdl = load_single(rel)
    if str(sdl.get("version")) != "2.0":
        errors.append(f"{rel}: expected SDL version 2.0")
    svcs = sdl.get("services") or {}
    for svc_name, svc in svcs.items():
        exposes = svc.get("expose") or []
        if not exposes or exposes[0].get("port") != 8000 or exposes[0].get("as") != 80:
            errors.append(f"{rel}: services.{svc_name}.expose must map port 8000 as: 80 for HTTP/HTTPS ingress")
        if exposes and exposes[0].get("proto") == "tcp":
            errors.append(f"{rel}: services.{svc_name}.expose must not claim raw proto: tcp serves direct HTTPS")

with open(os.path.join(repo_root, "docs/NETWORKS.md"), "r", encoding="utf-8") as fh:
    networks_doc = fh.read()
if "https://<akash-lease-host>:8000" in networks_doc:
    errors.append("docs/NETWORKS.md still instructs https:// directly against raw port 8000")
for doc_rel in ("docs/NETWORKS.md", "docs/SECURITY.md"):
    with open(os.path.join(repo_root, doc_rel), "r", encoding="utf-8") as fh:
        doc_txt = fh.read()
    for req_token in (
        "TENSORFOLD_IPC_MODE=tcp",
        "TENSORFOLD_BIND_HOST=127.0.0.1",
        "TENSORFOLD_REQUIRE_API_KEY=1",
        "TENSORFOLD_API_KEY_FILE=/run/secrets/tensorfold_api_key",
    ):
        if req_token not in doc_txt:
            errors.append(f"{doc_rel} missing authenticated remote VLAN worker setting {req_token!r}")
    if "front each remote backend's `0600` Unix socket" in doc_txt or "bridging `https://<vlan-ip>:8443` to its owner-only `0600` Unix-socket worker" in doc_txt:
        errors.append(f"{doc_rel} still instructs a host proxy to reach inside a container-private Unix socket")

if errors:
    for err in errors:
        sys.stderr.write(f"[FAIL] {err}\n")
    sys.exit(1)

print(f"Validated {len(yaml_files)} YAML files with 0 unescaped Compose vars and 0 policy errors")
PY_EOF
pass "PyYAML + Compose/SDL policy audit passed across all deploy/**/*.y*ml files"

if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  FORGE_CFG_OUT="${WORK_TMP}/forge-compose-config.yml"
  (
    export TENSORFOLD_SHA256="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    export TENSORFOLD_MODEL="tensorfold-org/test-model@1111111111111111111111111111111111111111"
    docker compose -f "${REPO_ROOT}/deploy/forge/docker-compose.yml" --profile cuda --profile vulkan config > "${FORGE_CFG_OUT}"
  ) || fail "docker compose config failed for deploy/forge/docker-compose.yml (--profile cuda --profile vulkan)"
  grep -Fq "pull_policy: build" "${FORGE_CFG_OUT}" || fail "rendered forge compose missing pull_policy: build"
  grep -Fq "localhost/tensorfold-forge-cuda:" "${FORGE_CFG_OUT}" || fail "rendered forge compose missing localhost/tensorfold-forge-cuda image"
  grep -Fq "localhost/tensorfold-forge-vulkan:" "${FORGE_CFG_OUT}" || fail "rendered forge compose missing localhost/tensorfold-forge-vulkan image"
  grep -Fq "TENSORFOLD_EXPECTED_BIN_SHA256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" "${FORGE_CFG_OUT}" \
    || fail "rendered forge compose missing TENSORFOLD_EXPECTED_BIN_SHA256"
  pass "docker compose config validated deploy/forge/docker-compose.yml (--profile cuda --profile vulkan)"
fi

# ---------------------------------------------------------------------------
# 2. Extract and syntax-check ALL embedded scripts from Dockerfiles
# ---------------------------------------------------------------------------
EXTRACTED_DIR="${WORK_TMP}/extracted"
mkdir -m 0700 -p "${EXTRACTED_DIR}"

"${PYTHON_BIN}" -B - "${REPO_ROOT}" "${EXTRACTED_DIR}" <<'PY_EOF'
import os
import re
import sys

repo_root = sys.argv[1]
out_dir = sys.argv[2]

expected = {
    "serve": ["entrypoint.sh"],
    "cuda": ["entrypoint.sh", "healthcheck.sh", "cc-preflight.sh", "cc-healthcheck.sh"],
    "vulkan": ["entrypoint.sh", "healthcheck.sh"],
}

HEREDOC_START_RE = re.compile(r"^RUN\s+cat\s+<<'([A-Za-z0-9_]+)'\s*>\s*/usr/local/bin/([A-Za-z0-9._-]+)\s*$")

for target, req_scripts in expected.items():
    df_path = os.path.join(repo_root, "deploy", target, "Dockerfile")
    with open(df_path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()

    found = {}
    i = 0
    while i < len(lines):
        m = HEREDOC_START_RE.match(lines[i].rstrip("\r\n"))
        if m:
            delim, name = m.group(1), m.group(2)
            i += 1
            body = []
            while i < len(lines) and lines[i].rstrip("\r\n") != delim:
                body.append(lines[i])
                i += 1
            if i >= len(lines):
                sys.stderr.write(f"[FAIL] Unterminated heredoc {delim} for {target}/{name}\n")
                sys.exit(1)
            found[name] = "".join(body)
        i += 1

    for req in req_scripts:
        if req not in found:
            sys.stderr.write(f"[FAIL] Missing embedded script /usr/local/bin/{req} in deploy/{target}/Dockerfile\n")
            sys.exit(1)
        out_path = os.path.join(out_dir, f"{target}_{req}")
        with open(out_path, "w", encoding="utf-8") as out:
            out.write(found[req])
        os.chmod(out_path, 0o700)

    print(f"Extracted {len(found)} script(s) from deploy/{target}/Dockerfile: {', '.join(sorted(found))}")
PY_EOF

for script in "${EXTRACTED_DIR}"/*.sh; do
  bash -n "${script}" || fail "bash -n failed on extracted script $(basename "${script}")"
done
sh -n "${EXTRACTED_DIR}/serve_entrypoint.sh" || fail "sh -n failed on serve_entrypoint.sh"
bash -n "${WORK_TMP}/gonka_preflight.sh" || fail "bash -n failed on extracted gonka_preflight.sh"
pass "Extracted and syntax-checked all 7 Dockerfile scripts + gonka-image-preflight script"

# ---------------------------------------------------------------------------
# 3. Behavioral tests on extracted Dockerfile & Compose preflight scripts
# ---------------------------------------------------------------------------
VALID_MODEL="tensorfold-org/test-model@1111111111111111111111111111111111111111"

# 3a. SAFE_EXTRA_ARGS rejections (cuda + vulkan) and extra-arg rejection (serve)
for target in cuda vulkan; do
  ep="${EXTRACTED_DIR}/${target}_entrypoint.sh"
  for bad_arg in "--log-file=/tmp/x" "--no-confidential" "--host=0.0.0.0" "-v" "--max-tokens=abc" "--max-tokens=0" "--seed=-1" "--gpu-memory-utilization=1.5" "--quant=q4;id"; do
    if env -i PATH="/usr/bin:/bin:/sbin" TENSORFOLD_MODEL="${VALID_MODEL}" \
        bash "${ep}" "${bad_arg}" >/dev/null 2>&1; then
      fail "${target}/entrypoint.sh accepted disallowed argument: ${bad_arg}"
    fi
  done
done
if env -i PATH="/usr/bin:/bin:/sbin" TENSORFOLD_API_KEY="valid-secret-token-12345" \
    sh "${EXTRACTED_DIR}/serve_entrypoint.sh" --port 9999 >/dev/null 2>&1; then
  fail "serve/entrypoint.sh accepted disallowed runtime argument"
fi
pass "SAFE_EXTRA_ARGS and serve extra-argument rejections verified behaviorally"

# 3b. Unexpanded {{ ... }} placeholder rejections across cuda, vulkan, serve
BAD_KEY_FILE="${WORK_TMP}/unexpanded.key"
printf '{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}\n' > "${BAD_KEY_FILE}"
chmod 0600 "${BAD_KEY_FILE}"

GOOD_CFG="${WORK_TMP}/serve-good.json"
printf '{"port":8080,"backends":[{"id":"b1","kind":"unix","socketPath":"/run/tensorfold/mlx-local.sock","models":["%s"]}]}\n' "${VALID_MODEL}" > "${GOOD_CFG}"
BAD_CFG_BEARER="${WORK_TMP}/serve-bad-bearer.json"
printf '{"port":8080,"auth":{"bearerKeys":["{{ RUNPOD_SECRET_BEARER }}"]},"backends":[{"id":"b1","kind":"unix","socketPath":"/run/tensorfold/mlx-local.sock","models":["%s"]}]}\n' "${VALID_MODEL}" > "${BAD_CFG_BEARER}"
BAD_CFG_BACKEND="${WORK_TMP}/serve-bad-backend.json"
printf '{"port":8080,"backends":[{"id":"b1","kind":"http","baseUrl":"https://10.0.0.2:8443","apiKey":"{{ RUNPOD_SECRET_BACKEND }}","models":["%s"]}]}\n' "${VALID_MODEL}" > "${BAD_CFG_BACKEND}"

for target in cuda vulkan; do
  ep="${EXTRACTED_DIR}/${target}_entrypoint.sh"
  for bad_secret in "{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}" "prefix-{{ secret }}" "unclosed-}}" "REPLACE_WITH_SECRET"; do
    err_out=""
    if err_out="$(env -i PATH="/usr/bin:/bin:/sbin" TENSORFOLD_MODEL="${VALID_MODEL}" TENSORFOLD_IPC_MODE="tcp" TENSORFOLD_API_KEY="${bad_secret}" bash "${ep}" 2>&1)"; then
      fail "${target}/entrypoint.sh accepted placeholder TENSORFOLD_API_KEY: ${bad_secret}"
    fi
    printf '%s' "${err_out}" | grep -qi "placeholder\|unexpanded" \
      || fail "${target}/entrypoint.sh failed for unexpected reason on ${bad_secret}: ${err_out}"
  done
  err_out=""
  if err_out="$(env -i PATH="/usr/bin:/bin:/sbin" TENSORFOLD_MODEL="${VALID_MODEL}" TENSORFOLD_IPC_MODE="tcp" TENSORFOLD_API_KEY_FILE="${BAD_KEY_FILE}" bash "${ep}" 2>&1)"; then
    fail "${target}/entrypoint.sh accepted unexpanded {{ ... }} in TENSORFOLD_API_KEY_FILE"
  fi
  printf '%s' "${err_out}" | grep -qi "placeholder\|unexpanded" \
    || fail "${target}/entrypoint.sh failed for unexpected reason on key file: ${err_out}"
done

SERVE_PATH="$(dirname "$(command -v "${NODE_BIN}")"):/usr/bin:/bin"
for bad_secret in "{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}" "prefix-{{ secret }}" "unclosed-}}" "REPLACE_WITH_SECRET"; do
  err_out=""
  if err_out="$(env -i PATH="${SERVE_PATH}" TENSORFOLD_SERVE_CONFIG="${GOOD_CFG}" TENSORFOLD_API_KEY="${bad_secret}" sh "${EXTRACTED_DIR}/serve_entrypoint.sh" 2>&1)"; then
    fail "serve/entrypoint.sh accepted placeholder TENSORFOLD_API_KEY: ${bad_secret}"
  fi
  printf '%s' "${err_out}" | grep -qi "placeholder\|unexpanded" \
    || fail "serve/entrypoint.sh failed for unexpected reason on ${bad_secret}: ${err_out}"
done
if env -i PATH="${SERVE_PATH}" TENSORFOLD_SERVE_CONFIG="${GOOD_CFG}" TENSORFOLD_API_KEY_FILE="${BAD_KEY_FILE}" sh "${EXTRACTED_DIR}/serve_entrypoint.sh" >/dev/null 2>&1; then
  fail "serve/entrypoint.sh accepted unexpanded {{ ... }} in TENSORFOLD_API_KEY_FILE"
fi
if env -i PATH="${SERVE_PATH}" TENSORFOLD_SERVE_CONFIG="${GOOD_CFG}" TENSORFOLD_API_KEY="good-token-999999" TENSORFOLD_HASHCASH_SECRET="{{ RUNPOD_SECRET_HC }}" sh "${EXTRACTED_DIR}/serve_entrypoint.sh" >/dev/null 2>&1; then
  fail "serve/entrypoint.sh accepted unexpanded {{ ... }} in TENSORFOLD_HASHCASH_SECRET"
fi
if env -i PATH="${SERVE_PATH}" TENSORFOLD_SERVE_CONFIG="${BAD_CFG_BEARER}" TENSORFOLD_API_KEY="good-token-999999" sh "${EXTRACTED_DIR}/serve_entrypoint.sh" >/dev/null 2>&1; then
  fail "serve/entrypoint.sh accepted unexpanded {{ ... }} in config.json auth.bearerKeys"
fi
if env -i PATH="${SERVE_PATH}" TENSORFOLD_SERVE_CONFIG="${BAD_CFG_BACKEND}" TENSORFOLD_API_KEY="good-token-999999" sh "${EXTRACTED_DIR}/serve_entrypoint.sh" >/dev/null 2>&1; then
  fail "serve/entrypoint.sh accepted unexpanded {{ ... }} in config.json backends[].apiKey"
fi
pass "Unexpanded {{ ... }} and placeholder secret rejections verified across cuda, vulkan, and serve"

# 3c. NVIDIA CC fail-closed behavioral checks on BOTH cc-preflight.sh and cuda/entrypoint.sh
MOCK_BIN_ON="${WORK_TMP}/mock_bin_on"
MOCK_BIN_OFF="${WORK_TMP}/mock_bin_off"
MOCK_BIN_DEVTOOLS="${WORK_TMP}/mock_bin_devtools"
mkdir -m 0700 -p "${MOCK_BIN_ON}" "${MOCK_BIN_OFF}" "${MOCK_BIN_DEVTOOLS}"

cat <<'EOF' > "${MOCK_BIN_ON}/nvidia-smi"
#!/bin/sh
echo "CC status: ON"
EOF
cat <<'EOF' > "${MOCK_BIN_OFF}/nvidia-smi"
#!/bin/sh
echo "CC status: OFF"
EOF
cat <<'EOF' > "${MOCK_BIN_DEVTOOLS}/nvidia-smi"
#!/bin/sh
echo "CC status: DEVTOOLS"
EOF
chmod 0700 "${MOCK_BIN_ON}/nvidia-smi" "${MOCK_BIN_OFF}/nvidia-smi" "${MOCK_BIN_DEVTOOLS}/nvidia-smi"

ATTEST_OK="${WORK_TMP}/attest_ok.sh"
ATTEST_FAIL="${WORK_TMP}/attest_fail.sh"
ATTEST_SYMLINK="${WORK_TMP}/attest_link.sh"
printf '#!/bin/sh\nexit 0\n' > "${ATTEST_OK}"
printf '#!/bin/sh\nexit 1\n' > "${ATTEST_FAIL}"
chmod 0700 "${ATTEST_OK}" "${ATTEST_FAIL}"
ln -s "${ATTEST_OK}" "${ATTEST_SYMLINK}"

SHA_OK="$(sha256sum "${ATTEST_OK}" | awk '{print $1}')"
SHA_FAIL="$(sha256sum "${ATTEST_FAIL}" | awk '{print $1}')"
SHA_WRONG="ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
SHA_ZERO="0000000000000000000000000000000000000000000000000000000000000000"

CC_PRE="${EXTRACTED_DIR}/cuda_cc-preflight.sh"
CC_HC="${EXTRACTED_DIR}/cuda_cc-healthcheck.sh"
CUDA_EP="${EXTRACTED_DIR}/cuda_entrypoint.sh"
[ -f "${CC_PRE}" ] && [ -f "${CC_HC}" ] && [ -f "${CUDA_EP}" ] || fail "Extracted CUDA scripts missing"

# Reject CC status OFF / DEVTOOLS on cc-preflight.sh, cc-healthcheck.sh, and cuda/entrypoint.sh
for bad_mock in "${MOCK_BIN_OFF}" "${MOCK_BIN_DEVTOOLS}"; do
  cc_err=""
  if cc_err="$(env -i PATH="${bad_mock}:/usr/bin:/bin:/sbin" TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV=1 \
      TENSORFOLD_CC_ATTESTATION_BIN="${ATTEST_OK}" TENSORFOLD_CC_ATTESTATION_SHA256="${SHA_OK}" \
      bash "${CC_PRE}" 2>&1)"; then
    fail "cc-preflight.sh failed to reject non-ON CC status (${bad_mock})"
  fi
  printf '%s' "${cc_err}" | grep -q "Confidential Computing mode is NOT ON" \
    || fail "cc-preflight.sh failed for unexpected reason on non-ON CC: ${cc_err}"
  if env -i PATH="${bad_mock}:/usr/bin:/bin:/sbin" TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV=1 \
      bash "${CC_HC}" >/dev/null 2>&1; then
    fail "cc-healthcheck.sh failed to reject non-ON CC status (${bad_mock})"
  fi
  if cc_err="$(env -i PATH="${bad_mock}:/usr/bin:/bin:/sbin" TENSORFOLD_MODEL="${VALID_MODEL}" \
      TENSORFOLD_REQUIRE_CC_ATTESTATION=1 TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV=1 \
      TENSORFOLD_CC_ATTESTATION_BIN="${ATTEST_OK}" TENSORFOLD_CC_ATTESTATION_SHA256="${SHA_OK}" \
      bash "${CUDA_EP}" 2>&1)"; then
    fail "cuda/entrypoint.sh failed to reject non-ON CC status (${bad_mock})"
  fi
  printf '%s' "${cc_err}" | grep -q "Confidential Computing mode is NOT ON" \
    || fail "cuda/entrypoint.sh failed for unexpected reason on non-ON CC: ${cc_err}"
done

# Reject missing Confidential VM guest device when TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV is NOT set
if [ ! -c /dev/sev-guest ] && [ ! -c /dev/tdx_guest ] && [ ! -c /dev/tdx-guest ]; then
  cc_err=""
  if cc_err="$(env -i PATH="${MOCK_BIN_ON}:/usr/bin:/bin:/sbin" \
      TENSORFOLD_CC_ATTESTATION_BIN="${ATTEST_OK}" TENSORFOLD_CC_ATTESTATION_SHA256="${SHA_OK}" \
      bash "${CC_PRE}" 2>&1)"; then
    fail "cc-preflight.sh failed to reject missing CVM guest device"
  fi
  printf '%s' "${cc_err}" | grep -q "Confidential VM guest device not found" \
    || fail "cc-preflight.sh failed for unexpected reason on missing CVM dev: ${cc_err}"
  if env -i PATH="${MOCK_BIN_ON}:/usr/bin:/bin:/sbin" \
      bash "${CC_HC}" >/dev/null 2>&1; then
    fail "cc-healthcheck.sh failed to reject missing CVM guest device"
  fi
  if cc_err="$(env -i PATH="${MOCK_BIN_ON}:/usr/bin:/bin:/sbin" TENSORFOLD_MODEL="${VALID_MODEL}" \
      TENSORFOLD_REQUIRE_CC_ATTESTATION=1 \
      TENSORFOLD_CC_ATTESTATION_BIN="${ATTEST_OK}" TENSORFOLD_CC_ATTESTATION_SHA256="${SHA_OK}" \
      bash "${CUDA_EP}" 2>&1)"; then
    fail "cuda/entrypoint.sh failed to reject missing CVM guest device"
  fi
  printf '%s' "${cc_err}" | grep -q "Confidential VM guest device not found" \
    || fail "cuda/entrypoint.sh failed for unexpected reason on missing CVM dev: ${cc_err}"
fi

# Reject missing BIN, missing SHA256, symlink BIN, mismatched SHA256, zero SHA256, failing verifier
for script_mode in preflight entrypoint_req entrypoint_tee; do
  run_cc_case() {
    local bin_v="$1"
    local sha_v="$2"
    local expect_pat="$3"
    local out_err=""
    if [ "${script_mode}" = "preflight" ]; then
      if out_err="$(env -i PATH="${MOCK_BIN_ON}:/usr/bin:/bin:/sbin" TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV=1 \
          TENSORFOLD_CC_ATTESTATION_BIN="${bin_v}" TENSORFOLD_CC_ATTESTATION_SHA256="${sha_v}" \
          bash "${CC_PRE}" 2>&1)"; then
        return 0
      fi
    elif [ "${script_mode}" = "entrypoint_req" ]; then
      if out_err="$(env -i PATH="${MOCK_BIN_ON}:/usr/bin:/bin:/sbin" TENSORFOLD_MODEL="${VALID_MODEL}" \
          TENSORFOLD_REQUIRE_CC_ATTESTATION=1 TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV=1 \
          TENSORFOLD_CC_ATTESTATION_BIN="${bin_v}" TENSORFOLD_CC_ATTESTATION_SHA256="${sha_v}" \
          bash "${CUDA_EP}" 2>&1)"; then
        return 0
      fi
    else
      if out_err="$(env -i PATH="${MOCK_BIN_ON}:/usr/bin:/bin:/sbin" TENSORFOLD_MODEL="${VALID_MODEL}" \
          TENSORFOLD_HARDWARE_TEE=nvidia_cc TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV=1 \
          TENSORFOLD_CC_ATTESTATION_BIN="${bin_v}" TENSORFOLD_CC_ATTESTATION_SHA256="${sha_v}" \
          bash "${CUDA_EP}" 2>&1)"; then
        return 0
      fi
    fi
    printf '%s' "${out_err}" | grep -Eq "${expect_pat}" \
      || fail "${script_mode} failed for unexpected reason (expected /${expect_pat}/): ${out_err}"
    return 1
  }
  run_cc_case "" "" "requires BOTH" && fail "${script_mode} accepted missing BIN + SHA256"
  run_cc_case "${ATTEST_OK}" "" "requires BOTH" && fail "${script_mode} accepted missing SHA256"
  run_cc_case "" "${SHA_OK}" "requires BOTH" && fail "${script_mode} accepted missing BIN"
  run_cc_case "${ATTEST_SYMLINK}" "${SHA_OK}" "non-symlink" && fail "${script_mode} accepted symlinked verifier"
  run_cc_case "${ATTEST_OK}" "${SHA_WRONG}" "SHA-256 verification failed" && fail "${script_mode} accepted mismatched SHA256"
  run_cc_case "${ATTEST_OK}" "${SHA_ZERO}" "non-zero single-line 64-character hex" && fail "${script_mode} accepted all-zero SHA256"
  run_cc_case "${ATTEST_FAIL}" "${SHA_FAIL}" "attestation verifier failed" && fail "${script_mode} accepted non-zero verifier exit"
done

# Positive pass on cc-preflight.sh with valid CC status ON + dev CVM flag + verified verifier
env -i PATH="${MOCK_BIN_ON}:/usr/bin:/bin:/sbin" TENSORFOLD_ALLOW_UNVERIFIED_CVM_DEV=1 \
  TENSORFOLD_CC_ATTESTATION_BIN="${ATTEST_OK}" TENSORFOLD_CC_ATTESTATION_SHA256="${SHA_OK}" \
  bash "${CC_PRE}" || fail "cc-preflight.sh failed valid positive CC attestation test"
pass "NVIDIA CC fail-closed gates (CC status, CVM dev, BIN+SHA256, verifier exit) verified on cc-preflight, cc-healthcheck, and cuda/entrypoint"

# 3d. Gonka GONKA_POC_IMAGE digest-pin behavioral tests
for bad_img in \
  "" \
  "ghcr.io/org/gonka-poc-worker:latest" \
  "ghcr.io/org/gonka-poc-worker:0.1.0" \
  "ghcr.io/org/gonka-poc-worker:latest@sha256:1111111111111111111111111111111111111111111111111111111111111111" \
  "ghcr.io/org/gonka-poc-worker@sha256:0000000000000000000000000000000000000000000000000000000000000000" \
  "{{ RUNPOD_SECRET_IMAGE }}"; do
  if env -i PATH="/usr/bin:/bin" GONKA_POC_IMAGE="${bad_img}" bash "${WORK_TMP}/gonka_preflight.sh" >/dev/null 2>&1; then
    fail "gonka-image-preflight accepted unpinned/invalid image: ${bad_img}"
  fi
done
env -i PATH="/usr/bin:/bin" \
  GONKA_POC_IMAGE="ghcr.io/org/gonka-poc-worker@sha256:3333333333333333333333333333333333333333333333333333333333333333" \
  bash "${WORK_TMP}/gonka_preflight.sh" || fail "gonka-image-preflight rejected valid @sha256 digest image"
pass "Gonka GONKA_POC_IMAGE fail-closed @sha256 digest pin verified behaviorally"

# ---------------------------------------------------------------------------
# 4. python3 -B in-memory compile & unit tests for deploy/chutes/tensorfold_chute.py
# ---------------------------------------------------------------------------
"${PYTHON_BIN}" -B - "${REPO_ROOT}/deploy/chutes/tensorfold_chute.py" "${WORK_TMP}" <<'PY_EOF'
import ast
import importlib.util
import os
import stat
import sys

sys.dont_write_bytecode = True

chute_path = sys.argv[1]
work_tmp = sys.argv[2]

with open(chute_path, "r", encoding="utf-8") as fh:
    source = fh.read()

# In-memory syntax/AST compile (writes zero .pyc files).
ast.parse(source, filename=chute_path)
compile(source, chute_path, "exec")

spec = importlib.util.spec_from_file_location("tensorfold_chute_test", chute_path)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def assert_raises(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except RuntimeError:
        return
    raise AssertionError(f"Expected RuntimeError for {fn.__name__}({args}, {kwargs})")


# 1. _validate_pinned_base_image (\Z newline, all-zero SHA, mutable tag, placeholders)
valid_img = "ghcr.io/tensorfold/cuda@sha256:" + "a" * 64
assert mod._validate_pinned_base_image(valid_img) == valid_img
assert_raises(mod._validate_pinned_base_image, "")
assert_raises(mod._validate_pinned_base_image, "ghcr.io/tensorfold/cuda:latest")
assert_raises(mod._validate_pinned_base_image, "ghcr.io/tensorfold/cuda@sha256:" + "0" * 64)
assert_raises(mod._validate_pinned_base_image, valid_img + "\n")
assert_raises(mod._validate_pinned_base_image, "ghcr.io/tensorfold/cuda@sha256:REPLACE_WITH_DIGEST")

# 2. _validate_model_ref (\Z newline, all-zero SHA, traversal, mutable refs)
valid_model = "tensorfold-org/model-70b@" + "b" * 40
mod._validate_model_ref(valid_model)
assert_raises(mod._validate_model_ref, "tensorfold-org/model-70b@main")
assert_raises(mod._validate_model_ref, "tensorfold-org/model-70b@" + "0" * 40)
assert_raises(mod._validate_model_ref, "tensorfold-org/model-70b@" + "b" * 40 + "\n")
assert_raises(mod._validate_model_ref, "../evil/repo@" + "b" * 40)
assert_raises(mod._validate_model_ref, "org/re..po@" + "b" * 40)

# 3. SHA256_RE \Z newline check & all-zero SHA rejection in _validate_inputs
assert mod.SHA256_RE.match("c" * 64)
assert not mod.SHA256_RE.match("c" * 64 + "\n")
prev_sha = mod.TENSORFOLD_SHA256
try:
    mod.TENSORFOLD_SHA256 = "0" * 64
    assert_raises(mod._validate_inputs)
finally:
    mod.TENSORFOLD_SHA256 = prev_sha

# 4. _verify_ram_backed_path (/proc/mounts tmpfs/ramfs vs ext4/overlay/nested/non-linux/override)
mounts_path = os.path.join(work_tmp, "proc_mounts")
real_tmp = os.path.realpath(work_tmp)
ram_sub = os.path.join(real_tmp, "ram_mount")
ram_nested_disk = os.path.join(ram_sub, "disk_sub")
disk_sub = os.path.join(real_tmp, "disk_mount")
os.makedirs(ram_nested_disk, mode=0o700, exist_ok=True)
os.makedirs(disk_sub, mode=0o700, exist_ok=True)

with open(mounts_path, "w", encoding="utf-8") as fh:
    fh.write(f"overlay / overlay rw 0 0\n")
    fh.write(f"tmpfs {ram_sub} tmpfs rw,nosuid,nodev,noexec 0 0\n")
    fh.write(f"/dev/sda1 {ram_nested_disk} ext4 rw 0 0\n")
    fh.write(f"/dev/nvme0n1 {disk_sub} ext4 rw 0 0\n")
    fh.write(f"ramfs /ramfs_root ramfs rw 0 0\n")

os.environ.pop("TF_ALLOW_NON_RAM_SCRATCH", None)
assert mod._verify_ram_backed_path(os.path.join(ram_sub, "run"), mounts_file=mounts_path, platform="linux") == os.path.join(ram_sub, "run")
assert mod._verify_ram_backed_path("/ramfs_root/sub", mounts_file=mounts_path, platform="linux") == "/ramfs_root/sub"
assert_raises(mod._verify_ram_backed_path, os.path.join(disk_sub, "run"), mounts_file=mounts_path, platform="linux")
assert_raises(mod._verify_ram_backed_path, os.path.join(ram_nested_disk, "run"), mounts_file=mounts_path, platform="linux")
assert_raises(mod._verify_ram_backed_path, os.path.join(ram_sub, "run"), mounts_file=mounts_path, platform="darwin")

os.environ["TF_ALLOW_NON_RAM_SCRATCH"] = "invalid"
assert_raises(mod._verify_ram_backed_path, os.path.join(disk_sub, "run"), mounts_file=mounts_path, platform="linux")
os.environ["TF_ALLOW_NON_RAM_SCRATCH"] = "1"
assert mod._verify_ram_backed_path(os.path.join(disk_sub, "run"), mounts_file=mounts_path, platform="darwin") == os.path.join(disk_sub, "run")
os.environ.pop("TF_ALLOW_NON_RAM_SCRATCH", None)

# 5. _prepare_runtime_dir & _prepare_ram_scratch (lstat symlink rejection, 0700, HF_HOME under RAM dir)
sym_dir = os.path.join(ram_sub, "sym_run")
os.symlink(disk_sub, sym_dir)
assert_raises(mod._prepare_runtime_dir, sym_dir, mounts_file=mounts_path, platform="linux")
assert_raises(mod._prepare_runtime_dir, os.path.join(sym_dir, "child"), mounts_file=mounts_path, platform="linux")

run_dir = mod._prepare_runtime_dir(os.path.join(ram_sub, "rt"), mounts_file=mounts_path, platform="linux")
scratch = mod._prepare_ram_scratch(run_dir, mounts_file=mounts_path, platform="linux")
assert scratch["hf_home"].startswith(scratch["ram_dir"] + "/")
assert scratch["hf_home"] != "/tmp/hf-cache"
assert scratch["xdg_cache"].startswith(scratch["ram_dir"] + "/")
for p in (run_dir, scratch["ram_dir"], scratch["hf_home"], scratch["xdg_cache"]):
    st = os.lstat(p)
    assert stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)
    assert stat.S_IMODE(st.st_mode) == 0o700

print("tensorfold_chute.py compile + unit assertions passed")
PY_EOF
pass "deploy/chutes/tensorfold_chute.py python3 -B compile and unit assertions passed"

# ---------------------------------------------------------------------------
# 5. bash -n across all deploy shell scripts + zero <<< herestring check
# ---------------------------------------------------------------------------
SHELL_SCRIPTS=(
  "deploy/mlx/start-mlx-worker.sh"
  "deploy/smoke/verify_zero_log.sh"
  "deploy/smoke/verify_deploy_recipes.sh"
  "deploy/forge/smoke-verify.sh"
  "deploy/forge/smoke-self-test.sh"
  "deploy/forge/mlx/start-forge-worker.sh"
)
for rel in "${SHELL_SCRIPTS[@]}"; do
  full="${REPO_ROOT}/${rel}"
  [ -f "${full}" ] || fail "Expected shell script not found: ${rel}"
  bash -n "${full}" || fail "bash -n failed on ${rel}"
done

if grep -rn '<<<' "${REPO_ROOT}/deploy/forge/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
  fail "deploy/forge/mlx/start-forge-worker.sh must not use <<< herestrings (use printf | ... pipes)"
fi
pass "bash -n passed across all 6 deploy shell scripts and zero <<< herestrings in start-forge-worker.sh"

# ---------------------------------------------------------------------------
# 6. Strict validation of runpod.template.json and serve/config.example.json
# ---------------------------------------------------------------------------
"${PYTHON_BIN}" -B - "${REPO_ROOT}" <<'PY_EOF'
import json
import os
import sys

repo_root = sys.argv[1]
errors = []

# Validate deploy/cuda/runpod.template.json
rp_path = os.path.join(repo_root, "deploy/cuda/runpod.template.json")
with open(rp_path, "r", encoding="utf-8") as fh:
    rp = json.load(fh)

forbidden_rp_keys = ("readOnlyRootfs", "runAsUser", "runAsGroup", "readinessProbe", "securityNote")
for fk in forbidden_rp_keys:
    if fk in rp:
        errors.append(f"runpod.template.json must not contain unsupported non-RunPod field {fk!r}")

if rp.get("volumeInGb") != 0:
    errors.append("runpod.template.json volumeInGb must be 0")
if rp.get("startSsh") is not False or rp.get("startJupyter") is not False:
    errors.append("runpod.template.json must set startSsh=false and startJupyter=false")

env_map = {item["key"]: item["value"] for item in rp.get("env", []) if isinstance(item, dict)}
if env_map.get("TENSORFOLD_RAM_DIR") != "/dev/shm/tensorfold-scratch":
    errors.append(
        f"runpod.template.json TENSORFOLD_RAM_DIR must be '/dev/shm/tensorfold-scratch' (got {env_map.get('TENSORFOLD_RAM_DIR')!r})"
    )
for k in ("HF_HOME", "XDG_CACHE_HOME"):
    if not str(env_map.get(k, "")).startswith("/dev/shm/"):
        errors.append(f"runpod.template.json {k} must reside under /dev/shm/ (got {env_map.get(k)!r})")
if env_map.get("TENSORFOLD_API_KEY") != "{{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}":
    errors.append("runpod.template.json TENSORFOLD_API_KEY must reference {{ RUNPOD_SECRET_TENSORFOLD_API_KEY }}")

# Validate deploy/serve/config.example.json
cfg_path = os.path.join(repo_root, "deploy/serve/config.example.json")
with open(cfg_path, "r", encoding="utf-8") as fh:
    cfg = json.load(fh)

if cfg.get("zeroLog") is not True or cfg.get("e2ePassThrough") is not True:
    errors.append("config.example.json must set zeroLog=true and e2ePassThrough=true")
if (cfg.get("auth") or {}).get("allowUnauthenticated") is not False:
    errors.append("config.example.json must set auth.allowUnauthenticated=false")

if not cfg.get("_remoteBackendAuthNote") or "TENSORFOLD_API_KEY_FILE" not in str(cfg.get("_remoteBackendAuthNote")):
    errors.append("config.example.json missing _remoteBackendAuthNote documenting authenticated remote VLAN workers and backends[].apiKey")
backends = {b["id"]: b for b in cfg.get("backends", []) if isinstance(b, dict)}
local_mlx = backends.get("local-mlx-unix")
if not local_mlx or local_mlx.get("kind") != "unix" or local_mlx.get("socketPath") != "/run/tensorfold/mlx-local.sock":
    errors.append(
        f"config.example.json local-mlx-unix must use kind='unix' and socketPath='/run/tensorfold/mlx-local.sock' (got {local_mlx!r})"
    )

if errors:
    for err in errors:
        sys.stderr.write(f"[FAIL] {err}\n")
    sys.exit(1)
PY_EOF

# Also validate deploy/serve/config.example.json with @tensorfold/serve's real parseServeConfig when built.
SERVE_CONFIG_JS="${REPO_ROOT}/packages/serve/dist/src/config.js"
if [ -f "${SERVE_CONFIG_JS}" ] && command -v "${NODE_BIN}" >/dev/null 2>&1; then
  "${NODE_BIN}" --input-type=module - "${SERVE_CONFIG_JS}" "${REPO_ROOT}/deploy/serve/config.example.json" <<'NODE_EOF'
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [configJsPath, exampleJsonPath] = process.argv.slice(2);
const { parseServeConfig } = await import(pathToFileURL(configJsPath).href);
const raw = fs.readFileSync(exampleJsonPath, 'utf8');
const parsed = parseServeConfig(raw);
if (!parsed || !parsed.zeroLog || !parsed.e2ePassThrough || parsed.backends.length < 1) {
  process.stderr.write('[FAIL] parseServeConfig returned unexpected config for config.example.json\n');
  process.exit(1);
}
NODE_EOF
fi
pass "Strict JSON + schema validation passed for runpod.template.json and serve/config.example.json"

printf '=== All verify_deploy_recipes.sh checks PASSED (%d/%d) ===\n' "${PASS_COUNT}" "${PASS_COUNT}"
