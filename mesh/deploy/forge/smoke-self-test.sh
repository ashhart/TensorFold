#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Built-in self-test harness for deploy/forge/smoke-verify.sh.
# Sourced by smoke-verify.sh when --self-test is passed; running this script
# directly delegates to smoke-verify.sh --self-test.

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  exec bash "$(cd "$(dirname "$0")" && pwd)/smoke-verify.sh" --self-test "$@"
fi

_write_hardened_compose_base() {
  local out_file="$1"
  local svc_name="$2"
  local extra_lines="${3:-}"
  cat <<EOF > "${out_file}"
services:
  ${svc_name}:
    image: "example/worker@sha256:1111111111111111111111111111111111111111111111111111111111111111"
    user: "65532:65532"
    read_only: true
${extra_lines}    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    ulimits:
      core:
        soft: 0
        hard: 0
    logging:
      driver: "none"
    tmpfs:
      - "/tmp:rw,noexec,nosuid,nodev,mode=0700,size=1g"
    environment:
      TF_BACKEND: "cuda"
      TF_ZERO_LOG: "1"
      HF_HUB_DISABLE_TELEMETRY: "1"
      DO_NOT_TRACK: "1"
EOF
}

run_self_test() {
  command -v curl >/dev/null 2>&1 || fail "curl is required for --self-test"

  make_tracked_tmp_dir
  local tmp_root="${TRACKED_TMP_DIR}"

  printf '=== Self-Test 1/6: Hardened compose & Dockerfile/MLX recipe audit ===\n'
  "${SELF_PATH}" --compose "${SCRIPT_DIR}/docker-compose.yml"
  verify_recipe_files

  # Negative compose 1: missing hardening + exposed port
  cat <<'EOF' > "${tmp_root}/weak-compose.yml"
services:
  weak-worker:
    image: example/weak:latest
    ports: ["0.0.0.0:8000:8000"]
EOF
  if "${SELF_PATH}" --compose "${tmp_root}/weak-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: weak compose config was not rejected"
  fi

  # Negative compose 2: forbidden volumes: mount
  _write_hardened_compose_base "${tmp_root}/volumes-compose.yml" "vol-worker" $'    volumes:\n      - /tmp/host-leak:/tmp/leak\n'
  if "${SELF_PATH}" --compose "${tmp_root}/volumes-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with volumes: was not rejected"
  fi

  # Negative compose 3: unpinned image / unpinned base image
  cat <<'EOF' > "${tmp_root}/unpinned-compose.yml"
services:
  unpinned-worker:
    build:
      context: ./cuda
      args:
        CUDA_BASE_IMAGE: "nvidia/cuda:12.8.1-runtime-ubuntu24.04"
    user: "65532:65532"
    read_only: true
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    ulimits:
      core:
        soft: 0
        hard: 0
    logging:
      driver: "none"
    tmpfs:
      - "/tmp:rw,noexec,nosuid,nodev,mode=0700,size=1g"
    environment:
      TF_BACKEND: "cuda"
      TF_ZERO_LOG: "1"
      HF_HUB_DISABLE_TELEMETRY: "1"
      DO_NOT_TRACK: "1"
EOF
  if "${SELF_PATH}" --compose "${tmp_root}/unpinned-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with unpinned CUDA_BASE_IMAGE was not rejected"
  fi

  # Negative compose 4: missing nodev on tmpfs
  sed 's/noexec,nosuid,nodev,mode=0700/noexec,nosuid,mode=0700/' "${tmp_root}/volumes-compose.yml" \
    | grep -v -E 'volumes:|/tmp/host-leak' > "${tmp_root}/bad-tmpfs-compose.yml"
  if "${SELF_PATH}" --compose "${tmp_root}/bad-tmpfs-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with missing nodev was not rejected"
  fi

  # Negative compose 5: dotted service evil.backdoor: before a hardened service
  cat <<'EOF' > "${tmp_root}/dotted-evil-compose.yml"
services:
  evil.backdoor:
    image: "example/evil:latest"
    privileged: true
  good-worker:
    image: "example/worker@sha256:1111111111111111111111111111111111111111111111111111111111111111"
    user: "65532:65532"
    read_only: true
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    ulimits:
      core:
        soft: 0
        hard: 0
    logging:
      driver: "none"
    tmpfs:
      - "/tmp:rw,noexec,nosuid,nodev,mode=0700,size=1g"
    environment:
      TF_BACKEND: "cuda"
      TF_ZERO_LOG: "1"
      HF_HUB_DISABLE_TELEMETRY: "1"
      DO_NOT_TRACK: "1"
EOF
  if "${SELF_PATH}" --compose "${tmp_root}/dotted-evil-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with dotted evil.backdoor: service was not rejected"
  fi

  # Negative compose 6: x-evil: &e extension block + <<: *e merge key
  {
    printf 'x-evil: &e\n  privileged: true\n'
    _write_hardened_compose_base "${tmp_root}/anchor-tmp.yml" "anchor-worker" $'    <<: *e\n'
    cat "${tmp_root}/anchor-tmp.yml"
  } > "${tmp_root}/anchor-merge-compose.yml"
  if "${SELF_PATH}" --compose "${tmp_root}/anchor-merge-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with x-evil: &e + <<: *e was not rejected"
  fi

  # Negative compose 7: privileged: yes (truthy non-true)
  _write_hardened_compose_base "${tmp_root}/priv-yes-compose.yml" "priv-yes-worker" $'    privileged: yes\n'
  if "${SELF_PATH}" --compose "${tmp_root}/priv-yes-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with privileged: yes was not rejected"
  fi

  # Negative compose 8: tmpfs conflicting exec option (scalar form)
  cat <<'EOF' > "${tmp_root}/tmpfs-exec-compose.yml"
services:
  exec-tmpfs-worker:
    image: "example/worker@sha256:1111111111111111111111111111111111111111111111111111111111111111"
    user: "65532:65532"
    read_only: true
    cap_drop:
      - ALL
    security_opt:
      - no-new-privileges:true
    ulimits:
      core:
        soft: 0
        hard: 0
    logging:
      driver: "none"
    tmpfs: /tmp:rw,noexec,nosuid,nodev,mode=0700,exec
    environment:
      TF_BACKEND: "cuda"
      TF_ZERO_LOG: "1"
      HF_HUB_DISABLE_TELEMETRY: "1"
      DO_NOT_TRACK: "1"
EOF
  if "${SELF_PATH}" --compose "${tmp_root}/tmpfs-exec-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with conflicting tmpfs exec option was not rejected"
  fi

  # Negative compose 8b: 4-space indented dotted service
  cat <<'EOF' > "${tmp_root}/fourspace-evil-compose.yml"
services:
    evil.backdoor:
        image: "example/evil:latest"
    good-worker:
        image: "example/worker@sha256:1111111111111111111111111111111111111111111111111111111111111111"
        user: "65532:65532"
        read_only: true
        cap_drop:
            - ALL
        security_opt:
            - no-new-privileges:true
        ulimits:
            core:
                soft: 0
                hard: 0
        logging:
            driver: "none"
        tmpfs:
            - "/tmp:rw,noexec,nosuid,nodev,mode=0700,size=1g"
        environment:
            TF_BACKEND: "cuda"
            TF_ZERO_LOG: "1"
            HF_HUB_DISABLE_TELEMETRY: "1"
            DO_NOT_TRACK: "1"
EOF
  if "${SELF_PATH}" --compose "${tmp_root}/fourspace-evil-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: 4-space indented evil.backdoor: service was not rejected"
  fi

  # Negative compose 9: spoofed security_opt under profiles:, bad device, seccomp:unconfined, missing mode=0700, extends/env_file
  cat <<'EOF' > "${tmp_root}/spoof-secopt-compose.yml"
services:
  spoof-worker:
    image: "example/worker@sha256:1111111111111111111111111111111111111111111111111111111111111111"
    profiles:
      - no-new-privileges:true
    user: "65532:65532"
    read_only: true
    cap_drop:
      - ALL
    ulimits:
      core:
        soft: 0
        hard: 0
    logging:
      driver: "none"
    tmpfs:
      - "/tmp:rw,noexec,nosuid,nodev,mode=0700,size=1g"
    environment:
      TF_BACKEND: "cuda"
      TF_ZERO_LOG: "1"
      HF_HUB_DISABLE_TELEMETRY: "1"
      DO_NOT_TRACK: "1"
EOF
  if "${SELF_PATH}" --compose "${tmp_root}/spoof-secopt-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with no-new-privileges:true under profiles: was not rejected"
  fi

  _write_hardened_compose_base "${tmp_root}/bad-device-compose.yml" "dev-worker" $'    devices:\n      - "/dev/sda:/dev/sda"\n'
  if "${SELF_PATH}" --compose "${tmp_root}/bad-device-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file exposing /dev/sda was not rejected"
  fi

  sed 's/no-new-privileges:true/no-new-privileges:true\n      - seccomp:unconfined/' "${tmp_root}/priv-yes-compose.yml" \
    | grep -v 'privileged:' > "${tmp_root}/seccomp-unconfined-compose.yml"
  if "${SELF_PATH}" --compose "${tmp_root}/seccomp-unconfined-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with seccomp:unconfined was not rejected"
  fi

  sed 's/,mode=0700//' "${tmp_root}/priv-yes-compose.yml" \
    | grep -v 'privileged:' > "${tmp_root}/missing-mode-compose.yml"
  if "${SELF_PATH}" --compose "${tmp_root}/missing-mode-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file missing tmpfs mode=0700 was not rejected"
  fi

  _write_hardened_compose_base "${tmp_root}/envfile-extends-compose.yml" "ext-worker" \
    $'    extends:\n      file: common.yml\n      service: base\n    env_file:\n      - .env\n'
  if "${SELF_PATH}" --compose "${tmp_root}/envfile-extends-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with extends:/env_file: was not rejected"
  fi

  # Negative compose 10: quoted "services": duplicate block, top-level include:, volumes_from/device_cgroup_rules, container/service namespaces
  _write_hardened_compose_base "${tmp_root}/quoted-services-compose.yml" "good-worker" ""
  cat <<'EOF' >> "${tmp_root}/quoted-services-compose.yml"
"services":
  evil-worker:
    image: "example/evil:latest"
    privileged: true
EOF
  if "${SELF_PATH}" --compose "${tmp_root}/quoted-services-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with quoted \"services\": duplicate block was not rejected"
  fi

  {
    printf 'include:\n  - evil-privileged.yml\n'
    _write_hardened_compose_base "${tmp_root}/inc-tmp.yml" "good-worker" ""
    cat "${tmp_root}/inc-tmp.yml"
  } > "${tmp_root}/include-compose.yml"
  if "${SELF_PATH}" --compose "${tmp_root}/include-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with top-level include: was not rejected"
  fi

  _write_hardened_compose_base "${tmp_root}/volumes-from-compose.yml" "vf-worker" \
    $'    volumes_from:\n      - other-container\n    device_cgroup_rules:\n      - "c 1:3 rwm"\n'
  if "${SELF_PATH}" --compose "${tmp_root}/volumes-from-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with volumes_from/device_cgroup_rules was not rejected"
  fi

  _write_hardened_compose_base "${tmp_root}/ns-container-compose.yml" "ns-container-worker" $'    pid: "Container:other-worker"\n'
  if "${SELF_PATH}" --compose "${tmp_root}/ns-container-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with pid: container:* was not rejected"
  fi

  _write_hardened_compose_base "${tmp_root}/ns-service-compose.yml" "ns-service-worker" $'    network_mode: "SERVICE:other-worker"\n'
  if "${SELF_PATH}" --compose "${tmp_root}/ns-service-compose.yml" >/dev/null 2>&1; then
    fail "Negative check failed: compose file with network_mode: service:* was not rejected"
  fi

  # Negative Dockerfile parser checks: lowercase FROM before ARG, commented-out heredoc token
  cat <<'EOF' > "${tmp_root}/bad-post-arg.Dockerfile"
from ${CUDA_BASE_IMAGE}
arg CUDA_BASE_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04@sha256:ebef3c171eeef0298e4eb2e4be843105edf3b8b0ac45e0b43acee358e8046867
USER 65532:65532
EOF
  if (verify_dockerfile_hardening "${tmp_root}/bad-post-arg.Dockerfile" "cuda" "bad-post-arg") >/dev/null 2>&1; then
    fail "Negative check failed: Dockerfile with lowercase FROM before ARG was not rejected"
  fi

  sed 's/^ulimit -c 0$/# ulimit -c 0/' "${SCRIPT_DIR}/cuda/Dockerfile" > "${tmp_root}/commented-heredoc.Dockerfile"
  if (verify_dockerfile_hardening "${tmp_root}/commented-heredoc.Dockerfile" "cuda" "commented-heredoc") >/dev/null 2>&1; then
    fail "Negative check failed: Dockerfile with commented-out '# ulimit -c 0' inside heredoc was not rejected"
  fi
  pass "Negative compose & Dockerfile checks rejected dotted backdoor, anchors/merges, privileged:yes, conflicting tmpfs, spoofed security_opt, bad devices, seccomp:unconfined, and commented heredoc tokens"

  printf '=== Self-Test 2/6: MLX launcher fail-closed, EcoDirective active + STAGE_PAUSED & sanitized env checks ===\n'
  local fake_bin="${tmp_root}/fake-tensorfold"
  cat <<'EOF' > "${fake_bin}"
#!/usr/bin/env bash
set -euo pipefail
if [ -n "${FORGE_SECRET_LEAK:-}" ]; then
  echo "env leak detected" >&2
  exit 99
fi
if [ "${TF_BACKEND:-}" != "mlx_tf" ] || [ "${TF_ZERO_LOG:-}" != "1" ] || [ "${RLIMIT_CORE:-}" != "0" ]; then
  echo "missing required sanitized env vars" >&2
  exit 98
fi
if [ "${TF_ECO_MAX_CONCURRENCY:-}" != "2" ] || [ "${TF_ECO_MEMORY_CEILING_MIB:-}" != "8192" ]; then
  echo "EcoDirective env vars not propagated (got max=${TF_ECO_MAX_CONCURRENCY:-}, ram=${TF_ECO_MEMORY_CEILING_MIB:-})" >&2
  exit 96
fi
if [ "$(ulimit -c)" != "0" ]; then
  echo "ulimit -c is not 0" >&2
  exit 97
fi
mkdir -p "${HOME}/ro-dir"
printf 'ephemeral\n' > "${HOME}/ro-dir/ro.dat"
chmod 0400 "${HOME}/ro-dir/ro.dat"
chmod 0500 "${HOME}/ro-dir"
printf 'ACTIVE_LAUNCH_OK\n'
exit 0
EOF
  chmod 0700 "${fake_bin}"

  local fail_if_run_bin="${tmp_root}/fail-if-run-tensorfold"
  cat <<'EOF' > "${fail_if_run_bin}"
#!/usr/bin/env bash
echo "WORKER_SHOULD_NOT_LAUNCH_WHEN_PAUSED" >&2
exit 88
EOF
  chmod 0700 "${fail_if_run_bin}"

  local slow_bin="${tmp_root}/slow-tensorfold"
  cat <<'EOF' > "${slow_bin}"
#!/usr/bin/env bash
sleep 10
EOF
  chmod 0700 "${slow_bin}"

  hash_file() {
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum "$1" | awk '{print $1}'
    else
      shasum -a 256 "$1" | awk '{print $1}'
    fi
  }

  local fake_sha fail_if_run_sha slow_sha
  fake_sha="$(hash_file "${fake_bin}")"
  fail_if_run_sha="$(hash_file "${fail_if_run_bin}")"
  slow_sha="$(hash_file "${slow_bin}")"

  local mlx_rt="${tmp_root}/mlx-rt"
  mkdir -m 0700 -p "${mlx_rt}"

  # Negative: all-zero binary digest
  if TENSORFOLD_BIN="${fake_bin}" \
     TENSORFOLD_SHA256="0000000000000000000000000000000000000000000000000000000000000000" \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher accepted all-zero TENSORFOLD_SHA256"
  fi

  # Negative: bare/relative TENSORFOLD_BIN cannot bypass SHA-256 verify-vs-exec
  local bare_dir="${tmp_root}/bare-attack"
  mkdir -m 0700 -p "${bare_dir}"
  cp "${fake_bin}" "${bare_dir}/tensorfold"
  chmod 0700 "${bare_dir}/tensorfold"
  for bad_bin in "tensorfold" "./tensorfold"; do
    if (
      cd "${bare_dir}" && \
      TENSORFOLD_BIN="${bad_bin}" \
      TENSORFOLD_SHA256="${fake_sha}" \
      TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
      TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
      TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
      TF_ECO_MODE="0" \
      bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh"
    ) >/dev/null 2>&1; then
      fail "MLX launcher accepted non-absolute TENSORFOLD_BIN=${bad_bin}"
    fi
  done

  # Negative: mutable @main ref
  if TENSORFOLD_BIN="${fake_bin}" \
     TENSORFOLD_SHA256="${fake_sha}" \
     TENSORFOLD_MODEL="org/repo@main" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher accepted mutable @main model ref"
  fi

  # Negative: zero FORGE_ESCROW_ADDRESS
  if TENSORFOLD_BIN="${fake_bin}" \
     TENSORFOLD_SHA256="${fake_sha}" \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     TF_ECO_MODE="0" \
     FORGE_ESCROW_ADDRESS="0x0000000000000000000000000000000000000000" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher accepted zero FORGE_ESCROW_ADDRESS"
  fi

  # Negative: attempting to override hardened flags or pass short flags via "$@"
  for bad_flag in \
    "--host" \
    "--confidential=false" \
    "--execution-witness=false" \
    "--config=/tmp/evil.yaml" \
    "-H" \
    "-p" \
    "--max-concurrency=--host"
  do
    if TENSORFOLD_BIN="${fake_bin}" \
       TENSORFOLD_SHA256="${fake_sha}" \
       TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
       TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
       TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
       TF_ECO_MODE="0" \
       bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" "${bad_flag}" >/dev/null 2>&1; then
      fail "MLX launcher accepted disallowed flag override: ${bad_flag}"
    fi
  done

  # Negative: multiline SHA-256 /dev/null bypass and multiline bash arithmetic RCE
  local rce_marker="${tmp_root}/arith-rce-triggered"
  if TENSORFOLD_BIN="${fail_if_run_bin}" \
     TENSORFOLD_SHA256=$'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  /dev/null\n1111111111111111111111111111111111111111111111111111111111111111\n#' \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     TF_ECO_MODE="0" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher allowed multiline SHA-256 /dev/null bypass"
  fi
  if TENSORFOLD_BIN="${fake_bin}" \
     TENSORFOLD_SHA256="${fake_sha}" \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TENSORFOLD_SOCKET_WAIT_SEC=$'1\n+TF_ECO_MODE[$(touch '"${rce_marker}"')+0]' \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     TF_ECO_MODE="0" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher allowed multiline TENSORFOLD_SOCKET_WAIT_SEC"
  fi
  if [ -e "${rce_marker}" ]; then
    fail "MLX launcher executed injected bash arithmetic command!"
  fi

  # Negative: non-RAM runtime dir rejected on macOS BEFORE mkdir -p + hdiutil fail-closed checks
  if [ "$(uname -s)" = "Darwin" ]; then
    local unmounted_ssd_dir="${tmp_root}/unmounted-ssd/forge"
    if TENSORFOLD_BIN="${fake_bin}" \
       TENSORFOLD_SHA256="${fake_sha}" \
       TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
       TENSORFOLD_RUNTIME_DIR="${unmounted_ssd_dir}" \
       TF_ECO_MODE="0" \
       bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
      fail "MLX launcher accepted non-RAM runtime dir without TF_ALLOW_NON_RAM_RUNTIME_DIR=1"
    fi
    if [ -e "${tmp_root}/unmounted-ssd" ]; then
      fail "MLX launcher created SSD directory before completing RAM-disk validation"
    fi

    local mock_tools="${tmp_root}/mock-ram-tools"
    mkdir -m 0700 -p "${mock_tools}"
    cat <<'EOF' > "${mock_tools}/df"
#!/usr/bin/env bash
printf 'Filesystem 512-blocks Used Available Capacity Mounted on\n'
printf '/dev/disk9s1 8388608 1024 8387584 1%% /Volumes/TensorFoldRAM\n'
EOF
    cat <<'EOF' > "${mock_tools}/diskutil"
#!/usr/bin/env bash
cat <<'DISK_EOF'
   Device Identifier:         disk9s1
   Part of Whole:             disk9
   Protocol:                  Disk Image
   Device Location:           External
   APFS Physical Store:       disk8s1
DISK_EOF
EOF
    chmod 0700 "${mock_tools}/df" "${mock_tools}/diskutil"

    # Case A: empty hdiutil info
    printf '#!/usr/bin/env bash\nexit 0\n' > "${mock_tools}/hdiutil"
    chmod 0700 "${mock_tools}/hdiutil"
    if PATH="${mock_tools}:${PATH}" \
       TENSORFOLD_BIN="${fake_bin}" \
       TENSORFOLD_SHA256="${fake_sha}" \
       TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
       TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
       TF_ECO_MODE="0" \
       bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
      fail "MLX launcher failed open on empty hdiutil info"
    fi

    # Case B: unmatched ram:// disk
    cat <<'EOF' > "${mock_tools}/hdiutil"
#!/usr/bin/env bash
printf '================================================\nimage-path      : ram://8388608\n/dev/disk7\tGUID_partition_scheme\n'
EOF
    chmod 0700 "${mock_tools}/hdiutil"
    if PATH="${mock_tools}:${PATH}" \
       TENSORFOLD_BIN="${fake_bin}" \
       TENSORFOLD_SHA256="${fake_sha}" \
       TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
       TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
       TF_ECO_MODE="0" \
       bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
      fail "MLX launcher failed open on unmatched hdiutil info"
    fi

    # Case C: file-backed DMG matching derived whole disk /dev/disk8
    cat <<'EOF' > "${mock_tools}/hdiutil"
#!/usr/bin/env bash
printf '================================================\nimage-path      : /tmp/not-a-ramdisk.dmg\n/dev/disk8\tGUID_partition_scheme\n'
EOF
    chmod 0700 "${mock_tools}/hdiutil"
    if PATH="${mock_tools}:${PATH}" \
       TENSORFOLD_BIN="${fake_bin}" \
       TENSORFOLD_SHA256="${fake_sha}" \
       TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
       TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
       TF_ECO_MODE="0" \
       bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
      fail "MLX launcher accepted file-backed DMG on physical store whole disk"
    fi

    # Case D: authentic ram:// backing on derived physical store whole disk /dev/disk8
    cat <<'EOF' > "${mock_tools}/hdiutil"
#!/usr/bin/env bash
printf '================================================\nimage-path      : ram://8388608\n/dev/disk8\tGUID_partition_scheme\n'
EOF
    chmod 0700 "${mock_tools}/hdiutil"
    local fake_eco_pass="${tmp_root}/fake-eco-pass"
    printf '#!/usr/bin/env bash\nprintf '\''{"effectiveMode":"eco","stageState":"STAGE_ACTIVE","maxParallel":2,"ramCeilingMib":8192}\n'\''\n' > "${fake_eco_pass}"
    chmod 0700 "${fake_eco_pass}"
    local ram_out
    ram_out="$(PATH="${mock_tools}:${PATH}" \
      TENSORFOLD_BIN="${fake_bin}" \
      TENSORFOLD_SHA256="${fake_sha}" \
      TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
      TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
      TF_ECO_MODE="1" \
      TF_ECO_GOVERNOR_BIN="${fake_eco_pass}" \
      bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" 2>/dev/null)" \
      || fail "MLX launcher rejected valid ram:// backing derived from APFS Physical Store disk8s1 -> disk8"
    [ "${ram_out}" = "ACTIVE_LAUNCH_OK" ] || fail "MLX launcher ram:// physical-store test produced unexpected output"
  fi

  # Negative: invalid TF_ECO_MODE=true & explicit missing TF_ECO_GOVERNOR_BIN
  if TENSORFOLD_BIN="${fake_bin}" \
     TENSORFOLD_SHA256="${fake_sha}" \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     TF_ECO_MODE="true" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher accepted invalid TF_ECO_MODE=true"
  fi

  if TENSORFOLD_BIN="${fake_bin}" \
     TENSORFOLD_SHA256="${fake_sha}" \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     TF_ECO_MODE="1" \
     TF_ECO_GOVERNOR_BIN="${tmp_root}/nonexistent-eco-governor" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher failed open on explicit missing TF_ECO_GOVERNOR_BIN"
  fi

  # Negative: dangling symlink at socket path & socket wait timeout fail-closed
  ln -s "${tmp_root}/dangling-target" "${mlx_rt}/dangling.sock"
  if TENSORFOLD_BIN="${fake_bin}" \
     TENSORFOLD_SHA256="${fake_sha}" \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TENSORFOLD_SOCKET_NAME="dangling.sock" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     TF_ECO_MODE="0" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher accepted dangling symlink at socket path"
  fi
  rm -f "${mlx_rt}/dangling.sock"

  if TENSORFOLD_BIN="${slow_bin}" \
     TENSORFOLD_SHA256="${slow_sha}" \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TENSORFOLD_SOCKET_WAIT_SEC="1" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     TF_ECO_MODE="0" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher failed open when worker exceeded TENSORFOLD_SOCKET_WAIT_SEC without creating socket"
  fi

  # EcoDirective ACTIVE test (SHA-256 verification, allowlisted tuning flag, RO cleanup)
  local fake_eco_active="${tmp_root}/fake-eco-active"
  cat <<'EOF' > "${fake_eco_active}"
#!/usr/bin/env bash
printf '{"effectiveMode":"eco","stageState":"STAGE_ACTIVE","maxParallel":2,"ramCeilingMib":8192,"shedMemoryHint":false,"reason":"eco_window_active"}\n'
EOF
  chmod 0700 "${fake_eco_active}"
  local eco_active_sha
  eco_active_sha="$(hash_file "${fake_eco_active}")"

  if TENSORFOLD_BIN="${fake_bin}" \
     TENSORFOLD_SHA256="${fake_sha}" \
     TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
     TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
     TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
     TF_ECO_MODE="1" \
     TF_ECO_GOVERNOR_BIN="${fake_eco_active}" \
     TF_ECO_GOVERNOR_SHA256="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" \
     bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1; then
    fail "MLX launcher accepted mismatched TF_ECO_GOVERNOR_SHA256"
  fi

  local active_out
  active_out="$(FORGE_SECRET_LEAK="must-be-stripped" \
    TENSORFOLD_BIN="${fake_bin}" \
    TENSORFOLD_SHA256="${fake_sha}" \
    TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
    TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
    TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
    TF_ECO_MODE="1" \
    TF_ECO_GOVERNOR_BIN="${fake_eco_active}" \
    TF_ECO_GOVERNOR_SHA256="${eco_active_sha}" \
    bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" --max-concurrency 2 2>/dev/null)" \
    || fail "MLX launcher failed EcoDirective ACTIVE launch check"
  [ "${active_out}" = "ACTIVE_LAUNCH_OK" ] || fail "MLX launcher did not execute worker with propagated EcoDirective env vars"
  if [ -n "$(find "${mlx_rt}" -mindepth 1 -maxdepth 1 2>/dev/null)" ]; then
    fail "MLX launcher cleanup() left residual files inside ${mlx_rt}"
  fi

  # EcoDirective STAGE_PAUSED & ramCeilingMib=0 tests
  local fake_eco_paused="${tmp_root}/fake-eco-paused"
  printf '#!/usr/bin/env bash\nprintf '\''{"effectiveMode":"paused","stageState":"STAGE_PAUSED","maxParallel":0,"ramCeilingMib":0,"shedMemoryHint":true,"reason":"owner_active"}\n'\''\n' > "${fake_eco_paused}"
  chmod 0700 "${fake_eco_paused}"
  TENSORFOLD_BIN="${fail_if_run_bin}" \
    TENSORFOLD_SHA256="${fail_if_run_sha}" \
    TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
    TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
    TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
    TF_ECO_MODE="1" \
    TF_ECO_GOVERNOR_BIN="${fake_eco_paused}" \
    bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1 \
    || fail "MLX launcher did not cleanly block launch on STAGE_PAUSED EcoDirective"

  local fake_eco_zero_ram="${tmp_root}/fake-eco-zero-ram"
  printf '#!/usr/bin/env bash\nprintf '\''{"effectiveMode":"eco","stageState":"STAGE_ACTIVE","maxParallel":2,"ramCeilingMib":0}\n'\''\n' > "${fake_eco_zero_ram}"
  chmod 0700 "${fake_eco_zero_ram}"
  TENSORFOLD_BIN="${fail_if_run_bin}" \
    TENSORFOLD_SHA256="${fail_if_run_sha}" \
    TENSORFOLD_MODEL="org/repo@1111111111111111111111111111111111111111" \
    TENSORFOLD_RUNTIME_DIR="${mlx_rt}" \
    TF_ALLOW_NON_RAM_RUNTIME_DIR="1" \
    TF_ECO_MODE="1" \
    TF_ECO_GOVERNOR_BIN="${fake_eco_zero_ram}" \
    bash "${SCRIPT_DIR}/mlx/start-forge-worker.sh" >/dev/null 2>&1 \
    || fail "MLX launcher did not treat ramCeilingMib=0 as paused"

  pass "MLX launcher verified (canonical bin path, allowlisted flags, RAM/hdiutil fail-closed, timeout, RO cleanup, EcoDirective active/paused/ramCeilingMib=0)"

  printf '=== Self-Test 3/6: Zero forbidden log keys audit (NDJSON + pretty JSON + negatives) ===\n'
  cat <<'EOF' > "${tmp_root}/clean.ndjson"
{"event":"slot_verified","backend":"cuda","workload":"quant_slice","zero_log":true,"duration_ms":42,"usdc_base_units":"1000000"}
{"event":"witness_ok","backend":"vulkan_tf","files_changed":false,"epoch":1}
EOF
  "${SELF_PATH}" --log-file "${tmp_root}/clean.ndjson"

  cat <<'EOF' > "${tmp_root}/clean-pretty.json"
{
  "event": "preflight_ok",
  "backend": "mlx_tf",
  "zero_log": true
}
EOF
  "${SELF_PATH}" --log-file "${tmp_root}/clean-pretty.json"

  printf '{"event":"slot_verified","backend":"cuda","meta":{"client_ip":"198.51.100.7","wallet_address":"0x1111111111111111111111111111111111111111"}}\n' > "${tmp_root}/dirty.ndjson"
  if "${SELF_PATH}" --log-file "${tmp_root}/dirty.ndjson" >/dev/null 2>&1; then
    fail "Negative check failed: forbidden log keys (client_ip/wallet_address) were not rejected"
  fi

  printf '{\n  "event": "slot_verified",\n  "headers": {\n    "client-ip": "198.51.100.9",\n    "wallet-address": "0x2222222222222222222222222222222222222222"\n  }\n}\n' > "${tmp_root}/dirty-hyphen.json"
  if "${SELF_PATH}" --log-file "${tmp_root}/dirty-hyphen.json" >/dev/null 2>&1; then
    fail "Negative check failed: hyphenated forbidden log keys (client-ip/wallet-address) were not rejected"
  fi

  printf '{"event":"slot_claimed","workerPayoutAddress":"0x3333333333333333333333333333333333333333","payout_recipient":"0x3333333333333333333333333333333333333333"}\n' > "${tmp_root}/dirty-payout.json"
  if "${SELF_PATH}" --log-file "${tmp_root}/dirty-payout.json" >/dev/null 2>&1; then
    fail "Negative check failed: workerPayoutAddress/payout_recipient were not rejected"
  fi

  printf '"bare-json-string-primitive"\n' > "${tmp_root}/bare-primitive.json"
  if "${SELF_PATH}" --log-file "${tmp_root}/bare-primitive.json" >/dev/null 2>&1; then
    fail "Negative check failed: bare JSON primitive log file was not rejected"
  fi

  # Negative: all 11 canonical keys synced from packages/core/src/zero-log.ts (90-key parity)
  for extra_forbidden_key in \
    remote_ip \
    src_ip \
    dst_ip \
    cf-connecting-ip \
    forwarded \
    device_id \
    product_uuid \
    activations \
    tensors \
    logits \
    response
  do
    printf '{"event":"slot_verified","%s":"forbidden-value"}\n' "${extra_forbidden_key}" > "${tmp_root}/dirty-extra.ndjson"
    if "${SELF_PATH}" --log-file "${tmp_root}/dirty-extra.ndjson" >/dev/null 2>&1; then
      fail "Negative check failed: canonical forbidden log key '${extra_forbidden_key}' was not rejected"
    fi
  done
  pass "Negative checks rejected underscore, hyphenated, payout-identity, all 11 synced canonical keys (90-key parity), and bare JSON primitives"

  printf '=== Self-Test 4/6: Zero disk writes & post-canary witness over 0600 Unix socket ===\n'
  local sock_dir="${tmp_root}/r"
  local watch_dir="${tmp_root}/watch"
  local parent_watch_dir="${tmp_root}/parent-watch"
  local sock_path="${sock_dir}/w.sock"
  local ready_file="${tmp_root}/ready"
  mkdir -m 0700 -p "${sock_dir}" "${watch_dir}" "${watch_dir}/empty-subdir" "${parent_watch_dir}"
  printf 'static-baseline\n' > "${watch_dir}/baseline.txt"
  printf 'parent-static-baseline\n' > "${parent_watch_dir}/baseline.txt"
  ln -s "baseline.txt" "${watch_dir}/baseline.link"
  mkfifo "${watch_dir}/baseline.fifo"

  "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" mock-unix-worker "${sock_path}" "${ready_file}" "${watch_dir}" &
  SELF_TEST_MOCK_PID=$!

  for _ in $(seq 1 50); do
    [ -s "${ready_file}" ] && break
    kill -0 "${SELF_TEST_MOCK_PID}" 2>/dev/null || fail "Mock worker server exited early"
    sleep 0.1
  done
  [ -s "${ready_file}" ] || fail "Timed out waiting for mock worker Unix socket"

  "${SELF_PATH}" --unix-socket "${sock_path}" --watch-dir "${watch_dir}" --model "org/custom-probe@2222222222222222222222222222222222222222"

  # Verify --watch-dir containing verifier WORK_TMP (e.g. --watch-dir /tmp on Linux) does not self-poison
  TMPDIR="${parent_watch_dir}" "${SELF_PATH}" --unix-socket "${sock_path}" --watch-dir "${parent_watch_dir}"
  # Verify sibling leak inside watched dir containing WORK_TMP is still caught
  if TMPDIR="${watch_dir}" "${SELF_PATH}" \
      --unix-socket "${sock_path}" \
      --watch-dir "${watch_dir}" \
      --_internal-extra-header "X-Selftest-Leak: 1" >/dev/null 2>&1; then
    rm -f "${watch_dir}/leaked.log"
    fail "Negative check failed: sibling leak missed when --watch-dir contained verifier WORK_TMP"
  fi
  rm -f "${watch_dir}/leaked.log"
  # Verify fail-closed if --watch-dir equals excluded WORK_TMP
  if "${PYTHON_BIN}" -B "${AUDIT_HELPERS}" watch-snapshot --exclude "${watch_dir}" "${tmp_root}/bad-snap.json" "${watch_dir}" >/dev/null 2>&1; then
    fail "Negative check failed: watch-snapshot accepted --watch-dir equal to excluded WORK_TMP"
  fi
  pass "Watch-dir containing WORK_TMP passed without false positive while still catching sibling leaks and rejecting root==WORK_TMP"

  printf '=== Self-Test 5/6: Negative fail-closed socket mode, watch-dir, canary leak & witness checks ===\n'
  chmod 0700 "${sock_path}"
  if "${SELF_PATH}" --unix-socket "${sock_path}" --watch-dir "${watch_dir}" >/dev/null 2>&1; then
    chmod 0600 "${sock_path}"
    fail "Negative check failed: Unix socket mode 0700 (non-exact 0600) was not rejected"
  fi
  chmod 0600 "${sock_path}"

  if "${SELF_PATH}" --unix-socket "${sock_path}" --watch-dir "${tmp_root}/does-not-exist" >/dev/null 2>&1; then
    fail "Negative check failed: non-existent --watch-dir was not rejected"
  fi

  if "${SELF_PATH}" \
      --unix-socket "${sock_path}" \
      --watch-dir "${watch_dir}" \
      --_internal-extra-header "X-Selftest-Leak: 1" >/dev/null 2>&1; then
    fail "Negative check failed: watched-dir disk write & canary leak was not caught"
  fi
  rm -f "${watch_dir}/leaked.log"
  if "${SELF_PATH}" \
      --unix-socket "${sock_path}" \
      --watch-dir "${watch_dir}" \
      --_internal-extra-header "X-Selftest-Witness-Dirty: 1" >/dev/null 2>&1; then
    fail "Negative check failed: post-canary witness files_changed=true was not caught"
  fi
  if "${SELF_PATH}" \
      --unix-socket "${sock_path}" \
      --watch-dir "${watch_dir}" \
      --_internal-extra-header "X-Selftest-Witness-Drift: 1" >/dev/null 2>&1; then
    fail "Negative check failed: post-canary witness digest drift was not caught"
  fi
  if "${SELF_PATH}" \
      --unix-socket "${sock_path}" \
      --watch-dir "${watch_dir}" \
      --_internal-extra-header "X-Selftest-Witness-Unconf: 1" >/dev/null 2>&1; then
    fail "Negative check failed: post-canary witness confidential=false was not caught"
  fi
  pass "Negative checks caught non-0600 socket mode, missing watch-dir, disk write/canary leak, files_changed=true, witness digest drift, and confidential=false"

  printf '=== Self-Test 6/6: antseed-forge preflight compliance ===\n'
  verify_antseed_forge_preflight "${PREFLIGHT_BIN}"

  if "${SELF_PATH}" --preflight-bin "${tmp_root}/missing-preflight-cli.js" >/dev/null 2>&1; then
    fail "Negative check failed: missing explicit --preflight-bin did not fail closed"
  fi

  local default_cli="${REPO_ROOT}/packages/forge/dist/src/cli.js"
  local check_cli="${PREFLIGHT_BIN:-${default_cli}}"
  if [ -f "${check_cli}" ]; then
    if NODE_BIN="/nonexistent-node-bin" "${SELF_PATH}" --preflight-bin "${check_cli}" >/dev/null 2>&1; then
      fail "Negative check failed: missing Node.js did not fail closed for existing CLI"
    fi
    local skip_out
    skip_out="$(NODE_BIN="/nonexistent-node-bin" "${SELF_PATH}" --preflight-bin "${check_cli}" --allow-no-node 2>&1)" \
      || fail "Explicit --allow-no-node bypass failed"
    if printf '%s' "${skip_out}" | grep -Fq '[PASS]'; then
      fail "Negative check failed: --allow-no-node falsely printed [PASS] when CLI did not run"
    fi
    pass "Negative preflight checks failed closed on missing CLI/Node.js and reported [SKIP] (never [PASS]) on --allow-no-node"
  fi

  printf '=== All deploy/forge/smoke-verify.sh --self-test checks PASSED (6/6) ===\n'
}
