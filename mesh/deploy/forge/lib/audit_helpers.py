#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit and verification helpers for deploy/forge/smoke-verify.sh.

Provides focused, standalone subcommands for:
- Hardened Docker Compose YAML auditing (`compose`)
- Hardened Dockerfile + embedded entrypoint auditing (`dockerfile`)
- MLX worker launcher hardening auditing (`mlx-launcher`)
- Zero-log forbidden JSON/NDJSON key auditing (`log-keys`)
- Owner-only Unix socket permission auditing (`socket-perms`)
- Watch-directory zero-write / symlink / canary leak verification (`watch-snapshot`, `watch-diff`)
- Canary probe generation and capabilities/witness verification (`probe-body`, `probe-verify`)
- antseed-forge preflight contract & invariant checks (`preflight-pkg`, `preflight-schema`, `preflight-invariants`)
- Inline mock Unix-socket worker server for self-tests (`mock-unix-worker`)
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import re
import resource
import signal
import socketserver
import stat
import sys
from typing import Any

FORBIDDEN_LOG_KEYS = frozenset(
    {
        # All 90 canonical normalized keys from packages/core/src/zero-log.ts
        "prompt", "prompts", "messages", "message", "content", "contents", "text", "input", "inputs",
        "completion", "completions", "choices", "delta", "reasoning", "reasoningcontent", "system",
        "systemprompt", "authorization", "apikey", "cookie", "setcookie", "token", "accesstoken",
        "refreshtoken", "secret", "password", "passphrase", "privatekey", "signingkey", "xapikey",
        "voucher", "blindvoucher", "xtensorfoldvoucher", "hashcash", "xpow", "xtensorfoldpow",
        "ip", "clientip", "peerip", "clientaddress", "peeraddress", "remoteaddress", "remoteaddr",
        "xforwardedfor", "xrealip", "hostname", "host", "serial", "serialnumber", "hardwareuuid",
        "machineid", "macaddress", "email", "useragent", "body", "rawbody", "requestbody",
        "responsebody", "errorbody", "stack",
        "walletaddress", "wallet", "distinctid", "sellerid", "mnemonic", "seedphrase", "payoutaddress",
        "workerpayoutaddress", "payoutrecipient", "reply", "replies", "rawtokens", "activationtensor",
        "upstreamerrorbody", "workerip", "ipaddress", "udid", "username", "bearertoken",
        "remoteip", "srcip", "dstip", "cfconnectingip", "forwarded", "deviceid", "productuuid",
        "activations", "tensors", "logits", "response",
    }
)


# ---------------------------------------------------------------------------
# 1. Hardened docker-compose.yml verifier
# ---------------------------------------------------------------------------
def _strip_yaml_comment(line: str) -> str:
    in_s = False
    in_d = False
    out: list[str] = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and in_d and i + 1 < len(line):
            out.append(ch)
            out.append(line[i + 1])
            i += 2
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            if i == 0 or line[i - 1].isspace():
                break
        out.append(ch)
        i += 1
    return "".join(out).rstrip()


def _strip_quoted_strings(line: str) -> str:
    out: list[str] = []
    in_s = False
    in_d = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and in_d and i + 1 < len(line):
            i += 2
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            out.append(" ")
            i += 1
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            out.append(" ")
            i += 1
            continue
        if not in_s and not in_d:
            out.append(ch)
        i += 1
    return "".join(out)


def _unquote(val: str) -> str:
    v = val.strip()
    if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
        return v[1:-1]
    return v


def _has_valid_digest(ref: str) -> bool:
    m = re.search(r"@sha256:([0-9a-f]{64})(?:[\"'}\s]|\Z)", ref)
    return bool(m and m.group(1) != "0" * 64)


def _annotate_block_scalars(lines: list[str]) -> list[tuple[str, bool]]:
    annotated: list[tuple[str, bool]] = []
    in_scalar = False
    scalar_indent = -1
    for line in lines:
        if not line.strip():
            annotated.append((line, in_scalar))
            continue
        indent = len(line) - len(line.lstrip(" "))
        if in_scalar:
            if indent > scalar_indent:
                annotated.append((line, True))
                continue
            in_scalar = False
            scalar_indent = -1
        annotated.append((line, False))
        unquoted_scan = _strip_quoted_strings(line)
        if re.search(r"(?::|\s-)\s*[|>][0-9+-]*\s*\Z", unquoted_scan):
            in_scalar = True
            scalar_indent = indent
    return annotated


def _parse_list_items(rest: str, sub_lines: list[tuple[str, bool]]) -> tuple[list[str], bool]:
    items: list[str] = []
    malformed = False
    r = rest.strip()
    if r:
        if r.startswith("[") and r.endswith("]"):
            inner = r[1:-1].strip()
            if inner:
                cur: list[str] = []
                in_s = False
                in_d = False
                for ch in inner:
                    if ch == "'" and not in_d:
                        in_s = not in_s
                        cur.append(ch)
                    elif ch == '"' and not in_s:
                        in_d = not in_d
                        cur.append(ch)
                    elif ch == "," and not in_s and not in_d:
                        items.append(_unquote("".join(cur)))
                        cur = []
                    else:
                        cur.append(ch)
                if cur:
                    items.append(_unquote("".join(cur)))
        else:
            items.append(_unquote(r))
    for sub_line, is_scalar in sub_lines:
        if not sub_line.strip() or is_scalar:
            continue
        s = sub_line.strip()
        if s.startswith("- "):
            items.append(_unquote(s[2:].strip()))
        elif s == "-":
            malformed = True
        elif s.startswith("-"):
            items.append(_unquote(s[1:].strip()))
        else:
            malformed = True
    return items, malformed


def cmd_compose(args: list[str]) -> int:
    if len(args) != 1:
        sys.stderr.write("usage: audit_helpers.py compose <compose_path>\n")
        return 2
    path = args[0]
    with open(path, "r", encoding="utf-8") as fh:
        raw_lines = fh.read().splitlines()

    lines = [_strip_yaml_comment(line) for line in raw_lines]
    annotated = _annotate_block_scalars(lines)
    errors: list[str] = []

    for lineno, (line, is_scalar) in enumerate(annotated, 1):
        if not line.strip():
            continue
        leading = line[: len(line) - len(line.lstrip())]
        if "\t" in leading:
            errors.append(f"line {lineno}: tab indentation is forbidden in hardened compose files")
        if is_scalar:
            continue
        if re.search(r"(?:seccomp|apparmor)\s*[:=]\s*unconfined", line, re.I):
            errors.append(f"line {lineno}: forbidden unconfined seccomp/apparmor profile")
        unq = _strip_quoted_strings(line)
        if re.search(r"(?:^|[\s{,])<<\s*:", unq):
            errors.append(f"line {lineno}: YAML merge key (<<:) is forbidden")
        if re.search(r"(?:^|[\s:\-\[{,])&[A-Za-z0-9_.-]+", unq):
            errors.append(f"line {lineno}: YAML anchor (&) is forbidden")
        if re.search(r"(?:^|[\s:\-\[{,])\*[A-Za-z0-9_.-]+", unq):
            errors.append(f"line {lineno}: YAML alias (*) is forbidden")
        if re.match(r"\Avolumes\s*:", line):
            errors.append(f"line {lineno}: top-level volumes: section is forbidden")
        if re.match(r"\Ax-[A-Za-z0-9._-]*\s*:", line):
            errors.append(f"line {lineno}: top-level extension block ({line.split(':', 1)[0]}) is forbidden")
        if re.match(r"\A\s*(extends|env_file)\s*:", line):
            errors.append(f"line {lineno}: forbidden directive '{line.strip().split(':', 1)[0]}:'")

    services: dict[str, list[tuple[int, str, bool]]] = {}
    in_services = False
    seen_services = False
    svc_indent: int | None = None
    cur_svc: str | None = None

    for lineno, (line, is_scalar) in enumerate(annotated, 1):
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if not is_scalar and indent == 0:
            stripped0 = line.strip()
            if stripped0 in {"---", "..."}:
                errors.append(f"line {lineno}: multi-document YAML separator '{stripped0}' is forbidden")
                in_services = False
                cur_svc = None
                continue
            m_top = re.match(r"""\A([A-Za-z0-9._-]+|"[A-Za-z0-9._-]+"|'[A-Za-z0-9._-]+')\s*:(.*)\Z""", stripped0)
            if not m_top:
                errors.append(f"line {lineno}: invalid top-level YAML line '{stripped0}'")
                in_services = False
                cur_svc = None
                continue
            top_key = _unquote(m_top.group(1))
            top_rest = m_top.group(2).strip()
            if top_key == "services":
                if top_rest:
                    errors.append(f"line {lineno}: inline/flow services: definition is forbidden")
                    in_services = False
                    cur_svc = None
                    continue
                if seen_services:
                    errors.append(f"line {lineno}: duplicate top-level services: section")
                seen_services = True
                in_services = True
                svc_indent = None
                cur_svc = None
                continue
            if top_key in {"name", "networks"}:
                in_services = False
                cur_svc = None
                continue
            errors.append(f"line {lineno}: disallowed top-level compose key '{top_key}'")
            in_services = False
            cur_svc = None
            continue

        if not in_services:
            continue

        if not is_scalar:
            if svc_indent is None:
                svc_indent = indent
            if indent < svc_indent:
                errors.append(f"line {lineno}: invalid indentation under services:")
                cur_svc = None
                continue
            if indent == svc_indent:
                stripped = line.lstrip(" ")
                m = re.match(r"""\A([A-Za-z0-9._-]+|"[A-Za-z0-9._-]+"|'[A-Za-z0-9._-]+')\s*:(.*)\Z""", stripped)
                if not m:
                    errors.append(f"line {lineno}: invalid or disallowed service header '{stripped}'")
                    cur_svc = None
                    continue
                rest = m.group(2).strip()
                if rest:
                    errors.append(
                        f"line {lineno}: service '{_unquote(m.group(1))}' must use a block mapping (inline value '{rest}' rejected)"
                    )
                    cur_svc = None
                    continue
                svc_name = _unquote(m.group(1))
                if svc_name in services:
                    errors.append(f"line {lineno}: duplicate service '{svc_name}'")
                cur_svc = svc_name
                services[cur_svc] = []
                continue

        if cur_svc is not None:
            services[cur_svc].append((lineno, line, is_scalar))

    if not services:
        errors.append("no services found under services:")

    for name, svc_entries in services.items():
        if not svc_entries:
            errors.append(f"service '{name}' has an empty definition")
            continue

        block = "\n".join(line for _, line, _ in svc_entries)
        if "0.0.0.0" in block:
            errors.append(f"service '{name}' references unauthenticated 0.0.0.0 bind")

        prop_indent = len(svc_entries[0][1]) - len(svc_entries[0][1].lstrip(" "))
        props: dict[str, tuple[str, list[tuple[str, bool]]]] = {}
        cur_key: str | None = None
        for lineno, line, is_scalar in svc_entries:
            indent = len(line) - len(line.lstrip(" "))
            if not is_scalar and indent < prop_indent:
                errors.append(f"service '{name}' line {lineno}: invalid property indentation")
                cur_key = None
                continue
            if not is_scalar and indent == prop_indent:
                stripped = line.lstrip(" ")
                m = re.match(r"""\A([A-Za-z0-9._-]+|"[A-Za-z0-9._-]+"|'[A-Za-z0-9._-]+')\s*:(.*)\Z""", stripped)
                if not m:
                    errors.append(f"service '{name}' line {lineno}: invalid property line '{stripped}'")
                    cur_key = None
                    continue
                key = _unquote(m.group(1))
                rest = m.group(2).strip()
                if key in props:
                    errors.append(f"service '{name}' line {lineno}: duplicate property '{key}'")
                props[key] = (rest, [])
                cur_key = key
            elif cur_key is not None:
                props[cur_key][1].append((line, is_scalar))

        for forbidden_key, msg in (
            ("volumes", "defines forbidden volumes: mount"),
            ("volumes_from", "defines forbidden volumes_from: directive"),
            ("device_cgroup_rules", "defines forbidden device_cgroup_rules: directive"),
            ("extends", "defines forbidden extends: directive"),
            ("env_file", "defines forbidden env_file: directive"),
            ("cap_add", "defines forbidden cap_add:"),
            ("expose", "defines forbidden expose:"),
            ("ports", "exposes network ports (must use 0600 Unix socket IPC)"),
        ):
            if forbidden_key in props:
                errors.append(f"service '{name}' {msg}")

        for host_ns_key in ("network_mode", "pid", "ipc", "uts", "cgroup", "userns_mode"):
            if host_ns_key in props:
                val = _unquote(props[host_ns_key][0]).strip().lower()
                if (
                    val == "host"
                    or val.startswith("host:")
                    or val.startswith("container:")
                    or val.startswith("service:")
                    or val == ""
                    or props[host_ns_key][1]
                ):
                    errors.append(f"service '{name}' sets forbidden {host_ns_key}: {props[host_ns_key][0]}")

        if "privileged" in props:
            priv_rest, priv_sub = props["privileged"]
            priv_val = _unquote(priv_rest).strip().lower()
            if priv_sub or priv_val not in {"false", "no", "off", "0"}:
                errors.append(f"service '{name}' sets forbidden non-false privileged value: '{priv_rest}'")

        if "devices" in props:
            dev_items, dev_malformed = _parse_list_items(*props["devices"])
            if dev_malformed or not dev_items:
                errors.append(f"service '{name}' devices: section must be a strict list of /dev/dri entries")
            for dev in dev_items:
                if not re.match(r"\A/dev/dri(?::/dev/dri(?::[rwm]+)?)?\Z", dev.strip()):
                    errors.append(f"service '{name}' devices: entry '{dev}' is forbidden (only /dev/dri is permitted)")

        if "read_only" not in props or props["read_only"][1] or _unquote(props["read_only"][0]).strip().lower() != "true":
            errors.append(f"service '{name}' missing read_only: true")

        if "user" not in props or props["user"][1] or _unquote(props["user"][0]).strip() != "65532:65532":
            errors.append(f"service '{name}' missing non-root user 65532:65532")

        cap_drop_ok = False
        if "cap_drop" in props:
            cap_items, cap_malformed = _parse_list_items(*props["cap_drop"])
            if not cap_malformed and any(c.strip().upper() == "ALL" for c in cap_items):
                cap_drop_ok = True
        if not cap_drop_ok:
            errors.append(f"service '{name}' missing cap_drop: [ALL]")

        sec_opt_ok = False
        if "security_opt" in props:
            sec_items, sec_malformed = _parse_list_items(*props["security_opt"])
            if not sec_malformed:
                for item in sec_items:
                    norm_item = item.strip().lower()
                    if re.search(r"(?:seccomp|apparmor)\s*[:=]\s*unconfined", norm_item):
                        errors.append(f"service '{name}' security_opt contains forbidden unconfined profile '{item}'")
                    if norm_item in {"no-new-privileges:false", "no-new-privileges=false"}:
                        errors.append(f"service '{name}' security_opt disables no-new-privileges")
                    if norm_item == "no-new-privileges:true":
                        sec_opt_ok = True
        if not sec_opt_ok:
            errors.append(f"service '{name}' missing security_opt no-new-privileges:true")

        logging_ok = False
        if "logging" in props:
            _, log_sub = props["logging"]
            drivers: list[str] = []
            for sub_line, is_scalar in log_sub:
                if not is_scalar:
                    dm = re.match(r"\A\s+driver\s*:\s*(.+)\Z", sub_line)
                    if dm:
                        drivers.append(_unquote(dm.group(1)).strip().lower())
            if len(drivers) == 1 and drivers[0] == "none":
                logging_ok = True
        if not logging_ok:
            errors.append(f"service '{name}' missing logging driver: none")

        ulimit_core_ok = False
        if "ulimits" in props:
            _, ul_sub = props["ulimits"]
            ul_block = "\n".join(line for line, sc in ul_sub if not sc)
            if re.search(r"^\s+core:\s*\n\s+soft:\s*0\s*\n\s+hard:\s*0\s*$", ul_block, re.M) or re.search(
                r"^\s+core:\s*0\s*$", ul_block, re.M
            ):
                ulimit_core_ok = True
        if not ulimit_core_ok:
            errors.append(f"service '{name}' missing ulimits.core soft=0/hard=0 (RLIMIT_CORE=0)")

        tmpfs_entries: list[str] = []
        if "tmpfs" in props:
            tmpfs_entries, tmpfs_malformed = _parse_list_items(*props["tmpfs"])
            if tmpfs_malformed:
                errors.append(f"service '{name}' tmpfs: section contains malformed entries")
        if not tmpfs_entries:
            errors.append(f"service '{name}' missing tmpfs scratch mounts")
        for mount in tmpfs_entries:
            if ":" not in mount:
                errors.append(
                    f"service '{name}' tmpfs mount '{mount}' missing mount options (noexec,nosuid,nodev,mode=0700)"
                )
                continue
            _, opts_str = mount.split(":", 1)
            raw_opts = [o.strip().lower() for o in opts_str.split(",") if o.strip()]
            opts = set(raw_opts)
            missing_opts = [o for o in ("noexec", "nosuid", "nodev") if o not in opts]
            if missing_opts:
                errors.append(
                    f"service '{name}' tmpfs mount '{mount}' missing required options: {','.join(missing_opts)}"
                )
            mode_opts = [o for o in raw_opts if o.startswith("mode=")]
            if not mode_opts or any(m != "mode=0700" for m in mode_opts):
                errors.append(f"service '{name}' tmpfs mount '{mount}' must enforce mode=0700")
            bad_opts = [o for o in ("exec", "suid", "dev", "defaults") if o in opts]
            if bad_opts:
                errors.append(
                    f"service '{name}' tmpfs mount '{mount}' contains conflicting/forbidden options: {','.join(bad_opts)}"
                )

        env_map: dict[str, str] = {}
        if "environment" in props:
            env_rest, env_sub = props["environment"]
            if env_rest:
                env_items, _ = _parse_list_items(env_rest, [])
                for item in env_items:
                    if "=" in item:
                        k, v = item.split("=", 1)
                        env_map[k.strip()] = _unquote(v)
            for sub_line, is_scalar in env_sub:
                if is_scalar or not sub_line.strip():
                    continue
                s = sub_line.strip()
                if s.startswith("-"):
                    item = _unquote(s[1:].strip())
                    if "=" in item:
                        k, v = item.split("=", 1)
                        env_map[k.strip()] = _unquote(v)
                elif ":" in s:
                    k, v = s.split(":", 1)
                    env_map[k.strip()] = _unquote(v)

        if env_map.get("TF_BACKEND") not in {"cuda", "vulkan_tf", "mlx_tf"}:
            errors.append(f"service '{name}' missing valid TF_BACKEND (cuda|vulkan_tf|mlx_tf)")
        if env_map.get("TF_ZERO_LOG") != "1":
            errors.append(f"service '{name}' missing TF_ZERO_LOG=1")
        if env_map.get("HF_HUB_DISABLE_TELEMETRY") != "1":
            errors.append(f"service '{name}' missing HF_HUB_DISABLE_TELEMETRY=1")
        if env_map.get("DO_NOT_TRACK") != "1":
            errors.append(f"service '{name}' missing DO_NOT_TRACK=1")

        if "build" in props:
            build_block = "\n".join(line for line, sc in props["build"][1] if not sc)
            base_args = re.findall(r"^\s+([A-Z0-9_]*BASE_IMAGE):\s*(.+)$", build_block, re.M)
            if not base_args:
                errors.append(f"service '{name}' build section missing pinned *_BASE_IMAGE build arg")
            for arg_k, arg_v in base_args:
                if not _has_valid_digest(_unquote(arg_v)):
                    errors.append(
                        f"service '{name}' build arg {arg_k} is not pinned to a non-zero @sha256:<64-hex> digest"
                    )
            if "pull_policy" not in props or props["pull_policy"][1] or _unquote(props["pull_policy"][0]).strip() != "build":
                errors.append(f"service '{name}' with build: must set pull_policy: build")
            if "image" in props:
                img_val = _unquote(props["image"][0]).strip()
                if not img_val.startswith("localhost/"):
                    errors.append(
                        f"service '{name}' with build: must use a localhost/* image name (got '{img_val}')"
                    )
            expected_sha = env_map.get("TENSORFOLD_EXPECTED_BIN_SHA256", "")
            has_expected_sha = "TENSORFOLD_SHA256:?" in expected_sha or (
                bool(re.match(r"\A[0-9a-fA-F]{64}\Z", expected_sha)) and expected_sha != "0" * 64
            )
            if not has_expected_sha:
                errors.append(
                    f"service '{name}' with build: missing required TENSORFOLD_EXPECTED_BIN_SHA256"
                )
        else:
            if "image" not in props or not _has_valid_digest(_unquote(props["image"][0])):
                errors.append(f"service '{name}' image is not pinned to a non-zero @sha256:<64-hex> digest")

    if errors:
        for err in errors:
            sys.stderr.write(f"[FAIL] {path}: {err}\n")
        return 1
    return 0


# ---------------------------------------------------------------------------
# 2. Hardened Dockerfile & MLX launcher verifiers
# ---------------------------------------------------------------------------
def _strip_shell_comment(line: str) -> str:
    if line.lstrip().startswith("#"):
        return ""
    in_s = False
    in_d = False
    param_depth = 0
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and not in_s and i + 1 < n:
            out.append(ch)
            out.append(line[i + 1])
            i += 2
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            out.append(ch)
            i += 1
            continue
        if ch == '"' and not in_s:
            in_d = not in_d
            out.append(ch)
            i += 1
            continue
        if not in_s and ch == "$" and i + 1 < n and line[i + 1] == "{":
            param_depth += 1
            out.append("${")
            i += 2
            continue
        if not in_s and param_depth > 0 and ch == "}":
            param_depth -= 1
            out.append(ch)
            i += 1
            continue
        if not in_s and not in_d and param_depth == 0 and ch == "#":
            if i == 0 or line[i - 1].isspace() or line[i - 1] in ";|&(":
                break
        out.append(ch)
        i += 1
    return "".join(out).rstrip()


def _resolve_arg_ref(ref: str, arg_map: dict[str, str]) -> str:
    def repl(match: re.Match[str]) -> str:
        k = match.group(1) or match.group(2)
        return arg_map.get(k, match.group(0))

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", repl, ref)


def _is_pinned_digest(ref: str) -> bool:
    m = re.search(r"@sha256:([0-9a-f]{64})\Z", ref)
    return bool(m and m.group(1) != "0" * 64)


def cmd_dockerfile(args: list[str]) -> int:
    if len(args) != 4:
        sys.stderr.write("usage: audit_helpers.py dockerfile <df_path> <backend> <label> <out_ep>\n")
        return 2
    df_path, backend, label, out_ep = args
    with open(df_path, "r", encoding="utf-8") as fh:
        txt = fh.read()

    global_args: dict[str, str] = {}
    all_base_args: list[tuple[str, str]] = []
    resolved_froms: list[tuple[str, str]] = []
    uncommented_lines: list[str] = []
    entrypoint_lines: list[str] = []
    heredoc_delim: str | None = None
    capturing_entrypoint = False
    seen_from = False

    for raw in txt.splitlines():
        if heredoc_delim is not None:
            if raw.strip() == heredoc_delim:
                heredoc_delim = None
                capturing_entrypoint = False
                continue
            if capturing_entrypoint:
                entrypoint_lines.append(raw)
            cleaned = _strip_shell_comment(raw)
            if cleaned:
                uncommented_lines.append(cleaned)
            continue

        stripped = raw.lstrip()
        if stripped.startswith("#"):
            continue

        m_hd = re.search(r"<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?", raw)
        if m_hd:
            heredoc_delim = m_hd.group(1)
            capturing_entrypoint = "forge-entrypoint.sh" in raw
            uncommented_lines.append(raw)
            continue

        code = _strip_shell_comment(raw)
        if not code:
            continue
        uncommented_lines.append(code)

        m_arg = re.match(r"\A\s*ARG\s+([A-Za-z_][A-Za-z0-9_]*)=(.+)\Z", code, re.I)
        if m_arg:
            k = m_arg.group(1)
            v = m_arg.group(2).strip().strip("\"'")
            if not seen_from:
                global_args[k] = v
            all_base_args.append((k, v))

        m_from = re.match(r"\A\s*FROM\s+(?:--platform=\S+\s+)?(\S+)", code, re.I)
        if m_from:
            seen_from = True
            raw_ref = m_from.group(1).strip()
            resolved_froms.append((raw_ref, _resolve_arg_ref(raw_ref, global_args)))

    active_txt = "\n".join(uncommented_lines)
    errors: list[str] = []

    if not resolved_froms:
        errors.append(f"{label} missing FROM instruction")
    for raw_ref, resolved in resolved_froms:
        if not _is_pinned_digest(resolved):
            errors.append(
                f"{label} FROM '{raw_ref}' (resolved '{resolved}') is not pinned to a non-zero @sha256:<64-hex> digest"
            )
    for arg_k, arg_v in all_base_args:
        if arg_k.upper().endswith("BASE_IMAGE") and not _is_pinned_digest(arg_v):
            errors.append(f"{label} ARG {arg_k}='{arg_v}' is not pinned to a non-zero @sha256:<64-hex> digest")

    required_tokens = [
        "USER 65532:65532",
        "ulimit -c 0",
        "umask 077",
        f"TF_BACKEND={backend}",
        "TF_ZERO_LOG=1",
        "HOME=/tmp/forge-scratch",
        'HOME="/tmp/forge-scratch"',
        "HF_HUB_DISABLE_TELEMETRY=1",
        "DO_NOT_TRACK=1",
        "RLIMIT_CORE=0",
        "--no-request-log",
        "--no-journal",
        "--no-saved-conversations",
        "--execution-witness",
        "chmod 0600",
        "chmod -R u+w",
        "env -i",
        "trap - EXIT INT TERM",
        "TENSORFOLD_SOCKET_WAIT_SEC",
        "SAFE_EXTRA_ARGS",
        "SOCKET_READY",
        '"confidential"',
        '"execution_witness"',
    ]
    if backend == "cuda":
        required_tokens.append("CUDA_CACHE_DISABLE=1")
        required_tokens.append("LD_LIBRARY_PATH")
    else:
        required_tokens.append("MESA_SHADER_CACHE_DISABLE")

    for required in required_tokens:
        if required not in active_txt:
            errors.append(f"{label} missing required hardening token: {required}")
    if "0.0.0.0" in active_txt:
        errors.append(f"{label} contains forbidden 0.0.0.0 bind")

    if entrypoint_lines:
        with open(out_ep, "w", encoding="utf-8") as fh:
            fh.write("\n".join(entrypoint_lines) + "\n")

    if errors:
        for err in errors:
            sys.stderr.write(f"[FAIL] {err}\n")
        return 1
    return 0


def cmd_mlx_launcher(args: list[str]) -> int:
    if len(args) != 1:
        sys.stderr.write("usage: audit_helpers.py mlx-launcher <script_path>\n")
        return 2
    with open(args[0], "r", encoding="utf-8") as fh:
        mlx_txt = fh.read()
    mlx_active = "\n".join(
        line for line in mlx_txt.splitlines() if not line.lstrip().startswith("#")
    )
    errors: list[str] = []
    for required in (
        "ulimit -c 0",
        "umask 077",
        'TF_BACKEND="mlx_tf"',
        'TF_ZERO_LOG="1"',
        'RLIMIT_CORE="0"',
        "tf-eco-governor",
        "effectiveMode",
        "stageState",
        "maxParallel",
        "ramCeilingMib",
        "ram_ceiling_mib == 0",
        "chmod 0600",
        "chmod -R u+w",
        "env -i",
        "trap - EXIT INT TERM",
        "--no-request-log",
        "--execution-witness",
        "SAFE_EXTRA_ARGS",
        "SOCKET_READY",
        "canonicalize_existing_bin",
        "verify_ram_backed_path",
        "found_ram",
    ):
        if required not in mlx_active:
            errors.append(f"mlx/start-forge-worker.sh missing required hardening token: {required}")

    if errors:
        for err in errors:
            sys.stderr.write(f"[FAIL] {err}\n")
        return 1
    return 0


# ---------------------------------------------------------------------------
# 3. Zero forbidden log keys verifier (whole-document JSON + NDJSON)
# ---------------------------------------------------------------------------
def _walk_log_obj(obj: Any, path_prefix: str, violations: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            norm = re.sub(r"[^a-z0-9]", "", str(k).lower())
            cur_path = f"{path_prefix}.{k}" if path_prefix else str(k)
            if norm in FORBIDDEN_LOG_KEYS:
                violations.append(f"forbidden log key '{cur_path}'")
            _walk_log_obj(v, cur_path, violations)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_log_obj(item, f"{path_prefix}[{i}]", violations)


def cmd_log_keys(args: list[str]) -> int:
    if len(args) != 1:
        sys.stderr.write("usage: audit_helpers.py log-keys <log_path>\n")
        return 2
    violations: list[str] = []
    with open(args[0], "r", encoding="utf-8") as fh:
        raw_text = fh.read()

    stripped = raw_text.strip()
    if stripped:
        parsed_whole = False
        doc: Any = None
        try:
            doc = json.loads(stripped)
            parsed_whole = True
        except Exception:
            parsed_whole = False

        if parsed_whole:
            if not isinstance(doc, (dict, list)):
                violations.append(
                    f"top-level JSON document must be an object or array (got {type(doc).__name__})"
                )
            else:
                _walk_log_obj(doc, "doc", violations)
        else:
            for lineno, raw in enumerate(raw_text.splitlines(), 1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except Exception as exc:
                    violations.append(f"line {lineno}: non-JSON structured log entry ({exc})")
                    continue
                if not isinstance(record, (dict, list)):
                    violations.append(
                        f"line {lineno}: JSON log entry must be an object or array (got {type(record).__name__})"
                    )
                    continue
                _walk_log_obj(record, f"line[{lineno}]", violations)

    if violations:
        for v in violations:
            sys.stderr.write(f"[FAIL] Forbidden log audit violation: {v}\n")
        return 1
    return 0


# ---------------------------------------------------------------------------
# 4. Unix socket permission, watch-dir snapshot/diff, and probe verifiers
# ---------------------------------------------------------------------------
def cmd_socket_perms(args: list[str]) -> int:
    if len(args) != 1:
        sys.stderr.write("usage: audit_helpers.py socket-perms <sock_path>\n")
        return 2
    sock_path = os.path.abspath(args[0])
    my_uid = os.getuid()
    st = os.lstat(sock_path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        sys.stderr.write("[FAIL] Target path is not a Unix socket\n")
        return 1
    if st.st_uid != my_uid:
        sys.stderr.write(f"[FAIL] Unix socket UID {st.st_uid} does not match current UID {my_uid}\n")
        return 1
    mode = stat.S_IMODE(st.st_mode)
    if mode != 0o600:
        sys.stderr.write(f"[FAIL] Unix socket mode {oct(mode)} must be exact 0o600\n")
        return 1

    parent = os.path.dirname(sock_path)
    pst = os.lstat(parent)
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        sys.stderr.write(f"[FAIL] Unix socket parent {parent} is not a real directory\n")
        return 1
    if pst.st_uid != my_uid:
        sys.stderr.write(f"[FAIL] Unix socket parent UID {pst.st_uid} does not match current UID {my_uid}\n")
        return 1
    pmode = stat.S_IMODE(pst.st_mode)
    if pmode != 0o700:
        sys.stderr.write(f"[FAIL] Unix socket parent dir mode {oct(pmode)} must be 0o700\n")
        return 1
    return 0


def _parse_watch_exclude(args: list[str]) -> tuple[str, list[str]]:
    excluded = ""
    rest = list(args)
    if len(rest) >= 2 and rest[0] == "--exclude":
        excluded = os.path.realpath(rest[1])
        rest = rest[2:]
    return excluded, rest


def _prune_excluded_dir(dirpath: str, dirnames: list[str], excluded_tmp: str) -> None:
    if not excluded_tmp:
        return
    kept: list[str] = []
    for dname in dirnames:
        dpath = os.path.join(dirpath, dname)
        try:
            dst = os.lstat(dpath)
        except OSError:
            kept.append(dname)
            continue
        if not stat.S_ISLNK(dst.st_mode) and os.path.realpath(dpath) == excluded_tmp:
            continue
        kept.append(dname)
    dirnames[:] = kept


def cmd_watch_snapshot(args: list[str]) -> int:
    excluded_tmp, pos = _parse_watch_exclude(args)
    if len(pos) < 2:
        sys.stderr.write("usage: audit_helpers.py watch-snapshot [--exclude <tmp_dir>] <out_path> <dir>...\n")
        return 2
    out_path, roots = pos[0], pos[1:]
    manifest: dict[str, dict[str, Any]] = {}
    for root in roots:
        trimmed = root.rstrip("/") or "/"
        try:
            rst = os.lstat(trimmed)
        except OSError:
            sys.stderr.write(f"[FAIL] --watch-dir is not an existing directory: {root}\n")
            return 1
        if stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
            sys.stderr.write(f"[FAIL] --watch-dir must be a real non-symlink directory: {root}\n")
            return 1
        abs_root = os.path.abspath(trimmed)
        root_real = os.path.realpath(abs_root)
        if excluded_tmp and (root_real == excluded_tmp or root_real.startswith(excluded_tmp + os.sep)):
            sys.stderr.write(f"[FAIL] --watch-dir cannot point to or inside verifier WORK_TMP: {root}\n")
            return 1
        for dp, dirnames, fns in os.walk(abs_root, followlinks=False):
            _prune_excluded_dir(dp, dirnames, excluded_tmp)
            manifest[dp] = {"type": "dir"}
            for dn in dirnames:
                sub = os.path.join(dp, dn)
                st = os.lstat(sub)
                if stat.S_ISLNK(st.st_mode):
                    manifest[sub] = {"type": "symlink", "target": os.readlink(sub)}
            for fn in fns:
                fp = os.path.join(dp, fn)
                st = os.lstat(fp)
                if stat.S_ISLNK(st.st_mode):
                    manifest[fp] = {"type": "symlink", "target": os.readlink(fp)}
                elif stat.S_ISREG(st.st_mode):
                    h = hashlib.sha256()
                    with open(fp, "rb") as fh:
                        for chunk in iter(lambda: fh.read(65536), b""):
                            h.update(chunk)
                    manifest[fp] = {"type": "file", "size": st.st_size, "sha256": h.hexdigest()}
                else:
                    manifest[fp] = {"type": "special", "mode": st.st_mode, "ino": st.st_ino}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)
    return 0


def cmd_watch_diff(args: list[str]) -> int:
    excluded_tmp, pos = _parse_watch_exclude(args)
    if len(pos) < 3:
        sys.stderr.write("usage: audit_helpers.py watch-diff [--exclude <tmp_dir>] <before_path> <canary_str> <dir>...\n")
        return 2
    before_path, canary_str, roots = pos[0], pos[1], pos[2:]
    with open(before_path, "r", encoding="utf-8") as fh:
        before = json.load(fh)
    canary = canary_str.encode("utf-8")
    after: dict[str, dict[str, Any]] = {}
    violations: list[str] = []

    for root in roots:
        trimmed = root.rstrip("/") or "/"
        try:
            rst = os.lstat(trimmed)
        except OSError:
            sys.stderr.write(f"[FAIL] --watch-dir missing after canary probe: {root}\n")
            return 1
        if stat.S_ISLNK(rst.st_mode) or not stat.S_ISDIR(rst.st_mode):
            sys.stderr.write(f"[FAIL] --watch-dir became symlink or non-directory: {root}\n")
            return 1
        abs_root = os.path.abspath(trimmed)
        root_real = os.path.realpath(abs_root)
        if excluded_tmp and (root_real == excluded_tmp or root_real.startswith(excluded_tmp + os.sep)):
            sys.stderr.write(f"[FAIL] --watch-dir cannot point to or inside verifier WORK_TMP: {root}\n")
            return 1
        for dp, dirnames, fns in os.walk(abs_root, followlinks=False):
            _prune_excluded_dir(dp, dirnames, excluded_tmp)
            after[dp] = {"type": "dir"}
            for dn in dirnames:
                sub = os.path.join(dp, dn)
                st = os.lstat(sub)
                if stat.S_ISLNK(st.st_mode):
                    target = os.readlink(sub)
                    after[sub] = {"type": "symlink", "target": target}
                    if canary_str in target:
                        violations.append(f"CANARY LEAK in symlink target {sub}")
            for fn in fns:
                fp = os.path.join(dp, fn)
                st = os.lstat(fp)
                if stat.S_ISLNK(st.st_mode):
                    target = os.readlink(fp)
                    after[fp] = {"type": "symlink", "target": target}
                    if canary_str in target:
                        violations.append(f"CANARY LEAK in symlink target {fp}")
                elif stat.S_ISREG(st.st_mode):
                    h = hashlib.sha256()
                    leaked = False
                    overlap = b""
                    tail = max(len(canary) - 1, 0)
                    with open(fp, "rb") as fh:
                        for chunk in iter(lambda: fh.read(65536), b""):
                            h.update(chunk)
                            buf = overlap + chunk
                            if canary in buf:
                                leaked = True
                            overlap = buf[-tail:] if tail else b""
                    if leaked:
                        violations.append(f"CANARY LEAK in {fp}")
                    after[fp] = {"type": "file", "size": st.st_size, "sha256": h.hexdigest()}
                else:
                    after[fp] = {"type": "special", "mode": st.st_mode, "ino": st.st_ino}

    for path_k, cur in after.items():
        if path_k not in before:
            violations.append(f"new {cur['type']} created in watched dir: {path_k}")
        elif before[path_k] != cur:
            violations.append(f"entry modified in watched dir: {path_k} ({before[path_k]} -> {cur})")

    for path_k, prev in before.items():
        if path_k not in after:
            violations.append(f"{prev['type']} deleted from watched dir: {path_k}")

    if violations:
        for v in violations:
            sys.stderr.write(f"[FAIL] {v}\n")
        return 1
    return 0


def cmd_probe_body(args: list[str]) -> int:
    if len(args) != 2:
        sys.stderr.write("usage: audit_helpers.py probe-body <canary_nonce> <model>\n")
        return 2
    print(
        json.dumps(
            {
                "model": args[1],
                "messages": [{"role": "user", "content": f"Forge canary probe: {args[0]}"}],
                "max_tokens": 4,
                "temperature": 0,
            }
        )
    )
    return 0


def cmd_probe_verify(args: list[str]) -> int:
    if len(args) != 4:
        sys.stderr.write("usage: audit_helpers.py probe-verify <cap> <wit_before> <probe> <wit_after>\n")
        return 2
    with open(args[0], "r", encoding="utf-8") as fh:
        cap = json.load(fh)
    with open(args[1], "r", encoding="utf-8") as fh:
        wit_before = json.load(fh)
    with open(args[2], "r", encoding="utf-8") as fh:
        probe = json.load(fh)
    with open(args[3], "r", encoding="utf-8") as fh:
        wit_after = json.load(fh)

    if cap.get("backend") not in {"mlx_tf", "cuda", "vulkan_tf"}:
        sys.stderr.write(f"[FAIL] Invalid backend in /v1/capabilities: {cap.get('backend')!r}\n")
        return 1
    if cap.get("confidential") is not True or cap.get("execution_witness") is not True:
        sys.stderr.write("[FAIL] /v1/capabilities must advertise confidential=true and execution_witness=true\n")
        return 1
    if not isinstance(probe, dict) or not isinstance(probe.get("choices"), list) or len(probe["choices"]) == 0:
        sys.stderr.write("[FAIL] /v1/chat/completions probe response missing non-empty choices array\n")
        return 1

    digests: dict[str, str] = {}
    for label, wit in (("pre-canary", wit_before), ("post-canary", wit_after)):
        if wit.get("confidential") is not True:
            sys.stderr.write(f"[FAIL] /v1/execution/witness ({label}) reported confidential != true\n")
            return 1
        if wit.get("files_changed") is not False:
            sys.stderr.write(f"[FAIL] /v1/execution/witness ({label}) reported files_changed != false\n")
            return 1
        digest = str(wit.get("witness") or wit.get("witness_digest") or wit.get("digest") or "")
        if not re.match(r"\A[0-9a-fA-F]{64}\Z", digest) or re.match(r"\A0{64}\Z", digest):
            sys.stderr.write(f"[FAIL] /v1/execution/witness ({label}) missing valid non-zero 64-hex witness digest\n")
            return 1
        digests[label] = digest.lower()

    if digests["pre-canary"] != digests["post-canary"]:
        sys.stderr.write(
            f"[FAIL] /v1/execution/witness digest changed across canary probe ({digests['pre-canary']} != {digests['post-canary']})\n"
        )
        return 1
    return 0


# ---------------------------------------------------------------------------
# 5. antseed-forge preflight validators
# ---------------------------------------------------------------------------
def cmd_preflight_pkg(args: list[str]) -> int:
    if len(args) != 1:
        sys.stderr.write("usage: audit_helpers.py preflight-pkg <pkg_json>\n")
        return 2
    with open(args[0], "r", encoding="utf-8") as fh:
        pkg = json.load(fh)
    bin_map = pkg.get("bin") or {}
    if "antseed-forge" not in bin_map:
        sys.stderr.write("[FAIL] packages/forge/package.json missing bin.antseed-forge entry\n")
        return 1
    return 0


def cmd_preflight_schema(args: list[str]) -> int:
    if len(args) != 1:
        sys.stderr.write("usage: audit_helpers.py preflight-schema <out_file>\n")
        return 2
    with open(args[0], "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("cli") != "antseed-forge":
        sys.stderr.write(f"[FAIL] unexpected preflight cli field: {doc.get('cli')!r}\n")
        return 1
    return 0


def cmd_preflight_invariants(args: list[str]) -> int:
    if len(args) != 1:
        sys.stderr.write("usage: audit_helpers.py preflight-invariants <iso_home>\n")
        return 2
    soft_core, _ = resource.getrlimit(resource.RLIMIT_CORE)
    if soft_core != 0:
        sys.stderr.write(f"[FAIL] RLIMIT_CORE soft limit must be 0 (got {soft_core})\n")
        return 1
    if os.path.exists(os.path.join(args[0], ".antseed")):
        sys.stderr.write("[FAIL] Isolated preflight unexpectedly created ~/.antseed state\n")
        return 1
    return 0


# ---------------------------------------------------------------------------
# 6. Mock Unix-socket HTTP worker for self-tests
# ---------------------------------------------------------------------------
def cmd_mock_unix_worker(args: list[str]) -> int:
    if len(args) != 3:
        sys.stderr.write("usage: audit_helpers.py mock-unix-worker <sock_path> <ready_file> <watch_dir>\n")
        return 2
    sock_path, ready_file, watch_dir = args
    witness = hashlib.sha256(b"forge-selftest-witness-v1").hexdigest()
    drifted_witness = hashlib.sha256(b"forge-selftest-witness-drifted").hexdigest()
    state = {
        "next_dirty": False,
        "next_drift": False,
        "next_unconf": False,
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *log_args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/capabilities":
                self._send_json(
                    200,
                    {
                        "backend": "cuda",
                        "confidential": True,
                        "execution_witness": True,
                        "zero_log": True,
                    },
                )
            elif self.path == "/v1/execution/witness":
                dirty = state["next_dirty"]
                drift = state["next_drift"]
                unconf = state["next_unconf"]
                state["next_dirty"] = False
                state["next_drift"] = False
                state["next_unconf"] = False
                self._send_json(
                    200,
                    {
                        "schema": 1,
                        "confidential": not unconf,
                        "files_changed": dirty,
                        "witness": drifted_witness if drift else witness,
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length)
                if self.headers.get("X-Selftest-Leak") == "1":
                    leak_path = os.path.join(watch_dir, "leaked.log")
                    with open(leak_path, "wb") as fh:
                        fh.write(raw)
                    os.chmod(leak_path, 0o600)
                if self.headers.get("X-Selftest-Witness-Dirty") == "1":
                    state["next_dirty"] = True
                if self.headers.get("X-Selftest-Witness-Drift") == "1":
                    state["next_drift"] = True
                if self.headers.get("X-Selftest-Witness-Unconf") == "1":
                    state["next_unconf"] = True
                self._send_json(
                    200,
                    {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]},
                )
            else:
                self._send_json(404, {"error": "not_found"})

    class UnixHTTPServer(socketserver.UnixStreamServer):
        def get_request(self) -> tuple[Any, tuple[str, int]]:
            req, _ = super().get_request()
            return req, ("local", 0)

    try:
        os.unlink(sock_path)
    except FileNotFoundError:
        pass

    server = UnixHTTPServer(sock_path, Handler)
    os.chmod(sock_path, 0o600)
    with open(ready_file, "w", encoding="utf-8") as fh:
        fh.write("ready")
    os.chmod(ready_file, 0o600)

    def _stop(_signum: int, _frame: Any) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
        try:
            os.unlink(sock_path)
        except FileNotFoundError:
            pass
    return 0


COMMANDS = {
    "compose": cmd_compose,
    "dockerfile": cmd_dockerfile,
    "mlx-launcher": cmd_mlx_launcher,
    "log-keys": cmd_log_keys,
    "socket-perms": cmd_socket_perms,
    "watch-snapshot": cmd_watch_snapshot,
    "watch-diff": cmd_watch_diff,
    "probe-body": cmd_probe_body,
    "probe-verify": cmd_probe_verify,
    "preflight-pkg": cmd_preflight_pkg,
    "preflight-schema": cmd_preflight_schema,
    "preflight-invariants": cmd_preflight_invariants,
    "mock-unix-worker": cmd_mock_unix_worker,
}


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in COMMANDS:
        sys.stderr.write(f"usage: audit_helpers.py <{'|'.join(sorted(COMMANDS))}> [args...]\n")
        return 2
    return COMMANDS[argv[1]](argv[2:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
