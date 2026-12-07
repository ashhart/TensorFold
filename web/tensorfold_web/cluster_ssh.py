"""SSH peer discovery, bootstrap, and TB5 model weight sync for Cluster Studio."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from .cluster_plan import resolve_worker_model_path
from .cluster_telemetry import collect_local_telemetry
from .cluster_tls import issue_worker_cert


def _file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _remote_file_sha256(ssh_cmd: list[str], remote_rel: str) -> str | None:
    """Compute SHA-256 hex digest of a file under remote $HOME, or None if missing."""
    py = (
        f"import hashlib,pathlib; p=pathlib.Path.home()/{remote_rel!r}; "
        "h=hashlib.sha256(); "
        "f=p.open('rb') if p.is_file() else None; "
        "[h.update(c) for c in iter(lambda: f.read(4194304), b'')] if f else None; "
        "f.close() if f else None; "
        "print(h.hexdigest() if f else '')"
    )
    res = subprocess.run(
        ssh_cmd + [f"/usr/bin/python3 -c {shlex.quote(py)}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    digest = res.stdout.strip().lower()
    return digest if res.returncode == 0 and len(digest) == 64 else None

SLAVE_SYNC_FILES: tuple[str, ...] = (
    "__init__.py",
    "cluster_rank.py",
    "cluster_telemetry.py",
    "slave.py",
)


def _push_remote_file(ssh_cmd: list[str], remote_rel: str, payload: bytes, mode: str) -> None:
    """Atomically write bytes to a remote path under $HOME via SSH stdin without leaking secrets in argv."""
    remote_expr = f'"$HOME/{remote_rel}"'
    tmp_expr = f'"$HOME/{remote_rel}.tmp"'
    cmd = ssh_cmd + [f"umask 077 && cat > {tmp_expr} && chmod {mode} {tmp_expr} && mv -f {tmp_expr} {remote_expr}"]
    res = subprocess.run(cmd, input=payload, capture_output=True, timeout=15, check=False)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or b"ssh write failed").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"failed writing remote ~/{remote_rel}: {err[:200]}")


def _ssh_base(host: str, user: str | None = None, port: int = 22, key_path: str | None = None) -> list[str]:
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
        "-o", "StrictHostKeyChecking=yes",
    ]
    if port and port != 22:
        cmd.extend(["-p", str(port)])
    if key_path:
        cmd.extend(["-i", os.path.expanduser(key_path), "-o", "IdentitiesOnly=yes"])
    target = f"{user}@{host}" if user and "@" not in host else host
    cmd.append(target)
    return cmd


def discover_peers(studio, *, probe_hosts: list[str] | None = None) -> list[dict[str, Any]]:
    """List candidate slave peers passively from local TB5 /30 links and ~/.ssh/config; probe only selected hosts."""
    local = collect_local_telemetry(studio.master_rank, role="master")
    existing_hosts = {n.get("ssh_host") for n in studio._data["nodes"]}
    existing_urls = {n.get("slave_url") for n in studio._data["nodes"]}
    candidates: dict[str, dict[str, Any]] = {}

    # 1. Local TB5 /30 peer IPs (10.10.x.1 <-> 10.10.x.2)
    for port in local.get("rdma") or []:
        pip = port.get("peer_ip")
        if not pip:
            continue
        candidates[pip] = {
            "host": pip,
            "ssh_host": pip,
            "name": f"tb5-{port['iface']}",
            "source": f"Thunderbolt 5 ({port['device']} · {port['subnet']})",
            "tb5_iface": port["iface"],
            "tb5_device": port["device"],
            "already_added": pip in existing_hosts or any(pip in (u or "") for u in existing_urls),
            "probed": False,
            "slave_running": False,
            "ssh_reachable": False,
            "chip": None,
            "ram_gb": None,
            "probe_error": None,
        }

    # 2. ~/.ssh/config host aliases (listed passively without connecting until user explicitly probes them)
    ssh_cfg = Path.home() / ".ssh" / "config"
    if ssh_cfg.is_file():
        cur_alias: str | None = None
        cur_hostname: str | None = None
        cur_user: str | None = None
        cur_key: str | None = None

        def flush() -> None:
            if not cur_alias or "*" in cur_alias or cur_alias == local["hostname"]:
                return
            target_ip = cur_hostname or cur_alias
            # Merge with TB5 candidate if same IP!
            if target_ip in candidates:
                candidates[target_ip]["name"] = cur_alias
                candidates[target_ip]["ssh_host"] = cur_alias
                if cur_user:
                    candidates[target_ip]["ssh_user"] = cur_user
                if cur_key:
                    candidates[target_ip]["ssh_key"] = cur_key
                candidates[target_ip]["already_added"] = (
                    cur_alias in existing_hosts or target_ip in existing_hosts or candidates[target_ip]["already_added"]
                )
            else:
                candidates[cur_alias] = {
                    "host": target_ip,
                    "ssh_host": cur_alias,
                    "ssh_user": cur_user,
                    "ssh_key": cur_key,
                    "name": cur_alias,
                    "source": "~/.ssh/config",
                    "already_added": cur_alias in existing_hosts or target_ip in existing_hosts,
                    "probed": False,
                    "slave_running": False,
                    "ssh_reachable": False,
                    "chip": None,
                    "ram_gb": None,
                    "probe_error": None,
                }

        for line in ssh_cfg.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split(None, 1)
            if len(parts) < 2:
                continue
            k, v = parts[0].lower(), parts[1].strip()
            if k == "host":
                flush()
                cur_alias = v.split()[0]
                cur_hostname = None
                cur_user = None
                cur_key = None
            elif k == "hostname":
                cur_hostname = v
            elif k == "user":
                cur_user = v
            elif k == "identityfile":
                cur_key = v
        flush()

    items = list(candidates.values())
    if not items:
        return []
    wanted = {str(h).strip() for h in (probe_hosts or []) if str(h).strip()}
    if not wanted:
        items.sort(key=lambda x: x["name"])
        return items

    def probe_cand(c: dict[str, Any]) -> dict[str, Any]:
        if c["ssh_host"] not in wanted and c["host"] not in wanted:
            return c
        c["probed"] = True
        try:
            r = httpx.get(
                f"https://{c['host']}:8091/api/slave/health",
                timeout=0.6,
                verify=studio._tls_verify(),
                trust_env=False,
            )
            if r.status_code == 200:
                c["slave_running"] = True
        except httpx.HTTPError:
            pass
        cmd = _ssh_base(c["ssh_host"], c.get("ssh_user"), 22, c.get("ssh_key")) + [
            "hostname; sysctl -n machdep.cpu.brand_string hw.memsize 2>/dev/null || true"
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0, check=False)
            if res.returncode == 0:
                lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
                c["ssh_reachable"] = True
                if lines:
                    c["hostname"] = lines[0].split(".")[0]
                    if c["name"].startswith("tb5-"):
                        c["name"] = c["hostname"]
                if len(lines) >= 2:
                    c["chip"] = lines[1]
                if len(lines) >= 3 and lines[2].isdigit():
                    c["ram_gb"] = round(int(lines[2]) / (1024**3))
            else:
                err = (res.stderr or res.stdout or "SSH check failed").strip()
                c["probe_error"] = err[:160]
        except (OSError, subprocess.SubprocessError) as exc:
            c["probe_error"] = str(exc)[:160]
        return c

    with ThreadPoolExecutor(max_workers=min(8, len(items))) as ex:
        results = list(ex.map(probe_cand, items))
    results.sort(key=lambda x: (not x["ssh_reachable"], not x["probed"], x["name"]))
    return results


def test_ssh(studio, host: str, user: str | None = None, port: int = 22, key_path: str | None = None) -> dict[str, Any]:
    script = (
        "echo HOST=$(hostname -s); "
        "echo CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m); "
        "echo RAM=$(sysctl -n hw.memsize 2>/dev/null || echo 0); "
        "echo GPU=$(ioreg -r -d 1 -c IOAccelerator 2>/dev/null | grep -o '\"gpu-core-count\" = [0-9]*' | head -n1 | awk '{print $3}'); "
        "echo RDMA=$(ibv_devinfo -l 2>/dev/null | tail -n +2 | tr -d ' ' | paste -sd, -); "
        "echo NATIVE=$(test -x ~/bin/tensorfold-native && echo yes || echo no); "
        "echo MCDMA=$(test -f ~/lib/libmcdma-fabric.dylib && echo yes || echo no); "
        "echo PY=$(which python3 2>/dev/null || echo '')"
    )
    cmd = _ssh_base(host, user, port, key_path) + [script]
    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=8.0, check=False)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "SSH connection timed out (8s)"}
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "SSH failed").strip()
        return {"ok": False, "latency_ms": ms, "error": err[:300]}
    kv: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    ram_bytes = int(kv["RAM"]) if kv.get("RAM", "").isdigit() else 0
    return {
        "ok": True,
        "latency_ms": ms,
        "hostname": kv.get("HOST") or host,
        "chip": kv.get("CHIP") or "Unknown",
        "ram_bytes": ram_bytes,
        "ram_gb": round(ram_bytes / (1024**3)) if ram_bytes else None,
        "gpu_cores": int(kv["GPU"]) if kv.get("GPU", "").isdigit() else None,
        "rdma_devices": [x for x in (kv.get("RDMA") or "").split(",") if x],
        "has_native": kv.get("NATIVE") == "yes",
        "has_mcdma": kv.get("MCDMA") == "yes",
        "python": kv.get("PY") or None,
    }


def bootstrap_slave(studio,
    *,
    host: str,
    user: str | None = None,
    port: int = 22,
    key_path: str | None = None,
    name: str | None = None,
    slave_port: int = 8091,
    slave_host: str | None = None,
) -> dict[str, Any]:
    """1-click SSH bootstrap: sync binaries + web package, start `tensorfold-web --slave`, verify & register."""
    probe = studio.test_ssh(host, user, port, key_path)
    if not probe.get("ok"):
        raise RuntimeError(f"SSH check failed for {host}: {probe.get('error')}")

    ssh_cmd = _ssh_base(host, user, port, key_path)
    target = ssh_cmd[-1]
    scp_opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=yes"]
    if port and port != 22:
        scp_opts.extend(["-P", str(port)])
    if key_path:
        scp_opts.extend(["-i", os.path.expanduser(key_path), "-o", "IdentitiesOnly=yes"])

    slave_port = int(slave_port)
    if not (1 <= slave_port <= 65535):
        raise ValueError(f"invalid slave_port: {slave_port}")

    # 1. Ensure remote directories exist with restricted permissions for secrets/TLS keys
    subprocess.run(
        ssh_cmd + ["mkdir -p ~/bin ~/lib ~/.config/tensorfold ~/.config/tensorfold/tls && chmod 700 ~/.config/tensorfold ~/.config/tensorfold/tls"],
        check=True,
        timeout=10,
    )

    # 2. Sync native engine + MCDMA dylib/tools by verified SHA-256 content identity (not just file length)
    home = Path.home()
    sync_pairs = [
        (home / "bin" / "tensorfold-native", "bin/tensorfold-native"),
        (home / "lib" / "libmcdma-fabric.dylib", "lib/libmcdma-fabric.dylib"),
        (home / "bin" / "fabric-check", "bin/fabric-check"),
        (home / "bin" / "mesh-check", "bin/mesh-check"),
    ]
    for src, rel_dst in sync_pairs:
        if src.is_file():
            local_sha = _file_sha256(src)
            remote_sha = _remote_file_sha256(ssh_cmd, rel_dst)
            if remote_sha != local_sha:
                dst = f"~/{rel_dst}"
                subprocess.run(["scp", "-q", *scp_opts, str(src), f"{target}:{dst}"], check=True, timeout=60)
                if rel_dst.startswith("bin/"):
                    subprocess.run(ssh_cmd + [f"chmod +x {dst}"], check=False, timeout=5)
                verified_sha = _remote_file_sha256(ssh_cmd, rel_dst)
                if verified_sha != local_sha:
                    raise RuntimeError(f"content hash mismatch after syncing {rel_dst} to {host}")

    # 3. Sync lightweight zero-dependency slave files (works on stock Python 3.9+ with ZERO pip packages!)
    pkg_dir = Path(__file__).resolve().parent
    subprocess.run(ssh_cmd + ["mkdir -p ~/cluster/web_src/tensorfold_web"], check=True, timeout=6)
    for pyfile in SLAVE_SYNC_FILES:
        p = pkg_dir / pyfile
        if not p.is_file():
            raise FileNotFoundError(f"required slave module missing from package: {pyfile}")
        subprocess.run(["scp", "-q", *scp_opts, str(p), f"{target}:~/cluster/web_src/tensorfold_web/{pyfile}"], check=True, timeout=20)

    # Resolve reachable IP/hostname for HTTPS calls from Master to Slave before issuing leaf TLS cert
    connect_host = slave_host
    if not connect_host:
        # Resolve via ssh -G hostname so aliases like `node-2` resolve to their TB5 IP `10.10.12.2`!
        g = subprocess.run(["ssh", "-G", host], capture_output=True, text=True, timeout=4, check=False)
        m_hn = re.search(r"^hostname\s+(\S+)", g.stdout, re.MULTILINE)
        connect_host = m_hn.group(1) if m_hn else host

    # 4. Issue per-worker CA-signed TLS cert/key and unique per-node secret token (written 0600 via SSH stdin)
    cert_hosts = [h for h in (connect_host, host, probe.get("hostname")) if h]
    tls_cert_path, tls_key_path = issue_worker_cert(studio.tls_dir, f"{connect_host}-{slave_port}", cert_hosts)
    node_token = secrets.token_hex(24)
    token_rel = f".config/tensorfold/slave-{slave_port}.token"
    cert_rel = f".config/tensorfold/tls/slave-{slave_port}.crt"
    key_rel = f".config/tensorfold/tls/slave-{slave_port}.key"
    _push_remote_file(ssh_cmd, token_rel, f"{node_token}\n".encode(), "600")
    _push_remote_file(ssh_cmd, cert_rel, tls_cert_path.read_bytes(), "644")
    _push_remote_file(ssh_cmd, key_rel, tls_key_path.read_bytes(), "600")

    # 5. Restart zero-dependency slave daemon over TLS using --token-file (never passing secret on argv)
    launch_script = (
        f"pkill -f 'tensorfold_web\\.slave.*--port {slave_port}' 2>/dev/null || true; "
        f"pkill -f 'tensorfold_web\\.cli.*--slave.*--port {slave_port}' 2>/dev/null || true; "
        f"sleep 0.3; "
        f"PYTHONPATH=\"$HOME/cluster/web_src\" nohup /usr/bin/python3 -m tensorfold_web.slave "
        f"--host 0.0.0.0 --port {slave_port} "
        f"--token-file \"$HOME/{token_rel}\" "
        f"--tls-cert \"$HOME/{cert_rel}\" "
        f"--tls-key \"$HOME/{key_rel}\" "
        f"> \"$HOME/.config/tensorfold/slave-{slave_port}.log\" 2>&1 < /dev/null &"
    )
    subprocess.run(ssh_cmd + [launch_script], check=True, timeout=15)

    shown_host = f"[{connect_host}]" if ":" in connect_host and not connect_host.startswith("[") else connect_host
    slave_url = f"https://{shown_host}:{slave_port}"

    # 6. Wait up to 10s for TLS slave telemetry to come online
    tele = None
    last_err = "slave did not respond"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            r = studio._slave_request("GET", slave_url, "/api/slave/telemetry", token=node_token, timeout=1.5)
            if r.status_code == 200:
                tele = r.json()
                break
            last_err = f"HTTP {r.status_code}"
        except (httpx.HTTPError, ValueError) as exc:
            last_err = str(exc)
        time.sleep(0.5)

    if tele is None:
        log_tail = subprocess.run(
            ssh_cmd + [f"tail -n 20 ~/.config/tensorfold/slave-{slave_port}.log 2>/dev/null || true"],
            capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip()
        raise RuntimeError(f"Slave started on {host} but telemetry failed ({last_err}). Log:\n{log_tail}")

    node_name = name or probe.get("hostname") or host
    node_rec = studio.register_node(
        name=node_name,
        slave_url=slave_url,
        ssh_host=host,
        ssh_user=user,
        ssh_port=port,
        ssh_key=key_path,
        slave_port=slave_port,
        token=node_token,
    )
    return {"node": node_rec, "telemetry": tele}


def sync_model_to_slaves(studio, model_path: str, node_ids: list[str] | None = None) -> dict[str, Any]:
    """Fan out model safetensors from Master to Slaves in parallel over their direct TB5 links."""
    src = Path(model_path)
    if not src.is_dir():
        raise ValueError(f"Model directory not found on Master: {model_path}")
    st = studio.state()
    slaves = [n for n in st["nodes"] if n["role"] == "slave" and n["online"]]
    if node_ids:
        slaves = [n for n in slaves if n["id"] in node_ids]
    if not slaves:
        raise ValueError("No online slave nodes selected to sync")

    with studio._lock:
        reg_map = {n["id"]: n for n in studio._data["nodes"]}

    started: dict[str, Any] = {}
    for sl in slaves:
        nid = sl["id"]
        if studio._sync_jobs.get(nid, {}).get("state") == "running":
            started[nid] = studio._sync_jobs[nid]
            continue
        rn = reg_map.get(nid, {})
        ssh_host = rn.get("ssh_host") or sl["hostname"]
        ssh_user = rn.get("ssh_user")
        ssh_port = int(rn.get("ssh_port") or 22)
        ssh_key = rn.get("ssh_key")
        worker_dst = resolve_worker_model_path(sl, str(src))
        job = {
            "node_id": nid,
            "name": sl["name"],
            "model": src.name,
            "remote_path": worker_dst,
            "verified_sha256": False,
            "state": "running",
            "pct": 0.0,
            "rate": "",
            "started_at": time.time(),
            "error": None,
        }
        studio._sync_jobs[nid] = job
        started[nid] = job

        def run_sync(
            j: dict[str, Any], host: str, user: str | None, port: int, key: str | None, dst_spec: str
        ) -> None:
            try:
                ssh_e = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-T", "-c", "aes128-gcm@openssh.com"]
                if port != 22:
                    ssh_e.extend(["-p", str(port)])
                if key:
                    ssh_e.extend(["-i", os.path.expanduser(key), "-o", "IdentitiesOnly=yes"])
                target = f"{user}@{host}" if user and "@" not in host else host
                # Resolve worker-specific model path (~ expands to remote user's $HOME) and hash existing files
                chk_py = (
                    f"import hashlib,json,os,pathlib\np=pathlib.Path(os.path.expanduser({dst_spec!r}))\n"
                    "p.mkdir(parents=True, exist_ok=True)\nout={}\n"
                    "for f in sorted(p.iterdir()):\n"
                    "  if f.is_file() and not f.name.endswith('.syncing'):\n"
                    "    h=hashlib.sha256()\n"
                    "    with f.open('rb') as fh:\n"
                    "      for c in iter(lambda: fh.read(4194304), b''): h.update(c)\n"
                    "    out[f.name]={'size': f.stat().st_size, 'sha256': h.hexdigest()}\n"
                    "print(json.dumps({'dir': str(p), 'files': out}))"
                )
                rmap_res = subprocess.run(
                    [*ssh_e, target, f"/usr/bin/python3 -c {shlex.quote(chk_py)}"],
                    capture_output=True, text=True, timeout=600, check=False,
                )
                if rmap_res.returncode != 0 or not rmap_res.stdout.strip():
                    err = (rmap_res.stderr or rmap_res.stdout or "remote inspect failed").strip()
                    raise RuntimeError(f"failed inspecting worker model dir {dst_spec}: {err[:200]}")
                rinfo = json.loads(rmap_res.stdout)
                remote_dir = str(rinfo["dir"])
                rfiles = rinfo.get("files") or {}
                j["remote_path"] = remote_dir
                local_files = sorted(
                    f for f in src.iterdir()
                    if f.is_file() and not f.name.endswith(".part") and f.name != ".download_status.json"
                )
                local_meta = {f.name: (f.stat().st_size, _file_sha256(f)) for f in local_files}
                todo = [
                    f for f in local_files
                    if (rfiles.get(f.name) or {}).get("size") != local_meta[f.name][0]
                    or (rfiles.get(f.name) or {}).get("sha256") != local_meta[f.name][1]
                ]
                total_bytes = sum(local_meta[f.name][0] for f in todo)
                if not todo:
                    j["state"] = "done"
                    j["verified_sha256"] = True
                    j["pct"] = 100.0
                    j["rate"] = "up to date (sha256 verified)"
                    j["finished_at"] = time.time()
                    return
                done_bytes = 0
                lock_b = threading.Lock()
                t0 = time.perf_counter()

                def push_file(fp: Path) -> None:
                    nonlocal done_bytes
                    expected_sz, expected_sha = local_meta[fp.name]
                    tmp_r = f"{remote_dir.rstrip('/')}/{fp.name}.syncing"
                    dst_r = f"{remote_dir.rstrip('/')}/{fp.name}"
                    recv_py = (
                        f"import hashlib,os,sys; tmp={tmp_r!r}; dst={dst_r!r}; h=hashlib.sha256(); n=0\n"
                        "with open(tmp, 'wb') as out:\n"
                        "  while True:\n"
                        "    c = sys.stdin.buffer.read(4194304)\n"
                        "    if not c: break\n"
                        "    out.write(c); h.update(c); n += len(c)\n"
                        f"if n != {expected_sz} or h.hexdigest() != {expected_sha!r}:\n"
                        "  os.unlink(tmp); sys.exit(2)\n"
                        "os.replace(tmp, dst)\n"
                    )
                    with fp.open("rb") as fin:
                        res = subprocess.run(
                            [*ssh_e, target, f"/usr/bin/python3 -c {shlex.quote(recv_py)}"],
                            stdin=fin, capture_output=True, check=False,
                        )
                    if res.returncode != 0:
                        raise RuntimeError(f"verified transfer failed for {fp.name} (rc={res.returncode})")
                    with lock_b:
                        done_bytes += expected_sz
                        dt = max(0.05, time.perf_counter() - t0)
                        mb_s = (done_bytes / (1024 * 1024)) / dt
                        j["pct"] = round(min(100.0, (done_bytes / max(1, total_bytes)) * 100.0), 1)
                        j["rate"] = f"{mb_s / 1024.0:.2f} GB/s" if mb_s >= 1024 else f"{mb_s:.0f} MB/s"

                with ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [ex.submit(push_file, fp) for fp in todo]
                    for fut in futs:
                        fut.result()
                j["state"] = "done"
                j["verified_sha256"] = True
                j["pct"] = 100.0
            except Exception as exc:  # noqa: BLE001
                j["state"] = "failed"
                j["error"] = str(exc)[:200]
            j["finished_at"] = time.time()

        threading.Thread(
            target=run_sync,
            args=(job, ssh_host, ssh_user, ssh_port, ssh_key, worker_dst),
            name=f"sync-{sl['name']}",
            daemon=True,
        ).start()
    return {"jobs": started}
