#!/usr/bin/env python3
"""Preflight diagnostics for DGX Spark (sm_121) and Blackwell (sm_120) ConnectX-7 RoCE serving."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
from typing import Callable

MAX_TF_ROCE_HCAS = 2
JUMBO_MTU_MIN = 4200
STD_MTU_MIN = 1500
DEFAULT_MASTER_PORT = 29583
DEFAULT_HTTP_PORT = 8080
DEFAULT_MODEL = "nvidia/GLM-5.3-Flash-FP4-Local"

CommandRunner = Callable[[list[str]], tuple[int, str, str]]


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    compute_cap: str
    memory_mib: int
    arch: str


@dataclass(frozen=True)
class NetDevInfo:
    name: str
    operstate: str
    mtu: int
    ipv4_addrs: tuple[str, ...]


@dataclass(frozen=True)
class HcaPortInfo:
    hca: str
    port: int
    state: str
    phys_state: str
    link_layer: str
    rate: str
    gid_index: int | None
    gid_ipv4: str | None
    subnet_24: str | None
    netdev: str | None
    ibv_mtu: int | None


@dataclass(frozen=True)
class CheckResult:
    id: str
    severity: str
    summary: str
    detail: str
    fix: str = ""


def _default_run(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _classify_arch(name: str, compute_cap: str) -> str:
    low, cap = name.lower(), compute_cap.strip()
    if re.fullmatch(r"\d+\.\d+", cap):
        major, minor = cap.split(".")
        return f"sm_{major}{minor}"
    if "gb10" in low or "dgx spark" in low:
        return "sm_121"
    if "5090" in low or "blackwell" in low:
        return "sm_120"
    return "unknown"


def parse_nvidia_smi(output: str) -> list[GpuInfo]:
    gpus: list[GpuInfo] = []
    for raw in output.splitlines():
        parts = [p.strip() for p in raw.strip().split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        mem_m = re.search(r"\d+", parts[3])
        mem_mib = int(mem_m.group(0)) if mem_m else 0
        gpus.append(GpuInfo(int(parts[0]), parts[1], parts[2], mem_mib, _classify_arch(parts[1], parts[2])))
    return gpus


def parse_gid_ipv4(gid_text: str) -> str | None:
    try:
        v4 = ipaddress.IPv6Address(gid_text.strip()).ipv4_mapped
    except ValueError:
        return None
    return str(v4) if (v4 is not None and not v4.is_unspecified) else None


def parse_ibv_devinfo(output: str) -> dict[tuple[str, int], dict[str, str | int]]:
    info: dict[tuple[str, int], dict[str, str | int]] = {}
    cur_hca: str | None = None
    cur_port: int | None = None
    for raw in output.splitlines():
        line = raw.strip()
        if line.startswith("hca_id:"):
            cur_hca, cur_port = line.split(":", 1)[1].strip(), None
        elif line.startswith("port:") and cur_hca:
            m = re.search(r"\d+", line.split(":", 1)[1])
            cur_port = int(m.group(0)) if m else None
            if cur_port is not None:
                info.setdefault((cur_hca, cur_port), {})
        elif cur_hca and cur_port is not None and ":" in line:
            key, val = (s.strip() for s in line.split(":", 1))
            entry = info[(cur_hca, cur_port)]
            if key in ("state", "link_layer"):
                entry[key] = val
            elif key == "active_mtu" and (m := re.search(r"\d+", val)):
                entry["active_mtu"] = int(m.group(0))
    return info


def parse_ip_addr(output: str) -> dict[str, NetDevInfo]:
    text = output.strip()
    if not text:
        return {}
    if text.startswith("["):
        try:
            items = json.loads(text)
        except ValueError:
            items = []
        devs: dict[str, NetDevInfo] = {}
        for item in items:
            if not isinstance(item, dict) or not item.get("ifname"):
                continue
            name = str(item["ifname"])
            v4s = tuple(
                f"{ai['local']}/{ai.get('prefixlen', 24)}"
                for ai in (item.get("addr_info") or [])
                if isinstance(ai, dict) and ai.get("family") == "inet" and ai.get("local")
            )
            devs[name] = NetDevInfo(name, str(item.get("operstate", "UNKNOWN")).upper(), int(item.get("mtu") or 0), v4s)
        return devs
    return _parse_ip_addr_text(text)


def _parse_ip_addr_text(text: str) -> dict[str, NetDevInfo]:
    devs: dict[str, NetDevInfo] = {}
    cur_name, cur_state, cur_mtu, cur_v4s = None, "UNKNOWN", 0, []
    for line in text.splitlines():
        head = re.match(r"^\d+:\s+([^:@\s]+)(?:@[^:\s]+)?:\s+<([^>]*)>(.*)$", line)
        if head:
            if cur_name:
                devs[cur_name] = NetDevInfo(cur_name, cur_state, cur_mtu, tuple(cur_v4s))
            cur_name, flags, rest = head.group(1), head.group(2), head.group(3)
            mtu_m, st_m = re.search(r"\bmtu\s+(\d+)", rest), re.search(r"\bstate\s+(\S+)", rest)
            cur_mtu = int(mtu_m.group(1)) if mtu_m else 0
            cur_state = st_m.group(1).upper() if st_m else ("UP" if "UP" in flags.split(",") else "DOWN")
            cur_v4s = []
        elif cur_name and (im := re.match(r"^\s+inet\s+(\d+\.\d+\.\d+\.\d+/\d+)", line)):
            cur_v4s.append(im.group(1))
    if cur_name:
        devs[cur_name] = NetDevInfo(cur_name, cur_state, cur_mtu, tuple(cur_v4s))
    return devs


def _find_roce_v2_gid(port_dir: Path) -> tuple[int | None, str | None, str | None]:
    gids_dir = port_dir / "gids"
    if not gids_dir.is_dir():
        return None, None, None
    types_dir, ndevs_dir = port_dir / "gid_attrs" / "types", port_dir / "gid_attrs" / "ndevs"
    fallback_ndev: str | None = None
    for idx in sorted((int(p.name) for p in gids_dir.iterdir() if p.name.isdigit())):
        gid_v4 = parse_gid_ipv4(_read_text(gids_dir / str(idx)))
        gtype = _read_text(types_dir / str(idx))
        ndev = _read_text(ndevs_dir / str(idx)) or None
        if ndev and fallback_ndev is None:
            fallback_ndev = ndev
        if gid_v4 and ("roce v2" in gtype.lower() or not gtype):
            return idx, gid_v4, ndev
    return None, None, fallback_ndev


def scan_sysfs_infiniband(
    sysfs_root: Path,
    ibv_map: dict[tuple[str, int], dict[str, str | int]],
) -> list[HcaPortInfo]:
    if not sysfs_root.is_dir():
        return []
    ports: list[HcaPortInfo] = []
    for hca_dir in sorted(sysfs_root.iterdir(), key=lambda p: p.name):
        ports_dir = hca_dir / "ports"
        if not ports_dir.is_dir():
            continue
        for port_dir in sorted(ports_dir.iterdir(), key=lambda p: p.name):
            if not port_dir.name.isdigit():
                continue
            pnum = int(port_dir.name)
            ibv = ibv_map.get((hca_dir.name, pnum), {})
            state = _read_text(port_dir / "state") or str(ibv.get("state", ""))
            layer = _read_text(port_dir / "link_layer") or str(ibv.get("link_layer", ""))
            gid_idx, gid_v4, ndev = _find_roce_v2_gid(port_dir)
            subnet = str(ipaddress.IPv4Network(f"{gid_v4}/24", strict=False)) if gid_v4 else None
            ibv_mtu = ibv.get("active_mtu")
            ports.append(HcaPortInfo(
                hca_dir.name, pnum, state, _read_text(port_dir / "phys_state"),
                layer, _read_text(port_dir / "rate"), gid_idx, gid_v4, subnet, ndev,
                ibv_mtu if isinstance(ibv_mtu, int) else None,
            ))
    return ports


def _is_active(port: HcaPortInfo) -> bool:
    return "ACTIVE" in port.state.upper()


def _detect_dual_hca_groups(active_ports: list[HcaPortInfo]) -> list[tuple[str, list[HcaPortInfo]]]:
    by_key: dict[str, list[HcaPortInfo]] = {}
    for p in active_ports:
        by_key.setdefault(p.netdev or p.subnet_24 or f"{p.hca}:{p.port}", []).append(p)
    return [(k, v) for k, v in sorted(by_key.items()) if len(v) >= 2]


def _check_rank_secret(secret_path: str | None, tp: int) -> CheckResult | None:
    if tp < 2:
        return None
    if not secret_path:
        return CheckResult("rank_secret", "warn", "No --rank-secret path supplied for multi-rank launch",
                           "Cross-host --tp >= 2 requires an owner-only (chmod 600) shared rank secret.",
                           "Create rank.key with umask 077, copy privately to all ranks, and pass --rank-secret.")
    path = Path(secret_path)
    if not path.is_file():
        return CheckResult("rank_secret", "fail", f"Rank secret file missing: {secret_path}",
                           "TensorFold refuses multi-rank startup when --rank-secret does not exist.",
                           f"Create and distribute {secret_path} with mode 0600 on every host.")
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        return CheckResult("rank_secret", "fail", f"Rank secret permissions too open ({oct(mode)}): {secret_path}",
                           "TensorFold refuses any rank secret readable or writable by group or others.",
                           f"Run: chmod 600 {shlex.quote(secret_path)}")
    return CheckResult("rank_secret", "pass", f"Rank secret verified ({oct(mode)}): {secret_path}", "Owner-only file.")


def _select_hcas(active_ports: list[HcaPortInfo], tp: int, topology: str) -> tuple[list[HcaPortInfo], list[HcaPortInfo]]:
    if not active_ports:
        return [], []
    by_sub: dict[str, list[HcaPortInfo]] = {}
    for p in active_ports:
        by_sub.setdefault(p.subnet_24 or f"unassigned:{p.hca}", []).append(p)
    if tp in (3, 4) and topology in ("ring", "direct", "auto") and len(by_sub) >= 2:
        return active_ports, [grp[0] for _, grp in sorted(by_sub.items())[:MAX_TF_ROCE_HCAS]]
    return active_ports, active_ports[:MAX_TF_ROCE_HCAS]


def _build_env_and_command(
    tp: int, rank: int, master: str, master_port: int, model: str, rank_secret: str | None,
    topology: str, active_ports: list[HcaPortInfo], netdevs: dict[str, NetDevInfo],
    dual_groups: list[tuple[str, list[HcaPortInfo]]],
) -> tuple[dict[str, str], str]:
    if tp == 1:
        return {}, f"tensorfold serve {shlex.quote(model)} --host 127.0.0.1 --port {DEFAULT_HTTP_PORT}"
    env: dict[str, str] = {}
    nccl_ports, tf_roce_ports = _select_hcas(active_ports, tp, topology)
    subnets = sorted({p.subnet_24 for p in active_ports if p.subnet_24})
    eff_topo = topology
    if eff_topo == "auto":
        eff_topo = "ring" if (tp == 4 and len(subnets) >= 2) else ("direct" if (tp <= 3 and (tp == 2 or len(subnets) >= 2)) else "switch")

    ndev_names = sorted({p.netdev for p in nccl_ports if p.netdev})
    if ndev_names:
        env["NCCL_SOCKET_IFNAME"] = ",".join(ndev_names)
    if nccl_ports:
        hca_spec = ",".join(f"{p.hca}:{p.port}" for p in nccl_ports)
        env["NCCL_IB_HCA"] = f"={hca_spec}" if dual_groups else hca_spec
    gids = sorted({p.gid_index for p in nccl_ports if p.gid_index is not None})
    if len(gids) == 1:
        env["NCCL_IB_GID_INDEX"] = env["TF_ROCE_GID_INDEX"] = str(gids[0])
    multi_subs = sorted({
        p.subnet_24 for p in nccl_ports
        if p.netdev and p.subnet_24 and len(netdevs.get(p.netdev, NetDevInfo("", "", 0, ())).ipv4_addrs) > 1
    })
    if multi_subs:
        env["NCCL_IB_ADDR_RANGE"] = multi_subs[0]

    if tp in (2, 3) or (tp == 4 and eff_topo != "ring"):
        env["TF_ROCE"] = "1"
        if tp == 3:
            env["TF_GLM_ROCE_MULTI"] = "1"
        if tf_roce_ports:
            env["TF_ROCE_HCA"] = ",".join(p.hca for p in tf_roce_ports[:MAX_TF_ROCE_HCAS])
    elif tp == 4 and eff_topo == "ring":
        env.update({
            "TF_CUDA_PEER_RING": "1", "TF_GLM_PREFILL_REDUCE": "gather",
            "NCCL_CUMEM_ENABLE": "1", "NCCL_RUNTIME_CONNECT": "1", "NCCL_ALGO": "Ring",
            "NCCL_IB_SUBNET_AWARE_ROUTING": "1", "NCCL_IB_SUBNET_PREFIX_LEN": "24",
        })

    parts = [
        "tensorfold", "serve", shlex.quote(model),
        "--tp", str(tp), "--rank", str(rank),
        "--master", shlex.quote(master), "--master-port", str(master_port),
        "--rank-secret", shlex.quote(rank_secret) if rank_secret else '"$PWD/rank.key"',
    ]
    if rank == 0:
        parts.extend(["--host", "127.0.0.1", "--port", str(DEFAULT_HTTP_PORT)])
    return env, " ".join(parts)


def _check_links_and_mtu(active_ports: list[HcaPortInfo], netdevs: dict[str, NetDevInfo], checks: list[CheckResult]) -> None:
    missing_gid = [p for p in active_ports if p.gid_index is None or not p.gid_ipv4]
    if missing_gid:
        checks.append(CheckResult("roce_v2_gid", "fail", f"{len(missing_gid)} active RoCE port(s) missing RoCE v2 IPv4 GID",
                                  ", ".join(f"{p.hca}:{p.port}" for p in missing_gid),
                                  "Assign an IPv4 /24 address to each RoCE netdev and verify RoCE v2 GID entries."))
    else:
        sev = "warn" if len({p.gid_index for p in active_ports}) > 1 else "pass"
        checks.append(CheckResult("roce_v2_gid", sev, f"Resolved RoCE v2 IPv4 GIDs on {len(active_ports)} active port(s)",
                                  ", ".join(f"{p.hca}:{p.port}->gid {p.gid_index} ({p.subnet_24})" for p in active_ports),
                                  "Pin TF_ROCE_GID_INDEX / NCCL_IB_GID_INDEX per host if GID indices differ." if sev == "warn" else ""))
    mtus: dict[str, int] = {}
    down_ndevs: list[str] = []
    for p in active_ports:
        if p.netdev and p.netdev in netdevs:
            nd = netdevs[p.netdev]
            if nd.operstate not in ("UP", "UNKNOWN"):
                down_ndevs.append(f"{nd.name}={nd.operstate}")
            if nd.mtu > 0:
                mtus[nd.name] = nd.mtu
        elif p.ibv_mtu:
            mtus[f"{p.hca}:{p.port}"] = p.ibv_mtu
    if down_ndevs:
        checks.append(CheckResult("netdev_state", "fail", "RoCE backing netdev is not UP", ", ".join(down_ndevs),
                                  "Bring up the netdev with `ip link set <iface> up`."))
    unique_mtus = sorted(set(mtus.values()))
    detail = ", ".join(f"{k}={v}" for k, v in sorted(mtus.items()))
    if len(unique_mtus) > 1:
        checks.append(CheckResult("mtu_consistency", "fail", f"Mismatched MTUs across active RoCE interfaces: {unique_mtus}",
                                  detail, "Set identical MTU (4200 or 9000 recommended) on all RoCE netdevs."))
    elif unique_mtus:
        m = unique_mtus[0]
        if m < STD_MTU_MIN:
            checks.append(CheckResult("mtu_consistency", "fail", f"RoCE interface MTU too small ({m} < {STD_MTU_MIN})", detail, "Raise MTU to >= 1500."))
        elif m < JUMBO_MTU_MIN:
            checks.append(CheckResult("mtu_consistency", "warn", f"Uniform MTU={m} (non-jumbo; 4200 or 9000 recommended)", detail, "Set MTU 4200 or 9000."))
        else:
            checks.append(CheckResult("mtu_consistency", "pass", f"Uniform jumbo MTU={m} across active RoCE interfaces", detail))


def diagnose(
    *, tp: int = 2, rank: int = 0, master: str = "<rank0-host>", master_port: int = DEFAULT_MASTER_PORT,
    model: str = DEFAULT_MODEL, rank_secret: str | None = None, topology: str = "auto",
    sysfs_root: Path = Path("/sys/class/infiniband"), env_vars: dict[str, str] | None = None,
    run_cmd: CommandRunner = _default_run,
) -> dict:
    host_env = dict(os.environ) if env_vars is None else dict(env_vars)
    checks: list[CheckResult] = []
    rc_smi, out_smi, err_smi = run_cmd(["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total", "--format=csv,noheader,nounits"])
    gpus = parse_nvidia_smi(out_smi) if rc_smi == 0 else []
    if gpus:
        checks.append(CheckResult("gpu_present", "pass", f"Detected {len(gpus)} CUDA GPU(s): {', '.join(sorted({g.arch for g in gpus}))}",
                                  "; ".join(f"[{g.index}] {g.name} ({g.arch}, {g.memory_mib} MiB)" for g in gpus)))
    else:
        checks.append(CheckResult("gpu_present", "fail", "No CUDA GPU detected via nvidia-smi",
                                  err_smi.strip() or "nvidia-smi returned no GPU rows.", "Verify NVIDIA R580+ driver (CUDA 13.0+)."))

    rc_ibv, out_ibv, _ = run_cmd(["ibv_devinfo"])
    ibv_map = parse_ibv_devinfo(out_ibv) if rc_ibv == 0 else {}
    rc_ip, out_ip, _ = run_cmd(["ip", "-j", "addr"])
    if rc_ip != 0 or not out_ip.strip():
        rc_ip, out_ip, _ = run_cmd(["ip", "addr"])
    netdevs = parse_ip_addr(out_ip) if rc_ip == 0 else {}
    hcas = scan_sysfs_infiniband(sysfs_root, ibv_map)
    roce_ports = [p for p in hcas if not p.link_layer or "ethernet" in p.link_layer.lower()]
    active_ports = [p for p in roce_ports if _is_active(p)]

    if tp == 1:
        checks.append(CheckResult("rdma_devices", "pass", f"Single-rank (--tp 1) needs no RoCE fabric ({len(active_ports)} active port(s))",
                                  "Cross-host RDMA checks are advisory only for --tp 1."))
    elif not roce_ports:
        checks.append(CheckResult("rdma_devices", "fail", "No ConnectX / RoCE RDMA devices found under /sys/class/infiniband",
                                  f"Scanned {sysfs_root} and found 0 Ethernet RDMA ports.", "Verify ConnectX-7 NICs, mlx5_ib, and libibverbs."))
    else:
        checks.append(CheckResult("rdma_devices", "pass", f"Found {len(roce_ports)} RoCE port(s) ({len(active_ports)} ACTIVE)",
                                  ", ".join(f"{p.hca}:{p.port}({p.state or 'unknown'})" for p in roce_ports)))
        down_ports = [p for p in roce_ports if not _is_active(p)]
        if not active_ports:
            checks.append(CheckResult("rdma_link_state", "fail", "All RoCE RDMA ports are DOWN",
                                      ", ".join(f"{p.hca}:{p.port}={p.state}/{p.phys_state}" for p in down_ports),
                                      "Check QSFP cabling and bring up the ConnectX interfaces."))
        elif down_ports:
            checks.append(CheckResult("rdma_link_state", "warn", f"{len(active_ports)} RoCE port(s) ACTIVE, {len(down_ports)} DOWN",
                                      "Down: " + ", ".join(f"{p.hca}:{p.port}({p.state})" for p in down_ports),
                                      "Restrict NCCL_IB_HCA / TF_ROCE_HCA to active ports."))
        else:
            checks.append(CheckResult("rdma_link_state", "pass", f"All {len(active_ports)} RoCE port(s) ACTIVE and LinkUp",
                                      ", ".join(f"{p.hca}:{p.port}({p.rate or 'active'})" for p in active_ports)))

    if tp >= 2 and active_ports:
        _check_links_and_mtu(active_ports, netdevs, checks)
    dual_groups = _detect_dual_hca_groups(active_ports)
    if tp >= 2 and dual_groups:
        checks.append(CheckResult("gb10_dual_hca", "pass", f"Detected GB10 dual-PCIe ConnectX-7 HCA pairing ({len(dual_groups)} group(s))",
                                  "; ".join(f"{k}: {', '.join(p.hca for p in grp)}" for k, grp in dual_groups)))
    if tp >= 2:
        raw_tf_hca = host_env.get("TF_ROCE_HCA", "").strip()
        if raw_tf_hca:
            listed = [x.strip() for x in raw_tf_hca.split(",") if x.strip()]
            sev = "fail" if len(listed) > MAX_TF_ROCE_HCAS else "pass"
            msg = (f"TF_ROCE_HCA lists {len(listed)} HCAs (maximum is {MAX_TF_ROCE_HCAS})" if sev == "fail"
                   else f"TF_ROCE_HCA count ({len(listed)}) within limit ({MAX_TF_ROCE_HCAS})")
            fix = f"Pass at most {MAX_TF_ROCE_HCAS} HCAs in TF_ROCE_HCA." if sev == "fail" else ""
            checks.append(CheckResult("tf_roce_hca_limit", sev, msg, f"TF_ROCE_HCA={raw_tf_hca}", fix))
        subnets = sorted({p.subnet_24 for p in active_ports if p.subnet_24})
        if tp in (3, 4) and topology in ("ring", "direct") and len(subnets) < 2:
            checks.append(CheckResult("subnet_topology", "fail",
                                      f"--tp {tp} {topology} expects 2 distinct /24 link subnets, found {len(subnets)}",
                                      f"Detected /24 subnets: {subnets or ['none']}",
                                      "Cable both ConnectX-7 ports on distinct /24 subnets or pass --topology switch."))
        elif active_ports:
            checks.append(CheckResult("subnet_topology", "pass", f"Detected {len(subnets)} RoCE /24 subnet(s) for --tp {tp}",
                                      ", ".join(subnets) if subnets else "none"))

    eff_secret = rank_secret or host_env.get("TF_RANK_SECRET_FILE")
    if (sec_check := _check_rank_secret(eff_secret, tp)) is not None:
        checks.append(sec_check)
    rec_env, serve_cmd = _build_env_and_command(
        tp, rank, master, master_port, model, eff_secret, topology, active_ports, netdevs, dual_groups,
    )
    status = "fail" if any(c.severity == "fail" for c in checks) else ("warn" if any(c.severity == "warn" for c in checks) else "pass")
    return {
        "schema": 1, "status": status, "tp": tp, "rank": rank, "topology": topology,
        "gpus": [asdict(g) for g in gpus], "hcas": [asdict(p) for p in hcas],
        "netdevs": [asdict(n) for n in sorted(netdevs.values(), key=lambda x: x.name)],
        "checks": [asdict(c) for c in checks], "recommended_env": rec_env, "serve_command": serve_cmd,
    }


def format_report(report: dict) -> str:
    lines = [f"TensorFold Spark RoCE Preflight Doctor (tp={report['tp']}, rank={report['rank']}, status={report['status'].upper()})", "-" * 78]
    for chk in report["checks"]:
        lines.append(f"[{chk['severity'].upper().ljust(4)}] {chk['id']}: {chk['summary']}")
        if chk["detail"]:
            lines.append(f"       {chk['detail']}")
        if chk["fix"]:
            lines.append(f"       Fix: {chk['fix']}")
    lines.extend(["-" * 78, "Recommended launch:"] + [f"  export {k}={shlex.quote(v)}" for k, v in report["recommended_env"].items()] + [f"  {report['serve_command']}"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Preflight ConnectX-7 RoCE diagnostics for DGX Spark (sm_121) and Blackwell (sm_120).")
    p.add_argument("--tp", type=int, choices=(1, 2, 3, 4), default=2, help="Tensor-parallel world size (1..4).")
    p.add_argument("--rank", type=int, default=0, help="Rank index for the local node (0..tp-1).")
    p.add_argument("--master", default="<rank0-host>", help="Rank 0 host or link address.")
    p.add_argument("--master-port", type=int, default=DEFAULT_MASTER_PORT, help="Control TCP port.")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Checkpoint repo or local directory.")
    p.add_argument("--rank-secret", default=None, help="Path to owner-only (chmod 600) rank secret file.")
    p.add_argument("--topology", choices=("auto", "direct", "switch", "ring"), default="auto")
    p.add_argument("--sysfs-root", type=Path, default=Path("/sys/class/infiniband"))
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p.add_argument("--strict", action="store_true", help="Exit 1 on warnings as well as failures.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rank < 0 or args.rank >= args.tp:
        parser.error(f"--rank must be in 0..{args.tp - 1} for --tp {args.tp}")
    report = diagnose(tp=args.tp, rank=args.rank, master=args.master, master_port=args.master_port,
                      model=args.model, rank_secret=args.rank_secret, topology=args.topology, sysfs_root=args.sysfs_root)
    exit_code = 1 if (report["status"] == "fail" or (args.strict and report["status"] == "warn")) else 0
    report["exit_code"] = exit_code
    print(json.dumps(report, indent=2, sort_keys=True) if args.as_json else format_report(report))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
