#!/usr/bin/env python3
"""Unit tests for tools/spark_roce_doctor.py using mocked sysfs, ip, ibv_devinfo, and nvidia-smi."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import spark_roce_doctor as doctor  # pylint: disable=wrong-order-import


def _ipv4_to_gid(a: int, b: int, c: int, d: int) -> str:
    return f"0000:0000:0000:0000:0000:ffff:{a:02x}{b:02x}:{c:02x}{d:02x}"


def _make_sysfs(root: Path, ports: list[dict]) -> None:
    for spec in ports:
        pdir = root / spec["hca"] / "ports" / str(spec.get("port", 1))
        (pdir / "gids").mkdir(parents=True, exist_ok=True)
        (pdir / "gid_attrs" / "types").mkdir(parents=True, exist_ok=True)
        (pdir / "gid_attrs" / "ndevs").mkdir(parents=True, exist_ok=True)
        (pdir / "state").write_text(spec.get("state", "4: ACTIVE") + "\n", encoding="utf-8")
        (pdir / "phys_state").write_text(spec.get("phys_state", "5: LinkUp") + "\n", encoding="utf-8")
        (pdir / "link_layer").write_text(spec.get("link_layer", "Ethernet") + "\n", encoding="utf-8")
        (pdir / "rate").write_text(spec.get("rate", "200 Gb/sec (4X NDR)") + "\n", encoding="utf-8")
        for idx, gid_spec in spec.get("gids", {}).items():
            (pdir / "gids" / str(idx)).write_text(gid_spec["gid"] + "\n", encoding="utf-8")
            (pdir / "gid_attrs" / "types" / str(idx)).write_text(gid_spec["type"] + "\n", encoding="utf-8")
            (pdir / "gid_attrs" / "ndevs" / str(idx)).write_text(gid_spec["ndev"] + "\n", encoding="utf-8")


def _fake_runner(nvidia_out: str, ip_json: list[dict], ibv_out: str = ""):
    def _run(cmd: list[str]) -> tuple[int, str, str]:
        if cmd[0] == "nvidia-smi":
            return (0, nvidia_out, "") if nvidia_out else (1, "", "nvidia-smi failed")
        if cmd[0] == "ibv_devinfo":
            return (0, ibv_out, "") if ibv_out else (127, "", "not found")
        if cmd[0] == "ip" and "-j" in cmd:
            return 0, json.dumps(ip_json), ""
        return 1, "", "unsupported command"
    return _run


def _ip_entry(name: str, mtu: int, addrs: list[tuple[str, int]], state: str = "UP") -> dict:
    return {
        "ifname": name,
        "operstate": state,
        "mtu": mtu,
        "addr_info": [{"family": "inet", "local": ip, "prefixlen": plen} for ip, plen in addrs],
    }


def _v4(a: int, b: int, c: int, d: int) -> str:
    return f"{a}.{b}.{c}.{d}"


class SparkRoceDoctorTests(unittest.TestCase):
    def _make_secret(self, td: str, mode: int = 0o600) -> str:
        p = Path(td) / "rank.key"
        p.write_text("dummy-secret-for-unit-test\n", encoding="utf-8")
        os.chmod(p, mode)
        return str(p)

    def test_single_gb10_tp1_passes_without_rdma(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep = doctor.diagnose(
                tp=1,
                rank=0,
                model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
                sysfs_root=Path(td) / "empty-ib",
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", []),
            )
            self.assertEqual(rep["status"], "pass")
            self.assertEqual(rep["gpus"][0]["arch"], "sm_121")
            self.assertEqual(rep["recommended_env"], {})
            self.assertIn("tensorfold serve mistralai/NemoChonk-Nano-95B-A7B-Preview", rep["serve_command"])
            self.assertNotIn("--tp", rep["serve_command"])
            self.assertNotIn("--kv-cache", rep["serve_command"])

    def test_rtx_5090_sm120_classification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep = doctor.diagnose(
                tp=1,
                rank=0,
                sysfs_root=Path(td) / "empty-ib",
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GeForce RTX 5090, 12.0, 32607\n", []),
            )
            self.assertEqual(rep["status"], "pass")
            self.assertEqual(rep["gpus"][0]["arch"], "sm_120")

    def test_2x_gb10_dual_hca_tp2_generates_dual_nccl_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ib = Path(td) / "ib"
            gid3 = _ipv4_to_gid(198, 51, 100, 1)
            _make_sysfs(ib, [
                {
                    "hca": "rocep1s0f0",
                    "gids": {
                        0: {"gid": "fe80::1", "type": "RoCE v2", "ndev": "enp1s0f0np0"},
                        3: {"gid": gid3, "type": "RoCE v2", "ndev": "enp1s0f0np0"},
                    },
                },
                {
                    "hca": "roceP2p1s0f0",
                    "gids": {
                        0: {"gid": "fe80::1", "type": "RoCE v2", "ndev": "enp1s0f0np0"},
                        3: {"gid": gid3, "type": "RoCE v2", "ndev": "enp1s0f0np0"},
                    },
                },
            ])
            secret = self._make_secret(td, 0o600)
            ip_json = [
                _ip_entry("enp1s0f0np0", 9000, [(_v4(198, 51, 100, 1), 24), (_v4(203, 0, 113, 1), 24)]),
            ]
            rep = doctor.diagnose(
                tp=2,
                rank=0,
                master="<rank0-host>",
                rank_secret=secret,
                sysfs_root=ib,
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", ip_json),
            )
            self.assertEqual(rep["status"], "pass")
            env = rep["recommended_env"]
            self.assertEqual(env["TF_ROCE"], "1")
            self.assertEqual(env["NCCL_IB_HCA"], "=roceP2p1s0f0:1,rocep1s0f0:1")
            self.assertEqual(env["TF_ROCE_HCA"], "roceP2p1s0f0,rocep1s0f0")
            self.assertEqual(env["NCCL_IB_GID_INDEX"], "3")
            self.assertEqual(env["TF_ROCE_GID_INDEX"], "3")
            self.assertEqual(env["NCCL_SOCKET_IFNAME"], "enp1s0f0np0")
            self.assertEqual(env["NCCL_IB_ADDR_RANGE"], _v4(198, 51, 100, 0) + "/24")
            self.assertIn("--tp 2 --rank 0", rep["serve_command"])
            self.assertIn("--host 127.0.0.1 --port 8080", rep["serve_command"])
            chk_ids = {c["id"]: c["severity"] for c in rep["checks"]}
            self.assertEqual(chk_ids["gb10_dual_hca"], "pass")
            self.assertEqual(chk_ids["mtu_consistency"], "pass")

    def test_3x_gb10_switchless_triangle_tp3_sets_roce_multi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ib = Path(td) / "ib"
            _make_sysfs(ib, [
                {
                    "hca": "rocep1s0f0",
                    "gids": {3: {"gid": _ipv4_to_gid(198, 51, 100, 1), "type": "RoCE v2", "ndev": "enp1s0f0np0"}},
                },
                {
                    "hca": "rocep1s0f1",
                    "gids": {3: {"gid": _ipv4_to_gid(203, 0, 113, 1), "type": "RoCE v2", "ndev": "enp1s0f1np1"}},
                },
            ])
            secret = self._make_secret(td, 0o600)
            ip_json = [
                _ip_entry("enp1s0f0np0", 4200, [(_v4(198, 51, 100, 1), 24)]),
                _ip_entry("enp1s0f1np1", 4200, [(_v4(203, 0, 113, 1), 24)]),
            ]
            rep = doctor.diagnose(
                tp=3,
                rank=1,
                rank_secret=secret,
                topology="direct",
                sysfs_root=ib,
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", ip_json),
            )
            self.assertEqual(rep["status"], "pass")
            env = rep["recommended_env"]
            self.assertEqual(env["TF_ROCE"], "1")
            self.assertEqual(env["TF_GLM_ROCE_MULTI"], "1")
            self.assertEqual(env["TF_ROCE_HCA"], "rocep1s0f0,rocep1s0f1")
            self.assertIn("--tp 3 --rank 1", rep["serve_command"])
            self.assertNotIn("--host 127.0.0.1", rep["serve_command"])

    def test_4x_gb10_switchless_ring_tp4_sets_ring_nccl_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ib = Path(td) / "ib"
            _make_sysfs(ib, [
                {
                    "hca": "rocep1s0f0",
                    "gids": {3: {"gid": _ipv4_to_gid(198, 51, 100, 1), "type": "RoCE v2", "ndev": "enp1s0f0np0"}},
                },
                {
                    "hca": "rocep1s0f1",
                    "gids": {3: {"gid": _ipv4_to_gid(203, 0, 113, 1), "type": "RoCE v2", "ndev": "enp1s0f1np1"}},
                },
            ])
            secret = self._make_secret(td, 0o600)
            ip_json = [
                _ip_entry("enp1s0f0np0", 9000, [(_v4(198, 51, 100, 1), 24)]),
                _ip_entry("enp1s0f1np1", 9000, [(_v4(203, 0, 113, 1), 24)]),
            ]
            rep = doctor.diagnose(
                tp=4,
                rank=0,
                rank_secret=secret,
                topology="ring",
                sysfs_root=ib,
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", ip_json),
            )
            self.assertEqual(rep["status"], "pass")
            env = rep["recommended_env"]
            self.assertEqual(env["TF_CUDA_PEER_RING"], "1")
            self.assertEqual(env["TF_GLM_PREFILL_REDUCE"], "gather")
            self.assertEqual(env["NCCL_ALGO"], "Ring")
            self.assertEqual(env["NCCL_CUMEM_ENABLE"], "1")
            self.assertEqual(env["NCCL_RUNTIME_CONNECT"], "1")
            self.assertEqual(env["NCCL_IB_SUBNET_AWARE_ROUTING"], "1")
            self.assertEqual(env["NCCL_IB_SUBNET_PREFIX_LEN"], "24")

    def test_mismatched_mtu_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ib = Path(td) / "ib"
            _make_sysfs(ib, [
                {
                    "hca": "rocep1s0f0",
                    "gids": {3: {"gid": _ipv4_to_gid(198, 51, 100, 1), "type": "RoCE v2", "ndev": "enp1s0f0np0"}},
                },
                {
                    "hca": "rocep1s0f1",
                    "gids": {3: {"gid": _ipv4_to_gid(203, 0, 113, 1), "type": "RoCE v2", "ndev": "enp1s0f1np1"}},
                },
            ])
            secret = self._make_secret(td, 0o600)
            ip_json = [
                _ip_entry("enp1s0f0np0", 9000, [(_v4(198, 51, 100, 1), 24)]),
                _ip_entry("enp1s0f1np1", 1500, [(_v4(203, 0, 113, 1), 24)]),
            ]
            rep = doctor.diagnose(
                tp=2,
                rank=0,
                rank_secret=secret,
                sysfs_root=ib,
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", ip_json),
            )
            self.assertEqual(rep["status"], "fail")
            chk = {c["id"]: c for c in rep["checks"]}["mtu_consistency"]
            self.assertEqual(chk["severity"], "fail")
            self.assertIn("Mismatched MTUs", chk["summary"])

    def test_down_rdma_link_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ib = Path(td) / "ib"
            _make_sysfs(ib, [
                {"hca": "rocep1s0f0", "state": "1: DOWN", "phys_state": "3: Disabled", "gids": {}},
            ])
            secret = self._make_secret(td, 0o600)
            rep = doctor.diagnose(
                tp=2,
                rank=0,
                rank_secret=secret,
                sysfs_root=ib,
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", []),
            )
            self.assertEqual(rep["status"], "fail")
            chk = {c["id"]: c for c in rep["checks"]}["rdma_link_state"]
            self.assertEqual(chk["severity"], "fail")

    def test_missing_rdma_devices_fails_for_tp2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            secret = self._make_secret(td, 0o600)
            rep = doctor.diagnose(
                tp=2,
                rank=0,
                rank_secret=secret,
                sysfs_root=Path(td) / "nonexistent",
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", []),
            )
            self.assertEqual(rep["status"], "fail")
            chk = {c["id"]: c for c in rep["checks"]}["rdma_devices"]
            self.assertEqual(chk["severity"], "fail")

    def test_tf_roce_hca_more_than_two_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ib = Path(td) / "ib"
            _make_sysfs(ib, [
                {
                    "hca": "rocep1s0f0",
                    "gids": {3: {"gid": _ipv4_to_gid(198, 51, 100, 1), "type": "RoCE v2", "ndev": "enp1s0f0np0"}},
                },
            ])
            secret = self._make_secret(td, 0o600)
            ip_json = [_ip_entry("enp1s0f0np0", 9000, [(_v4(198, 51, 100, 1), 24)])]
            rep = doctor.diagnose(
                tp=2,
                rank=0,
                rank_secret=secret,
                sysfs_root=ib,
                env_vars={"TF_ROCE_HCA": "rocep1s0f0,roceP2p1s0f0,rocep1s0f1"},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", ip_json),
            )
            self.assertEqual(rep["status"], "fail")
            chk = {c["id"]: c for c in rep["checks"]}["tf_roce_hca_limit"]
            self.assertEqual(chk["severity"], "fail")

    def test_insecure_rank_secret_mode_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ib = Path(td) / "ib"
            _make_sysfs(ib, [
                {
                    "hca": "rocep1s0f0",
                    "gids": {3: {"gid": _ipv4_to_gid(198, 51, 100, 1), "type": "RoCE v2", "ndev": "enp1s0f0np0"}},
                },
            ])
            secret = self._make_secret(td, 0o644)
            ip_json = [_ip_entry("enp1s0f0np0", 9000, [(_v4(198, 51, 100, 1), 24)])]
            rep = doctor.diagnose(
                tp=2,
                rank=0,
                rank_secret=secret,
                sysfs_root=ib,
                env_vars={},
                run_cmd=_fake_runner("0, NVIDIA GB10, 12.1, 131072\n", ip_json),
            )
            self.assertEqual(rep["status"], "fail")
            chk = {c["id"]: c for c in rep["checks"]}["rank_secret"]
            self.assertEqual(chk["severity"], "fail")

    def test_ibv_devinfo_and_text_ip_parsers(self) -> None:
        ibv = (
            "hca_id: rocep1s0f0\n"
            "  port: 1\n"
            "    state: PORT_ACTIVE (4)\n"
            "    active_mtu: 4096 (5)\n"
            "    link_layer: Ethernet\n"
        )
        parsed = doctor.parse_ibv_devinfo(ibv)
        self.assertEqual(parsed[("rocep1s0f0", 1)]["active_mtu"], 4096)
        self.assertEqual(parsed[("rocep1s0f0", 1)]["link_layer"], "Ethernet")

        ip_txt = (
            "2: enp1s0f0np0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 9000 qdisc mq state UP\n"
            f"    inet {_v4(198, 51, 100, 2)}/24 scope global enp1s0f0np0\n"
        )
        devs = doctor.parse_ip_addr(ip_txt)
        self.assertEqual(devs["enp1s0f0np0"].mtu, 9000)
        self.assertEqual(devs["enp1s0f0np0"].operstate, "UP")
        self.assertEqual(devs["enp1s0f0np0"].ipv4_addrs, (f"{_v4(198, 51, 100, 2)}/24",))

    def test_cli_json_and_strict_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = doctor.main(["--tp", "2", "--sysfs-root", str(Path(td) / "none"), "--json"])
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["schema"], 1)
            self.assertEqual(payload["exit_code"], 1)
            self.assertEqual(payload["status"], "fail")

            # Invalid rank >= tp exits with argparse status 2
            with self.assertRaises(SystemExit) as cm:
                with contextlib.redirect_stderr(io.StringIO()):
                    doctor.main(["--tp", "2", "--rank", "2"])
            self.assertEqual(cm.exception.code, 2)

    def test_compute_cap_precedes_name_substrings_for_sm100_blackwell(self) -> None:
        self.assertEqual(doctor._classify_arch("NVIDIA B200 Blackwell", "10.0"), "sm_100")
        self.assertEqual(doctor._classify_arch("NVIDIA GB200 Blackwell", "10.0"), "sm_100")
        self.assertEqual(doctor._classify_arch("NVIDIA Hopper GPU", "9.0"), "sm_90")
        self.assertEqual(doctor._classify_arch("NVIDIA RTX PRO 5000 72GB Blackwell", "12.0"), "sm_120")
        self.assertEqual(doctor._classify_arch("NVIDIA GB10", "12.1"), "sm_121")
        self.assertEqual(doctor._classify_arch("NVIDIA DGX Spark", ""), "sm_121")
        self.assertEqual(doctor._classify_arch("NVIDIA GeForce RTX 5090", ""), "sm_120")
        self.assertEqual(doctor._classify_arch("Unknown GPU", ""), "unknown")


if __name__ == "__main__":
    unittest.main()
