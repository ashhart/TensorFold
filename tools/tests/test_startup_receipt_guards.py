"""Regression guards for startup_receipt checkpoint validation, timeouts, and truncated HTTP."""
import http.client
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import startup_receipt as sr
import startup_receipt_format as fmt


def _ready_line():
    rows = []
    for name in fmt.PHASES:
        at = 100 if name == "server_ready" else 10
        pending = name in ("first_completion", "metal_source_build", "metal_pipeline_build")
        rows.append({
            "phase": name,
            "start_ns": None if pending else 0,
            "end_ns": None if pending else at,
            "total_ns": 0 if pending else at,
            "calls": 0 if pending else 1,
        })
    rec = {
        "startup": {
            "schema": 1, "event": "ready", "deployment": "qwen27-metal", "clock": "awake_monotonic",
            "origin": "native_main_entry", "units": "ns", "inclusive": True, "at_ns": 100, "phases": rows,
        },
        "port": 12345,
        "token_sha256": None,
        "resources": {
            "physical_footprint_bytes": 10,
            "lifetime_peak_physical_footprint_bytes": 20,
            "disk_io_bytes_read": 30,
        },
    }
    return fmt.PREFIX + json.dumps(rec).encode() + b"\n"


class StartupReceiptGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _base_model(self, name):
        model = self.root / name
        model.mkdir()
        cfg = {"hidden_size": 5120, "num_hidden_layers": 64, "quantization": {"bits": 4, "group_size": 64}}
        (model / "config.json").write_text(json.dumps(cfg))
        (model / "model.safetensors").write_bytes(b"weights")
        return model

    def test_warm_checkpoint_rejects_malformed_json_empty_shards_and_symlinks(self):
        bad_cfg = self.root / "bad-cfg"
        bad_cfg.mkdir()
        (bad_cfg / "config.json").write_text("[]")
        with self.assertRaises(sr.RunFailed):
            sr.warm_checkpoint(bad_cfg)

        deep_cfg = self.root / "deep-cfg"
        deep_cfg.mkdir()
        (deep_cfg / "config.json").write_text("[" * 10000 + "]" * 10000)
        with self.assertRaises(sr.RunFailed):
            sr.warm_checkpoint(deep_cfg)

        for idx, shard_name in enumerate(("", ".", "   ")):
            model = self._base_model(f"empty-shard-{idx}")
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": shard_name}}))
            with self.subTest(shard=shard_name), self.assertRaises(sr.RunFailed):
                sr.warm_checkpoint(model)

        model = self._base_model("bad-index")
        (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": ["not-a-dict"]}))
        with self.assertRaises(sr.RunFailed):
            sr.warm_checkpoint(model)

        outside = self.root / "outside.bin"
        outside.write_bytes(b"secret")
        sym_model = self._base_model("symlink-shard")
        (sym_model / "model.safetensors").unlink()
        (sym_model / "model.safetensors").symlink_to(outside)
        with self.assertRaises(sr.RunFailed):
            sr.warm_checkpoint(sym_model)

    def test_wait_record_validates_timeout_and_drains_queued_event_after_fast_exit(self):
        code = "print(" + repr(_ready_line().decode().strip()) + ", flush=True)"
        child = sr.Child([sys.executable, "-c", code], dict(os.environ), self.root / "fast.log")
        self.addCleanup(child.stop)
        for bad_timeout in (True, False, 0, -1, float("nan"), float("inf"), 10**400):
            with self.subTest(timeout=bad_timeout), self.assertRaises(sr.RunFailed):
                child.wait_record("ready", bad_timeout)
        child.process.wait(timeout=5)
        for t in child.threads:
            t.join(timeout=5)
        got = child.wait_record("ready", 1.0)
        self.assertEqual(got["port"], 12345)

    def test_request_rejects_invalid_port_timeout_nan_body_and_truncated_response(self):
        for bad_port in (True, 0, -1, 65536, "8080"):
            with self.subTest(port=bad_port), self.assertRaises(sr.RunFailed):
                sr.request(bad_port, 1.0, "GET", "/health")

        for bad_timeout in (True, 0, -1, float("nan"), float("inf"), 10**400):
            with self.subTest(timeout=bad_timeout), self.assertRaises(sr.RunFailed):
                sr.request(8080, bad_timeout, "GET", "/health")

        with mock.patch.object(http.client, "HTTPConnection") as conn_cls:
            with self.assertRaises(ValueError):
                sr.request(8080, 1.0, "POST", "/v1/completions", {"temperature": float("nan")})
            conn_cls.return_value.request.assert_not_called()

            resp = mock.Mock(status=200, length=10)
            resp.read.return_value = b"{}"
            conn_cls.return_value.getresponse.return_value = resp
            with self.assertRaises(sr.RunFailed):
                sr.request(8080, 1.0, "GET", "/health")


if __name__ == "__main__":
    unittest.main()
