"""One signed receipt submitted under two names, or named twice on the command line, is one leaderboard row."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import leaderboard_verify as lv  # noqa: E402


def receipt(key_id: str) -> dict:
    digests = {"plain_digest": "9f86d081884c7d65", "drafted_digest": "9f86d081884c7d65",
               "fresh_digest": "4e07408562bedb8b", "resumed_digest": "4e07408562bedb8b",
               "solo_digest": "4b227777d4dd1fc6", "concurrent_digest": "4b227777d4dd1fc6", "paired_kl_micro": 0}
    return {"schema": lv.SCHEMA_VERSION, "key_id": key_id, "model": "Qwen/Qwen3-32B",
            "checkpoint_sha256": "a" * 64, "hardware": "Reference Box", "backend": "cuda",
            "engine_commit": "0000000000", "decode_tps": 84.2, "ttft_ms": 142.5, "parity": digests}


class LeaderboardDuplicateReceiptTests(unittest.TestCase):
    @unittest.skipUnless(lv.openssl_supports_ed25519(), "OpenSSL 3+ with Ed25519 -rawin required")
    def test_duplicate_receipt_is_listed_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            priv, pub = tmp / "ci.priv.pem", tmp / "ci.pub.pem"
            subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(priv)], check=True,
                           capture_output=True)
            subprocess.run(["openssl", "pkey", "-in", str(priv), "-pubout", "-out", str(pub)], check=True,
                           capture_output=True)
            keys = tmp / "keys.json"
            keys.write_text(json.dumps({"ci-1": pub.read_text(encoding="utf-8")}), encoding="utf-8")
            signed = receipt("ci-1")
            private = priv.read_text(encoding="utf-8")
            signed["signature_b64"] = lv.sign_ed25519(private, lv.canonical_payload(signed))
            subs = tmp / "subs"
            subs.mkdir()
            for name in ("run1.json", "run1-resubmitted.json"):
                (subs / name).write_text(json.dumps(signed), encoding="utf-8")
            for args in ([str(subs)], [str(subs / "run1.json"), str(subs / "run1.json")]):
                with self.subTest(args=args):
                    out, err = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        rc = lv.main(["--json-out", "--trusted-keys", str(keys), *args])
                    self.assertEqual(rc, 0, err.getvalue())
                    self.assertEqual(len(json.loads(out.getvalue())), 1)
                    self.assertIn("duplicate", err.getvalue())


if __name__ == "__main__":
    unittest.main()
