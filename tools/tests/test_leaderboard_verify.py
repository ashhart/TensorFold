"""Unit tests for tools/leaderboard_verify.py (allowlist verification, escaping, and malformed receipt rejection)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import leaderboard_verify as lv


def _gen_ed25519_keypair(tmp: Path, name: str) -> tuple[str, str]:
    priv = tmp / f"{name}.priv.pem"
    pub = tmp / f"{name}.pub.pem"
    subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(priv)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run(["openssl", "pkey", "-in", str(priv), "-pubout", "-out", str(pub)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return priv.read_text(encoding="utf-8"), pub.read_text(encoding="utf-8")


def _sample_receipt(key_id: str) -> dict:
    return {
        "schema": lv.SCHEMA_VERSION,
        "key_id": key_id,
        "model": "Qwen/Qwen3-32B",
        "checkpoint_sha256": "a" * 64,
        "hardware": "Reference Host",
        "backend": "cuda",
        "engine_commit": "0000000000",
        "decode_tps": 84.2,
        "ttft_ms": 142.5,
        "parity": {
            "plain_digest": "9f86d081884c7d65",
            "drafted_digest": "9f86d081884c7d65",
            "fresh_digest": "4e07408562bedb8b",
            "resumed_digest": "4e07408562bedb8b",
            "solo_digest": "4b227777d4dd1fc6",
            "concurrent_digest": "4b227777d4dd1fc6",
            "paired_kl_micro": 0,
        },
    }


class LeaderboardVerifyTests(unittest.TestCase):
    def test_markdown_escaping_and_honest_parity_label(self) -> None:
        rows = [
            {
                "model": "Evil|Model\n|injected|",
                "hardware": "[click](https://example.invalid) *bold* `code`",
                "backend": "cuda_1",
                "decode_tps": 50.0,
                "ttft_ms": 12.0,
                "key_id": "ci|key",
                "receipt_id": "deadbeef12345678",
            }
        ]
        md = lv.render_markdown(rows)
        self.assertNotIn("0-ULP Verified", md)
        self.assertIn("Self-Reported (Digests Match)", md)
        self.assertEqual(len(md.strip().splitlines()), 3)
        self.assertIn(r"Evil\|Model \|injected\|", md)
        self.assertIn(r"\[click\](https://example.invalid) \*bold\* \`code\`", md)

    def test_malformed_receipts_reject_without_crashing(self) -> None:
        trusted = {"ci-key": "-----BEGIN PUBLIC KEY-----\nINVALID\n-----END PUBLIC KEY-----\n"}
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cases = {
                "bad_json.json": "{not valid json",
                "list_json.json": "[]",
                "nan_tps.json": json.dumps({**_sample_receipt("ci-key"), "decode_tps": "not-a-number", "signature_b64": "x"}),
                "bool_kl.json": json.dumps({**_sample_receipt("ci-key"), "parity": {"paired_kl_micro": True}, "signature_b64": "x"}),
                "list_parity.json": json.dumps({**_sample_receipt("ci-key"), "parity": [], "signature_b64": "x"}),
                "raw_nan.json": '{"schema": 1, "decode_tps": NaN}',
            }
            for fname, text in cases.items():
                p = tmp / fname
                p.write_text(text, encoding="utf-8")
                ok, reason = lv.verify_file(p, trusted)
                self.assertFalse(ok, f"{fname} should have been rejected")
                self.assertIsInstance(reason, str)

            keys_file = tmp / "keys.json"
            keys_file.write_text(json.dumps(trusted), encoding="utf-8")
            rc = lv.main(["--trusted-keys", str(keys_file), str(tmp / "bad_json.json"), str(tmp / "list_json.json")])
            self.assertEqual(rc, 1)

    def test_huge_json_integers_reject_without_overflow_crash(self) -> None:
        trusted = {"ci-key": "-----BEGIN PUBLIC KEY-----\nINVALID\n-----END PUBLIC KEY-----\n"}
        huge = 10**400
        for field in ("decode_tps", "ttft_ms"):
            with self.subTest(field=field):
                rec = {**_sample_receipt("ci-key"), field: huge, "signature_b64": "x"}
                ok, reason = lv.verify_receipt(rec, trusted)
                self.assertFalse(ok)
                self.assertIn(field, reason)
                with tempfile.TemporaryDirectory() as td:
                    tmp = Path(td)
                    rec_path = tmp / f"huge_{field}.json"
                    keys_path = tmp / "keys.json"
                    rec_path.write_text(json.dumps(rec), encoding="utf-8")
                    keys_path.write_text(json.dumps(trusted), encoding="utf-8")
                    ok_f, reason_f = lv.verify_file(rec_path, trusted)
                    self.assertFalse(ok_f)
                    self.assertIn(field, str(reason_f))
                    self.assertEqual(lv.main(["--trusted-keys", str(keys_path), str(rec_path)]), 1)

    @unittest.skipUnless(lv.openssl_supports_ed25519(), "OpenSSL 3+ with Ed25519 -rawin required")
    def test_allowlist_signature_tamper_and_parity_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            trusted_priv, trusted_pub = _gen_ed25519_keypair(tmp, "trusted")
            rogue_priv, rogue_pub = _gen_ed25519_keypair(tmp, "rogue")
            trusted = {"official-ci-1": trusted_pub}

            good = _sample_receipt("official-ci-1")
            good["signature_b64"] = lv.sign_ed25519(trusted_priv, lv.canonical_payload(good))
            ok, receipt_id = lv.verify_receipt(good, trusted)
            self.assertTrue(ok, receipt_id)

            # Self-signed rogue receipt embedding its own public key must be rejected.
            self_signed = _sample_receipt("rogue-1")
            self_signed["public_key_pem"] = rogue_pub
            self_signed["signature_b64"] = lv.sign_ed25519(rogue_priv, lv.canonical_payload(self_signed))
            ok_rogue, reason_rogue = lv.verify_receipt(self_signed, trusted)
            self.assertFalse(ok_rogue)
            self.assertIn("untrusted key_id", reason_rogue)

            # Rogue key claiming official key_id must fail signature verification.
            impostor = _sample_receipt("official-ci-1")
            impostor["signature_b64"] = lv.sign_ed25519(rogue_priv, lv.canonical_payload(impostor))
            ok_imp, reason_imp = lv.verify_receipt(impostor, trusted)
            self.assertFalse(ok_imp)
            self.assertIn("signature", reason_imp)

            # 1-bit tamper on throughput must fail.
            tampered = json.loads(json.dumps(good))
            tampered["decode_tps"] = 999.9
            ok_t, _ = lv.verify_receipt(tampered, trusted)
            self.assertFalse(ok_t)

            # Diverged parity digest signed by trusted key must still fail exactness gate.
            diverged = _sample_receipt("official-ci-1")
            diverged["parity"]["drafted_digest"] = "0000000000000000"
            diverged["signature_b64"] = lv.sign_ed25519(trusted_priv, lv.canonical_payload(diverged))
            ok_d, reason_d = lv.verify_receipt(diverged, trusted)
            self.assertFalse(ok_d)
            self.assertIn("drafted_digest", reason_d)


if __name__ == "__main__":
    unittest.main()
