"""Unit tests and planted negative controls for tools/perf_receipt.py."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import os
import unittest
import perf_receipt as pr

BASE_SHA = "a" * 40
HEAD_SHA = "b" * 40


def make_valid_receipt(base_rates=(100.0, 100.4), head_rates=(106.0, 106.5)):
    """Build a valid canonical receipt matching tools/receipt_prompts.json for testing."""
    pack, pack_sha = pr.load_pack(pr.DEFAULT_PACK)
    prompts = {}
    for i, item in enumerate(pack["prompts"]):
        tok_sha = f"{i + 1:064x}"
        out_sha = f"{i + 101:064x}"
        arm = {"tokens": 64, "prompt_tokens": 32, "cached_tokens": 0, "complete": True,
               "token_sha256": tok_sha, "output_sha256": out_sha, "tok_s": 100.0, "ttft_s": 0.1}
        prompts[item["id"]] = {"base": dict(arm), "head": dict(arm, tok_s=106.0), "token_equal": True}
    order = ["base", "head", "head", "base"]
    rounds = [
        {"index": 0, "arm": "base", "agg_tok_s": base_rates[0]},
        {"index": 1, "arm": "head", "agg_tok_s": head_rates[0]},
        {"index": 2, "arm": "head", "agg_tok_s": head_rates[1]},
        {"index": 3, "arm": "base", "agg_tok_s": base_rates[1]},
    ]
    receipt = {
        "schema": pr.SCHEMA,
        "pack_id": pack["pack_id"],
        "pack_sha256": pack_sha,
        "generated_at_utc": "2026-12-02T22:00:00Z",
        "claim": "Candidate decodes 6% faster than main with identical tokens.",
        "git": {"base_sha": BASE_SHA, "head_sha": HEAD_SHA},
        "environment": {
            "chip": "rtx-5090", "os": "linux", "arch": "x86_64",
            "checkpoint_id": "Qwen/Qwen3.8-27B@rev1", "draft": True,
            "base_binary_sha256": "1" * 64, "head_binary_sha256": "2" * 64,
        },
        "control": {
            "prompt_id": "prose_seeded", "seed_a": 424242, "seed_b": 989898,
            "base_token_sha256": "c" * 64, "alt_token_sha256": "d" * 64, "diverged": True,
        },
        "draft_check": {"prompt_id": "prose_greedy", "plain_token_sha256": f"{1:064x}",
                        "draft_token_sha256": f"{1:064x}", "equal": True},
        "order": order,
        "rounds": rounds,
        "summary": {"mean_base_tok_s": 100.2, "mean_head_tok_s": 106.25, "gain_pct": 6.038, "base_noise_pct": 0.4},
        "prompts": prompts,
        "exactness_sha256": pr.exactness_digest(prompts),
    }
    receipt["receipt_sha256"] = pr.receipt_digest(receipt)
    return receipt


class PerfReceiptTests(unittest.TestCase):
    def test_valid_receipt_passes_with_sha_and_golden_check(self):
        rec = make_valid_receipt()
        golden = {"Qwen/Qwen3.8-27B@rev1": {"prose_greedy": f"{1:064x}", "code_greedy": f"{2:064x}"}}
        errors, meta = pr.verify_receipt(rec, expect_base=BASE_SHA, expect_head=HEAD_SHA,
                                         golden=golden, require_golden=True)
        self.assertEqual(errors, [])
        self.assertTrue(meta["golden_checked"])

    def test_tampered_number_fails_receipt_hash(self):
        rec = make_valid_receipt()
        rec["rounds"][1]["agg_tok_s"] = 999.0
        errors, _ = pr.verify_receipt(rec)
        self.assertTrue(any("receipt_sha256 mismatch" in e for e in errors))

    def test_stale_head_or_base_sha_fails(self):
        rec = make_valid_receipt()
        errors, _ = pr.verify_receipt(rec, expect_base=BASE_SHA, expect_head="f" * 40)
        self.assertTrue(any("stale head_sha" in e for e in errors))

    def test_receipt_committed_after_its_measured_head_passes(self):
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as d:
            g = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            subprocess.run(["git", "init", "-q", d], check=True)
            def commit(path, text, msg):
                full = os.path.join(d, path); os.makedirs(os.path.dirname(full), exist_ok=True)
                open(full, "w").write(text)
                subprocess.run(g + ["add", "-A"], check=True); subprocess.run(g + ["commit", "-qm", msg], check=True)
                return subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
            measured = commit("src/a.zig", "a", "code")
            head = commit("docs/receipts/x/perf-receipt.json", "{}", "receipt")
            self.assertTrue(pr.receipt_only_after(measured, head, d))
            later = commit("src/a.zig", "b", "more code")
            self.assertFalse(pr.receipt_only_after(measured, later, d))
            self.assertFalse(pr.receipt_only_after(head, measured, d))

    def test_vacuous_negative_control_fails(self):
        rec = make_valid_receipt()
        rec["control"]["alt_token_sha256"] = rec["control"]["base_token_sha256"]
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        errors, _ = pr.verify_receipt(rec)
        self.assertTrue(any("negative control" in e for e in errors))

    def test_token_divergence_and_golden_mismatch_fail(self):
        rec = make_valid_receipt()
        rec["prompts"]["prose_greedy"]["head"]["token_sha256"] = "e" * 64
        rec["exactness_sha256"] = pr.exactness_digest(rec["prompts"])
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        golden = {"Qwen/Qwen3.8-27B@rev1": {"prose_greedy": f"{1:064x}"}}
        errors, _ = pr.verify_receipt(rec, golden=golden)
        self.assertTrue(any("token_sha256 mismatch" in e for e in errors))
        self.assertTrue(any("golden token_sha256 mismatch" in e for e in errors))

    def test_non_abba_order_and_noise_bound_fail(self):
        rec = make_valid_receipt(base_rates=(100.0, 105.0), head_rates=(106.0, 106.1))
        errors, _ = pr.verify_receipt(rec)
        self.assertTrue(any("noise/min floor" in e for e in errors))
        rec2 = make_valid_receipt()
        rec2["order"] = ["base", "base", "head", "head"]
        rec2["receipt_sha256"] = pr.receipt_digest(rec2)
        errors2, _ = pr.verify_receipt(rec2)
        self.assertTrue(any("mirrored ABBA" in e for e in errors2))

    def test_private_home_path_and_non_loopback_ip_rejected(self):
        rec = make_valid_receipt()
        rec["claim"] = "Tested from " + "/" + "Users" + "/alice on " + ".".join(("198", "51", "100", "4"))
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        errors, _ = pr.verify_receipt(rec)
        self.assertTrue(any("home-directory" in e for e in errors))

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for Ed25519 signing test")
    def test_ed25519_sign_verify_and_tamper_control(self):
        rec = make_valid_receipt()
        with tempfile.TemporaryDirectory() as td:
            priv, pub = Path(td) / "priv.pem", Path(td) / "pub.pem"
            subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(priv)],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            subprocess.run(["openssl", "pkey", "-in", str(priv), "-pubout", "-out", str(pub)],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            signed = pr.sign_receipt(rec, priv, "test-hw-ci")
            unverified_errors, unverified_meta = pr.verify_receipt(signed)
            self.assertEqual(unverified_errors, [])
            self.assertFalse(unverified_meta["signed"])
            req_errors, req_meta = pr.verify_receipt(signed, require_signed=True)
            self.assertTrue(any("--pubkey" in e for e in req_errors))
            self.assertFalse(req_meta["signed"])
            errors, meta = pr.verify_receipt(signed, pubkey_path=pub, require_signed=True)
            self.assertEqual(errors, [])
            self.assertTrue(meta["signed"])
            signed["claim"] = "Tampered claim"
            signed["receipt_sha256"] = pr.receipt_digest(signed)
            bad_errors, bad_meta = pr.verify_receipt(signed, pubkey_path=pub, require_signed=True)
            self.assertTrue(any("Ed25519" in e for e in bad_errors))
            self.assertFalse(bad_meta["signed"])


if __name__ == "__main__":
    unittest.main()
