"""Unit tests and planted negative controls for tools/perf_receipt.py."""
from pathlib import Path
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import os
import unittest
import perf_receipt as pr

BASE_SHA = "a" * 40
HEAD_SHA = "b" * 40


def rounds_summary(base, head):
    """The summary block the generator writes for these round rates, computed here on its own."""
    mean_base, mean_head = sum(base) / len(base), sum(head) / len(head)
    return {"mean_base_tok_s": round(mean_base, 3), "mean_head_tok_s": round(mean_head, 3),
            "gain_pct": round(((mean_head - mean_base) / max(mean_base, 1e-9)) * 100.0, 3),
            "base_noise_pct": round(((max(base) - min(base)) / max(min(base), 1e-9)) * 100.0, 3)}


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
        "summary": rounds_summary(base_rates, head_rates),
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

    def test_code_moved_into_receipts_after_its_measured_head_fails(self):
        with tempfile.TemporaryDirectory() as d:
            g = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            subprocess.run(["git", "init", "-q", d], check=True)
            os.makedirs(os.path.join(d, "src"))
            open(os.path.join(d, "src", "kernel.zig"), "w").write("pub fn k() void {}\n" * 20)
            subprocess.run(g + ["add", "-A"], check=True); subprocess.run(g + ["commit", "-qm", "code"], check=True)
            measured = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            os.makedirs(os.path.join(d, "docs", "receipts", "x"))
            subprocess.run(g + ["mv", "src/kernel.zig", "docs/receipts/x/kernel.zig"], check=True)
            subprocess.run(g + ["commit", "-qm", "move"], check=True)
            head = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            self.assertFalse(pr.receipt_only_after(measured, head, d))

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

    def test_non_finite_round_rate_fails(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(repr(bad)):
                rec = make_valid_receipt()
                rec["rounds"][1]["agg_tok_s"] = bad
                errors, _ = pr.verify_receipt(rec)
                self.assertTrue(any("non-finite" in e for e in errors), errors)
                self.assertRaises(ValueError, pr.receipt_digest, rec)
        for text in ("nan", "inf"):
            with self.subTest(text):
                rec = make_valid_receipt()
                rec["rounds"][1]["agg_tok_s"] = text
                rec["receipt_sha256"] = pr.receipt_digest(rec)
                errors, _ = pr.verify_receipt(rec)
                self.assertTrue(any("finite and positive" in e for e in errors), errors)

    def test_receipt_file_with_a_non_finite_number_fails_verify(self):
        rec = make_valid_receipt()
        del rec["receipt_sha256"]
        nan, inf = float("nan"), float("inf")
        cases = ((106.5, "106.5", 0), (nan, "NaN", 1), (inf, "Infinity", 1), (inf, "1e999", 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            for rate, literal, want in cases:
                with self.subTest(literal):
                    rec["rounds"][2]["agg_tok_s"] = rate
                    body = json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                    forged = dict(rec, receipt_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest())
                    path.write_text(json.dumps(forged).replace("Infinity", literal), encoding="utf-8")
                    run = subprocess.run([sys.executable, str(Path(pr.__file__)), "verify", str(path)],
                                         capture_output=True, text=True, check=False)
                    self.assertEqual(run.returncode, want, run.stdout + run.stderr)
                    self.assertNotIn("Traceback", run.stderr)

    def test_private_home_path_and_non_loopback_ip_rejected(self):
        rec = make_valid_receipt()
        rec["claim"] = "Tested from " + "/" + "Users" + "/alice on " + ".".join(("198", "51", "100", "4"))
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        errors, _ = pr.verify_receipt(rec)
        self.assertTrue(any("home-directory" in e for e in errors))

    def test_ipv4_with_a_zero_padded_octet_is_still_a_private_address(self):
        cases = ((("192", "168", "1", "7"), True), (("192", "168", "001", "7"), True), (("10", "0", "0", "05"), True),
                 (("172", "016", "4", "9"), True), (("169", "254", "01", "1"), True), (("8", "8", "8", "8"), True),
                 (("13", "3", "1", "008"), False), (("127", "0", "0", "1"), False), (("999", "1", "1", "1"), False))
        for octets, private in cases:
            with self.subTest(octets):
                leak = pr.has_private_text("measured against " + ".".join(octets))
                self.assertEqual("IPv4" in leak, private)

    @unittest.skipUnless(shutil.which("openssl"), "openssl required for Ed25519 signing test")
    def test_skipped_logprobs_prompt_verifies(self):
        rec = make_valid_receipt()
        rec["prompts"]["logprobs_long"] = {
            "base": {"skipped": pr.SKIP_REASON}, "head": {"skipped": pr.SKIP_REASON}}
        rec["exactness_sha256"] = pr.exactness_digest(rec["prompts"])
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        errors, _ = pr.verify_receipt(rec)
        self.assertEqual(errors, [])

    def test_skipped_plain_prompt_fails(self):
        rec = make_valid_receipt()
        rec["prompts"]["prose_greedy"] = {
            "base": {"skipped": pr.SKIP_REASON}, "head": {"skipped": pr.SKIP_REASON}}
        rec["exactness_sha256"] = pr.exactness_digest(rec["prompts"])
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        errors, _ = pr.verify_receipt(rec)
        self.assertTrue(any("not a logprobs prompt" in e for e in errors))

    def test_skip_with_other_reason_fails(self):
        rec = make_valid_receipt()
        rec["prompts"]["logprobs_long"] = {
            "base": {"skipped": "skipped: server too busy"}, "head": {"skipped": pr.SKIP_REASON}}
        rec["exactness_sha256"] = pr.exactness_digest(rec["prompts"])
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        errors, _ = pr.verify_receipt(rec)
        self.assertTrue(any("skipped with a different reason" in e for e in errors))

    def test_skip_in_one_arm_only_fails(self):
        rec = make_valid_receipt()
        rec["prompts"]["logprobs_long"] = {
            "base": {"skipped": pr.SKIP_REASON}, "head": rec["prompts"]["logprobs_long"]["head"]}
        rec["exactness_sha256"] = pr.exactness_digest(rec["prompts"])
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        errors, _ = pr.verify_receipt(rec)
        self.assertTrue(any("skipped on the" in e and "arm only" in e for e in errors))

    def test_prompt_complete_flag_must_be_the_boolean_true(self):
        for arm in ("base", "head"):
            for value, passes in ((True, True), (False, False), ("false", False), ("no", False), (1, False)):
                with self.subTest(arm=arm, value=value):
                    rec = make_valid_receipt()
                    rec["prompts"]["prose_greedy"][arm]["complete"] = value
                    rec["exactness_sha256"] = pr.exactness_digest(rec["prompts"])
                    rec["receipt_sha256"] = pr.receipt_digest(rec)
                    errors, _ = pr.verify_receipt(rec)
                    self.assertEqual(not any("incomplete or empty" in e for e in errors), passes, errors)

    def test_draft_check_equal_flag_must_be_the_boolean_true(self):
        for value, passes in ((True, True), (False, False), ("false", False), ("no", False), (1, False)):
            with self.subTest(value=value):
                rec = make_valid_receipt()
                rec["draft_check"]["equal"] = value
                rec["receipt_sha256"] = pr.receipt_digest(rec)
                errors, _ = pr.verify_receipt(rec)
                self.assertEqual(not any("draft_check failed" in e for e in errors), passes, errors)

    def test_draft_check_needs_two_equal_token_hashes(self):
        same, other = f"{1:064x}", f"{2:064x}"
        cases = (
            ("as generated", {"plain_token_sha256": same, "draft_token_sha256": same, "equal": True}, True),
            ("no draft run", None, True),
            ("hashes differ", {"plain_token_sha256": same, "draft_token_sha256": other, "equal": True}, False),
            ("draft hash missing", {"plain_token_sha256": same, "equal": True}, False),
            ("both hashes missing", {"equal": True}, False),
            ("not hashes", {"plain_token_sha256": "x", "draft_token_sha256": "x", "equal": True}, False),
            ("empty hashes", {"plain_token_sha256": "", "draft_token_sha256": "", "equal": True}, False),
            ("hashes are numbers", {"plain_token_sha256": 10 ** 63, "draft_token_sha256": 10 ** 63, "equal": True}, False),
            ("not an object", "yes", False),
            ("a list", [True], False),
        )
        for label, draft_check, passes in cases:
            with self.subTest(label):
                rec = make_valid_receipt()
                rec["draft_check"] = draft_check
                rec["receipt_sha256"] = pr.receipt_digest(rec)
                errors, _ = pr.verify_receipt(rec)
                self.assertEqual(not any("draft_check failed" in e for e in errors), passes, errors)

    def test_summary_must_match_the_rounds(self):
        cases = (("as generated", {}, True), ("gain", {"gain_pct": 500.0}, False),
                 ("mean base", {"mean_base_tok_s": 20.0}, False), ("mean head", {"mean_head_tok_s": 999.0}, False),
                 ("noise", {"base_noise_pct": 0.0}, False), ("gain as text", {"gain_pct": "6.038"}, False),
                 ("missing", None, False), ("not an object", [], False), ("extra field", {"note": "kept"}, True))
        for name, change, passes in cases:
            with self.subTest(name):
                rec = make_valid_receipt()
                if isinstance(change, dict):
                    rec["summary"].update(change)
                elif change is None:
                    del rec["summary"]
                else:
                    rec["summary"] = change
                rec["receipt_sha256"] = pr.receipt_digest(rec)
                errors, _ = pr.verify_receipt(rec)
                self.assertEqual(not any("summary does not match" in e for e in errors), passes, errors)
                self.assertEqual(errors == [], passes, errors)

    def test_summary_bool_is_not_a_number(self):
        for field, value, passes in (("base_noise_pct", 0.0, True), ("base_noise_pct", False, False),
                                     ("gain_pct", 1.0, True), ("gain_pct", True, False), ("mean_base_tok_s", 100, True)):
            with self.subTest(field=field, value=value):
                rec = make_valid_receipt(base_rates=(100.0, 100.0), head_rates=(101.0, 101.0))
                self.assertEqual(rec["summary"][field], value)
                rec["summary"][field] = value
                rec["receipt_sha256"] = pr.receipt_digest(rec)
                self.assertEqual(pr.verify_receipt(rec)[0] == [], passes)

    def test_summary_is_checked_when_no_speedup_is_required(self):
        rec = make_valid_receipt(head_rates=(100.1, 100.3))
        self.assertEqual(pr.verify_receipt(rec, require_speedup=False)[0], [])
        rec["summary"]["gain_pct"] = 12.0
        rec["receipt_sha256"] = pr.receipt_digest(rec)
        errors, _ = pr.verify_receipt(rec, require_speedup=False)
        self.assertEqual(errors, ["summary does not match the rounds' agg_tok_s measurements"])

    def test_unchanged_full_receipt_still_verifies(self):
        rec = make_valid_receipt()
        errors, _ = pr.verify_receipt(rec)
        self.assertEqual(errors, [])

    def test_run_arm_round_records_logprobs_skip_and_continues(self):
        """A logprobs prompt the server refuses is recorded as a skip; other prompts still run."""
        import urllib.error
        refused = urllib.error.HTTPError(
            "http://127.0.0.1:1/v1/chat/completions", 400, "Bad Request",
            {"Content-Type": "application/json"},
            io.BytesIO(json.dumps({"error": {"message": pr.LOGPROBS_REFUSAL,
                                              "type": "invalid_request_error"}}).encode()))
        measured = {"tokens": 64, "prompt_tokens": 32, "cached_tokens": 0, "complete": True,
                    "token_sha256": "a" * 64, "output_sha256": "b" * 64, "tok_s": 100.0,
                    "ttft_s": 0.1, "wall_s": 1.0}
        calls = []

        def fake_stream(url, model, prompt, draft, seed_override=None, api_key="", timeout=300):
            calls.append(prompt["id"])
            if prompt.get("logprobs"):
                raise refused
            return dict(measured)

        pack, _ = pr.load_pack()
        logprobs_prompt = next(p for p in pack["prompts"] if p.get("logprobs"))
        plain_prompt = next(p for p in pack["prompts"] if not p.get("logprobs"))
        orig = pr._stream_chat
        pr._stream_chat = fake_stream
        try:
            out = pr._run_arm_round("http://127.0.0.1:1", "m", [plain_prompt, logprobs_prompt],
                                    False, "")
        finally:
            pr._stream_chat = orig
        self.assertEqual(calls, [plain_prompt["id"], logprobs_long_id := logprobs_prompt["id"]])
        self.assertEqual(out["prompts"][logprobs_prompt["id"]]["skipped"], pr.SKIP_REASON)
        self.assertEqual(out["prompts"][plain_prompt["id"]]["token_sha256"], "a" * 64)
        self.assertEqual(out["agg_tok_s"], round(64 / max(max(1.0 - 0.1, 1e-6), 1e-6), 3))

    def test_run_arm_round_reraises_other_refusals(self):
        """A non-logprobs refusal still stops the run."""
        import urllib.error
        refused = urllib.error.HTTPError(
            "http://127.0.0.1:1/v1/chat/completions", 400, "Bad Request",
            {"Content-Type": "application/json"},
            io.BytesIO(json.dumps({"error": {"message": "this engine decodes greedily only",
                                              "type": "invalid_request_error"}}).encode()))

        def fake_stream(url, model, prompt, draft, seed_override=None, api_key="", timeout=300):
            raise refused

        pack, _ = pr.load_pack()
        logprobs_prompt = next(p for p in pack["prompts"] if p.get("logprobs"))
        orig = pr._stream_chat
        pr._stream_chat = fake_stream
        try:
            with self.assertRaises(urllib.error.HTTPError):
                pr._run_arm_round("http://127.0.0.1:1", "m", [logprobs_prompt], False, "")
        finally:
            pr._stream_chat = orig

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
