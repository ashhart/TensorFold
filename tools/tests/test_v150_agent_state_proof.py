#!/usr/bin/env python3
"""Unit and planted-fault tests for tools/v150_agent_state_proof.py."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import session_receipt_chain as receipt_chain  # noqa: E402
import v150_agent_state_fixture as fixture  # noqa: E402
import v150_agent_state_proof as proof  # noqa: E402

MOCK_CLI_SOURCE = r'''#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import sys

PUBKEY = "a" * 64


def hhex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hfile(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sign_fields(fields):
    body = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    sig = hhex("sig1:" + body) + hhex("sig2:" + body)
    return {**fields, "public_key": PUBKEY, "signature": sig}


def parse_opts(args):
    opts, multi = {}, {}
    i = 0
    while i < len(args):
        k = args[i]
        v = args[i + 1] if i + 1 < len(args) else ""
        if k in ("--branch", "--control-hash"):
            multi.setdefault(k, []).append(v)
        else:
            opts[k] = v
        i += 2
    return opts, multi


def token_seq(seed_str, count):
    digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
    return [1 + (digest[i % len(digest)] % 90) for i in range(count)]


def hash_tokens(tokens):
    raw = b"".join(int(t).to_bytes(4, "little") for t in tokens)
    return hashlib.sha256(raw).hexdigest()


def main():
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] == "session" and args[1] == "--help":
        print("usage: tensorfold session <freeze|thaw|fork|control|verify>")
        return 0
    sub = args[1]
    opts, multi = parse_opts(args[2:])
    fault = os.environ.get("TF_TEST_FAULT", "")

    if sub == "control":
        prompt = opts["--prompt"]
        extra = opts.get("--extra-prompt", "")
        prefix_n = int(opts["--prefix"])
        steps = int(opts["--steps"])
        seed = opts.get("--seed", "0")
        temp = opts.get("--temperature", "0")
        pref = token_seq(f"pref:{prompt}:{seed}:{temp}", prefix_n)
        if fault == "short_seeded_prefix" and "--seed" in opts:
            pref = pref[:-1]
        cont = token_seq(f"cont:{prompt}:{extra}:{seed}:{temp}", steps)
        if fault == "short_seeded_cont" and "--seed" in opts:
            cont = cont[:-1]
        print(json.dumps({
            "action": "control",
            "continuation_hash": hash_tokens(cont),
            "prefix_tokens": pref,
            "continuation_tokens": cont,
            "continuation_text": "mock",
        }))
        return 0

    if sub == "freeze":
        prompt = opts["--prompt"]
        steps = int(opts["--steps"])
        seed = opts.get("--seed", "0")
        temp = opts.get("--temperature", "0")
        pref = token_seq(f"pref:{prompt}:{seed}:{temp}", steps)
        if fault == "short_seeded_prefix" and "--seed" in opts:
            pref = pref[:-1]
        state_hash = hhex(f"state:{prompt}:{seed}:{temp}")
        snap_payload = json.dumps({
            "prompt": prompt, "seed": seed, "temp": temp,
            "state_hash": state_hash, "prefix_tokens": pref,
        }, sort_keys=True).encode("utf-8")
        snap_path = Path(opts["--out"])
        snap_path.write_bytes(snap_payload)
        if "--key" in opts:
            Path(opts["--key"]).write_text("mock-private-key\n", encoding="utf-8")
        tfsnap_sha = hfile(snap_path)
        print(json.dumps({
            "action": "freeze",
            "model_digest": hfile(opts["--model"]),
            "contract_digest": hhex("contract-v1"),
            "prompt_hash": hhex(prompt),
            "state_hash": state_hash,
            "tfsnap_sha256": tfsnap_sha,
            "tfsnap_path": str(snap_path),
            "prompt_tokens": len(prompt),
            "prefix_generated_tokens": steps,
            "prefix_tokens": pref,
            "prefix_text": "mock",
            "uncompressed_bytes": len(snap_payload) * 2,
            "compressed_tfsnap_bytes": len(snap_payload),
            "compression_ratio": 2.0,
            "freeze_ms": 1.25,
            "kv_pages": 3,
            "exp_pack_pages": 2,
            "rle_pages": 1,
            "raw_pages": 0,
        }))
        return 0

    if sub == "thaw":
        snap_path = Path(opts["--in"])
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        steps = int(opts["--steps"])
        cont = token_seq(f"cont:{snap['prompt']}::{snap['seed']}:{snap['temp']}", steps)
        if fault == "short_seeded_cont" and snap["temp"] != "0":
            cont = cont[:-1]
        cont_hash = hash_tokens(cont)
        if fault == "thaw_hash_drift":
            cont_hash = ("0" if cont_hash[0] != "0" else "1") + cont_hash[1:]
        want = opts.get("--control-hash")
        exact = (cont_hash == want) if want else True
        rcpt_fields = {
            "branch_id": 0,
            "continuation_hash": cont_hash,
            "exact_match": exact,
            "state_hash": snap["state_hash"],
            "tfsnap_sha256": hfile(snap_path),
        }
        if fault == "private_receipt":
            rcpt_fields["leak"] = "/" + "Users" + "/alice/private"
        rcpt = sign_fields(rcpt_fields)
        if "--receipt" in opts:
            Path(opts["--receipt"]).write_text(json.dumps(rcpt, indent=2) + "\n", encoding="utf-8")
        if "--key" in opts:
            Path(opts["--key"]).write_text("mock-private-key\n", encoding="utf-8")
        print(json.dumps({
            "action": "thaw",
            "state_hash": snap["state_hash"],
            "continuation_hash": cont_hash,
            "exact_match": exact,
            "thaw_ms": 0.75,
            "continuation_tokens": cont,
            "continuation_text": "mock",
            "tool_state": "{}",
            "receipt": rcpt,
        }))
        return 0 if exact else 1

    if sub == "fork":
        snap_path = Path(opts["--in"])
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        steps = int(opts["--steps"])
        branches = multi.get("--branch", [])
        wants = multi.get("--control-hash", [])
        prefix = opts.get("--receipt-prefix")
        out_branches = []
        all_exact = True
        for idx, bp in enumerate(branches, start=1):
            cont = token_seq(f"cont:{snap['prompt']}:{bp}:{snap['seed']}:{snap['temp']}", steps)
            cont_hash = hash_tokens(cont)
            exact = (cont_hash == wants[idx - 1]) if idx - 1 < len(wants) else True
            all_exact = all_exact and exact
            rcpt = sign_fields({
                "branch_id": idx,
                "continuation_hash": cont_hash,
                "exact_match": exact,
                "state_hash": snap["state_hash"],
                "tfsnap_sha256": hfile(snap_path),
            })
            if fault == "tamper_fork_receipt_5" and idx == 5:
                rcpt["signature"] = ("f" if rcpt["signature"][0] != "f" else "0") + rcpt["signature"][1:]
            if prefix:
                Path(f"{prefix}-{idx}.json").write_text(json.dumps(rcpt, indent=2) + "\n", encoding="utf-8")
            out_branches.append({
                "branch_id": idx,
                "shared_prefix_pages": 3,
                "fork_ms": 0.4 + idx * 0.01,
                "continuation_hash": cont_hash,
                "exact_match": exact,
                "continuation_tokens": cont,
                "continuation_text": "mock",
                "receipt": rcpt,
            })
        print(json.dumps({
            "action": "fork",
            "parent_state_hash": snap["state_hash"],
            "shared_prefix_pages": 3,
            "root_thaw_ms": 0.5,
            "branches": out_branches,
            "all_exact_match": all_exact,
        }))
        return 0 if all_exact else 1

    if sub == "verify":
        rcpt = json.loads(Path(opts["--receipt"]).read_text(encoding="utf-8"))
        fields = {k: v for k, v in rcpt.items() if k not in ("public_key", "signature")}
        expected = sign_fields(fields)
        if "--pubkey" not in opts or "--tfsnap" not in opts:
            sys.stderr.write("missing verification context\n")
            return 2
        if fault != "bypass_ed25519_verify" and rcpt.get("signature") != expected["signature"]:
            reason = "MalformedReceipt" if fault == "wrong_tamper_error" else "InvalidSignature"
            sys.stderr.write(f"tensorfold session verify: FAILED ({reason})\n")
            return 1
        if "--pubkey" in opts and rcpt.get("public_key") != opts["--pubkey"]:
            sys.stderr.write("UntrustedPublicKey\n")
            return 1
        if "--tfsnap" in opts and rcpt.get("tfsnap_sha256") != hfile(opts["--tfsnap"]):
            sys.stderr.write("TfsnapDigestMismatch\n")
            return 1
        print(json.dumps({
            "action": "verify",
            "valid": True,
            "exact_match": rcpt["exact_match"],
            "branch_id": rcpt["branch_id"],
            "continuation_hash": rcpt["continuation_hash"],
            "public_key": rcpt["public_key"],
        }))
        return 0 if rcpt["exact_match"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
'''


class AgentStateProofTest(unittest.TestCase):
    """End-to-end and fault-injection tests for the v1.5.0 agent-state proof runner."""

    def make_mock_cli(self, root):
        script = Path(root) / "mock-tensorfold"
        script.write_text(MOCK_CLI_SOURCE, encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        return script

    def test_tiny_gguf_fixture_structure_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = fixture.write_tiny_gguf(Path(tmp) / "a.gguf")
            p2 = fixture.write_tiny_gguf(Path(tmp) / "b.gguf")
            raw1, raw2 = p1.read_bytes(), p2.read_bytes()
            self.assertEqual(raw1, raw2)
            self.assertEqual(raw1[:4], b"GGUF")
            ver, n_tensors, n_kv = struct.unpack_from("<IQQ", raw1, 4)
            self.assertEqual((ver, n_tensors, n_kv), (3, 21, 14))
            self.assertEqual(len(raw1) % 32, 0)

    def test_full_proof_suite_8way_fork_and_chains_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = self.make_mock_cli(tmp)
            out_dir = Path(tmp) / "bundle"
            scratch = Path(tmp) / "scratch-tmp"
            scratch.mkdir()
            args = proof.parse_args([
                "--binary", str(cli), "--tiny-gguf-fixture",
                "--out-dir", str(out_dir), "--branches", "8", "--rev", "v1.5.0",
            ])
            with mock.patch.object(tempfile, "tempdir", str(scratch)):
                bundle = proof.run_suite(args)
            self.assertEqual(list(scratch.rglob("ed25519-signing.key")), [])
            self.assertEqual(list(scratch.iterdir()), [])
            self.assertEqual(bundle["status"], "PASS")
            self.assertTrue(bundle["freeze_thaw"]["greedy"]["exact_match"])
            self.assertTrue(bundle["freeze_thaw"]["seeded"]["exact_match"])
            self.assertEqual(bundle["fork"]["branch_count"], 8)
            self.assertTrue(bundle["fork"]["all_exact_match"])
            self.assertTrue(bundle["fork"]["all_receipts_verified"])
            self.assertTrue(bundle["fork"]["all_chains_verified"])
            self.assertTrue(bundle["tamper_checks"]["ed25519_tamper_rejected"])
            self.assertEqual(bundle["tamper_checks"]["ed25519_tamper_fields"], ["continuation_hash", "signature"])
            self.assertTrue(bundle["tamper_checks"]["chain_tamper_rejected"])
            self.assertFalse((out_dir / "ed25519-signing.key").exists())

            self.assertTrue((out_dir / "proof-bundle.json").is_file())
            summary = (out_dir / "proof-bundle.md").read_text(encoding="utf-8")
            self.assertIn("CLI startup/help latency", summary)
            self.assertNotIn("cold-boot-to-ready", summary)
            self.assertGreaterEqual(bundle["telemetry"]["cli_startup_help_ms"], 0)
            before = {p: p.read_bytes() for p in out_dir.rglob("*") if p.is_file()}
            with mock.patch.dict(os.environ, {"TF_TEST_FAULT": "thaw_hash_drift"}):
                with self.assertRaisesRegex(ValueError, "empty directory"):
                    proof.run_suite(args)
            self.assertEqual({p: p.read_bytes() for p in out_dir.rglob("*") if p.is_file()}, before)
            chain_files = sorted((out_dir / "receipts").glob("*-chain*.json"))
            self.assertEqual(len(chain_files), 10)
            for cf in chain_files:
                rep, _ = receipt_chain.evaluate(cf)
                self.assertEqual(rep.failures, [], f"{cf.name} failed chain validation")

    def run_fault_suite(self, fault_name, expected_exc, msg_substr=None):
        with tempfile.TemporaryDirectory() as tmp:
            cli = self.make_mock_cli(tmp)
            out_dir = Path(tmp) / f"bundle-{fault_name}"
            scratch = Path(tmp) / "scratch-tmp"
            scratch.mkdir()
            args = proof.parse_args([
                "--binary", str(cli), "--tiny-gguf-fixture", "--out-dir", str(out_dir), "--branches", "8",
            ])
            with mock.patch.dict(os.environ, {"TF_TEST_FAULT": fault_name}):
                with mock.patch.object(tempfile, "tempdir", str(scratch)):
                    with self.assertRaises(expected_exc) as ctx:
                        proof.run_suite(args)
            if msg_substr:
                self.assertIn(msg_substr, str(ctx.exception))
            self.assertFalse(out_dir.exists())
            self.assertEqual(list(out_dir.parent.glob(".tf-v150-*")), [])
            self.assertEqual(list(scratch.rglob("ed25519-signing.key")), [])
            self.assertEqual(list(scratch.iterdir()), [])

    def test_planted_fault_thaw_continuation_hash_fails_red(self):
        self.run_fault_suite("thaw_hash_drift", (AssertionError, RuntimeError))

    def test_planted_fault_tampered_fork_receipt_5_fails_red(self):
        self.run_fault_suite("tamper_fork_receipt_5", (AssertionError, RuntimeError))

    def test_planted_fault_ed25519_verify_bypass_fails_red(self):
        self.run_fault_suite("bypass_ed25519_verify", AssertionError, "tampered Ed25519 receipt")

    def test_planted_fault_tampered_fork_chain_rejected_by_checker(self):
        with tempfile.TemporaryDirectory() as tmp:
            cli = self.make_mock_cli(tmp)
            out_dir = Path(tmp) / "bundle-chain-fault"
            args = proof.parse_args([
                "--binary", str(cli), "--tiny-gguf-fixture", "--out-dir", str(out_dir), "--branches", "8",
            ])
            proof.run_suite(args)
            chain5 = out_dir / "receipts" / "fork-chain-5.json"
            doc = json.loads(chain5.read_text(encoding="utf-8"))
            doc["turns"][1]["parent_receipt_sha256"] = "0" * 64
            chain5.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
            rep, _ = receipt_chain.evaluate(chain5)
            self.assertGreater(len(rep.failures), 0)

    def test_invalid_seeded_inputs_do_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            for flag, values in (("temperature", ("0", "-1", "nan", "inf", "-inf")),
                                 ("prefix-tokens", ("0", "-1")), ("cont-tokens", ("0", "-1"))):
                for value in values:
                    with self.subTest(flag=flag, value=value):
                        args = proof.parse_args([
                            "--binary", "unused", "--tiny-gguf-fixture",
                            "--out-dir", str(out), f"--{flag}={value}",
                        ])
                        with self.assertRaisesRegex(ValueError, "positive"):
                            proof.run_suite(args)
                        self.assertFalse(out.exists())

    def test_matching_short_seeded_results_cannot_pass(self):
        for fault in ("short_seeded_prefix", "short_seeded_cont"):
            with self.subTest(fault=fault):
                self.run_fault_suite(fault, AssertionError, "seeded: unexpected generated token count")

    def test_unrelated_verifier_failure_cannot_pass_tamper_check(self):
        self.run_fault_suite("wrong_tamper_error", AssertionError, "got exit 1: tensorfold session verify: FAILED (MalformedReceipt)")

    def test_private_signed_receipt_prevents_publication(self):
        self.run_fault_suite("private_receipt", AssertionError, "receipts/greedy-receipt.json contains a home-directory path")

    def test_public_bundle_hygiene_rejects_paths_ips_and_nonfinite_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "receipts").mkdir()
            (root / "proof-bundle.json").write_text('{"host": "127.0.0.1"}', encoding="utf-8")
            bad_home = "/" + "Users" + "/alice/model.gguf"
            win_home = "C:\\" + "Users" + "\\alice\\x.gguf"
            bad_ip = ".".join(("10", "0", "0", "42"))
            for name, text, error, message in (
                ("receipts/greedy-receipt.json", json.dumps({"path": win_home}), AssertionError, "home-directory"),
                ("receipts/fork-chain-8.json", json.dumps({"turns": [{"path": bad_home}]}), AssertionError, "home-directory"),
                ("receipts/http-live-receipt.json", json.dumps({"host": bad_ip}), AssertionError, "non-loopback"),
                ("receipts/seeded-receipt.json", '{"ms": NaN}', ValueError, "non-finite"),
                ("receipts/seeded-chain.json", '{"ms": 1e999}', ValueError, "non-finite"),
                ("receipts/overflow-duplicate.json", '{"ms": 1e999, "ms": 1}', ValueError, "duplicate JSON object key"),
                ("receipts/nested-duplicate.json", '{"turns": [{"ms": 1, "ms": 2}]}', ValueError, "duplicate JSON object key"),
                ("proof-bundle.md", f"host {bad_ip}", AssertionError, "non-loopback"),
            ):
                with self.subTest(name=name):
                    path = root / name
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(error, f"{name} contains .*{message}"):
                        fixture.assert_public_bundle_clean(root)
                    path.unlink()

    def test_wait_http_ready_fails_fast_on_early_server_exit(self):
        url = "http://127.0.0.1:1"
        proc = mock.Mock(returncode=42)
        proc.poll.side_effect = [None, 42]
        with mock.patch.object(proof.time, "perf_counter", return_value=0), \
             mock.patch.object(proof.LOOPBACK_OPENER, "open", side_effect=TimeoutError) as probe:
            with self.assertRaisesRegex(RuntimeError, "exited early with code 42"):
                proof.wait_http_ready(url, proc=proc)
        probe.assert_called_once_with(f"{url}/health", timeout=0.5)

    def test_wait_http_ready_bounds_probe_and_sleep_to_remaining_budget(self):
        url = "http://127.0.0.1:1"
        remaining = 0.015625
        for monitored in (False, True):
            with self.subTest(monitored=monitored):
                proc = mock.Mock(**{"poll.return_value": None}) if monitored else None
                clock = [0, 0, 1 - remaining, 1 - remaining, 1]
                with mock.patch.object(proof.time, "perf_counter", side_effect=clock), \
                     mock.patch.object(proof.time, "sleep") as sleep, \
                     mock.patch.object(proof.LOOPBACK_OPENER, "open", side_effect=TimeoutError) as probe:
                    with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                        proof.wait_http_ready(url, timeout_s=1, proc=proc)
                probe.assert_called_once_with(f"{url}/health", timeout=remaining)
                sleep.assert_called_once_with(remaining)

    def test_wait_http_ready_skips_probe_when_poll_consumes_budget(self):
        now = 0

        def poll():
            nonlocal now
            now = 1

        proc = mock.Mock(**{"poll.side_effect": poll})
        with mock.patch.object(proof.time, "perf_counter", side_effect=lambda: now), \
             mock.patch.object(proof.time, "sleep") as sleep, \
             mock.patch.object(proof.LOOPBACK_OPENER, "open", side_effect=AssertionError) as probe:
            with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                proof.wait_http_ready("http://127.0.0.1:1", timeout_s=1, proc=proc)
        probe.assert_not_called()
        sleep.assert_not_called()

    def test_loopback_http_ignores_ambient_proxy(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()
                self.wfile.write(b"ok")

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                body = json.dumps({"ok": True, "echo": json.loads(raw.decode("utf-8"))}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            proxy_env = {
                "HTTP_PROXY": "http://127.0.0.1:1",
                "http_proxy": "http://127.0.0.1:1",
                "ALL_PROXY": "http://127.0.0.1:1",
                "NO_PROXY": "",
                "no_proxy": "",
            }
            with mock.patch.dict(os.environ, proxy_env):
                boot_ms = proof.wait_http_ready(f"http://127.0.0.1:{port}", timeout_s=5.0)
                self.assertGreaterEqual(boot_ms, 0.0)
                reply = proof.http_post(f"http://127.0.0.1:{port}/echo", {"v": 1})
                self.assertEqual(reply, {"ok": True, "echo": {"v": 1}})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_energy_summary_real_vs_unavailable(self):
        self.assertFalse(fixture.summarize_energy(None, None)["available"])
        res = fixture.summarize_energy({"intel-rapl:0": 1000}, {"intel-rapl:0": 2500})
        self.assertTrue(res["available"])
        self.assertEqual(res["delta_uj"], 1500)
        self.assertEqual(res["delta_mj"], 1.5)


if __name__ == "__main__":
    unittest.main()
