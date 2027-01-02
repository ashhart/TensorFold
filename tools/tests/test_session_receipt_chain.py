"""Host tests for the v0 turn-chained session receipt checker."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SESSION = "sess-0000-0000-0001"
DOMAIN = "tensorfold-session-receipt-v0"
TOOLS = Path(__file__).resolve().parents[1]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _load(name, path):
    """Load a tools module by path so the tests work regardless of PYTHONPATH."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


EXACT = _load("exact_receipt", TOOLS / "exact_receipt.py")
PERF = _load("perf_receipt", TOOLS / "perf_receipt.py")
MOD = _load("session_receipt_chain", TOOLS / "session_receipt_chain.py")


def _canonical(obj):
    """Serialize deterministically the way both receipt formats define canonical bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _sha(obj):
    """Return the lowercase SHA-256 hex digest of the canonical JSON of obj."""
    return hashlib.sha256(_canonical(obj)).hexdigest()


def _text_sha(text):
    """Return the lowercase SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _token_sha(ids):
    """Return the exact_receipt token digest for a list of token ids."""
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _make_turn(index, parent_receipt, parent_state):
    """Build one deterministic turn with every preimage present."""
    tokens = [100 + index, 200 + index, 300 + index]
    args = {"table": "rows", "row": index}
    descriptor = {"snapshot": "tfsnap", "slot": index}
    return {
        "version": "0",
        "session_id": SESSION,
        "turn_index": index,
        "parent_receipt_sha256": parent_receipt,
        "request": {
            "prompt_sha256": _text_sha(f"prompt-{index}"),
            "tokens_in": 120 + index,
            "seed": None,
            "temperature": 0.0,
        },
        "response": {
            "tokens_sha256": _token_sha(tokens),
            "tokens": tokens,
            "finish_reason": "stop",
            "tool_calls": [{"name": "lookup", "args_sha256": _sha(args), "args": args}],
        },
        "state": {
            "state_sha256": _sha(descriptor),
            "parent_state_sha256": parent_state,
            "tfsnap_sha256": None,
            "kv_fork_id": None,
            "descriptor": descriptor,
        },
        "engine": {
            "version": "1.0.0",
            "backend": "cpu",
            "tp_ranks": 1,
            "model": "Example-Model",
            "adapter_sha256": None,
        },
        "signature": None,
        "notes": None,
    }


def _receipt(turn):
    """Hash a turn without its notes and signature fields."""
    body = {key: value for key, value in turn.items() if key not in ("notes", "signature")}
    return _sha(body)


def _fixture():
    """Build a valid three-turn chain with linked receipts and state digests."""
    turns = []
    parent_receipt = None
    parent_state = None
    for index in range(3):
        turn = _make_turn(index, parent_receipt, parent_state)
        turns.append(turn)
        parent_receipt = _receipt(turn)
        parent_state = turn["state"]["state_sha256"]
    return {
        "chain_version": "0",
        "session_id": SESSION,
        "head": _receipt(turns[-1]),
        "turns": turns,
    }


def _relink(chain):
    """Recompute parent links and the head after an allowed state field edit."""
    previous_receipt, previous_state = None, None
    for turn in chain["turns"]:
        turn["parent_receipt_sha256"] = previous_receipt
        turn["state"]["parent_state_sha256"] = previous_state
        previous_receipt = _receipt(turn)
        previous_state = turn["state"]["state_sha256"]
    chain["head"] = previous_receipt
    return chain


class SessionReceiptChainTests(unittest.TestCase):
    def run_cli(self, chain, flag="--check", raw=None):
        """Write a chain document to a temporary file and run the checker CLI on it."""
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "chain.json"
            text = raw if raw is not None else json.dumps(chain)
            target.write_text(text, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(TOOLS / "session_receipt_chain.py"), flag, str(target)],
                capture_output=True, text=True, timeout=60,
            )

    def failures(self, result):
        """Parse FAIL lines into (where, name, detail) entries."""
        entries = []
        for line in result.stdout.splitlines():
            if line.startswith("FAIL "):
                parts = line.split(" ", 3)
                self.assertEqual(len(parts), 4, line)
                entries.append((parts[1], parts[2], parts[3]))
        return entries

    def assert_failure(self, result, name, where=None):
        """Assert exit 1 and a named FAIL entry, optionally at the given location."""
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        entries = self.failures(result)
        self.assertTrue(entries, result.stdout)
        matched = [entry for entry in entries if entry[1] == name and (where is None or where in entry[0])]
        self.assertTrue(matched, f"no FAIL {name} at {where}; got {entries}")

    def test_valid_chain_passes_check_and_head(self):
        chain = _fixture()
        result = self.run_cli(chain)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("RESULT: PASS  head=" + chain["head"], result.stdout)
        self.assertIn("turns: 3; signatures_present: 0 (Ed25519 not verified)", result.stdout)
        head = self.run_cli(chain, "--head")
        self.assertEqual(head.returncode, 0, head.stdout + head.stderr)
        self.assertEqual(head.stdout, chain["head"] + "\n")
        self.assertNotIn("RESULT", head.stdout)

    def test_unknown_versions_refused(self):
        chain = _fixture()
        chain["chain_version"] = "1"
        self.assert_failure(self.run_cli(chain), "version", "chain")
        chain = _fixture()
        chain["turns"][1]["version"] = "1"
        self.assert_failure(self.run_cli(chain), "version", "turn[1]")

    def test_parent_link_missing_and_mismatched(self):
        chain = _fixture()
        chain["turns"][1]["parent_receipt_sha256"] = None
        self.assert_failure(self.run_cli(chain), "parent_receipt_sha256", "turn[1].parent_receipt_sha256")
        chain = _fixture()
        chain["turns"][1]["parent_receipt_sha256"] = _text_sha("other receipt")
        self.assert_failure(self.run_cli(chain), "parent_receipt_sha256", "turn[1].parent_receipt_sha256")

    def test_malformed_hex_refused_naming_field(self):
        chain = _fixture()
        chain["turns"][1]["parent_receipt_sha256"] = chain["turns"][1]["parent_receipt_sha256"].upper()
        self.assert_failure(self.run_cli(chain), "hex", "turn[1].parent_receipt_sha256")
        chain = _fixture()
        chain["turns"][0]["request"]["prompt_sha256"] = chain["turns"][0]["request"]["prompt_sha256"][:-1]
        self.assert_failure(self.run_cli(chain), "hex", "turn[0].request.prompt_sha256")
        chain = _fixture()
        chain["turns"][1]["response"]["tokens_sha256"] += "0"
        self.assert_failure(self.run_cli(chain), "hex", "turn[1].response.tokens_sha256")

    def test_state_link_mismatch_refused(self):
        chain = _fixture()
        chain["turns"][1]["state"]["parent_state_sha256"] = _text_sha("other state")
        self.assert_failure(self.run_cli(chain), "parent_state_sha256", "turn[1].state.parent_state_sha256")

    def test_single_field_tamper_breaks_child_link_and_last_head(self):
        chain = _fixture()
        chain["turns"][1]["response"]["finish_reason"] = "length"
        self.assert_failure(self.run_cli(chain), "parent_receipt_sha256", "turn[2].parent_receipt_sha256")
        chain = _fixture()
        chain["turns"][2]["response"]["finish_reason"] = "length"
        self.assert_failure(self.run_cli(chain), "head", "chain")

    def test_declared_head_altered_refused(self):
        chain = _fixture()
        chain["head"] = _text_sha("other head")
        self.assert_failure(self.run_cli(chain), "head", "chain")

    def test_recomputation_mismatches(self):
        chain = _fixture()
        chain["turns"][1]["response"]["tokens"] = [1, 2, 3]
        self.assert_failure(self.run_cli(chain), "tokens_sha256", "turn[1].response")
        chain = _fixture()
        chain["turns"][1]["response"]["tool_calls"][0]["args"] = {"table": "other", "row": 1}
        self.assert_failure(self.run_cli(chain), "args_sha256", "turn[1].response.tool_calls[0]")
        chain = _fixture()
        chain["turns"][1]["state"]["descriptor"] = {"snapshot": "tfsnap", "slot": 99}
        self.assert_failure(self.run_cli(chain), "state_sha256", "turn[1].state")

    def signature_template(self):
        """Return a valid-shape Ed25519 signature field."""
        return {"alg": "ed25519", "domain": DOMAIN, "public_key": "a" * 64, "signature": "b" * 128}

    def test_signature_shape_only(self):
        chain = _fixture()
        chain["turns"][0]["signature"] = self.signature_template()
        chain["turns"][0]["signature"]["domain"] = "other-domain"
        self.assert_failure(self.run_cli(chain), "signature.format", "turn[0].signature")
        chain = _fixture()
        chain["turns"][0]["signature"] = self.signature_template()
        chain["turns"][0]["signature"]["alg"] = "rsa"
        self.assert_failure(self.run_cli(chain), "signature.format", "turn[0].signature")
        chain = _fixture()
        chain["turns"][0]["signature"] = self.signature_template()
        chain["turns"][0]["signature"]["signature"] = "b" * 127
        self.assert_failure(self.run_cli(chain), "signature.format", "turn[0].signature")
        chain = _fixture()
        chain["turns"][2]["signature"] = self.signature_template()
        result = self.run_cli(chain)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("signatures_present: 1 (Ed25519 not verified)", result.stdout)

    def test_notes_excluded_and_unknown_keys_refused(self):
        chain = _fixture()
        chain["turns"][1]["notes"] = {"label": "changed"}
        chain["turns"][2]["notes"] = {"anything": [1, 2, 3]}
        result = self.run_cli(chain)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("RESULT: PASS", result.stdout)
        chain = _fixture()
        chain["extra"] = True
        self.assert_failure(self.run_cli(chain), "keys", "chain")
        chain = _fixture()
        chain["turns"][1]["extra"] = True
        self.assert_failure(self.run_cli(chain), "keys", "turn[1]")

    def test_cross_tool_conventions(self):
        ids = [11, 22, 33]
        self.assertEqual(MOD.token_sha256(ids), EXACT.token_sha256(ids))
        self.assertEqual(MOD.token_sha256(ids), _token_sha(ids))
        obj = {"z": [1, {"b": True, "a": None}], "a": "caf\u00e9"}
        self.assertEqual(MOD.canonical_json(obj), PERF.canonical_json(obj))
        self.assertEqual(MOD.canonical_json(obj), _canonical(obj))

    def test_malformed_json_and_nan_constant_fail_cleanly(self):
        nan_chain = ('{"chain_version": "0", "session_id": "sess-0000-0000-0001", '
                     + '"head": "' + "0" * 64 + '", "turns": [NaN]}')
        for raw in ("not json", nan_chain):
            with self.subTest(raw=raw[:20]):
                result = self.run_cli(None, raw=raw)
                self.assert_failure(result, "json", "document")
                self.assertNotIn("Traceback", result.stdout + result.stderr)

    def test_valid_fixture_is_a_pass_negative_control(self):
        result = self.run_cli(_fixture())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("RESULT: PASS", result.stdout)

    def test_head_mode_fails_on_tamper_and_missing_file_is_named(self):
        chain = _fixture()
        chain["head"] = _text_sha("other head")
        result = self.run_cli(chain, "--head")
        self.assert_failure(result, "head", "chain")
        self.assertNotIn("RESULT", result.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "absent.json"
            got = subprocess.run(
                [sys.executable, str(TOOLS / "session_receipt_chain.py"), "--check", str(missing)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(got.returncode, 2, got.stdout + got.stderr)
            self.assertIn("ERROR:", got.stderr)
            self.assertNotIn("Traceback", got.stdout + got.stderr)

    def test_document_nesting_limit_in_notes(self):
        chain = _fixture()
        # Chain, turns, turn and notes consume four levels. Quoted brackets do not count.
        value = 'quoted "[' + '{"' * 256 + '\\'
        for _ in range(252):
            value = [value]
        notes = chain["turns"][0]["notes"] = {"nested": value}
        for flag in ("--check", "--head"):
            result = self.run_cli(chain, flag)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        notes["nested"] = {"extra": value}
        for flag in ("--check", "--head"):
            result = self.run_cli(chain, flag)
            self.assert_failure(result, "json", "document")
            self.assertEqual(self.failures(result), [("document", "json", "JSON nesting too deep")])

    def test_nesting_beyond_decoder_recursion_limit_fails_cleanly(self):
        raw = "[" * 2000 + "]" * 2000
        for flag in ("--check", "--head"):
            result = self.run_cli(None, flag, raw=raw)
            self.assert_failure(result, "json", "document")
            self.assertNotIn("Traceback", result.stderr)

    def test_overflow_floats_refused_as_document_json(self):
        raws = []
        chain = _fixture()
        chain["turns"][1]["response"]["tool_calls"][0]["args"] = {"table": "OVERFLOW", "row": 1}
        raws.append(("args", json.dumps(chain).replace('"OVERFLOW"', "1e309")))
        chain = _fixture()
        chain["turns"][1]["state"]["descriptor"] = {"snapshot": "OVERFLOW", "slot": 1}
        raws.append(("descriptor", json.dumps(chain).replace('"OVERFLOW"', "1e309")))
        chain = _fixture()
        chain["turns"][1]["notes"] = {"x": "OVERFLOW"}
        raws.append(("notes", json.dumps(chain).replace('"OVERFLOW"', "1e309")))
        for label, raw in raws:
            with self.subTest(label=label):
                self.assertIn("1e309", raw)
                result = self.run_cli(None, raw=raw)
                self.assert_failure(result, "json", "document")
                self.assertNotIn("Traceback", result.stdout + result.stderr)
                self.assertNotIn("RESULT: PASS", result.stdout)

    def test_duplicate_json_keys_refused_as_document_json(self):
        base = json.dumps(_fixture())
        cases = {
            "chain": base.replace('"chain_version": "0"',
                                  '"chain_version": "0", "chain_version": "0"', 1),
            "response": base.replace('"finish_reason": "stop"',
                                     '"finish_reason": "stop", "finish_reason": "stop"', 1),
            "args": base.replace('"args": {"table": "rows", "row": 0}',
                                 '"args": {"table": "rows", "row": 0, "row": 1}', 1),
        }
        for label, raw in cases.items():
            with self.subTest(level=label):
                self.assertNotEqual(raw, base)
                result = self.run_cli(None, raw=raw)
                self.assert_failure(result, "json", "document")
                self.assertNotIn("Traceback", result.stdout + result.stderr)

    def test_finish_reason_charset_and_spoof_refused(self):
        for value in ("stop\nRESULT: PASS  head=", "stop\t", "stop\x07", "stop\x7f", ""):
            with self.subTest(value=value):
                chain = _fixture()
                chain["turns"][0]["response"]["finish_reason"] = value
                result = self.run_cli(chain)
                self.assert_failure(result, "finish_reason", "turn[0].response.finish_reason")
                self.assertNotIn("RESULT: PASS", result.stdout)
        chain = _fixture()
        chain["turns"][0]["response"]["finish_reason"] = "stop\nRESULT: PASS  head="
        result = self.run_cli(chain)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stdout + result.stderr)
        for line in result.stdout.splitlines():
            self.assertFalse(line.startswith("RESULT: PASS"), line)

    def test_turn_row_uses_placeholder_for_invalid_values(self):
        chain = _fixture()
        chain["turns"][0]["parent_receipt_sha256"] = "bad\nRESULT: PASS"
        result = self.run_cli(chain)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        row = [line for line in result.stdout.splitlines() if line.startswith("turn 0:")][0]
        self.assertIn("parent=-", row)
        self.assertNotIn("RESULT: PASS", result.stdout)

    def test_parent_link_failures_name_both_turns(self):
        chain = _fixture()
        chain["turns"][1]["parent_receipt_sha256"] = _text_sha("other receipt")
        result = self.run_cli(chain)
        self.assert_failure(result, "parent_receipt_sha256", "turn[1].parent_receipt_sha256")
        entries = [entry for entry in self.failures(result)
                   if entry[0] == "turn[1].parent_receipt_sha256"]
        self.assertTrue(any("turn[0] receipt" in entry[2] for entry in entries), entries)
        self.assertIn("turn[1]", result.stdout)
        chain = _fixture()
        chain["turns"][1]["state"]["parent_state_sha256"] = _text_sha("other state")
        result = self.run_cli(chain)
        self.assert_failure(result, "parent_state_sha256", "turn[1].state.parent_state_sha256")
        entries = [entry for entry in self.failures(result)
                   if entry[0] == "turn[1].state.parent_state_sha256"]
        self.assertTrue(any("turn[0] state" in entry[2] for entry in entries), entries)

    def test_turn_index_gap_duplicate_and_boolean_refused(self):
        for value, label in ((3, "gap"), (0, "duplicate"), (True, "boolean")):
            with self.subTest(case=label):
                chain = _fixture()
                chain["turns"][1]["turn_index"] = value
                self.assert_failure(self.run_cli(chain), "turn_index", "turn[1].turn_index")

    def test_session_id_mismatch_and_invalid_format_refused(self):
        chain = _fixture()
        chain["turns"][1]["session_id"] = "sess-0000-0000-0002"
        self.assert_failure(self.run_cli(chain), "session_id", "turn[1].session_id")
        for value in ("short", "bad id!", "A" * 129):
            with self.subTest(value=value[:12]):
                chain = _fixture()
                chain["session_id"] = value
                self.assert_failure(self.run_cli(chain), "session_id", "chain.session_id")

    def test_turn_zero_parents_must_be_null_and_turn_one_state_required(self):
        chain = _fixture()
        chain["turns"][0]["parent_receipt_sha256"] = _text_sha("x")
        self.assert_failure(self.run_cli(chain), "parent_receipt_sha256", "turn[0]")
        chain = _fixture()
        chain["turns"][0]["state"]["parent_state_sha256"] = _text_sha("x")
        self.assert_failure(self.run_cli(chain), "parent_state_sha256", "turn[0].state")
        chain = _fixture()
        chain["turns"][1]["state"]["parent_state_sha256"] = None
        self.assert_failure(self.run_cli(chain), "parent_state_sha256", "turn[1].state")

    def test_kv_fork_id_validation(self):
        chain = _fixture()
        chain["turns"][1]["state"]["kv_fork_id"] = "kvf_" + "0123456789abcdef" * 2
        _relink(chain)
        result = self.run_cli(chain)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("RESULT: PASS", result.stdout)
        for value in ("foo_" + "a" * 32, "kvf_" + "A" * 32, "kvf_" + "a" * 31, "kvf_" + "g" * 32):
            with self.subTest(value=value):
                chain = _fixture()
                chain["turns"][1]["state"]["kv_fork_id"] = value
                self.assert_failure(self.run_cli(chain), "kv_fork_id", "turn[1].state")

    def test_recompute_guard_fails_named_check_without_traceback(self):
        rep = MOD.Report()
        response = {"tokens_sha256": "0" * 64, "tokens": None, "finish_reason": "stop",
                    "tool_calls": [{"name": "x", "args_sha256": "0" * 64,
                                    "args": {"x": float("inf")}}]}
        MOD.check_response(rep, response, "turn[0].response")
        self.assertIn("args_sha256", [name for _, name, _ in rep.failures])
        state = {"state_sha256": "0" * 64, "parent_state_sha256": None, "tfsnap_sha256": None,
                 "kv_fork_id": None, "descriptor": {"x": object()}}
        MOD.check_state(rep, state, "turn[0].state")
        self.assertIn("state_sha256", [name for _, name, _ in rep.failures])

    def test_is_number_requires_finite_values(self):
        self.assertFalse(MOD.is_number(float("inf")))
        self.assertFalse(MOD.is_number(float("nan")))
        self.assertFalse(MOD.is_number(True))
        self.assertTrue(MOD.is_number(0))
        self.assertTrue(MOD.is_number(1.5))


if __name__ == "__main__":
    unittest.main()
