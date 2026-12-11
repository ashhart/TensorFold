"""Run the real benchmark client against a deterministic in-memory streaming endpoint."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adaptive_protocol as protocol
import bench_adaptive as bench


class Stream(io.BytesIO):
    def __init__(self, payload, barrier):
        super().__init__(payload)
        self.barrier = barrier

    def __iter__(self):
        for index, line in enumerate(self.readlines()):
            yield line
            if self.barrier and index == 0:
                self.barrier.wait(timeout=5)


class Server:
    def __init__(self):
        self.salts = {}
        self.enabled = False
        self.barrier = threading.Barrier(2)
        self.requests = []

    def __call__(self, request, **kwargs):
        body = json.loads(request.data)
        if request.full_url.endswith("/detokenize"):
            value = {"prompt": "".join(map(chr, body["tokens"]))}
        elif request.full_url.endswith("/tokenize"):
            text = body["messages"][0]["content"] if "messages" in body else body["prompt"]
            value = {"tokens": list(map(ord, text))}
        else:
            return self.reply(body)
        return io.BytesIO(json.dumps(value).encode())

    def reply(self, body):
        self.requests.append(body)
        text = body["messages"][0]["content"]
        salt = body["cache_salt"]
        reuse = 4096 if salt in self.salts else 0
        self.salts[salt] = True
        count = body["max_tokens"]
        draft = body.get("draft", True)
        lines = [{"choices": [{"index": 0, "delta": {"content": "word"}}]} for _ in range(count)]
        lines.append({"choices": [{"index": 0, "finish_reason": "length"}],
                      "usage": {"prompt_tokens": len(text), "completion_tokens": count,
                                "prompt_tokens_details": {"cached_tokens": reuse}},
                      "tensorfold": {"token_sha256": protocol.digest([text, body["seed"]])},
                      "speculative": {"accepted": 3 if draft else 0, "drafted": 5 if draft else 0, "rounds": 8}})
        if self.enabled:
            lines[-1]["speculative"]["adaptive"] = {
                **dict.fromkeys(protocol.SWITCHES, True), "voted_tokens": 2 if draft else 0,
                "voted_accepted": 1 if draft else 0, "adjusted_estimates": 2 if draft else 0}
        data = "".join("data: " + json.dumps(x) + "\n" for x in lines) + "data: [DONE]\n"
        pair = threading.current_thread() != threading.main_thread()
        return Stream(data.encode(), self.barrier if pair else None)


class AdaptiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = Server()
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        cls.reports = []
        cls.paths = []
        with patch("urllib.request.urlopen", side_effect=cls.server), redirect_stdout(io.StringIO()):
            for slot in protocol.SLOTS:
                path = root / (slot + ".json")
                args = ["capture", slot, "--output", str(path), "--model", "local-test-alias",
                        "--binary", __file__, "--reps", "2", "--tokens", "16", "--backend", "metal",
                        "--checkpoint", "a" * 40, "--device", "test", "--context", "16000", "--cache-gib", "8",
                        "--ram-gib", "64", "--lanes", "2", "--launch", "same fixed settings", "--drafter", "embedded"]
                cls.server.enabled = slot.startswith("B")
                if cls.server.enabled:
                    for feature in protocol.FEATURES:
                        args += ["--feature", feature]
                if bench.main(args):
                    raise AssertionError("fixture did not qualify")
                cls.reports.append(json.loads(path.read_text()))
                cls.paths.append(str(path))

    def test_offline_replay(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(0, bench.main(["compare", *self.paths]))
        report = json.loads(out.getvalue())
        self.assertTrue(report["paired_tokens_equal"])
        self.assertEqual(len(protocol.SCHEDULE), len(report["cells"]))
        self.assertEqual(8, report["cells"]["pattern/draft"]["candidate"]["voted_tokens"])
        self.assertEqual(4096, report["cells"]["edit2/draft"]["candidate"]["cached_median"])
        self.assertGreater(report["cells"]["prose/pair"]["control"]["pair_total_tps"], 0)
        self.assertNotIn("local-test-alias", json.dumps(self.reports))

    def test_serial_isolated_and_edits_share_only_the_draft_salt(self):
        requests = self.server.requests[:len(protocol.SCHEDULE)]
        self.assertEqual(len(requests) - 2, len({r["cache_salt"] for r in requests}))
        for index in (7, 9, 11):
            self.assertEqual(requests[7]["cache_salt"], requests[index]["cache_salt"])
            self.assertFalse(requests[index - 1]["draft"])
        self.assertEqual(0.7, requests[4]["temperature"])
        self.assertEqual(requests[4]["seed"], requests[5]["seed"])

    def test_reject_invalid_evidence(self):
        changes = [(0, "token_sha256", None), (1, "token_sha256", "a" * 64), (0, "drafted", 1),
                   (0, "cached_tokens", True), (1, "cached_tokens", 1), (0, "complete", False),
                   (0, "seed", 9), (0, "tokens", 1), (1, "ttft_s", float("nan")), (len(protocol.SCHEDULE) - 2, "overlap", False),
                   (11, "cached_tokens", 0), (0, "decode_tps", 42), (0, "rounds", 0), (0, "rendered", 2), (1, "finish", None)]
        for position, key, value in changes:
            with self.subTest(position=position, key=key), self.assertRaises(ValueError):
                reports = deepcopy(self.reports)
                reports[1]["rows"][position][key] = value
                protocol.compare(reports)

    def test_recompute_overlap_and_throughput_from_clocks(self):
        reports = deepcopy(self.reports)
        left, right = reports[2]["rows"][-2:]
        left["aggregate_tps"] = right["aggregate_tps"] = 0.1
        with self.assertRaisesRegex(ValueError, "pair timing"):
            protocol.compare(reports)
        right["times_s"] = {key: value + 1 for key, value in right["times_s"].items()}
        with self.assertRaisesRegex(ValueError, "no concurrent decode"):
            protocol.compare(reports)

    def test_reject_unconfirmed_switches_and_idle_features(self):
        for change in ({"voted_tokens": 0, "voted_accepted": 0}, {"voted_accepted": 5}, {"adjusted_estimates": 0},
                       {"suffix_vote": False}, {"edit_cache": False}, {"adaptive_depth": False}):
            reports = deepcopy(self.reports)
            for row in reports[1]["rows"]:
                row["adaptive"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                protocol.compare(reports)
        reports = deepcopy(self.reports)
        reports[0]["rows"][0]["adaptive"] = reports[1]["rows"][0]["adaptive"]
        with self.assertRaisesRegex(ValueError, "on control"):
            protocol.compare(reports)

    def test_cross_run_drift_even_when_every_local_pair_agrees(self):
        for k in ("token_sha256", "ids_sha256", "output_sha256"):
            reports = deepcopy(self.reports)
            for row in reports[1]["rows"]:
                row[k] = "b" * 64
            with self.assertRaisesRegex(ValueError, "cross-run"):
                protocol.compare(reports)

    def test_reject_mixed_runs_and_empty_controls(self):
        for mutate in (lambda r: r[1]["config"].update(context=32768), lambda r: r[1].update(binary_sha256="c" * 64),
                       lambda r: r.reverse(), lambda r: r[2].update(started_ns=r[1]["started_ns"]),
                       lambda r: r[1]["rows"].pop(), lambda r: r[2]["features"].pop(),
                       lambda r: [row.update(accepted=0) for row in r[1]["rows"]]):
            reports = deepcopy(self.reports)
            mutate(reports)
            with self.assertRaises(ValueError):
                protocol.compare(reports)

    def test_comparison_failure_exits_nonzero(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(1, bench.main(["compare", *reversed(self.paths)]))


if __name__ == "__main__":
    unittest.main()
