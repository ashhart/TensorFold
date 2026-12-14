"""Host tests for EK prompts, wire batches, summaries and exactness comparisons."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

BOXQ = Path(__file__).resolve().parents[1] / "boxq"
sys.path.insert(0, str(BOXQ))
import ek_cells  # noqa: E402
import ek_parse  # noqa: E402
import ek_prompts  # noqa: E402
from ek_fixture import BASH, PLAN  # noqa: E402


def fake_tokenize(content: str) -> list[int]:
    return [ord(ch) % 251 for ch in content[::4]]


class Reply:
    """A urlopen result: iterable SSE lines, or one JSON body through read()."""

    def __init__(self, lines=None, body=b""):
        self.lines, self.body = lines or [], body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return iter(self.lines)

    def read(self):
        return self.body


class Fake:
    """In-process deterministic completion server; diverge_at changes a drafted token."""
    diverge_at = None

    def urlopen(self, req, timeout=None):
        path = req.full_url.split("://", 1)[1].split("/", 1)[1]
        body = json.loads(req.data)
        if path == "tokenize":
            return Reply(body=json.dumps({"count": 0, "tokens": fake_tokenize(body["messages"][0]["content"])}).encode())
        context = list(body["prompt"])
        for _ in range(body["max_tokens"]):  # autoregressive: each token is a function of the two before it
            context.append((31 * context[-1] + 7 * context[-2] + body.get("seed", 0)) % 997)
        ids = context[len(body["prompt"]):]
        if Fake.diverge_at is not None and body.get("draft", True):
            ids[Fake.diverge_at] += 1
        frames = []
        for at in range(0, len(ids), 3):
            frames.append({"object": "tensorfold.token.chunk", "version": 1, "id": "cmpl-fake", "model": "ek", "offset": at, "token_ids": ids[at:at + 3]})
            entry = {"a": -0.1, "b": -2.6} if body.get("logprobs") else None
            frames.append({"id": "cmpl-fake", "model": "ek", "tensorfold_stream": {"version": 1, "token_count": at + len(ids[at:at+3]), "token_id": ids[min(at+2, len(ids)-1)]}, "choices": [{"text": "x", "logprobs": {"top_logprobs": [entry]} if entry else None}]})
        frames.append({"id": "cmpl-fake", "model": "ek", "tensorfold_stream": {"version": 1, "token_count": len(ids), "token_id": ids[-1]}, "choices": [], "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": len(ids), "prompt_tokens_details": {"cached_tokens": 0}},
                       "tensorfold": {"token_ids": ids, "token_sha256": ek_prompts.digest(ids), "prefill_seconds": 0.01},
                       "speculative": {"rounds": 4, "accepted": 6, "drafted": 8} if body.get("draft", True) else {}})
        return Reply(lines=[b"data: " + json.dumps(f).encode() + b"\n" for f in frames] + [b"data: [DONE]\n"])

    def __enter__(self):
        self.patch = mock.patch("urllib.request.urlopen", self.urlopen)
        self.patch.start()
        return "http://fake"

    def __exit__(self, *exc):
        self.patch.stop()
        Fake.diverge_at = None


class Prompts(unittest.TestCase):
    def test_texts_are_deterministic_and_recall_holds_the_needle(self):
        for kind in (*ek_prompts.KINDS, "recall"):
            self.assertEqual(ek_prompts.text(kind, 40), ek_prompts.text(kind, 40))
            self.assertTrue(ek_prompts.text(kind, 40).endswith(ek_prompts.QUESTION[kind]))
        self.assertIn(ek_prompts.NEEDLE, ek_prompts.text("recall", 40))
        self.assertNotEqual(ek_prompts.text("prose", 40, seed=1), ek_prompts.text("prose", 40, seed=2))

    def test_fit_lands_inside_the_budget(self):
        for kind in ek_prompts.KINDS:
            ids, units = ek_prompts.fit(fake_tokenize, kind, 3000)
            self.assertTrue(2700 <= len(ids) <= 3000, (kind, len(ids)))
            self.assertGreater(units, 0)
        with self.assertRaises(ValueError):
            ek_prompts.fit(fake_tokenize, "code", 40)

    def test_pinned_file_rejects_edited_ids(self):
        with Fake() as base, tempfile.TemporaryDirectory() as tmp:
            doc = ek_prompts.pin(base, [4096], 256, latency=2048)
            self.assertEqual(sorted(doc["prompts"]), ["admit-2048", "code-4096", "json-4096", "prose-4096", "recall-4096", "tool"])
            self.assertTrue(all(len(r["ids"]) <= 4096 - 256 - 64 for k, r in doc["prompts"].items() if k.endswith("-4096")))
            path = Path(tmp) / "p.json"
            path.write_text(json.dumps(doc))
            self.assertEqual(ek_prompts.load(path)["prompts"]["tool"]["sha256"], doc["prompts"]["tool"]["sha256"])
            doc["prompts"]["json-4096"]["ids"][0] += 1
            path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                ek_prompts.load(path)


class Stream(unittest.TestCase):
    def test_body_fields(self):
        g = ek_cells.body("m", [1, 2], 8, "greedy", 5, True)
        self.assertNotIn("seed", g)
        self.assertNotIn("draft", g)
        self.assertEqual(g["stream_options"]["tensorfold_token_stream_version"], 1)
        s = ek_cells.body("m", [1, 2], 8, "seeded", 5, False, logprobs=5)
        self.assertEqual((s["seed"], s["draft"], s["logprobs"], s["temperature"]), (5, False, 5, 0.7))

    def test_reader_keeps_batches_runtime_and_errors(self):
        clock = iter(range(100)).__next__
        from ek_fixture import frames, lines
        got = ek_cells.read_stream(lines(frames([4, 5], stride=2)), clock)
        self.assertEqual(got["batches"], [[0, 0, [4, 5]]])
        self.assertTrue(got["done"])
        self.assertIsNone(got["error"])
        bad = ek_cells.read_stream([b'data: {"error": "boom"}'])
        self.assertEqual((bad["error"], bad["done"]), ("ValueError: token stream", False))


def run_cells(base, tmp, *argv):
    out = str(Path(tmp) / "rows.jsonl")
    ek_cells.main([*argv, "--base", base, "--prompts", str(Path(tmp) / "prompts.json"), "--out", out])
    return out


class EndToEnd(unittest.TestCase):
    def test_cells_parse_and_gate_against_a_fake_server(self):
        with Fake() as base, tempfile.TemporaryDirectory() as tmp:
            ek_cells.main(["pin", "--base", base, "--contexts", "4096", "--out", str(Path(tmp) / "prompts.json"), "--generate", "32"])
            (Path(tmp) / "prompts.sha256").write_text(ek_parse.hashlib.sha256((Path(tmp) / "prompts.json").read_bytes()).hexdigest())
            run_cells(base, tmp, "batch", "--batch", "4", "--context", "4096", "--draft", "off")
            for label, batch, draft in (("solo-plain", "1", "off"), ("solo-draft", "1", "on"), ("batched-plain", "3", "off")):
                run_cells(base, tmp, "gate", "--batch", batch, "--context", "4096", "--draft", draft, "--label", label)
            doc = ek_parse.summarise(Path(tmp), None, 1000)
            batch = next(c for c in doc["cells"] if c["cell"] == "batch")
            self.assertEqual((batch["streams"], batch["failed"]), (4, 0))
            self.assertIsNotNone(batch["aggregate_tps"])
            checks = {c["check"] for c in doc["gate"]}
            self.assertTrue({"drafted == plain", "solo == batched", "resumed == fresh", "solo == batch B=4"} <= checks)
            self.assertFalse(doc["gate_passed"])
            self.assertEqual(doc["status"], "incomplete")
            self.assertEqual(doc["tool_margin"][0]["min_margin"], 2.5)
            self.assertIn("engine head", doc["missing_checks"])
            self.assertEqual({c["status"] for c in doc["gate"]}, {"equal"})
            Fake.diverge_at = 5
            run_cells(base, tmp, "gate", "--batch", "1", "--context", "4096", "--draft", "on", "--label", "batched-draft")
            doc = ek_parse.summarise(Path(tmp), None, 1000)
            self.assertFalse(doc["gate_passed"])
            bad = [c for c in doc["gate"] if c["status"] == "differs"]
            pair = [c for c in bad if c["check"] == "drafted batched == plain"]
            self.assertEqual(len(pair), 9)
            self.assertTrue(all(c["first_difference"]["position"] == 5 for c in pair if not c["prompt"].startswith("resumed")))
            self.assertTrue({"drafted batched == plain", "resumed == fresh"} <= {c["check"] for c in bad})

    def test_admit_cell_reports_pause_and_ttft(self):
        with Fake() as base, tempfile.TemporaryDirectory() as tmp:
            ek_cells.main(["pin", "--base", base, "--contexts", "4096", "--out", str(Path(tmp) / "prompts.json"), "--generate", "16"])
            run_cells(base, tmp, "admit", "--context", "4096", "--warm", "0")
            doc = ek_parse.summarise(Path(tmp), None, None)
            admit = next(c for c in doc["cells"] if c["cell"] == "admit")
            self.assertIsNotNone(admit["admitted_ttft_s"])


class Parse(unittest.TestCase):
    def test_percentiles_and_first_difference(self):
        self.assertEqual(ek_parse.pct([5, 1, 3, 2, 4], 50), 3)
        self.assertEqual(ek_parse.pct(list(range(1, 101)), 99), 99)
        self.assertIsNone(ek_parse.pct([], 50))
        self.assertIsNone(ek_parse.first_difference([1, 2], [1, 2]))
        self.assertEqual(ek_parse.first_difference([1, 2, 3], [1, 9, 3])["position"], 1)
        self.assertEqual(ek_parse.first_difference([1, 2], [1, 2, 3]), {"position": 2, "left": None, "right": 3, "left_len": 2, "right_len": 3})

    def test_gate_reports_errors_apart_from_differences(self):
        base = {"cell": "gate", "prompt": "json-4096", "sampler": "greedy", "done": True, "error": None, "token_ids": [1, 2],
                "probe": "p", "stream": 0, "role": "probe", "expected_tokens": 2}
        rows = [dict(base, label="solo-plain", cell_id="a"), dict(base, label="solo-draft", cell_id="b", done=False, error="Timeout")]
        self.assertEqual(ek_parse.gate(rows)[0]["status"], "error")

    def test_slot_bytes_match_the_audit_arithmetic(self):
        small, big = ek_parse.slot_bytes(4096), ek_parse.slot_bytes(131072)
        self.assertEqual((big["kv"] - small["kv"]) // (131072 - 4096), 23680)
        self.assertEqual(small["frames"], 18 * 64_536_576)
        self.assertEqual(big["kv"], 131072 * 23040 + 10 * 32768 * 256)

    def test_log_facts_and_samples(self):
        text = ("[round-profile] n=1 rows=5 offers=4 kept=3 held=0.50 fwd=2.00 keep=0.10 absorb=0.25 hold=0.25\n"
                "Qwen4: MTP drafting is off (room); copied drafts remain\n")
        f = ek_parse.log_facts(text)
        self.assertEqual((f["profiled_rounds"], f["verify_ms"], f["draft_ms"], f["kept"], f["mtp_off"]), (1, 2.0, 1.0, 3, True))
        self.assertEqual(ek_parse.log_facts("")["graph_captures"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "g.csv"
            p.write_text("10.0,100,1,2,50\n11.0,300,1,2,60\n12.0,[N/A],,,70\nbad\n20.0,999,0,0,0\n")
            s = ek_parse.samples(p, 10.0, 12.0)
            self.assertEqual((s["peak_mib"], s["rss_peak_mib"], s["rx_mb"], s["samples"]), (300, 70, 1.0, 3))

    @unittest.skipUnless(BASH, "ek_matrix.sh needs a POSIX bash (Git Bash on Windows); none found")
    def test_matrix_plan_and_argument_checks(self):
        script = (BOXQ / "ek_matrix.sh").as_posix()
        pinned = ["--model", "m", "--out", "o", "--batches", "1,4", "--contexts", "4096", "--long", "4096", "--plan"]
        self.assertEqual(subprocess.run([BASH, script, *pinned], capture_output=True, text=True, check=True).stdout, PLAN)
        plan = subprocess.run([BASH, script, "--model", "m", "--out", "o", "--batches", "1,32", "--contexts", "4096,131072",
                               "--drafter", "d", "--plan"], capture_output=True, text=True, check=True).stdout.splitlines()
        servers = [l.split()[1] for l in plan if l.startswith("SERVER")]
        self.assertEqual(len([s for s in servers if s.startswith("m-")]), 8)
        self.assertIn("solo-c131072", servers)
        self.assertEqual(sum(1 for l in plan if "m-b32-c131072-dflash2 batch" in l), 2)
        for argv in (["--plan"], ["--model", "m", "--out", "o", "--batches", "1;rm", "--plan"]):
            self.assertEqual(subprocess.run([BASH, script, *argv], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
