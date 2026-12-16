"""F1, F3, F5 and F6 regressions for complete, nonvacuous EK evidence."""
import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from ek_fixture import ek_cells, ek_parse, ek_prompts, frames, lines, manifest_for, sample, write_run


class Coverage(unittest.TestCase):
    def test_partial_campaign_never_passes(self):
        rows = [sample(), sample(label="solo-draft", cell_id="c1", draft="on")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_run(root, rows)
            doc = ek_parse.summarise(root, None, 0)
            self.assertFalse(doc["gate_passed"])
            self.assertEqual(doc["status"], "incomplete")

    def test_missing_seeded_admission_and_prompt_rows(self):
        rows = [sample(), sample(label="solo-draft", cell_id="c1", draft="on")]
        for missing in [sample(cell="admit", cell_id="admit", stream=3),
                        sample(cell="batch", sampler="seeded", cell_id="seeded"),
                        sample(prompt="code-4096", cell_id="missing")]:
            with self.subTest(cell=missing["cell_id"]), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                manifest = manifest_for(rows + [missing])
                write_run(root, rows, manifest)
                doc = ek_parse.summarise(root, None, 0)
                self.assertFalse(doc["gate_passed"])
                self.assertEqual(doc["status"], "incomplete")
                self.assertTrue(doc["coverage_errors"])

    def test_required_empty_and_disjoint_references(self):
        rows = [sample(), sample(label="solo-draft", cell_id="c1", draft="on")]
        for reference in [[], [sample(prompt="absent")]]:
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as tmp:
                write_run(Path(tmp), rows, manifest_for(rows))
                self.assertFalse(ek_parse.summarise(Path(tmp), reference, 0)["gate_passed"])


class FullCoverage(unittest.TestCase):
    def test_complete_matrix_and_matching_reference_pass(self):
        from ek_fixture import complete_campaign
        rows, manifest = complete_campaign()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_run(root, rows, manifest)
            for reference in [None, rows]:
                doc = ek_parse.summarise(root, reference, 0, root)
                self.assertTrue(doc["exact_passed"], (doc["coverage_errors"], doc["missing_checks"]))
                self.assertEqual(doc["status"], "exact_only")
            reference = copy.deepcopy(rows)
            reference.pop(next(i for i, r in enumerate(reference) if r["stream"] == 3))
            self.assertFalse(ek_parse.summarise(root, reference, 0, root)["exact_passed"])

    def test_complete_matrix_rejects_missing_failed_and_nofit_cells(self):
        from ek_fixture import complete_campaign
        rows, manifest = complete_campaign()
        mutations = {
            "missing_prompt": lambda rs, m: rs.pop(0),
            "missing_peer": lambda rs, m: rs.pop(next(i for i, r in enumerate(rs) if r["stream"] == 3)),
            "failed_peer": lambda rs, m: rs[next(i for i, r in enumerate(rs) if r["stream"] == 3)].update(error="refused"),
            "seeded_exit": lambda rs, m: next(c for c in m["cells"] if c["sampler"] == "seeded").update(exit_code=1),
            "admit_exit": lambda rs, m: next(c for c in m["cells"] if c["mode"] == "admit").update(exit_code=1),
            "nofit": lambda rs, m: m["servers"][0].update(status="nofit"),
            "startup_failure": lambda rs, m: m["servers"][0].update(status="startup_failed"),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                rs, m = copy.deepcopy(rows), copy.deepcopy(manifest)
                mutate(rs, m)
                write_run(Path(tmp), rs, m)
                doc = ek_parse.summarise(Path(tmp), None, 0)
                self.assertFalse(doc["gate_passed"])
                self.assertEqual(doc["status"], "incomplete")
                self.assertTrue(doc["coverage_errors"])


class Peers(unittest.TestCase):
    def test_gate_retains_failed_companions(self):
        doc = dict(generate=6, prompts={k: dict(ids=[1, 2]) for k in
                   ["json-4096", "code-4096", "prose-4096", "recall-4096", "tool"]})
        a = argparse.Namespace(model="ek", context=4096, batch=4, draft="off", label="batched-plain", base="unused")
        def request(*args, **kw):
            g = ek_cells.read_stream(lines(frames()))
            g.update(sent=9, finished=12)
            return g
        def together(base, payloads):
            peers = [request() for _ in payloads]
            peers[-1].update(error="refused", done=False)
            return peers
        with mock.patch.object(ek_cells, "together", together), mock.patch.object(ek_cells, "request", request):
            rows = ek_cells.gate_cell(a, doc)
        peers = [r for r in rows if r.get("probe") == "json-4096:greedy"]
        self.assertEqual(len(peers), 4)
        self.assertEqual(sum(bool(r["error"]) for r in peers), 1)

    def test_missing_serial_draft_and_cache_evidence_is_incomplete(self):
        cases = [[sample(batch=4)],
                 [sample(batch=4, stream=i, sent=i * 4, batches=[[i * 4 + 1, 0, 3], [i * 4 + 2, 3, 3]],
                         finished=i * 4 + 3) for i in range(4)],
                 [sample(draft="on", speculative=dict(accepted=0))],
                 [sample(prompt="resumed-4096", resumed_from="json-4096")]]
        for rows in cases:
            with self.subTest(rows=len(rows)):
                self.assertEqual(ek_parse.summarise_cell(rows).get("status"), "incomplete")


class Rates(unittest.TestCase):
    def test_decode_counts_whole_first_batch(self):
        self.assertEqual(ek_parse.stream_stats(sample())["decode_tps"], 3)
        self.assertEqual(ek_parse.stream_stats(sample(batches=[[10, 0, 1], [11, 1, 5]]))["decode_tps"], 5)
        self.assertIsNone(ek_parse.stream_stats(sample(batches=[[10, 0, 6]]))["decode_tps"])

    def test_aggregate_uses_sent_to_finish_count(self):
        rows = [sample(), sample(stream=1, sent=8, finished=14, batches=[[9, 0, 1], [13, 1, 5]],
                                 anchors=[[1, 1, 10], [1, 6, 15]])]
        self.assertEqual(ek_parse.summarise_cell(rows)["aggregate_tps"], 12 / 6)
        self.assertIsNone(ek_parse.summarise_cell([sample(batches=[[10, 0, 6]])])["aggregate_tps"])


class Startup(unittest.TestCase):
    def test_startup_fallback_is_joined_separately_from_cell_events(self):
        for startup, off in [("Qwen4: MTP drafting is off (room); copied drafts remain\n", True),
                             ("serving ek (drafts: MTP + copies; context: 4096)\n", False)]:
            with self.subTest(off=off), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows = [sample()]
                doc = manifest_for(rows)
                doc["servers"][0]["startup_bytes"] = len(startup.encode())
                write_run(root, rows, doc)
                text = "[round-profile] n=1 rows=5 offers=4 kept=3 held=0.50 fwd=2.00 keep=0.10 absorb=0.25 hold=0.25\n"
                (root / "test.log").write_text(startup + text)
                (root / "index.tsv").write_text(f"solo-plain\ttest\t{len(startup)}\t{len(startup + text)}\t1\t2\t1\t4096\tc0\n")
                result = ek_parse.summarise(root, None, 0)
                self.assertEqual(result["cells"][0].get("startup", {}).get("mtp_off"), off)
                self.assertFalse(result["cells"][0]["events"]["mtp_off"])
                self.assertEqual(result["cells"][0]["accepted_proposals"], 2)
                self.assertEqual(result["cells"][0]["startup"]["drafter_in_use"], "copies only" if off else "MTP + copies")

    def test_gate_marks_null_or_missing_token_ids_as_error_without_crashing(self):
        spec = [{"id": "x0", "check": "drafted == plain", "left": ["c0", "p", 0], "right": ["c1", "p", 0]}]
        right = sample(cell_id="c1", probe="p", stream=0)
        for bad_left in (
            {"cell_id": "c0", "probe": "p", "stream": 0, "token_ids": None},
            {"cell_id": "c0", "probe": "p", "stream": 0},
        ):
            with self.subTest(bad_left=bad_left):
                out = ek_parse.gate([bad_left, right], specs=spec)
                self.assertEqual(len(out), 1)
                self.assertEqual(out[0]["status"], "error")
                self.assertIsNone(out[0]["first_difference"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [sample(cell_id="c0", token_ids=None), sample(label="solo-draft", cell_id="c1", draft="on")]
            write_run(root, rows, manifest_for(rows))
            doc = ek_parse.summarise(root, None, 0)
            self.assertEqual(len(doc["cells"]), 2)
            self.assertTrue(any(g["status"] == "error" for g in doc["gate"]))


if __name__ == "__main__":
    unittest.main()
