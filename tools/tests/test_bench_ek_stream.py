"""F2: invalid streams and short resumed suffixes cannot qualify."""
import copy
import unittest
from ek_fixture import ek_cells, ek_parse, frames, lines, sample
import ek_stream


class Integrity(unittest.TestCase):
    def test_rejects_invalid_wire_evidence(self):
        mutations = {
            "final_ids": lambda f: f[-1]["tensorfold"]["token_ids"].__setitem__(1, 99),
            "offset_missing": lambda f: f[0].pop("offset"),
            "offset_initial": lambda f: f[0].update(offset=7),
            "offset_overlap": lambda f: f[2].update(offset=2),
            "offset_gap": lambda f: f[2].update(offset=4),
            "wrong_version": lambda f: f[0].update(version=2),
            "missing_version": lambda f: f[0].pop("version"),
            "wrong_id": lambda f: f[2].update(id="cmpl-other"),
            "missing_id": lambda f: f[0].pop("id"),
            "empty_batch": lambda f: f[0].update(token_ids=[]),
            "bool_id": lambda f: f[0].update(token_ids=[True, 11, 12]),
            "negative_id": lambda f: f[0].update(token_ids=[-1, 11, 12]),
            "missing_final": lambda f: f.pop(),
            "usage": lambda f: f[-1]["usage"].update(completion_tokens=5),
            "hash": lambda f: f[-1]["tensorfold"].update(token_sha256="0" * 64),
            "anchor": lambda f: f[1]["tensorfold_stream"].update(token_count=0),
            "missing_anchor": lambda f: f[1].pop("tensorfold_stream"),
            "cancelled": lambda f: f[-1].update(choices=[dict(finish_reason="cancelled")]),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                fs = frames()
                mutate(fs)
                try:
                    got = ek_cells.read_stream(lines(fs))
                except (KeyError, ValueError, TypeError):
                    self.fail("invalid evidence must remain a diagnostic result")
                self.assertTrue(got["error"], name)
        self.assertTrue(ek_cells.read_stream(["data: [DONE]"])["error"])

    def test_valid_batched_wire(self):
        got = ek_cells.read_stream(lines(frames()))
        self.assertTrue(got["done"])
        self.assertIsNone(got["error"])
        self.assertEqual([b[1] for b in got["batches"]], [0, 3])

    def test_imported_invalid_rows_are_errors(self):
        for fields in [dict(final_ids_match=False), dict(expected_tokens=7), dict(anchors=[]),
                       dict(runtime={"token_sha256": "0" * 64}), dict(usage={"completion_tokens": 5}),
                       dict(batches=[[10, 7, 3], [11, 10, 3]])]:
            with self.subTest(fields=fields):
                a = sample()
                b = sample(label="solo-draft", draft="on", cell_id="c1", **fields)
                pair = next(c for c in ek_parse.gate([a, b]) if c["check"] == "drafted == plain")
                self.assertEqual(pair["status"], "missing" if "expected_tokens" in fields else "error")

    def test_resumed_length_comes_from_original_request(self):
        src = sample()
        resumed = sample(prompt="resumed-4096", resumed_from="json-4096", token_ids=[13], expected_tokens=3,
                         probe="resumed", role="resumed", resume_offset=3)
        checks = ek_parse.gate([src, resumed])
        pair = next(c for c in checks if c["check"] == "resumed == fresh")
        self.assertNotEqual(pair["status"], "equal")
        self.assertEqual(pair["first_difference"]["left_len"], 3)

    def test_row_errors_rejects_malformed_types_huge_ints_and_bool_timestamps(self):
        cases = {
            "non_dict_row": [],
            "non_dict_usage": sample(usage=[1]),
            "non_dict_runtime": sample(runtime="bad"),
            "huge_sent": sample(sent=10**400),
            "huge_batch_ts": sample(batches=[[10**400, 0, 3], [11, 3, 3]]),
            "huge_finished": sample(finished=10**400),
            "bool_timestamps": sample(sent=False, batches=[[True, 0, 3], [True, 3, 3]], finished=True),
        }
        for name, row in cases.items():
            with self.subTest(case=name):
                self.assertTrue(ek_stream.row_errors(row), name)


if __name__ == "__main__":
    unittest.main()
