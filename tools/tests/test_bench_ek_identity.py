"""Imported identities and draft activity belong to the compared probe."""
import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from ek_fixture import complete_campaign, ek_parse, frames, lines, write_run


class Identity(unittest.TestCase):
    def check_campaign(self, rows, manifest, passed, reference=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_run(root, rows, manifest)
            doc = ek_parse.summarise(root, reference, 0, root)
            self.assertEqual(doc["exact_passed"], passed)
            self.assertEqual(doc["status"], "exact_only" if passed else "incomplete")
            if reference is None:
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(ek_parse.main([str(root), "--scope", "exact"]), 0 if passed else 1)

    def test_imported_model_is_required_and_matches_plan(self):
        rows, manifest = complete_campaign()
        self.check_campaign(rows, manifest, True)
        for value in [None, "", 7, False, [], "other-public-model"]:
            with self.subTest(value=value):
                changed = copy.deepcopy(rows)
                changed[0]["model"] = value
                self.check_campaign(changed, manifest, False)
        changed = copy.deepcopy(rows)
        del changed[0]["model"]
        self.check_campaign(changed, manifest, False)

    def test_reference_model_is_required_even_for_companions(self):
        rows, manifest = complete_campaign()
        for value in [None, "", 7, "other-public-model"]:
            with self.subTest(value=value):
                reference = copy.deepcopy(rows)
                next(r for r in reference if r["role"] == "companion")["model"] = value
                self.check_campaign(rows, manifest, False, reference)

    def test_wire_model_cannot_change_between_frames(self):
        from ek_fixture import ek_cells
        fs = frames()
        fs[2]["model"] = "other-public-model"
        self.assertTrue(ek_cells.read_stream(lines(fs))["error"])

    def test_companion_drafts_cannot_qualify_probe_or_resume(self):
        rows, manifest = complete_campaign()
        for role in ["probe", "resumed"]:
            with self.subTest(role=role):
                changed = copy.deepcopy(rows)
                probe = next(r for r in changed if r["label"] == "batched-draft" and r["role"] == role)
                probe["speculative"]["accepted"] = 0
                self.check_campaign(changed, manifest, False)
        inverse = copy.deepcopy(rows)
        for r in inverse:
            if r["role"] == "companion":
                r["speculative"]["accepted"] = 0
        self.check_campaign(inverse, manifest, True)

    def test_draft_counters_have_integer_ranges(self):
        rows, manifest = complete_campaign()
        for key in ["accepted", "drafted", "rounds"]:
            for value in [True, -1, 1.5, "2", 1 << 64, None]:
                with self.subTest(key=key, value=value):
                    changed = copy.deepcopy(rows)
                    probe = next(r for r in changed if r["label"] == "batched-draft" and r["role"] == "probe")
                    probe["speculative"][key] = value
                    self.check_campaign(changed, manifest, False)
        changed = copy.deepcopy(rows)
        probe = next(r for r in changed if r["label"] == "batched-draft" and r["role"] == "probe")
        probe["speculative"]["accepted"] = probe["speculative"]["drafted"] + 1
        self.check_campaign(changed, manifest, False)

    def test_imported_reference_probe_cannot_hide_behind_role_or_draft_fields(self):
        rows, manifest = complete_campaign()
        for fields in [dict(role="companion"), dict(role=None), dict(draft="off")]:
            with self.subTest(fields=fields):
                reference = copy.deepcopy(rows)
                probe = next(r for r in reference if r["label"] == "batched-draft" and r["role"] == "probe")
                probe["speculative"]["accepted"] = 0
                probe.update(fields)
                self.check_campaign(rows, manifest, False, reference)


if __name__ == "__main__":
    unittest.main()
