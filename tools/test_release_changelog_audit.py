"""Unit tests for tools/release_changelog_audit.py covering all release audit gates."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import release_changelog_audit as rca


class ReleaseChangelogAuditTests(unittest.TestCase):
    """Verify changelog auditing rules, open-PR filtering, legacy tag checks, and CLI output."""

    def test_clean_unreleased_section_passes(self):
        text = (
            "# What's new in TensorFold\n\n"
            "## Unreleased\n\n"
            "### Highlights\n\n"
            "- Core: add TFQ packed cache planner (#101, refs #55).\n\n"
            "- Metal: tune TFQ4 prompt scheduling (#102, #103, fixes #55).\n\n"
            "## 1.4.5\n\n"
            "- Core: earlier release item (#90).\n"
        )
        report = rca.audit_changelog_text(text, open_prs={55: "tracking issue", 200: "open pr"})
        self.assertTrue(report["ok"])
        self.assertEqual(report["sections_audited"], ["Unreleased"])
        self.assertEqual(report["summary"]["total_violations"], 0)
        self.assertEqual(report["violations"], [])

    def test_duplicate_pr_numbers_detected_without_flagging_issue_refs(self):
        text = (
            "## Unreleased\n\n"
            "- First entry (#401, refs #77).\n"
            "- Second entry (#402, refs #77, fixes #88).\n"
            "- Duplicate entry (#401, thanks @alice).\n"
            "- Carry entry (carry #403) (#404).\n"
            "- Duplicate carry (#403) and repeated (#405) (#405).\n"
            "- Another fix (#406, fixes #88).\n"
        )
        report = rca.audit_changelog_text(text)
        self.assertFalse(report["ok"])
        dupes = [v for v in report["violations"] if v["code"] == "duplicate_pr"]
        self.assertEqual([(v["pr"], v["first_line"], v["line"]) for v in dupes], [
            (401, 3, 5),
            (403, 6, 7),
            (405, 7, 7),
        ])

    def test_blank_runs_detected_and_code_fences_ignored(self):
        text = (
            "## Unreleased\n\n"
            "- Item one (#11).\n\n\n"
            "- Item two (#12).\n"
            "```text\n\n\n\n```\n\n\n\n"
            "- Item three (#13).\n"
        )
        report = rca.audit_changelog_text(text)
        blanks = [v for v in report["violations"] if v["code"] == "blank_run"]
        self.assertEqual([(v["line"], v["count"]) for v in blanks], [(4, 2), (12, 3)])
        relaxed = rca.audit_changelog_text(text, max_blank_run=2)
        blanks_relaxed = [v for v in relaxed["violations"] if v["code"] == "blank_run"]
        self.assertEqual([(v["line"], v["count"]) for v in blanks_relaxed], [(12, 3)])

    def test_malformed_headings_caught_while_valid_formats_pass(self):
        bad = (
            "# Title\n\n"
            "##Unreleased\n\n"
            "###NoSpace\n\n"
            "  ### Indented\n\n"
            "#### Too Deep\n\n"
            "# Stray H1\n\n"
            "- Valid bullet (#21).\n\n"
            "## Unreleased:\n\n"
            "## 1.4.6 (TBD)\n\n"
            "## Release Notes\n\n"
            "##   \n"
        )
        report = rca.audit_changelog_text(bad)
        self.assertFalse(report["ok"])
        codes = [v["code"] for v in report["violations"]]
        self.assertTrue(all(code == "malformed_heading" for code in codes))
        messages = "\n".join(v["message"] for v in report["violations"])
        self.assertIn("missing space", messages)
        self.assertIn("indented Markdown heading", messages)
        self.assertIn("heading depth past H3", messages)
        self.assertIn("unexpected level-1 heading", messages)
        self.assertIn("trailing colon", messages)
        self.assertIn("duplicate H2 section heading", messages)
        self.assertIn("invalid H2 release heading", messages)
        self.assertIn("empty Markdown heading", messages)

        good = (
            "# What's new in TensorFold\n\n"
            "## Unreleased\n\n"
            "### Moving to 1.5.0\n\n"
            "- Multi-line bullet referencing @alice\n"
            "  #39) and @bob (#35).\n\n"
            "## 1.2.3.400 (29 Sep 2026, pre-release)\n\n"
            "- Historical note (#1).\n"
        )
        clean = rca.audit_changelog_text(good, all_sections=True)
        self.assertTrue(clean["ok"], clean["violations"])

    def test_unnumbered_placeholders_detected(self):
        text = (
            "## Unreleased\n\n"
            "- Placeholder one (#N).\n"
            "- Placeholder two (#NNN, thanks @alice).\n"
            "- Placeholder three (carry #TBD).\n"
            "- Placeholder four (#101, #0).\n"
            "- Placeholder five (#PR, fixes #22).\n"
            "- Placeholder six (#).\n"
            "- Placeholder seven in prose PR #XXX.\n"
            "- Real number (#10403).\n"
        )
        report = rca.audit_changelog_text(text)
        found = [v for v in report["violations"] if v["code"] == "unnumbered_placeholder"]
        self.assertEqual([v["token"] for v in found], [
            "#N",
            "#NNN",
            "carry #TBD",
            "#0",
            "#PR",
            "#",
            "PR #XXX",
        ])

    def test_open_prs_json_variants_and_skipped_rider_detection(self):
        changelog = (
            "## Unreleased\n\n"
            "- Merged bullet (#500, refs #501).\n"
            "- Leaked skipped rider (#501).\n"
            "- Leaked carried rider (carry #502) (#503).\n"
            "- Closed PR bullet (#504).\n"
        )
        payloads = [
            [
                {"number": 501, "title": "pending rider"},
                {"number": 502, "title": "open carry", "state": "OPEN"},
                {"number": 504, "title": "already merged", "state": "MERGED"},
            ],
            {"open_prs": [501, "#502"]},
            [501, "502"],
            {
                "501": "pending rider",
                "502": {"title": "open carry", "state": "open"},
                "504": {"title": "closed", "state": "CLOSED"},
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, payload in enumerate(payloads):
                with self.subTest(variant=idx):
                    path = Path(tmp) / f"open_{idx}.json"
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    open_prs = rca.load_open_prs(path)
                    self.assertEqual(set(open_prs.keys()), {501, 502})
                    report = rca.audit_changelog_text(changelog, open_prs=open_prs)
                    hits = [v for v in report["violations"] if v["code"] == "open_pr_reference"]
                    self.assertEqual([(v["pr"], v["line"]) for v in hits], [(501, 4), (502, 5)])

    def test_legacy_internal_format_tags_flagged_and_opt_out(self):
        text = (
            "## Unreleased\n\n"
            "- CUDA: TFQ3 and TFQ5 kernels unified (#601).\n"
            "- HIP: reuse TFQ6 WMMA weights (#602).\n"
            "- Metal: tune TF_QWEN4_TFP6_PREFILL_ROWS and qwen4-tfq5 path (#603).\n"
            "- Core: public TFQ and TFQ4 naming and TFQ30 token are fine (#604).\n"
        )
        report = rca.audit_changelog_text(text)
        hits = [v for v in report["violations"] if v["code"] == "legacy_format_tag"]
        self.assertEqual(
            [(v["line"], v["tag"], v["recommended"]) for v in hits],
            [
                (3, "TFQ3", "TFQ"),
                (3, "TFQ5", "TFQ"),
                (4, "TFQ6", "TFQ"),
                (5, "TFP6", "TFQ"),
                (5, "TFQ5", "TFQ"),
            ],
        )
        allowed = rca.audit_changelog_text(text, check_legacy_tags=False)
        self.assertTrue(allowed["ok"])

    def test_target_version_section_all_sections_and_missing_section(self):
        text = (
            "## Unreleased\n\n"
            "- Unreleased legacy TFQ6 (#701).\n\n"
            "## 1.4.5 (18 Dec 2026)\n\n"
            "- Clean release bullet (#702).\n\n"
            "## 1.4.4\n\n"
            "- Old duplicate (#703).\n"
            "- Old duplicate again (#703).\n"
        )
        v145 = rca.audit_changelog_text(text, section="1.4.5")
        self.assertTrue(v145["ok"])
        self.assertEqual(v145["sections_audited"], ["1.4.5 (18 Dec 2026)"])

        all_rep = rca.audit_changelog_text(text, all_sections=True)
        self.assertFalse(all_rep["ok"])
        self.assertEqual(all_rep["summary"]["by_code"], {"duplicate_pr": 1, "legacy_format_tag": 1})

        missing = rca.audit_changelog_text(text, section="9.9.9")
        self.assertFalse(missing["ok"])
        self.assertEqual([v["code"] for v in missing["violations"]], ["missing_section"])

    def test_cli_json_text_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_md = root / "CLEAN.md"
            clean_md.write_text("# Changelog\n\n## Unreleased\n\n- Clean change (#801).\n", encoding="utf-8")
            bad_md = root / "BAD.md"
            bad_md.write_text("## Unreleased\n\n- Bad TFQ6 change (#N).\n", encoding="utf-8")
            open_json = root / "open.json"
            open_json.write_text(json.dumps([{"number": 801, "title": "still open"}]), encoding="utf-8")
            corrupt_json = root / "corrupt.json"
            corrupt_json.write_text("{not-json", encoding="utf-8")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = rca.main([str(clean_md), "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertTrue(parsed["ok"])
            self.assertEqual(parsed["changelog"], str(clean_md))

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = rca.main([str(clean_md), "--open-prs-json", str(open_json), "--json"])
            self.assertEqual(rc, 1)
            parsed = json.loads(stdout.getvalue())
            self.assertEqual(parsed["summary"]["by_code"], {"open_pr_reference": 1})

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = rca.main([str(bad_md)])
            self.assertEqual(rc, 1)
            self.assertIn("FAILED:", stdout.getvalue())
            self.assertIn("legacy_format_tag", stdout.getvalue())
            self.assertIn("unnumbered_placeholder", stdout.getvalue())

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = rca.main([str(root / "NO_SUCH_FILE.md")])
            self.assertEqual(rc, 2)
            self.assertIn("ERROR:", stderr.getvalue())

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = rca.main([str(clean_md), "--open-prs-json", str(corrupt_json)])
            self.assertEqual(rc, 2)
            self.assertIn("ERROR:", stderr.getvalue())

    def test_repo_changelog_headings_have_zero_malformed_false_positives(self):
        changelog = HERE.parent / "CHANGELOG.md"
        if not changelog.is_file():
            self.skipTest("CHANGELOG.md not present next to tools/")
        report = rca.audit_changelog_text(
            changelog.read_text(encoding="utf-8"),
            all_sections=True,
            check_legacy_tags=False,
        )
        bad_headings = [v for v in report["violations"] if v["code"] == "malformed_heading"]
        self.assertEqual(bad_headings, [])

    def test_pr_and_placeholder_extraction_stays_linear_on_long_space_runs(self):
        space_pr = "(" + "a" + " " * 20000 + "b)"
        space_placeholder = "(#" + " " * 20000 + "b)"
        start = time.perf_counter()
        self.assertEqual(rca.extract_pr_numbers(space_pr), [])
        self.assertEqual(rca.find_unnumbered_placeholders(space_placeholder), [])
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.1)


if __name__ == "__main__":
    unittest.main()
