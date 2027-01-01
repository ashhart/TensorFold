"""Unit tests for tools/release_credits.py 5-source contributor discovery and notes verification."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import release_credits as rc


def _addr(user: str, domain: str) -> str:
    """Build synthetic address strings for unit test fixtures without literal email tokens."""
    return user + "@" + domain


class ReleaseCreditsTests(unittest.TestCase):
    """Verify all 5 contributor credit sources, bot filtering, handle boundaries, and notes gating."""

    def test_five_source_union_catches_multi_author_carried_trailer_reviewer_and_issues(self):
        trailer_mail = _addr("trailer", "example.test")
        second_mail = _addr("second", "example.test")
        bot_mail = _addr("support", "github.test")
        fixture = {
            "since_iso": "2026-12-31T16:34:31Z",
            "until_iso": "2027-01-01T15:00:00Z",
            "changelog_section": (
                "- Feature A (#10514). Thanks to @cswenor and @bikepresentball.\n"
                "- Feature B (#12836, carries #12754, closes #12686). Thanks to @kotevcode.\n"
                "- Feature C (#13001, refs #6317, #6746).\n"
                "- Historical mention from #6195 in prose without keyword.\n"
            ),
            "commits": [
                {
                    "sha": "1111111111111111111111111111111111111111",
                    "author_name": "Main Author",
                    "author_email": _addr("100+cswenor", "users.noreply.github.com"),
                    "subject": "feat: add change (#10514)",
                    "body": f"feat: add change (#10514)\n\nCo-authored-by: Trailer Dev <{trailer_mail}>\n",
                },
                {
                    "sha": "2222222222222222222222222222222222222222",
                    "author_name": "Second Committer",
                    "author_email": second_mail,
                    "subject": "fix: second author inside #10514",
                    "body": "fix: second author inside #10514\n",
                },
                {
                    "sha": "3333333333333333333333333333333333333333",
                    "author_name": "ashhart",
                    "author_email": _addr("71890694+ashhart", "users.noreply.github.com"),
                    "subject": "carry: #12754 (#12836)",
                    "body": "carry: #12754 (#12836)\n\nCarries #12754\nCloses #12686\n",
                },
                {
                    "sha": "4444444444444444444444444444444444444444",
                    "author_name": "dependabot[bot]",
                    "author_email": _addr("49699333+dependabot[bot]", "users.noreply.github.com"),
                    "subject": "chore: bump dep (#12872)",
                    "body": f"Signed-off-by: dependabot[bot] <{bot_mail}>\n",
                },
                {
                    "sha": "5555555555555555555555555555555555555555",
                    "author_name": "Real Mail Dev",
                    "author_email": trailer_mail,
                    "subject": "feat: email-mapped author (#13001)",
                    "body": "feat: email-mapped author (#13001)\nRefs #6317, #6746\n",
                },
            ],
            "commit_authors": {
                "2222222222222222222222222222222222222222": "bikepresentball",
                "5555555555555555555555555555555555555555": "TrailerDev",
            },
            "window_prs": [10514, 12836, 12872, 13001],
            "items": {
                10514: {
                    "__typename": "PullRequest",
                    "number": 10514,
                    "state": "MERGED",
                    "title": "feat: add change",
                    "body": "Thanks to @BodyHelper for testing.",
                    "mergeCommit": {"oid": "1111111111111111111111111111111111111111"},
                    "author": {"login": "cswenor"},
                    "commits": {
                        "nodes": [
                            {"commit": {"oid": "1111111111111111111111111111111111111111", "author": {"email": _addr("100+cswenor", "users.noreply.github.com"), "user": {"login": "cswenor"}}}},
                            {"commit": {"oid": "2222222222222222222222222222222222222222", "author": {"email": second_mail, "user": {"login": "bikepresentball"}}}},
                        ]
                    },
                    "reviews": {
                        "nodes": [
                            {"state": "APPROVED", "author": {"login": "ashhart"}},
                            {"state": "COMMENTED", "author": {"login": "ExtReviewer"}},
                            {"state": "COMMENTED", "author": {"login": "cswenor"}},
                        ]
                    },
                },
                12836: {
                    "__typename": "PullRequest",
                    "number": 12836,
                    "state": "MERGED",
                    "title": "carry #12754",
                    "body": "Carries #12754, closes #12686.",
                    "mergeCommit": {"oid": "3333333333333333333333333333333333333333"},
                    "author": {"login": "ashhart"},
                    "commits": {"nodes": []},
                    "reviews": {"nodes": []},
                },
                12754: {
                    "__typename": "PullRequest",
                    "number": 12754,
                    "state": "CLOSED",
                    "title": "original carried PR",
                    "body": "",
                    "author": {"login": "kotevcode"},
                },
                12872: {
                    "__typename": "PullRequest",
                    "number": 12872,
                    "state": "MERGED",
                    "title": "bump dep",
                    "body": "",
                    "mergeCommit": {"oid": "4444444444444444444444444444444444444444"},
                    "author": {"login": "dependabot[bot]"},
                    "commits": {"nodes": []},
                    "reviews": {"nodes": []},
                },
                13001: {
                    "__typename": "PullRequest",
                    "number": 13001,
                    "state": "MERGED",
                    "title": "email-mapped PR",
                    "body": "Refs #6317, #6746",
                    "mergeCommit": {"oid": "5555555555555555555555555555555555555555"},
                    "author": {"login": "TrailerDev"},
                    "commits": {"nodes": []},
                    "reviews": {"nodes": []},
                },
                12686: {"__typename": "Issue", "number": 12686, "state": "CLOSED", "stateReason": "COMPLETED", "closedAt": "2026-12-31T22:39:41Z", "author": {"login": "kotevcode"}},
                6317: {"__typename": "Issue", "number": 6317, "state": "CLOSED", "stateReason": "COMPLETED", "closedAt": "2026-12-08T12:13:34Z", "author": {"login": "supernovae"}},
                6746: {"__typename": "Issue", "number": 6746, "state": "OPEN", "stateReason": None, "closedAt": None, "author": {"login": "SecondRefUser"}},
                6195: {"__typename": "Issue", "number": 6195, "state": "CLOSED", "stateReason": "COMPLETED", "closedAt": "2026-11-01T00:00:00Z", "author": {"login": "HistoricalOnly"}},
            },
            "completed_issues": [
                {"number": 12850, "stateReason": "COMPLETED", "closedAt": "2027-01-01T02:52:16Z", "author": {"login": "bitznbrewz"}},
                {"number": 5107, "stateReason": "NOT_PLANNED", "closedAt": "2026-12-31T21:48:41Z", "author": {"login": "NotPlannedUser"}},
                {"number": 11471, "stateReason": "COMPLETED", "closedAt": "2026-12-31T16:28:43Z", "author": {"login": "BeforeWindowUser"}},
            ],
        }
        report = rc.build_report(Path("."), "v1.5.2", "HEAD", fixture_data=fixture)
        self.assertEqual(report.unresolved_emails, [])
        self.assertEqual(
            report.sorted_handles(),
            [
                "bikepresentball",
                "bitznbrewz",
                "BodyHelper",
                "cswenor",
                "ExtReviewer",
                "kotevcode",
                "SecondRefUser",
                "supernovae",
                "TrailerDev",
            ],
        )
        # Verify handles PR-author-only scanning would have missed.
        self.assertEqual(
            report.missed_by_pr_author_only(),
            ["bikepresentball", "bitznbrewz", "BodyHelper", "ExtReviewer", "kotevcode", "SecondRefUser", "supernovae"],
        )
        self.assertIn("ashhart", report.excluded_seen)
        self.assertIn("dependabot[bot]", report.excluded_seen)

    def test_unresolved_commit_email_is_flagged(self):
        mystery_mail = _addr("mystery", "corp.test")
        fixture = {
            "since_iso": "2026-12-31T00:00:00Z",
            "until_iso": "2027-01-01T00:00:00Z",
            "commits": [
                {
                    "sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "author_name": "Mystery Person",
                    "author_email": mystery_mail,
                    "subject": "fix: mystery",
                    "body": "fix: mystery\n",
                }
            ],
            "commit_authors": {},
            "items": {},
            "completed_issues": [],
            "window_prs": [],
        }
        report = rc.build_report(Path("."), "v1.5.2", "HEAD", fixture_data=fixture)
        self.assertEqual(len(report.unresolved_emails), 1)
        self.assertIn(mystery_mail, report.unresolved_emails[0])

    def test_notes_comparison_and_case_insensitive_dedup(self):
        report = rc.CreditReport(base="v1.5.2", head="HEAD", commits=3, merged_prs=[1])
        report.add("bizuayeu", "commit:1")
        report.add("Bizuayeu", "pr:#1")
        report.add("kotevcode", "carried-pr:#2")
        self.assertEqual(report.sorted_handles(), ["Bizuayeu", "kotevcode"])
        self.assertEqual(report.format_markdown_list(), "`@Bizuayeu`, `@kotevcode`.")

        good_notes = (
            "## TensorFold 1.5.3\n\n"
            "Thank you to every community contributor who authored PRs and fixes for 1.5.3: "
            "`@Bizuayeu`, `@kotevcode`.\n"
        )
        cmp_good = rc.compare_notes_credits(report, good_notes)
        self.assertEqual(cmp_good["missing"], [])
        self.assertEqual(cmp_good["extra"], [])

        bad_notes = (
            "## TensorFold 1.5.3\n\n"
            "Thank you to every community contributor for 1.5.3: `@Bizuayeu`, `@GhostHandle`.\n"
        )
        cmp_bad = rc.compare_notes_credits(report, bad_notes)
        self.assertEqual(cmp_bad["missing"], ["kotevcode"])
        self.assertEqual(cmp_bad["extra"], ["GhostHandle"])

    def test_handle_extraction_ignores_checkpoint_pins_and_email_addresses(self):
        contact = _addr("user", "domain.test")
        notes = (
            "## TensorFold 1.5.3\n\n"
            "Pinned `repo/model@deadbeef1234` and `Qwen/Qwen4-35B@abcdef123456`.\n"
            f"Thanks to @alice, `@bob`, and @carol. Contact {contact}.\n"
        )
        self.assertEqual(rc.extract_credited_handles_from_notes(notes), ["alice", "bob", "carol"])
        self.assertEqual(rc.extract_thanks_handles(notes), {"alice", "bob", "carol"})

        thanks_para = (
            "Thank you to every community contributor: `@alice` "
            f"(fixed `repo/model@deadbeef1234`, contact {contact})."
        )
        self.assertEqual(rc.extract_credited_handles_from_notes(thanks_para), ["alice"])

    def test_issue_ref_list_and_iso_utc_parsing(self):
        refs = rc.extract_issue_refs("Refs #6317, #6746 and #9001; fixes #12818; mentions #6195")
        self.assertEqual(refs, [("refs", 6317), ("refs", 6746), ("refs", 9001), ("fixes", 12818)])
        t1 = rc.parse_iso_utc("2026-12-31T17:33:53Z")
        t2 = rc.parse_iso_utc("2026-12-31T18:33:53+01:00")
        self.assertEqual(t1, t2)


if __name__ == "__main__":
    unittest.main()
