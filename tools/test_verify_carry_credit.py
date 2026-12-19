"""Unit tests for tools/verify_carry_credit.py covering credit, noreply, timezone, and empty checks."""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import verify_carry_credit as vcc

CLEAN_ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
}
MAINTAINER_NAME = "ashhart"
MAINTAINER_EMAIL = "71890694+ashhart@users.noreply.github.com"


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged = CLEAN_ENV if env is None else {**CLEAN_ENV, **env}
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=merged,
        check=True,
    )
    return proc.stdout


def _commit(
    repo: Path,
    subject: str,
    *,
    author_name: str,
    author_email: str,
    author_date: str,
    committer_name: str = MAINTAINER_NAME,
    committer_email: str = MAINTAINER_EMAIL,
    committer_date: str = "2026-12-18T20:00:00+00:00",
    rel_file: str | None = None,
    content: str | None = None,
    allow_empty: bool = False,
) -> str:
    if rel_file is not None and content is not None:
        target = repo / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        _git(repo, "add", rel_file)
    cmd = ["commit", "-q", "-m", subject]
    if allow_empty:
        cmd.append("--allow-empty")
    env = {
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_AUTHOR_DATE": author_date,
        "GIT_COMMITTER_NAME": committer_name,
        "GIT_COMMITTER_EMAIL": committer_email,
        "GIT_COMMITTER_DATE": committer_date,
    }
    _git(repo, *cmd, env=env)
    return _git(repo, "rev-parse", "HEAD").strip()


def _init_repo(path: Path) -> str:
    _git(path, "init", "-q", "--template=")
    return _commit(
        path,
        "base commit",
        author_name=MAINTAINER_NAME,
        author_email=MAINTAINER_EMAIL,
        author_date="2026-12-17T00:00:00+00:00",
        rel_file="README.txt",
        content="base\n",
    )


class VerifyCarryCreditTests(unittest.TestCase):
    """Verify git carry credit verification against single-patch and multi-commit mboxes."""

    def test_is_noreply_email_validation(self):
        self.assertTrue(vcc.is_noreply_email("71890694+ashhart@users.noreply.github.com"))
        self.assertTrue(vcc.is_noreply_email("600316+jschmied@users.noreply.github.com"))
        self.assertTrue(vcc.is_noreply_email("octocat@users.noreply.github.com"))
        self.assertTrue(vcc.is_noreply_email("a@users.noreply.github.com"))
        self.assertFalse(vcc.is_noreply_email("alice@example.invalid"))
        self.assertFalse(vcc.is_noreply_email("alice@users.noreply.github.com.evil.invalid"))
        self.assertFalse(vcc.is_noreply_email("-bad@users.noreply.github.com"))
        self.assertFalse(vcc.is_noreply_email("bad-@users.noreply.github.com"))
        self.assertFalse(vcc.is_noreply_email("@users.noreply.github.com"))

    def test_single_commit_clean_carry_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            base = _init_repo(repo)
            _commit(
                repo,
                "core: preserve exact prefix hash",
                author_name="Alice Example",
                author_email="10001+alice@users.noreply.github.com",
                author_date="2026-12-17T14:06:56-06:00",
                rel_file="a.txt",
                content="one\n",
            )
            mbox = Path(tmp) / "contrib.mbox"
            mbox.write_text(_git(repo, "format-patch", "--stdout", f"{base}..HEAD"), encoding="utf-8")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = vcc.main(["--repo", str(repo), "--patch", str(mbox), f"{base}..HEAD", "--json"])
            self.assertEqual(rc, 0)
            report = json.loads(stdout.getvalue())
            self.assertTrue(report["ok"])
            self.assertEqual(report["actual_commits"], 1)
            self.assertEqual(report["expected_commits"], 1)
            self.assertEqual(report["empty_commits"], 0)
            self.assertEqual(report["commits"][0]["author_name"], "Alice Example")
            self.assertEqual(report["commits"][0]["author_tz"], "-0600")
            self.assertTrue(report["commits"][0]["matched_expected"])

    def test_multi_commit_mbox_utf8_names_folded_subjects_and_bracket_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            base = _init_repo(repo)
            subj1 = "[metal] Skip draft-ring copies on warm multi-step passes across long folded lines"
            subj2 = "router: handle café UTF-8 header normalization cleanly"
            _commit(
                repo,
                subj1,
                author_name="Jürgen Weber",
                author_email="20002+jweber@users.noreply.github.com",
                author_date="2026-12-17T19:55:12+01:00",
                rel_file="first.txt",
                content="first\n",
            )
            _commit(
                repo,
                subj2,
                author_name="Doe, Jane",
                author_email="30003+janedoe@users.noreply.github.com",
                author_date="2026-12-17T23:45:00+05:30",
                rel_file="second.txt",
                content="second\n",
            )
            mbox = Path(tmp) / "series.mbox"
            mbox.write_text(_git(repo, "format-patch", "--stdout", f"{base}..HEAD"), encoding="utf-8")
            patch1 = Path(tmp) / "0001.patch"
            patch2 = Path(tmp) / "0002.patch"
            patch1.write_text(_git(repo, "format-patch", "-1", "--stdout", "HEAD~1"), encoding="utf-8")
            patch2.write_text(_git(repo, "format-patch", "-1", "--stdout", "HEAD"), encoding="utf-8")

            commits = vcc.load_git_commits(repo, f"{base}..HEAD")
            from_mbox = vcc.audit_carry_commits(commits, vcc.load_patches([mbox]))
            self.assertTrue(from_mbox["ok"], from_mbox["violations"])
            self.assertEqual(from_mbox["commits"][0]["author_name"], "Jürgen Weber")
            self.assertEqual(from_mbox["commits"][0]["author_tz"], "+0100")
            self.assertEqual(from_mbox["commits"][0]["subject"], subj1)
            self.assertEqual(from_mbox["commits"][1]["author_name"], "Doe, Jane")
            self.assertEqual(from_mbox["commits"][1]["author_tz"], "+0530")
            self.assertEqual(from_mbox["commits"][1]["subject"], subj2)

            from_split = vcc.audit_carry_commits(commits, vcc.load_patches([patch1, patch2]))
            self.assertTrue(from_split["ok"], from_split["violations"])

    def test_in_body_mailinfo_overrides_and_non_utf8_diff_bytes(self):
        patch_bytes = (
            b"From 0123456789abcdef0123456789abcdef01234567 Mon Sep 17 00:00:00 2001\n"
            b"From: Relay Bot <99999+relay@users.noreply.github.com>\n"
            b"Date: Thu, 17 Dec 2026 00:00:00 +0000\n"
            b"Subject: [PATCH] wrapper subject\n\n"
            b"From: Sam Patel <40004+spatel@users.noreply.github.com>\n"
            b"Date: Thu, 17 Dec 2026 11:22:33 -0500\n"
            b"Subject: [PATCH v2] real contributor subject\n\n"
            b"Body line.\n---\n"
            b"diff --git a/bin.dat b/bin.dat\n"
            b"+latin1:\xe9\xff\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            patch_path = Path(tmp) / "override.patch"
            patch_path.write_bytes(patch_bytes)
            headers = vcc.load_patches([patch_path])
        self.assertEqual(len(headers), 1)
        self.assertEqual(headers[0].author_name, "Sam Patel")
        self.assertEqual(headers[0].author_email, "40004+spatel@users.noreply.github.com")
        self.assertEqual(headers[0].author_tz, "-0500")
        self.assertEqual(headers[0].subject, "real contributor subject")

    def test_author_name_email_noreply_date_timezone_and_subject_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            src_base = _init_repo(src)
            orig_date = "2026-12-17T19:55:12+01:00"
            _commit(
                src,
                "exact contributor subject",
                author_name="Alice Example",
                author_email="10001+alice@users.noreply.github.com",
                author_date=orig_date,
                rel_file="x.txt",
                content="change\n",
            )
            mbox = Path(tmp) / "orig.mbox"
            mbox.write_text(_git(src, "format-patch", "--stdout", f"{src_base}..HEAD"), encoding="utf-8")

            cases = [
                (
                    "name",
                    dict(
                        author_name="Alice E.",
                        author_email="10001+alice@users.noreply.github.com",
                        author_date=orig_date,
                        subject="exact contributor subject",
                    ),
                    {"author_name_mismatch"},
                ),
                (
                    "email",
                    dict(
                        author_name="Alice Example",
                        author_email=MAINTAINER_EMAIL,
                        author_date=orig_date,
                        subject="exact contributor subject",
                    ),
                    {"author_email_mismatch"},
                ),
                (
                    "non_noreply_and_mismatch",
                    dict(
                        author_name="Alice Example",
                        author_email="alice@example.invalid",
                        author_date=orig_date,
                        subject="exact contributor subject",
                    ),
                    {"author_email_mismatch", "non_noreply_author_email"},
                ),
                (
                    "timestamp_only",
                    dict(
                        author_name="Alice Example",
                        author_email="10001+alice@users.noreply.github.com",
                        author_date="2026-12-17T19:56:12+01:00",
                        subject="exact contributor subject",
                    ),
                    {"author_date_mismatch"},
                ),
                (
                    "timezone_only_same_instant",
                    dict(
                        author_name="Alice Example",
                        author_email="10001+alice@users.noreply.github.com",
                        author_date="2026-12-17T18:55:12+00:00",
                        subject="exact contributor subject",
                    ),
                    {"author_timezone_mismatch"},
                ),
                (
                    "subject",
                    dict(
                        author_name="Alice Example",
                        author_email="10001+alice@users.noreply.github.com",
                        author_date=orig_date,
                        subject="exact contributor subject (Carries #101)",
                    ),
                    {"subject_mismatch"},
                ),
            ]
            expected = vcc.load_patches([mbox])
            for label, params, want_codes in cases:
                with self.subTest(case=label):
                    dst = Path(tmp) / f"dst_{label}"
                    dst.mkdir()
                    base = _init_repo(dst)
                    _commit(
                        dst,
                        params["subject"],
                        author_name=params["author_name"],
                        author_email=params["author_email"],
                        author_date=params["author_date"],
                        rel_file="x.txt",
                        content="change\n",
                    )
                    report = vcc.audit_carry_commits(vcc.load_git_commits(dst, f"{base}..HEAD"), expected)
                    self.assertFalse(report["ok"])
                    got_codes = {v["code"] for v in report["violations"]}
                    self.assertEqual(got_codes, want_codes)

    def test_matching_non_noreply_email_still_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            base = _init_repo(repo)
            _commit(
                repo,
                "personal email commit",
                author_name="Alice Example",
                author_email="alice@example.invalid",
                author_date="2026-12-17T12:00:00+00:00",
                rel_file="p.txt",
                content="v\n",
            )
            mbox = Path(tmp) / "p.mbox"
            mbox.write_text(_git(repo, "format-patch", "--stdout", f"{base}..HEAD"), encoding="utf-8")
            report = vcc.audit_carry_commits(
                vcc.load_git_commits(repo, f"{base}..HEAD"),
                vcc.load_patches([mbox]),
            )
            self.assertFalse(report["ok"])
            self.assertEqual([v["code"] for v in report["violations"]], ["non_noreply_author_email"])

    def test_empty_commits_extra_commits_and_committer_noreply_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            base = _init_repo(repo)
            _commit(
                repo,
                "real contributor change",
                author_name="Alice Example",
                author_email="10001+alice@users.noreply.github.com",
                author_date="2026-12-17T10:00:00+02:00",
                rel_file="code.txt",
                content="payload\n",
            )
            mbox = Path(tmp) / "one.mbox"
            mbox.write_text(_git(repo, "format-patch", "--stdout", f"{base}..HEAD"), encoding="utf-8")
            _commit(
                repo,
                "followup fix",
                author_name=MAINTAINER_NAME,
                author_email=MAINTAINER_EMAIL,
                author_date="2026-12-18T10:00:00+00:00",
                committer_email="committer@example.invalid",
                rel_file="fix.txt",
                content="fix\n",
            )
            expected = vcc.load_patches([mbox])
            commits = vcc.load_git_commits(repo, f"{base}..HEAD")

            strict = vcc.audit_carry_commits(commits, expected)
            self.assertEqual([v["code"] for v in strict["violations"]], ["commit_count_mismatch"])

            allowed = vcc.audit_carry_commits(commits, expected, allow_extra_commits=True)
            self.assertTrue(allowed["ok"])

            checked_committer = vcc.audit_carry_commits(
                commits,
                expected,
                allow_extra_commits=True,
                check_committer_noreply=True,
            )
            self.assertEqual([v["code"] for v in checked_committer["violations"]], ["non_noreply_committer_email"])

            _commit(
                repo,
                "accidental empty commit",
                author_name=MAINTAINER_NAME,
                author_email=MAINTAINER_EMAIL,
                author_date="2026-12-18T11:00:00+00:00",
                allow_empty=True,
            )
            with_empty = vcc.audit_carry_commits(
                vcc.load_git_commits(repo, f"{base}..HEAD"),
                expected,
                allow_extra_commits=True,
            )
            self.assertFalse(with_empty["ok"])
            self.assertEqual(with_empty["empty_commits"], 1)
            self.assertEqual([v["code"] for v in with_empty["violations"]], ["empty_commit"])

    def test_empty_range_squashed_count_and_cli_error_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            base = _init_repo(repo)
            _commit(
                repo,
                "first",
                author_name="Alice Example",
                author_email="10001+alice@users.noreply.github.com",
                author_date="2026-12-17T10:00:00+00:00",
                rel_file="a.txt",
                content="1\n",
            )
            first_head = _git(repo, "rev-parse", "HEAD").strip()
            _commit(
                repo,
                "second",
                author_name="Alice Example",
                author_email="10001+alice@users.noreply.github.com",
                author_date="2026-12-17T10:05:00+00:00",
                rel_file="b.txt",
                content="2\n",
            )
            two_mbox = Path(tmp) / "two.mbox"
            two_mbox.write_text(_git(repo, "format-patch", "--stdout", f"{base}..HEAD"), encoding="utf-8")

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = vcc.main(["--repo", str(repo), "--patch", str(two_mbox), f"{base}..{first_head}"])
            self.assertEqual(rc, 1)
            self.assertIn("commit_count_mismatch", stdout.getvalue())

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = vcc.main(["--repo", str(repo), "--patch", str(two_mbox), f"{base}..{base}", "--json"])
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(stdout.getvalue())["summary"]["by_code"], {"empty_range": 1})

            bad_patch = Path(tmp) / "bad.patch"
            bad_patch.write_text(
                "From: Alice <10001+alice@users.noreply.github.com>\n"
                "Date: 2026-12-17T10:00:00\n"
                "Subject: [PATCH] missing tz\n\n",
                encoding="utf-8",
            )
            for bad_argv in (
                ["--repo", str(repo), "--patch", str(two_mbox), "HEAD"],
                ["--repo", str(repo), "--patch", str(two_mbox), f"{base}...HEAD"],
                ["--repo", str(repo), "--patch", str(two_mbox), f"{base}..{first_head}..HEAD"],
                ["--repo", str(repo), "--patch", str(two_mbox), "--", "--all..HEAD"],
                ["--repo", str(repo), "--patch", str(Path(tmp) / "missing.mbox"), f"{base}..HEAD"],
                ["--repo", str(repo), "--patch", str(bad_patch), f"{base}..HEAD"],
            ):
                with self.subTest(argv=bad_argv):
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        rc = vcc.main(bad_argv)
                    self.assertEqual(rc, 2)
                    self.assertIn("ERROR:", stderr.getvalue())

    def test_prose_in_body_headers_do_not_crash_or_corrupt(self):
        base_hdr = (
            "From: Alice Example <10001+alice@users.noreply.github.com>\n"
            "Date: Thu, 17 Dec 2026 10:00:00 +0100\n"
            "Subject: [PATCH] original subject\n\n"
        )
        for label, body in (
            ("prose_from", "From: someone else in commit body\n\nMore prose.\n"),
            ("prose_subject", "Subject: this is actually a prose line\n\nMore prose.\n"),
            ("prose_date", "Date: not a real date\n\nMore prose.\n"),
        ):
            with self.subTest(case=label):
                parsed = vcc.parse_patch_text(base_hdr + body)
                self.assertEqual(parsed[0].author_name, "Alice Example")
                self.assertEqual(parsed[0].author_email, "10001+alice@users.noreply.github.com")
                self.assertEqual(parsed[0].author_tz, "+0100")
                self.assertEqual(parsed[0].subject, "original subject")

        block = (
            base_hdr
            + "From: Sam Patel <40004+spatel@users.noreply.github.com>\n"
            + "Subject: real block subject\n\nBody.\n"
        )
        parsed_block = vcc.parse_patch_text(block)
        self.assertEqual(parsed_block[0].author_name, "Sam Patel")
        self.assertEqual(parsed_block[0].subject, "real block subject")

        explicit_subj = base_hdr + "Subject: [PATCH] explicit override\n\nBody.\n"
        self.assertEqual(vcc.parse_patch_text(explicit_subj)[0].subject, "explicit override")

    def test_cte_quoted_printable_base64_and_plain_utf8_overrides(self):
        hdr = (
            "From: Relay Bot <99999+relay@users.noreply.github.com>\n"
            "Date: Thu, 17 Dec 2026 00:00:00 +0000\n"
            "Subject: [PATCH] wrapper\n"
            "Content-Type: text/plain; charset=UTF-8\n"
        )
        qp = (
            hdr
            + "Content-Transfer-Encoding: quoted-printable\n\n"
            + "From: J=C3=BCrgen Weber <20002+jweber@users.noreply.github.com>\n"
            + "Subject: [PATCH] caf=C3=A9 fix\n\nBody.\n"
        )
        qp_res = vcc.parse_patch_text(qp)[0]
        self.assertEqual((qp_res.author_name, qp_res.subject), ("Jürgen Weber", "café fix"))

        raw_body = "From: Jürgen Weber <20002+jweber@users.noreply.github.com>\n\nBody.\n"
        b64 = (
            hdr
            + "Content-Transfer-Encoding: base64\n\n"
            + base64.b64encode(raw_body.encode("utf-8")).decode("ascii")
            + "\n"
        )
        self.assertEqual(vcc.parse_patch_text(b64)[0].author_name, "Jürgen Weber")

        plain = hdr + "\n" + raw_body
        self.assertEqual(vcc.parse_patch_text(plain)[0].author_name, "Jürgen Weber")

    def test_minus_zero_date_and_single_outer_patch_strip_end_to_end(self):
        ts, tz = vcc.parse_git_date("Thu, 17 Dec 2026 10:00:00 -0000")
        self.assertEqual((ts, tz), (1797501600, "-0000"))
        with self.assertRaises(ValueError):
            vcc.parse_git_date("Thu, 17 Dec 2026 10:00:00")
        self.assertEqual(
            vcc.clean_patch_subject("[PATCH] [PATCH] literal patch prefix"),
            "[PATCH] literal patch prefix",
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            base = _init_repo(repo)
            _commit(
                repo,
                "[PATCH] literal patch prefix\n\nFrom: someone else in commit body",
                author_name="Alice Example",
                author_email="10001+alice@users.noreply.github.com",
                author_date="Thu, 17 Dec 2026 10:00:00 -0000",
                rel_file="m.txt",
                content="ok\n",
            )
            mbox = Path(tmp) / "literal.mbox"
            raw_mbox = _git(repo, "format-patch", "--stdout", f"{base}..HEAD")
            mbox.write_text(raw_mbox.replace("+0000", "-0000", 1), encoding="utf-8")
            expected = vcc.load_patches([mbox])
            self.assertEqual(expected[0].author_tz, "-0000")
            self.assertEqual(expected[0].subject, "[PATCH] literal patch prefix")
            commits = vcc.load_git_commits(repo, f"{base}..HEAD")
            report = vcc.audit_carry_commits(commits, expected)
            self.assertTrue(report["ok"], report["violations"])


if __name__ == "__main__":
    unittest.main()
