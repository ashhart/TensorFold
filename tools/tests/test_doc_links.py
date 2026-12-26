#!/usr/bin/env python3
"""Focused anchor, path, pinned-ref, and planted-fault regression tests for tools/doc_links.py."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import doc_links  # noqa: E402

REPO_ROOT = TOOLS_DIR.parent


def _init_repo(folder, files, commit=False):
    git = ["git", "-C", str(folder)]
    subprocess.run([*git, "init", "-q"], check=True)
    for rel, content in files.items():
        path = Path(folder, rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    if commit:
        subprocess.run([*git, "config", "user.name", "test"], check=True)
        subprocess.run([*git, "config", "user.email", "test@example.com"], check=True)
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "seed"], check=True)
        return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return None


class DocLinksAnchorGateTests(unittest.TestCase):
    """Verify fail-closed anchor, file-path, and pinned-ref checks in tools/doc_links.py."""

    def test_broken_heading_anchors_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            _init_repo(tmp, {
                "README.md": "# Quick start\n\n## Install\n",
                "docs/quickstart.md": "# Quick start\n\n## macOS (Apple Silicon)\n",
                "docs/run-guide.md": (
                    "# Run guide\n\n"
                    "- [ok](quickstart.md#macos-apple-silicon)\n"
                    "- [moved](../README.md#macos-apple-silicon)\n"
                    "- [self-bad](#does-not-exist)\n"
                    "- [empty](quickstart.md#)\n"
                ),
            })
            problems, checked, _ = doc_links.check(Path(tmp))
            self.assertEqual(checked, 4)
            self.assertEqual(len(problems), 3)
            self.assertTrue(any("../README.md#macos-apple-silicon" in p for p in problems))
            self.assertTrue(any("#does-not-exist" in p for p in problems))
            self.assertTrue(any("empty heading anchor" in p for p in problems))

    def test_broken_relative_paths_and_removed_receipts_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            _init_repo(tmp, {
                "docs/receipts/README.md": "# Receipts\n",
                "docs/page.md": (
                    "# Page\n\n"
                    "- [ok](receipts/README.md#receipts)\n"
                    "- [dead-receipt](receipts/removed-slug/README.md)\n"
                    "- [wrong-case](Receipts/README.md)\n"
                    "- [dir-no-readme](sub#missing)\n"
                    "- [non-md-bad-frag](tool.py#not-a-line)\n"
                    "- [non-md-line-ok](tool.py#L1-L2)\n"
                ),
                "docs/sub/data.txt": "ok\n",
                "docs/tool.py": "a = 1\nb = 2\n",
            })
            problems, _, _ = doc_links.check(Path(tmp))
            self.assertEqual(len(problems), 4)
            self.assertTrue(any("removed-slug/README.md" in p for p in problems))
            self.assertTrue(any("Receipts/README.md" in p for p in problems))
            self.assertTrue(any("has no README.md for #missing" in p for p in problems))
            self.assertTrue(any("has no anchor for #not-a-line" in p for p in problems))

    def test_pinned_commit_blob_links_and_shallow_clone_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = _init_repo(tmp, {
                "docs/receipts/lfm3/sample.json": '{"ok": true}\n',
                "docs/receipts/lfm3/README.md": "# LFM3 Receipts\n\n## Summary\n",
            }, commit=True)
            base = "https://github.com/ashhart/TensorFold/blob"
            vanished = "3" * 40
            Path(tmp, "docs/guide.md").write_text(
                f"[ok-json]({base}/{sha}/docs/receipts/lfm3/sample.json)\n"
                f"[ok-md-anchor]({base}/{sha}/docs/receipts/lfm3/README.md#summary)\n"
                f"[bad-commit]({base}/{vanished}/docs/receipts/lfm3/sample.json)\n"
                f"[bad-anchor]({base}/{sha}/docs/receipts/lfm3/README.md#missing)\n",
                encoding="utf-8",
            )
            problems, _, _ = doc_links.check(Path(tmp))
            self.assertEqual(len(problems), 2)
            self.assertTrue(any(vanished in p for p in problems))
            self.assertTrue(any("#missing" in p for p in problems))

            with patch.object(doc_links, "is_shallow", return_value=True):
                shallow_problems, _, _ = doc_links.check(Path(tmp))
            self.assertEqual(len(shallow_problems), 1)
            self.assertTrue(any("#missing" in p for p in shallow_problems))

    def test_duplicate_and_reference_link_headings_match_github_anchors(self):
        text = "# Intro\n## Setup\n### Setup\n## See [guide][g]\n<a id=\"custom\"></a>\n"
        self.assertEqual(doc_links.anchors(text), {"intro", "setup", "setup-1", "see-guide", "custom"})

    def test_root_directory_and_main_tree_links_resolve_root_readme(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = "https://github.com/ashhart/TensorFold/tree/main"
            _init_repo(tmp, {
                "README.md": "# Quick start\n\n## Install\n",
                "docs/page.md": (
                    "# Page\n\n"
                    "- [ok-slash](/#quick-start)\n"
                    "- [ok-dotdot](..#quick-start)\n"
                    "- [ok-dotdot-slash](../#quick-start)\n"
                    f"- [ok-main-slash]({base}/#quick-start)\n"
                    f"- [ok-main-noslash]({base}#quick-start)\n"
                    f"- [ok-main-query]({base}?tab=readme-ov-file)\n"
                    f"- [ok-main-bare]({base})\n"
                    "- [bad-slash](/#missing)\n"
                    "- [bad-dotdot](..#missing)\n"
                    f"- [bad-main-noslash]({base}#missing)\n"
                    f"- [bad-main-empty]({base}#)\n"
                ),
            })
            problems, checked, _ = doc_links.check(Path(tmp))
            self.assertEqual(checked, 11)
            self.assertEqual(len(problems), 4)
            self.assertTrue(any("/#missing" in p for p in problems))
            self.assertTrue(any("..#missing" in p for p in problems))
            self.assertTrue(any(f"{base}#missing" in p for p in problems))
            self.assertTrue(any(f"{base}#" in p and "empty heading anchor" in p for p in problems))

    def test_pinned_root_tree_anchors_queries_and_empty_fragments(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = _init_repo(tmp, {
                "README.md": "# Quick start\n",
                "docs/a.md": "# A\n",
            }, commit=True)
            subprocess.run(["git", "-C", tmp, "tag", "v1.0.0"], check=True)
            tree = "https://github.com/ashhart/TensorFold/tree"
            Path(tmp, "docs/page.md").write_text(
                f"[ok-tag-anchor]({tree}/v1.0.0#quick-start)\n"
                f"[ok-tag-slash]({tree}/v1.0.0/#quick-start)\n"
                f"[ok-tag-query]({tree}/v1.0.0?tab=readme-ov-file)\n"
                f"[ok-sha-bare]({tree}/{sha})\n"
                f"[bad-tag-anchor]({tree}/v1.0.0#missing)\n"
                f"[bad-tag-slash]({tree}/v1.0.0/#missing)\n"
                f"[bad-tag-empty]({tree}/v1.0.0#)\n"
                f"[bad-sha-slash-empty]({tree}/{sha}/#)\n",
                encoding="utf-8",
            )
            problems, checked, _ = doc_links.check(Path(tmp))
            self.assertEqual(checked, 8)
            self.assertEqual(len(problems), 4)
            self.assertTrue(any(f"{tree}/v1.0.0#missing" in p for p in problems))
            self.assertTrue(any(f"{tree}/v1.0.0/#missing" in p for p in problems))
            self.assertTrue(any(f"{tree}/v1.0.0#:" in p and "empty heading anchor" in p for p in problems))
            self.assertTrue(any(f"{tree}/{sha}/#:" in p and "empty heading anchor" in p for p in problems))

        with tempfile.TemporaryDirectory() as no_readme:
            sha = _init_repo(no_readme, {"docs/only.md": "# Only\n"}, commit=True)
            tree = "https://github.com/ashhart/TensorFold/tree"
            Path(no_readme, "docs/only.md").write_text(
                f"[no-root-readme]({tree}/{sha}/#missing)\n",
                encoding="utf-8",
            )
            problems, _, _ = doc_links.check(Path(no_readme))
            self.assertEqual(len(problems), 1)
            self.assertIn("has no README.md for #missing", problems[0])

    def test_shallow_clone_still_rejects_empty_fragment_and_invalid_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            origin = Path(tmp, "origin")
            origin.mkdir()
            sha1 = _init_repo(origin, {"docs/a.md": "# A\n"}, commit=True)
            Path(origin, "docs/b.md").write_text("# B\n", encoding="utf-8")
            git = ["git", "-C", str(origin)]
            subprocess.run([*git, "add", "."], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "c2"], check=True)
            sha2 = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()

            shallow = Path(tmp, "shallow")
            subprocess.run(["git", "clone", "-q", "--depth=1", f"file://{origin}", str(shallow)], check=True)
            self.assertTrue(doc_links.is_shallow(shallow))

            base = "https://github.com/ashhart/TensorFold/blob"
            Path(shallow, "docs/check.md").write_text(
                f"[old-ok]({base}/{sha1}/docs/a.md)\n"
                f"[old-empty]({base}/{sha1}/docs/a.md#)\n"
                f"[bad-flag]({base}/--help/docs/a.md)\n"
                f"[bad-rev]({base}/HEAD~1/docs/a.md)\n"
                f"[head-ok]({base}/{sha2}/docs/b.md#b)\n"
                f"[head-bad-anchor]({base}/{sha2}/docs/b.md#missing)\n",
                encoding="utf-8",
            )
            problems, checked, _ = doc_links.check(shallow)
            self.assertEqual(checked, 6)
            self.assertEqual(len(problems), 4)
            self.assertTrue(any(f"{sha1}/docs/a.md#" in p and "empty heading anchor" in p for p in problems))
            self.assertTrue(any("--help" in p and "invalid pinned git ref" in p for p in problems))
            self.assertTrue(any("HEAD~1" in p and "invalid pinned git ref" in p for p in problems))
            self.assertTrue(any(f"{sha2}/docs/b.md#missing" in p for p in problems))

    def test_invalid_refs_and_null_bytes_fail_closed_without_invoking_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = _init_repo(tmp, {"README.md": "# Root\n"}, commit=True)
            base = "https://github.com/ashhart/TensorFold/blob"
            bad_urls = (
                f"{base}/-/README.md",
                f"{base}/--help/README.md",
                f"{base}/--batch=/README.md",
                f"{base}/%2d%2dhelp/README.md",
                f"{base}/HEAD~1/README.md",
                f"{base}/HEAD^/README.md",
                f"{base}/@/README.md",
                f"{base}/HEAD@{{0}}/README.md",
                f"{base}/foo:bar/README.md",
                f"{base}/a..b/README.md",
                f"{base}/v1%20bad/README.md",
                f"{base}/{sha}%00/README.md",
                f"{base}/{sha}%0a/README.md",
                f"{base}/{sha}/README.md%00foo",
            )
            lines = [f"[ok]({base}/{sha}/README.md#root)"] + [f"[b{i}]({u})" for i, u in enumerate(bad_urls)]
            Path(tmp, "docs").mkdir()
            Path(tmp, "docs/audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

            git_calls = []
            real_run = subprocess.run

            def spy_run(argv, *args, **kwargs):
                git_calls.append(list(argv))
                return real_run(argv, *args, **kwargs)

            with patch.object(doc_links.subprocess, "run", side_effect=spy_run):
                problems, checked, _ = doc_links.check(Path(tmp))

            self.assertEqual(checked, len(lines))
            self.assertEqual(len(problems), len(bad_urls))
            cat_calls = [cmd for cmd in git_calls if "cat-file" in cmd or "show" in cmd]
            self.assertTrue(any(cmd[-2:] == ["blob", f"{sha}:README.md"] for cmd in cat_calls))
            self.assertFalse(any("show" in cmd for cmd in cat_calls))
            for cmd in cat_calls:
                spec = cmd[-1]
                self.assertTrue(spec.startswith(sha), f"unexpected git call for invalid ref: {cmd}")
                self.assertNotIn("\x00", spec)

    def test_non_git_directory_skips_historical_pinned_refs_and_enforces_local_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp, "tarball-copy")
            (root / "tools").mkdir(parents=True)
            (root / "docs").mkdir()
            (root / ".pytest_cache").mkdir()
            shutil.copy2(TOOLS_DIR / "doc_links.py", root / "tools/doc_links.py")
            (root / "README.md").write_text("# TensorFold\n", encoding="utf-8")
            (root / "docs/guide.md").write_text("# Guide\n\n## Install\n", encoding="utf-8")
            (root / ".pytest_cache/README.md").write_text("[cache-dead](never-exists.md)\n", encoding="utf-8")
            blob = "https://github.com/ashhart/TensorFold/blob"
            tree = "https://github.com/ashhart/TensorFold/tree"
            hist_sha = "7b0a0971abb87116ce26ee764c0b53e48f1358b5"
            clean_page = (
                "# Page\n\n"
                f"- [tag]({blob}/v1.4.10/CHANGELOG.md)\n"
                f"- [sha]({blob}/{hist_sha}/docs/receipts/clef2-gb10/README.md#images-and-video-with-bf16-cuda)\n"
                f"- [tree]({tree}/v0.6.6)\n"
                "- [local](guide.md#install)\n"
                f"- [main]({blob}/main/docs/guide.md#install)\n"
            )
            (root / "docs/page.md").write_text(clean_page, encoding="utf-8")

            self.assertFalse(doc_links.is_git_checkout(root))
            self.assertFalse(doc_links.has_full_history(root))

            ok = subprocess.run([sys.executable, str(root / "tools/doc_links.py")], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

            strict = subprocess.run(
                [sys.executable, str(root / "tools/doc_links.py"), "--require-git-history"],
                capture_output=True, text=True,
            )
            self.assertEqual(strict.returncode, 1)
            self.assertIn("--require-git-history", strict.stderr)

            (root / "docs/page.md").write_text(
                clean_page
                + "- [dead-file](missing.md)\n"
                + "- [dead-anchor](guide.md#missing)\n"
                + f"- [empty-pinned]({blob}/v1.4.10/CHANGELOG.md#)\n"
                + f"- [bad-ref]({blob}/HEAD~1/CHANGELOG.md)\n",
                encoding="utf-8",
            )
            broken = subprocess.run([sys.executable, str(root / "tools/doc_links.py")], capture_output=True, text=True)
            self.assertEqual(broken.returncode, 1)
            self.assertIn("missing.md", broken.stderr)
            self.assertIn("guide.md#missing", broken.stderr)
            self.assertIn("empty heading anchor", broken.stderr)
            self.assertIn("invalid pinned git ref HEAD~1", broken.stderr)
            self.assertNotIn("is not in repository history", broken.stderr)
            self.assertNotIn("never-exists.md", broken.stderr)

    def test_shallow_clone_allows_historical_refs_while_catching_broken_local_links_and_anchors(self):
        with tempfile.TemporaryDirectory() as tmp:
            origin = Path(tmp, "origin")
            origin.mkdir()
            sha1 = _init_repo(origin, {"docs/old.md": "# Old\n"}, commit=True)
            git = ["git", "-C", str(origin)]
            subprocess.run([*git, "tag", "v1.0.0"], check=True)
            Path(origin, "docs/guide.md").write_text("# Guide\n\n## Setup\n", encoding="utf-8")
            subprocess.run([*git, "add", "."], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "c2"], check=True)
            sha2 = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()

            shallow = Path(tmp, "shallow")
            subprocess.run(
                ["git", "clone", "-q", "--depth=1", "--no-tags", f"file://{origin}", str(shallow)],
                check=True,
            )
            self.assertTrue(doc_links.is_shallow(shallow))
            self.assertFalse(doc_links.has_full_history(shallow))

            blob = "https://github.com/ashhart/TensorFold/blob"
            clean_page = (
                f"[old-tag]({blob}/v1.0.0/docs/old.md)\n"
                f"[old-sha]({blob}/{sha1}/docs/old.md#old)\n"
                f"[head-sha]({blob}/{sha2}/docs/guide.md#setup)\n"
                "[local-ok](guide.md#setup)\n"
            )
            Path(shallow, "docs/page.md").write_text(clean_page, encoding="utf-8")
            self.assertEqual(doc_links.check(shallow)[0], [])

            strict_problems, _, _ = doc_links.check(shallow, require_git_history=True)
            self.assertTrue(any("--require-git-history" in p for p in strict_problems))

            Path(shallow, "docs/page.md").write_text(
                clean_page + "[dead-local](gone.md)\n[dead-anchor](guide.md#nope)\n",
                encoding="utf-8",
            )
            problems, _, _ = doc_links.check(shallow)
            self.assertEqual(len(problems), 2)
            self.assertTrue(any("gone.md" in p for p in problems))
            self.assertTrue(any("guide.md#nope" in p for p in problems))

    def test_synthetic_git_init_staging_trees_skip_historical_refs_and_catch_local_breaks(self):
        blob = "https://github.com/ashhart/TensorFold/blob"
        hist_sha = "7b0a0971abb87116ce26ee764c0b53e48f1358b5"
        clean = (
            f"[tag]({blob}/v1.4.10/CHANGELOG.md)\n"
            f"[sha]({blob}/{hist_sha}/docs/receipts/clef2-gb10/README.md#images-and-video-with-bf16-cuda)\n"
            "[ok](guide.md#install)\n"
        )
        for mode in ("unborn", "single-commit-snapshot"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                files = {"docs/guide.md": "# Guide\n\n## Install\n", "docs/page.md": clean}
                if mode == "single-commit-snapshot":
                    files["tools/doc_links.py"] = (TOOLS_DIR / "doc_links.py").read_text(encoding="utf-8")
                _init_repo(tmp, files, commit=(mode == "single-commit-snapshot"))
                root = Path(tmp)
                self.assertTrue(doc_links.is_git_checkout(root))
                self.assertFalse(doc_links.is_shallow(root))
                self.assertFalse(doc_links.has_full_history(root))
                self.assertEqual(doc_links.check(root)[0], [])

                (root / "docs/page.md").write_text(
                    clean + "[bad-file](missing.md)\n[bad-anchor](guide.md#missing)\n",
                    encoding="utf-8",
                )
                problems, _, _ = doc_links.check(root)
                self.assertEqual(len(problems), 2)
                self.assertTrue(any("missing.md" in p for p in problems))
                self.assertTrue(any("guide.md#missing" in p for p in problems))

    def test_full_git_repo_catches_broken_pinned_refs_paths_and_anchors(self):
        with tempfile.TemporaryDirectory() as tmp:
            sha = _init_repo(tmp, {"docs/old.md": "# Old\n\n## Details\n"}, commit=True)
            subprocess.run(["git", "-C", tmp, "tag", "v1.0.0"], check=True)
            root = Path(tmp)
            self.assertTrue(doc_links.has_full_history(root))

            blob = "https://github.com/ashhart/TensorFold/blob"
            missing_sha = "0" * 40
            good = (
                f"[ok-sha]({blob}/{sha}/docs/old.md#details)\n"
                f"[ok-tag]({blob}/v1.0.0/docs/old.md#old)\n"
            )
            (root / "docs/page.md").write_text(good, encoding="utf-8")
            self.assertEqual(doc_links.check(root, require_git_history=True)[0], [])

            (root / "docs/page.md").write_text(
                good
                + f"[bad-sha]({blob}/{missing_sha}/docs/old.md)\n"
                + f"[bad-tag]({blob}/v9.9.9-missing/docs/old.md)\n"
                + f"[bad-path]({blob}/{sha}/docs/missing.md)\n"
                + f"[bad-anchor]({blob}/{sha}/docs/old.md#missing)\n",
                encoding="utf-8",
            )
            problems, _, _ = doc_links.check(root)
            self.assertEqual(len(problems), 4)
            self.assertTrue(any("0" * 40 in p and "not in repository history" in p for p in problems))
            self.assertTrue(any("v9.9.9-missing" in p and "not in repository history" in p for p in problems))
            self.assertTrue(any("docs/missing.md not found at" in p for p in problems))
            self.assertTrue(any("has no heading for #missing" in p for p in problems))

    def test_repository_docs_pass_link_and_anchor_gate(self):
        problems, checked, pages = doc_links.check(REPO_ROOT)
        self.assertGreater(pages, 100)
        self.assertGreater(checked, 500)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
