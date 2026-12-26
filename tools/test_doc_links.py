"""Unit tests for tools/doc_links.py: which links are broken, which resolve, and that code hides neither."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import doc_links


def broken(files, deleted=()):
    """Write `files` to a new repository, delete the `deleted` ones once staged, and list its broken links."""
    with tempfile.TemporaryDirectory() as folder:
        git = ["git", "-C", folder]
        subprocess.run([*git, "init", "-q"], check=True)
        for name, text in files.items():
            path = Path(folder, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        for name in deleted:
            subprocess.run([*git, "add", name], check=True)
            Path(folder, name).unlink()
        return [": ".join(problem.split(": ")[:2]) for problem in doc_links.check(Path(folder))[0]]


class DocLinksTests(unittest.TestCase):
    def test_every_kind_of_broken_link_is_reported_once_with_its_line(self):
        bad = ("receipts/gone/README.md", "../README.md#linux", "#nowhere", "Guide.md", "../../outside.md",
               "receipts#old", "https://github.com/ashhart/TensorFold/blob/main/docs/gone.md",
               "bare#nope", "script.py#nope", "guide.md#")
        page = "\n".join([f"[text]({target})" for target in bad]
                         + ['![picture](gone.png "title")', '<a href="gone.html">html</a>', "[label]: gone.md"])
        found = broken({"README.md": "# Quick start\n", "docs/guide.md": "# Guide\n", "docs/page.md": page,
                        "docs/receipts/README.md": "# Receipts\n", "docs/bare/a.txt": "x\n", "docs/script.py": "x=1\n"})
        expected = (*bad, "gone.png", "gone.html", "gone.md")
        self.assertEqual(sorted(found), sorted(f"docs/page.md:{n}: {t}" for n, t in enumerate(expected, 1)))

    def test_links_that_github_resolves_pass(self):
        good = ("guide.md", "../docs/guide.md#guide", "/docs/guide.md", "guide.md?plain=1#guide", "receipts",
                "receipts/#receipts", "a%20b.md", "<a b.md>", "guide.md 'title'", "#here", "../CHANGELOG.md#110",
                "script.py#L1-L2", "https://github.com/ashhart/TensorFold/blob/main/docs/guide.md#guide",
                "https://example.com/gone.md#x", "mailto:a@example.com")
        page = "# Here\n" + "\n".join(f"[text]({target})" for target in good)
        self.assertEqual(broken({"docs/page.md": page, "docs/guide.md": "# Guide\n", "docs/a b.md": "",
                                 "docs/receipts/README.md": "# Receipts\n", "docs/script.py": "a=1\nb=2\n",
                                 "CHANGELOG.md": "## 1.1.0\n"}), [])

    def test_headings_get_the_anchors_github_gives_them(self):
        page = ("# Linux and AMD (ROCm / HIP)\n## `--tp 2`, `_TF_X` & TF_Y\n## A _very fast_ [path](guide.md)\n"
                "## See [ref guide][rg]\n## 1024\u00b2 \u2014 warm ##\n## \U0001f680 Go\n## Setup\n### Setup\n"
                '```sh\n# not a heading\n```\n<a id="kept"></a>\n')
        self.assertEqual(doc_links.anchors(page), {
            "linux-and-amd-rocm--hip", "--tp-2-_tf_x--tf_y", "a-very-fast-path", "see-ref-guide",
            "1024--warm", "-go", "setup", "setup-1", "kept"})

    def test_pinned_repo_ref_links_and_anchors_are_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            git = ["git", "-C", folder]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "config", "user.name", "test"], check=True)
            subprocess.run([*git, "config", "user.email", "test@example.com"], check=True)
            Path(folder, "docs").mkdir()
            Path(folder, "docs/old.md").write_text("# Old Heading\n", encoding="utf-8")
            subprocess.run([*git, "add", "."], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "v1"], check=True)
            sha = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
            base = "https://github.com/ashhart/TensorFold/blob"
            page = "\n".join([
                f"[ok]({base}/{sha}/docs/old.md#old-heading)",
                f"[bad-ref]({base}/{'0' * 40}/docs/old.md)",
                f"[bad-path]({base}/{sha}/docs/missing.md)",
                f"[bad-anchor]({base}/{sha}/docs/old.md#missing)",
            ])
            Path(folder, "docs/page.md").write_text(page + "\n", encoding="utf-8")
            found = [": ".join(p.split(": ")[:2]) for p in doc_links.check(Path(folder))[0]]
            self.assertEqual(found, [
                f"docs/page.md:2: {base}/{'0' * 40}/docs/old.md",
                f"docs/page.md:3: {base}/{sha}/docs/missing.md",
                f"docs/page.md:4: {base}/{sha}/docs/old.md#missing",
            ])

    def test_links_inside_code_are_ignored(self):
        page = ("`[a](gone.md)` ``[b](gone.md) ` ``\n\n- ```md\n  [c](gone.md)\n  ```\n"
                "\n~~~\n```\n[d](gone.md)\n~~~\n\n````md\n```\n[e](gone.md)\n````\n")
        self.assertEqual(broken({"page.md": page}), [])

    def test_code_before_a_link_does_not_hide_it(self):
        for text in ("`serve\n--port 1` [x](gone.md) `y`", "- a ` b\n- [x](gone.md) ` c",
                     "a ` b\n\n[x](gone.md) ` c", "| a ` | b |\n| [x](gone.md) | ` |",
                     "- ```sh\n  a\n  ```\n[x](gone.md)", "```a``` [x](gone.md)"):
            with self.subTest(text=text):
                self.assertEqual([found.split(": ")[1] for found in broken({"page.md": text})], ["gone.md"])

    def test_changelog_entries_keep_their_links_but_links_to_them_are_checked(self):
        self.assertEqual(broken({"CHANGELOG.md": "## 1.1.0\n[x](gone.md)\n", "page.md": "[y](CHANGELOG.md#999)"}),
                         ["page.md:1: CHANGELOG.md#999"])

    def test_deleted_and_ignored_files_are_not_targets(self):
        files = {".gitignore": "out/\n", "out/built.md": "", "old.md": "",
                 "page.md": "[x](old.md) [y](out/built.md)"}
        self.assertEqual(broken(files, deleted=("old.md",)), ["page.md:1: old.md", "page.md:1: out/built.md"])

    def test_exit_status_follows_the_problems(self):
        for problems, status in ((["page.md:1: gone.md: not in the repository"], 1), ([], 0)):
            with patch.object(doc_links, "check", return_value=(problems, 1, 1)), \
                    patch("builtins.print"):
                self.assertEqual(doc_links.main(), status)


if __name__ == "__main__":
    unittest.main()
