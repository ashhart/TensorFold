#!/usr/bin/env python3
"""Fail when a link in the repository's Markdown names a local file or heading that does not exist."""
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
import sys
import unicodedata
from urllib.parse import unquote

# The changelog is history: an old entry keeps the links it shipped with
SKIPPED = {"CHANGELOG.md"}
REPO_MAIN = re.compile(r"https://(?:github\.com/ashhart/TensorFold/(?:blob|tree|raw)"
                       r"|raw\.githubusercontent\.com/ashhart/TensorFold)/main/")
EXTERNAL = re.compile(r"[a-z][a-z0-9+.-]*:|//", re.I)
FENCE = re.compile(r"[ \t>]*(?:(?:[-*+]|\d+[.)])[ \t]+)*(`{3,}(?=[^`]*$)|~{3,})")
# A code span may wrap onto the next line, but not into another paragraph, list item, heading or table row
NEXT_BLOCK = r"\n[ \t>]*(?:\n|[-*+][ \t]|\d+[.)][ \t]|#{1,6}[ \t]|\|)"
CODE_SPAN = re.compile(rf"(?<![`\\])(`+)(?!`)(?:(?!{NEXT_BLOCK}).)*?[^`]\1(?!`)", re.S)
TITLE = r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?"
LINKS = (
    re.compile(rf"(?<!\\)\]\(\s*(<[^<>\n]*>|(?:[^\s()]|\([^\s()]*\))+){TITLE}\s*\)"),
    re.compile(r"^ {0,3}\[(?!\^)[^\]\n]+\]:[ \t]*(<[^<>\n]*>|\S+)", re.M),
    re.compile(r"<[a-z][^>]*?\s(?:href|src)\s*=\s*[\"']([^\"']+)", re.I),
)
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", re.M)
HEADING_MARKUP = re.compile(r"(`+)(.+?)\1|\[([^\]]*)\]\([^)]*\)|(?<!\w)(_+)(\S|\S.*?\S)\4(?!\w)|<[^>]+>")
HTML_ID = re.compile(r"<[a-z][^>]*?\s(?:id|name)\s*=\s*[\"']([^\"']+)", re.I)


def without_fences(text):
    """Blank fenced code, keeping every line number."""
    lines, fence = [], ""
    for line in text.split("\n"):
        mark = FENCE.match(line)
        if fence:
            bare = line.strip(" \t>")
            if bare.startswith(fence) and not bare.strip(fence[0]):
                fence = ""
            line = ""
        elif mark:
            fence, line = mark[1], ""
        lines.append(line)
    return "\n".join(lines)


def without_code(text):
    """Blank fenced code and code spans, keeping every line number."""
    return CODE_SPAN.sub(lambda span: re.sub(r"[^\n]", " ", span[0]), without_fences(text))


def links(text):
    """Return (line number, target) for every inline, reference and HTML link outside code."""
    prose = without_code(text)
    return sorted((prose.count("\n", 0, match.start(1)) + 1, match[1].strip("<>"))
                  for pattern in LINKS for match in pattern.finditer(prose))


def slug(heading):
    """GitHub's anchor for a heading: letters, marks, digits, _ and - are kept, and each space is a hyphen."""
    plain = HEADING_MARKUP.sub(lambda markup: markup[2] or markup[3] or markup[5] or "", heading).lower()
    kinds = ((char, unicodedata.category(char)) for char in plain)
    kept = (char for char, kind in kinds if char in " -" or kind in ("Nd", "Pc") or kind[0] in "LM")
    return "".join(kept).replace(" ", "-")


def anchors(text):
    """Return a page's heading anchors, a repeated heading numbered as GitHub does, and its HTML ids."""
    seen, found = Counter(), set(HTML_ID.findall(without_code(text)))
    for heading in HEADING.findall(without_fences(text)):
        name = slug(heading)
        found.add(f"{name}-{seen[name]}" if seen[name] else name)
        seen[name] += 1
    return found


def destination(page, target):
    """Return the (path, fragment) a link on `page` names in this repository, or None for an external link."""
    target = REPO_MAIN.sub("/", target)
    if EXTERNAL.match(target):
        return None
    path, _, fragment = target.partition("#")
    path = unquote(path.partition("?")[0])
    if path.startswith("/"):
        path = path.lstrip("/")
    else:
        path = posixpath.join(posixpath.dirname(page), path) if path else page
    return posixpath.normpath(path), unquote(fragment)


def listed(root, *options):
    """Return the paths `git ls-files` prints for `options`."""
    argv = ["git", "-C", str(root), "ls-files", "-z", *options]
    output = subprocess.run(argv, stdout=subprocess.PIPE, check=True).stdout
    return {name for name in output.decode("utf-8", "surrogateescape").split("\0") if name}


def check(root):
    """Return (problems, links checked, pages read) for the checkout, uncommitted files included."""
    files = listed(root, "--cached", "--others", "--exclude-standard") - listed(root, "--deleted")
    folders = {parent.as_posix() for name in files for parent in PurePosixPath(name).parents}
    texts = {name: (root / name).read_text(encoding="utf-8", errors="replace")
             for name in files if name.lower().endswith(".md")}
    page_anchors = lru_cache(maxsize=None)(lambda name: anchors(texts[name]))
    pages, problems, checked = sorted(texts.keys() - SKIPPED), [], 0
    for page in pages:
        for line, target in links(texts[page]):
            found = destination(page, target)
            if found is None:
                continue
            checked += 1
            path, fragment = found
            shown = posixpath.join(path, "README.md") if path in folders else path
            if path not in files and path not in folders:
                problems.append(f"{page}:{line}: {target}: not in the repository (names are case-sensitive)")
            elif fragment and shown in texts and fragment not in page_anchors(shown):
                problems.append(f"{page}:{line}: {target}: {shown} has no heading for #{fragment}")
    return problems, checked, len(pages)


def main():
    problems, checked, pages = check(Path(__file__).resolve().parents[1])
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    print(f"doc_links: {len(problems)} broken of {checked} local links in {pages} Markdown files "
          f"({', '.join(sorted(SKIPPED))} not checked)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
