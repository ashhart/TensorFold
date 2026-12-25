#!/usr/bin/env python3
"""Fail when a link in the repository's Markdown names a local file, pinned ref, or heading that does not exist."""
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
REPO_MAIN = re.compile(
    r"^https://(?:github\.com/ashhart/TensorFold/(?:blob|tree|raw)"
    r"|raw\.githubusercontent\.com/ashhart/TensorFold)/main(?:/|(?=[?#]|$))"
)
REPO_REF = re.compile(
    r"^https://(?:github\.com/ashhart/TensorFold/(?:blob|tree|raw)"
    r"|raw\.githubusercontent\.com/ashhart/TensorFold)/([^/#?]+)(?:/([^#?]*))?(?:\?[^#]*)?(?:#(.*))?$"
)
SAFE_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*\Z")
EXTERNAL = re.compile(r"[a-z][a-z0-9+.-]*:|//", re.I)
LINE_FRAGMENT = re.compile(r"^L\d+(?:C\d+)?(?:-L\d+(?:C\d+)?)?\Z")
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
HEADING_MARKUP = re.compile(
    r"(`+)(.+?)\1|\[([^\]]*)\]\([^)]*\)|\[([^\]]*)\]\[[^\]]*\]|(?<!\w)(_+)(\S|\S.*?\S)\5(?!\w)|<[^>]+>"
)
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
    plain = HEADING_MARKUP.sub(lambda m: m[2] or m[3] or m[4] or m[6] or "", heading).lower()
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


def valid_ref(ref):
    """Return True when `ref` is a safe single-segment git ref without flags, revspecs, whitespace, or NUL."""
    return bool(SAFE_REF.match(ref)) and ".." not in ref and not ref.endswith(".")


def pinned_ref(target):
    """Return (ref, subpath, fragment) for a non-main GitHub blob/tree/raw link to this repo, else None."""
    match = REPO_REF.match(target)
    if not match or match[1] == "main":
        return None
    ref = unquote(match[1])
    raw_path = unquote(match[2] or "").strip("/")
    subpath = raw_path if "\x00" in raw_path else (posixpath.normpath(raw_path) if raw_path else "")
    return ref, subpath, unquote(match[3] or "")


def listed(root, *options):
    """Return the paths `git ls-files` prints for `options`."""
    argv = ["git", "-C", str(root), "ls-files", "-z", *options]
    output = subprocess.run(argv, stdout=subprocess.PIPE, check=True).stdout
    return {name for name in output.decode("utf-8", "surrogateescape").split("\0") if name}


def is_shallow(root):
    """Return True when the checkout at `root` is a shallow git clone."""
    proc = subprocess.run(["git", "-C", str(root), "rev-parse", "--is-shallow-repository"],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def check_pinned(page, line, target, ref, subpath, fragment, shallow, commit_ok, obj_type, ref_anchors):
    """Validate a commit/tag-pinned GitHub link against local git objects and Markdown anchors."""
    if target.endswith("#"):
        return f"{page}:{line}: {target}: empty heading anchor"
    if not valid_ref(ref):
        return f"{page}:{line}: {target}: invalid pinned git ref {ref}"
    if "\x00" in subpath:
        return f"{page}:{line}: {target}: invalid null byte in pinned path"
    if not commit_ok(ref):
        if shallow:
            return None
        return f"{page}:{line}: {target}: pinned git ref {ref} is not in repository history"
    kind = obj_type(ref, subpath) if subpath else "tree"
    if kind is None:
        return f"{page}:{line}: {target}: {subpath} not found at {ref}"
    if not fragment:
        return None
    md_path = posixpath.normpath(posixpath.join(subpath, "README.md")) if kind == "tree" else subpath
    if md_path.lower().endswith(".md"):
        if obj_type(ref, md_path) != "blob":
            loc = subpath or "repository root"
            return f"{page}:{line}: {target}: {loc} at {ref} has no README.md for #{fragment}"
        if fragment not in ref_anchors(ref, md_path):
            return f"{page}:{line}: {target}: {md_path} at {ref} has no heading for #{fragment}"
    elif not LINE_FRAGMENT.match(fragment):
        return f"{page}:{line}: {target}: {subpath} at {ref} has no anchor for #{fragment}"
    return None


def check(root):
    """Return (problems, links checked, pages read) for the checkout, uncommitted files included."""
    files = listed(root, "--cached", "--others", "--exclude-standard") - listed(root, "--deleted")
    folders = {parent.as_posix() for name in files for parent in PurePosixPath(name).parents}
    texts = {name: (root / name).read_text(encoding="utf-8", errors="replace")
             for name in files if name.lower().endswith(".md")}
    page_anchors = lru_cache(maxsize=None)(lambda name: anchors(texts[name]))
    shallow = is_shallow(root)

    @lru_cache(maxsize=None)
    def commit_ok(ref):
        if not valid_ref(ref):
            return False
        return subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{ref}^{{commit}}"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    @lru_cache(maxsize=None)
    def obj_type(ref, subpath):
        if not valid_ref(ref) or "\x00" in subpath:
            return None
        proc = subprocess.run(["git", "-C", str(root), "cat-file", "-t", f"{ref}:{subpath}"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else None

    @lru_cache(maxsize=None)
    def ref_anchors(ref, md_path):
        if not valid_ref(ref) or "\x00" in md_path:
            return set()
        proc = subprocess.run(["git", "-C", str(root), "cat-file", "blob", f"{ref}:{md_path}"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return anchors(proc.stdout.decode("utf-8", errors="replace")) if proc.returncode == 0 else set()

    pages, problems, checked = sorted(texts.keys() - SKIPPED), [], 0
    for page in pages:
        for line, target in links(texts[page]):
            pinned = pinned_ref(target)
            if pinned is not None:
                checked += 1
                err = check_pinned(page, line, target, *pinned, shallow, commit_ok, obj_type, ref_anchors)
                if err:
                    problems.append(err)
                continue
            found = destination(page, target)
            if found is None:
                continue
            checked += 1
            path, fragment = found
            shown = posixpath.normpath(posixpath.join(path, "README.md")) if path in folders else path
            if target.endswith("#"):
                problems.append(f"{page}:{line}: {target}: empty heading anchor")
            elif path not in files and path not in folders:
                problems.append(f"{page}:{line}: {target}: not in the repository (names are case-sensitive)")
            elif fragment:
                if shown in texts:
                    if fragment not in page_anchors(shown):
                        problems.append(f"{page}:{line}: {target}: {shown} has no heading for #{fragment}")
                elif path in folders:
                    problems.append(f"{page}:{line}: {target}: {path} has no README.md for #{fragment}")
                elif not LINE_FRAGMENT.match(fragment):
                    problems.append(f"{page}:{line}: {target}: {path} has no anchor for #{fragment}")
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
