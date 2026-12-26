#!/usr/bin/env python3
"""Static portability guards catching Windows, Metal 4, macOS core-export, and common-env breaks."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

WINDOWS_SKIP_EXACT = frozenset({"zig/src/platform/sys.zig"})
WINDOWS_SKIP_PREFIXES = ("zig/tests/dsv41_metal/", "zig/src/hip_serve/", "engines/mlx_tf/", "zig/src/metal/")
TENSORFOLD_ROOT, CORE_ROOT, SERVER_CLI = "zig/src/tensorfold.zig", "zig/src/core/root.zig", "zig/src/server/cli.zig"

WINDOWS_RULES = (
    (re.compile(r'\bextern\s+"c"\s+fn\s+(?:set|unset)env\b'), (".windows", "_putenv_s"),
     "unguarded extern setenv/unsetenv breaks Windows link (use sys.env or guard with .windows)"),
    (re.compile(r'\bextern\s+"c"\s+(?:var|const)\s+environ\b'), (".windows", "_environ"),
     "unguarded extern environ breaks Windows link (guard with .windows or _environ)"),
    (re.compile(r'\bextern\s+"c"\s+fn\s+(?:mmap|munmap|clock_gettime)\b'), (".windows",),
     "unguarded POSIX extern mmap/munmap/clock_gettime breaks Windows link (guard with .windows)"),
    (re.compile(r"\.fromMode\s*\("), (".windows", "@hasDecl"),
     "unguarded .fromMode() breaks Windows Zig 0.17 build (guard with @hasDecl or .windows)"),
)
EXTERN_MMAP_RE = re.compile(r'\bextern\s+"c"\s+fn\s+(?:mmap|munmap)\b')
TEST_DECL_RE = re.compile(r'^\s*test\s+"', re.M)
MMAP_USE_RE = re.compile(r"\b(?:mmap|munmap|mapFile)\b|\.open\s*\(")

ZIG_STR_OR_COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*')
C_COMMENT_OR_STR = re.compile(r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\\n])*'", re.S)
COOP_DEST_RE = re.compile(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*[^;]*\bget_(?:destination|left_input|right_input)_cooperative_tensor\b")
COOP_HEAD_RE = re.compile(r"\bcooperative_tensor\s*<")
COOP_COPY_RE = re.compile(r"\bauto\s+([A-Za-z_]\w*)\s*(?:=\s*([A-Za-z_]\w*)|\(\s*([A-Za-z_]\w*)\s*\)|\{\s*([A-Za-z_]\w*)\s*\})\s*;")
IDENT_RE = re.compile(r"[A-Za-z_]\w*")
PUB_DECL_RE = re.compile(r"^pub\s+(?:const|fn|var)\s+([A-Za-z_]\w*)\b", re.M)
CORE_ALIAS_RE = re.compile(r'\bconst\s+([A-Za-z_]\w*)\s*=\s*@import\s*\(\s*"core"\s*\)')
INLINE_CORE_RE = re.compile(r'@import\s*\(\s*"core"\s*\)\s*\.\s*([A-Za-z_]\w*)')
INLINE_HASDECL_RE = re.compile(r'@hasDecl\s*\(\s*@import\s*\(\s*"core"\s*\)\s*,\s*"([A-Za-z_]\w*)"\s*\)')
COMMON_SCOPE_RE = re.compile(r"\.scope\s*=\s*\.common\b")
RULE_NAME_RE = re.compile(r'\.name\s*=\s*"([A-Z][A-Z0-9_]+)"')


def _strip_zig_comments(text: str) -> str:
    """Strip Zig // comments while preserving string literals and exact line numbers."""
    return ZIG_STR_OR_COMMENT.sub(lambda m: m.group(0) if m.group(0)[0] == '"' else "", text)


def _strip_c_comments(text: str) -> str:
    """Blank C/Metal comments while preserving string literals and exact line numbers."""
    def repl(m: re.Match[str]) -> str:
        s = m.group(0)
        return s if s[0] in "\"'" else ("\n".join(" " * len(p) for p in s.split("\n")) if "\n" in s else " " * len(s))

    return C_COMMENT_OR_STR.sub(repl, text)


def _find_coop_vars(code: str) -> set[str]:
    """Find Metal 4 cooperative_tensor variable names, handling nested template angle brackets."""
    names, n = set(COOP_DEST_RE.findall(code)), len(code)
    for m in COOP_HEAD_RE.finditer(code):
        idx, depth = m.end(), 1
        while idx < n and depth > 0:
            depth += 1 if code[idx] == "<" else (-1 if code[idx] == ">" else 0)
            idx += 1
        while depth == 0 and idx < n and code[idx] in " \t\r\n":
            idx += 1
        ident = IDENT_RE.match(code, idx) if depth == 0 else None
        if ident and (ident.end() >= n or code[ident.end()] not in "(:"):
            names.add(ident.group(0))
    return names


def _iter_env_rule_blocks(code: str):
    """Yield (lineno, block_text) for balanced .{ ... } rule structs in environment*.zig."""
    n, i = len(code), 0
    while i < n:
        if code[i] == '"':
            m = ZIG_STR_OR_COMMENT.match(code, i)
            i = m.end() if m else i + 1
        elif code[i:i + 2] == ".{":
            start, depth, j = i, 1, i + 2
            while j < n and depth > 0:
                if code[j] == '"':
                    m = ZIG_STR_OR_COMMENT.match(code, j)
                    j = m.end() if m else j + 1
                    continue
                depth += 1 if code[j] == "{" else (-1 if code[j] == "}" else 0)
                j += 1
            if depth == 0 and ".name" in (blk := code[start:j]) and ".scope" in blk:
                yield code.count("\n", 0, start) + 1, blk
            i = j
        else:
            i += 1


def _windows_zig_findings(rel: str, body: str, added_lines) -> list[tuple[str, str]]:
    """Guard 1: reject unguarded POSIX externs and .fromMode() in Windows-compiled Zig sources."""
    if not rel.endswith(".zig") or rel in WINDOWS_SKIP_EXACT or rel.startswith(WINDOWS_SKIP_PREFIXES):
        return []
    code_adds = [(lineno, _strip_zig_comments(text)) for lineno, text in added_lines]
    if not code_adds:
        return []
    body_code, found = _strip_zig_comments(body), []
    for lineno, code in code_adds:
        for pattern, guards, msg in WINDOWS_RULES:
            if pattern.search(code) and not any(g in body_code for g in guards):
                found.append(("ERROR", f"{rel}:{lineno}: {msg}"))
    if not found and ".windows" not in body_code and EXTERN_MMAP_RE.search(body_code):
        added_code = "\n".join(c for _, c in code_adds)
        if TEST_DECL_RE.search(added_code) and MMAP_USE_RE.search(added_code):
            hit = next((n for n, c in code_adds if TEST_DECL_RE.search(c) or MMAP_USE_RE.search(c)), code_adds[0][0])
            found.append(("ERROR", f"{rel}:{hit}: test references unguarded POSIX mmap/munmap without .windows guard"))
    return found


def _metal4_coop_findings(rel: str, body: str, line_numbers=None) -> list[tuple[str, str]]:
    """Guard 2: reject Metal 4 cooperative_tensor copy-init that breaks Xcode 26.6 release-paths."""
    if not rel.endswith((".metal", ".h")) or ("get_destination_cooperative_tensor" not in body and "cooperative_tensor" not in body):
        return []
    body_code = _strip_c_comments(body)
    coop_vars = _find_coop_vars(body_code)
    if not coop_vars:
        return []
    lines = body_code.split("\n")
    targets = range(1, len(lines) + 1) if line_numbers is None else sorted(set(line_numbers))
    found = []
    for lineno in targets:
        if 1 <= lineno <= len(lines):
            for m in COOP_COPY_RE.finditer(lines[lineno - 1]):
                rhs = m.group(2) or m.group(3) or m.group(4)
                if rhs in coop_vars:
                    found.append(("ERROR", f"{rel}:{lineno}: Metal 4 cooperative_tensor copy-init ({rhs}) breaks Xcode 26.6"))
    return found


def _is_macos_cli_or_server(rel: str) -> bool:
    """True for non-test cli/server Zig sources compiled with zig/src/tensorfold.zig on macOS."""
    return (rel.startswith(("zig/src/cli/", "zig/src/server/")) and rel.endswith(".zig")
            and not rel.endswith("_test.zig") and not rel.startswith("zig/src/cli/cuda_"))


def _is_env_rules_file(rel: str) -> bool:
    """True for non-test platform environment rule definitions under zig/src/platform/."""
    return rel.startswith("zig/src/platform/environment") and rel.endswith(".zig") and not rel.endswith("_test.zig")


def _core_export_findings(current: dict[str, str], changes: set[str], additions: dict, full_tree: bool) -> list[tuple[str, str]]:
    """Guard 3: catch cli/server core.* imports exported by core/root.zig but missing in tensorfold.zig."""
    tf_txt, cr_txt = current.get(TENSORFOLD_ROOT), current.get(CORE_ROOT)
    if tf_txt is None or cr_txt is None:
        return []
    tf_decls = set(PUB_DECL_RE.findall(_strip_zig_comments(tf_txt)))
    cr_decls = set(PUB_DECL_RE.findall(_strip_zig_comments(cr_txt)))
    scan_all = full_tree or TENSORFOLD_ROOT in changes
    rels = sorted(r for r in (current if scan_all else changes) if _is_macos_cli_or_server(r) and r in current)
    found = []
    for rel in rels:
        body = current[rel]
        if '@import("core")' not in body:
            continue
        body_code = _strip_zig_comments(body)
        aliases = set(CORE_ALIAS_RE.findall(body_code))
        guarded = set(INLINE_HASDECL_RE.findall(body_code)) | {
            s for a in aliases for s in re.findall(rf'@hasDecl\s*\(\s*{re.escape(a)}\s*,\s*"([A-Za-z_]\w*)"\s*\)', body_code)
        }
        lines = body_code.split("\n")
        targets = range(1, len(lines) + 1) if (scan_all or rel not in additions) else sorted({n for n, _ in additions[rel]})
        seen = set()
        for lineno in targets:
            if not (1 <= lineno <= len(lines)):
                continue
            code = lines[lineno - 1]
            syms = list(INLINE_CORE_RE.findall(code)) + [s for a in aliases for s in re.findall(rf"\b{re.escape(a)}\.([A-Za-z_]\w*)\b", code)]
            for sym in syms:
                if sym in cr_decls and sym not in tf_decls and sym not in guarded and (lineno, sym) not in seen:
                    seen.add((lineno, sym))
                    found.append(("ERROR", f"{rel}:{lineno}: core.{sym} exported in {CORE_ROOT} is missing from {TENSORFOLD_ROOT}"))
    return found


def _common_env_findings(current: dict[str, str], changes: set[str], full_tree: bool) -> list[tuple[str, str]]:
    """Guard 4: every .scope = .common env var in platform/environment*.zig must be listed in server/cli.zig."""
    cli_txt = current.get(SERVER_CLI)
    if cli_txt is None:
        return []
    scan_all = full_tree or SERVER_CLI in changes
    rels = sorted(r for r in (current if scan_all else changes) if _is_env_rules_file(r) and r in current)
    if not rels:
        return []
    cli_code, found = _strip_zig_comments(cli_txt), []
    for rel in rels:
        for lineno, block in _iter_env_rule_blocks(_strip_zig_comments(current[rel])):
            if COMMON_SCOPE_RE.search(block) and (match := RULE_NAME_RE.search(block)) and f'"{match.group(1)}"' not in cli_code:
                found.append(("ERROR", f"{rel}:{lineno}: .scope = .common env var {match.group(1)} is missing from {SERVER_CLI}"))
    return found


def check_changes(base_files: dict[str, str], current: dict[str, str], changes: set[str], additions: dict) -> list[tuple[str, str]]:
    """Run all 4 portability guards against changed files and added lines (zero git dependency)."""
    _ = base_files
    found = []
    for rel in sorted(changes):
        if (body := current.get(rel)) is None:
            continue
        adds = additions.get(rel, ())
        found.extend(_windows_zig_findings(rel, body, adds))
        found.extend(_metal4_coop_findings(rel, body, [n for n, _ in adds]))
    found.extend(_core_export_findings(current, changes, additions, full_tree=False))
    found.extend(_common_env_findings(current, changes, full_tree=False))
    return found


def _read_into(root: Path, current: dict[str, str], rels) -> None:
    """Populate current[rel] from regular files under root without following symlinks."""
    for rel in rels:
        if rel not in current and (p := root / rel).is_file() and not p.is_symlink():
            current[rel] = p.read_text(encoding="utf-8", errors="replace")


def check_tree(root: Path, files: list[str] | None = None, include_windows_all: bool = False) -> list[tuple[str, str]]:
    """Check a directory without Git (works on CI staging tarballs and shallow clones)."""
    current: dict[str, str] = {}
    _read_into(root, current, (TENSORFOLD_ROOT, CORE_ROOT, SERVER_CLI))
    if files is not None:
        changes, additions, base_root = set(), {}, root.resolve()
        for raw in files:
            if (p := Path(raw) if Path(raw).is_absolute() else (root / raw)).is_file() and not p.is_symlink():
                rel = p.resolve().relative_to(base_root).as_posix()
                text = p.read_text(encoding="utf-8", errors="replace")
                current[rel], additions[rel] = text, list(enumerate(text.split("\n"), 1))
                changes.add(rel)
        if TENSORFOLD_ROOT in changes:
            rels = [p.relative_to(root).as_posix() for d in ("zig/src/cli", "zig/src/server") if (root / d).is_dir() for p in (root / d).rglob("*.zig")]
            _read_into(root, current, [r for r in rels if _is_macos_cli_or_server(r)])
        if SERVER_CLI in changes and (root / "zig/src/platform").is_dir():
            _read_into(root, current, [r for p in (root / "zig/src/platform").glob("environment*.zig") if _is_env_rules_file(r := p.relative_to(root).as_posix())])
        return check_changes({}, current, changes, additions)
    found = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or p.suffix not in (".zig", ".metal", ".h"):
            continue
        if (rel := p.relative_to(root).as_posix()).startswith((".git/", ".zig-cache/", "zig-out/")):
            continue
        current[rel] = text = p.read_text(encoding="utf-8", errors="replace")
        if p.suffix in (".metal", ".h"):
            found.extend(_metal4_coop_findings(rel, text, None))
        elif include_windows_all:
            found.extend(_windows_zig_findings(rel, text, list(enumerate(text.split("\n"), 1))))
    found.extend(_core_export_findings(current, set(), {}, full_tree=True))
    found.extend(_common_env_findings(current, set(), full_tree=True))
    return found


def _git_out(root: Path, *args: str) -> bytes:
    """Run git in root without mutating the repository."""
    return subprocess.run(["git", "-C", str(root), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout


def _added_lines_from_diff(diff: str) -> list[tuple[int, str]]:
    """Parse added (lineno, text) entries from a zero-context git diff."""
    out, number = [], None
    for line in diff.split("\n"):
        if line.startswith("@@ "):
            m = re.search(r"\+(\d+)(?:,\d+)? @@", line)
            number = int(m.group(1)) if m else None
        elif number is not None and line.startswith("+"):
            out.append((number, line[1:]))
            number += 1
        elif number is not None and line.startswith(" "):
            number += 1
        elif number is not None and not line.startswith(("-", "\\")):
            number = None
    return out


def _is_shallow_git(root: Path) -> bool:
    """True when root is inside a shallow git repository."""
    try:
        return _git_out(root, "rev-parse", "--is-shallow-repository").strip() == b"true"
    except (OSError, subprocess.CalledProcessError):
        return False


def check_git(root: Path, base: str | None = None) -> list[tuple[str, str]] | None:
    """Run diff-scoped checks against a local git merge-base; returns None if git/base is unavailable."""
    if not (root / ".git").exists():
        return None
    target = base
    for cand in (("refs/remotes/origin/main", "refs/heads/main") if target is None else ()):
        try:
            _git_out(root, "rev-parse", "--verify", cand)
            target = cand
            break
        except (OSError, subprocess.CalledProcessError):
            pass
    if target is None:
        return None
    try:
        rev = _git_out(root, "merge-base", "--", target, "HEAD").decode().strip()
        raw_changes = _git_out(root, "diff", "--name-only", "-z", "--no-ext-diff", rev, "--").split(b"\0")
        untracked = _git_out(root, "ls-files", "-z", "--others", "--exclude-standard").split(b"\0")
        tracked = {p.decode("utf-8", "surrogateescape") for p in _git_out(root, "ls-files", "-z").split(b"\0") if p}
    except (OSError, subprocess.CalledProcessError):
        return None
    changes = {p.decode("utf-8", "surrogateescape") for p in raw_changes + untracked if p}
    needed = set(changes) | {TENSORFOLD_ROOT, CORE_ROOT, SERVER_CLI}
    if TENSORFOLD_ROOT in changes:
        needed.update(r for r in tracked if _is_macos_cli_or_server(r))
    if SERVER_CLI in changes:
        needed.update(r for r in tracked if _is_env_rules_file(r))
    current, additions = {}, {}
    _read_into(root, current, sorted(needed))
    for rel in sorted(changes):
        if rel not in current:
            continue
        if rel not in tracked:
            additions[rel] = list(enumerate(current[rel].split("\n"), 1))
        else:
            patch = _git_out(root, "diff", "--no-ext-diff", "--no-textconv", "--text", "--unified=0", rev, "--", rel)
            additions[rel] = _added_lines_from_diff(patch.decode("utf-8", "replace"))
    return check_changes({}, current, changes, additions)


def main(argv=None) -> int:
    """CLI entry point supporting git diff mode, explicit --files, and non-git/shallow tree fallback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="local git base ref (defaults to origin/main, then main)")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="repository root")
    parser.add_argument("--all", action="store_true", help="scan the full tree without git diff")
    parser.add_argument("--files", nargs="+", help="check specific files without git")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.files or args.all:
        findings = check_tree(root, files=args.files)
    elif (findings := check_git(root, args.base)) is None:
        if args.base is not None and (root / ".git").exists() and not _is_shallow_git(root):
            print(f"ERROR: could not resolve git merge-base for {args.base}", file=sys.stderr)
            return 2
        findings = check_tree(root)
    for level, msg in findings:
        print(f"{level}: {msg}")
    return 1 if any(level == "ERROR" for level, _ in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
