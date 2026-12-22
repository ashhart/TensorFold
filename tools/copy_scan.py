#!/usr/bin/env python3
"""Clean-room gate: scan added source lines for rival-engine provenance, imports, or copied headers."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

SOURCE_SUFFIXES = {
    ".zig", ".py", ".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".hip", ".cl", ".metal",
    ".comp", ".glsl", ".vert", ".frag", ".wgsl", ".hlsl",
    ".sh", ".js", ".jsx", ".ts", ".tsx", ".swift", ".m", ".mm", ".rs", ".go",
}
SCANNED_ROOTS = ("zig/", "tools/", "engines/", "web/", "app/", "build.zig")
SELF_PATHS = {"tools/copy_scan.py", "tools/test_copy_scan.py", "tools/tests/test_copy_scan.py"}

RIVAL_REPOS = (
    r"vllm-project/vllm|sgl-project/sglang|ggml-org/llama\.cpp|ggerganov/llama\.cpp"
    r"|incoai/splash|jundot/omlx|Picom-code/pico-dgx-ds4|kindlingai/tessera"
    r"|REXL3/REXL3|zach0028/oxil|itsthecsguy/loopy"
)
RIVAL_ENGINES = r"vllm|sglang|llama\.cpp|ggml|splash|omlx|rexl3|oxil|loopy|tessera|pico-dgx"

RULES = (
    (
        "pinned-source-provenance",
        re.compile(
            r"^\s*(?://+|/\*+|\*|#)\s*"
            r"(?:(?:copied|ported|translated|lifted|borrowed|adapted)\s+(?:directly\s+)?from\s+"
            r"[^\r\n]+?"
            r"|from\s+[\w./-]+\s+[\w./-]+\.(?:comp|glsl|vert|frag|wgsl|hlsl|metal|cu|cuh|hip|cl)\s+)"
            r"(?:\b(?:commit|revision|rev|at)\s+|@)[`'\"]?[0-9a-f]{7,40}\b(?![0-9a-f])",
            re.IGNORECASE,
        ),
        "explicit source-copy attribution pinned to a project revision",
    ),
    (
        "rival-copyright",
        re.compile(
            r"Copyright\b.*(?:Georgi\s+Gerganov|vLLM\s+team|SGLang|Inco\s+AI|ggml-org|llama\.cpp)",
            re.IGNORECASE,
        ),
        "third-party rival copyright/license header in source file",
    ),
    (
        "rival-provenance",
        re.compile(
            rf"\b(?:copied|ported|translated|lifted|borrowed)\s+(?:directly\s+)?from\s+(?:{RIVAL_ENGINES}|{RIVAL_REPOS})\b",
            re.IGNORECASE,
        ),
        "explicit copy/port attribution from a rival inference engine",
    ),
    (
        "rival-source-url",
        re.compile(
            rf"https?://(?:raw\.githubusercontent\.com|github\.com)/(?:{RIVAL_REPOS})/(?:blob|raw|commit|tree)/",
            re.IGNORECASE,
        ),
        "direct link into a rival engine source tree in source code",
    ),
    (
        "rival-include",
        re.compile(
            r'^\s*(?:#include\s+[<"](?:ggml-|llama-)|(?:from|import)\s+(?:vllm|sglang|omlx|splash)(?:\.|\b))',
        ),
        "direct include or import of a rival inference engine module",
    ),
)


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        text=True,
    ).stdout


def resolve_base(root: Path, requested: str | None) -> str:
    if requested:
        return git(root, "merge-base", "--", requested, "HEAD").strip()
    for ref in ("refs/remotes/origin/main", "refs/heads/main"):
        try:
            return git(root, "merge-base", "--", ref, "HEAD").strip()
        except subprocess.CalledProcessError:
            continue
    raise ValueError("No local main ref found; pass --base REF")


def is_scanned_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    if norm in SELF_PATHS:
        return False
    if not any(norm == r or norm.startswith(r) for r in SCANNED_ROOTS):
        return False
    return Path(norm).suffix.lower() in SOURCE_SUFFIXES


def scan_lines(rel_path: str, lines: list[tuple[int, str]]) -> list[str]:
    findings: list[str] = []
    for line_no, text in lines:
        for rule_id, pattern, reason in RULES:
            if pattern.search(text):
                findings.append(f"{rel_path}:{line_no}: [{rule_id}] {reason}")
    return findings


def added_lines_from_diff(diff_text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    line_no: int | None = None
    for raw in diff_text.splitlines():
        if raw.startswith("@@ "):
            m = re.search(r"\+(\d+)(?:,\d+)? @@", raw)
            line_no = int(m.group(1)) if m else None
        elif line_no is not None:
            if raw.startswith("+") and not raw.startswith("+++"):
                out.append((line_no, raw[1:]))
                line_no += 1
            elif not raw.startswith("-"):
                line_no += 1
    return out


def scan_git_diff(root: Path, base: str) -> list[str]:
    changed = git(root, "diff", "--name-only", "--diff-filter=ACMR", f"{base}..HEAD").splitlines()
    findings: list[str] = []
    for rel in changed:
        if not is_scanned_path(rel):
            continue
        diff = git(root, "diff", "-U0", f"{base}..HEAD", "--", rel)
        findings.extend(scan_lines(rel, added_lines_from_diff(diff)))
    return findings


def scan_files(root: Path, paths: list[str]) -> list[str]:
    findings: list[str] = []
    for raw in paths:
        p = Path(raw)
        rel = str(p.relative_to(root)) if p.is_absolute() and root in p.parents else raw
        if not is_scanned_path(rel):
            continue
        full = p if p.is_absolute() else root / p
        if not full.is_file():
            continue
        content = full.read_text(encoding="utf-8", errors="replace").splitlines()
        findings.extend(scan_lines(rel, list(enumerate(content, start=1))))
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Clean-room source provenance and copy scanner")
    ap.add_argument("--root", default=".", help="Repository root (default: .)")
    ap.add_argument("--base", default=None, help="Git base ref for added-line diff scan")
    ap.add_argument("files", nargs="*", help="Explicit file paths to scan in full")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()

    if args.files:
        findings = scan_files(root, args.files)
    else:
        base = resolve_base(root, args.base)
        findings = scan_git_diff(root, base)

    if findings:
        for item in findings:
            print(f"FAIL: {item}", file=sys.stderr)
        print(f"copy_scan: {len(findings)} clean-room violation(s) found", file=sys.stderr)
        return 1
    print("copy_scan: PASS (0 clean-room findings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
