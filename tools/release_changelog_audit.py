#!/usr/bin/env python3
"""Audit CHANGELOG.md release sections for PR leaks, duplicates, formatting errors, and legacy tags."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

MAX_JSON_BYTES = 16 * 1024 * 1024
LEGACY_FORMAT_TAGS = ("TFQ3", "TFQ5", "TFQ6", "TFP6")
LEGACY_TAG_RE = re.compile(r"(?<![A-Za-z0-9])(TFQ[356]|TFP6)(?![A-Za-z0-9])", re.IGNORECASE)
FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<hashes>#{1,6})(?P<rest>.*)$")
VALID_H2_RE = re.compile(
    r"^(?:Unreleased|\d+\.\d+\.\d+(?:\.\d+)?(?:-[0-9A-Za-z.-]+)?(?:\s*\([^)]+\)|\s+[—-]\s+\S.*)?)$"
)
H2_PLACEHOLDER_RE = re.compile(r"\b(?:TBD|TODO|XXX+|YYYY)\b", re.IGNORECASE)
PAREN_GROUP_RE = re.compile(r"\(([^()\n]*)\)")
PR_TOKEN_RE = re.compile(r"^\s*(?:(?P<kw>[A-Za-z]+)\s+)?#(?P<num>\d+)(?:\s|$)")
PLACEHOLDER_TOKEN_RE = re.compile(
    r"^(?:(?:carry|carries|pr|refs?|fixes|closes|resolves)\s+)?#"
    r"(?:\s*(?:N+|X+|0+|\?+|TBD|TODO|PR|NUMBER))?$",
    re.IGNORECASE,
)
BARE_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z0-9_])PR\s+#(?:N+|X+|0+|\?+|TBD|TODO)\b", re.IGNORECASE)
PR_KEYWORDS = frozenset(("", "pr", "carry", "carries"))


@dataclass(frozen=True)
class Violation:
    """One structured audit finding for a changelog line or section."""

    code: str
    section: str
    line: int
    message: str
    extra: tuple[tuple[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "code": self.code,
            "section": self.section,
            "line": self.line,
            "message": self.message,
        }
        for key, value in self.extra:
            payload[key] = value
        return payload


@dataclass
class Section:
    """One parsed H2 section span in CHANGELOG.md."""

    name: str
    raw_heading: str
    start_line: int
    end_line: int
    lines: list[tuple[int, str]]


def _parse_pr_number(raw: object) -> int:
    if isinstance(raw, bool):
        raise ValueError("PR number must be a positive integer")
    if isinstance(raw, int):
        num = raw
    elif isinstance(raw, str):
        cleaned = raw.strip().lstrip("#")
        if not cleaned.isdigit():
            raise ValueError(f"invalid PR number: {raw!r}")
        num = int(cleaned)
    else:
        raise ValueError(f"unsupported PR entry type: {type(raw).__name__}")
    if num <= 0:
        raise ValueError(f"PR number must be positive: {num}")
    return num


def _ingest_open_pr_item(item: object, out: dict[int, str]) -> None:
    if isinstance(item, (int, str)) and not isinstance(item, bool):
        out[_parse_pr_number(item)] = ""
        return
    if not isinstance(item, dict):
        raise ValueError("open PR item must be an integer, string, or object")
    if "number" not in item:
        raise ValueError("open PR object is missing 'number'")
    state = item.get("state")
    if state is not None and str(state).strip().upper() != "OPEN":
        return
    num = _parse_pr_number(item["number"])
    title = str(item.get("title") or "").strip()
    out[num] = title


def load_open_prs(path: Path) -> dict[int, str]:
    """Load open PR numbers and optional titles from gh JSON or a simple list/mapping."""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) > MAX_JSON_BYTES:
        raise ValueError(f"open-prs JSON exceeds {MAX_JSON_BYTES} bytes")
    data = json.loads(raw_bytes.decode("utf-8"))
    out: dict[int, str] = {}
    if isinstance(data, list):
        for item in data:
            _ingest_open_pr_item(item, out)
        return out
    if isinstance(data, dict):
        for wrapper_key in ("open_prs", "prs", "pulls", "items"):
            if wrapper_key in data and isinstance(data[wrapper_key], list):
                for item in data[wrapper_key]:
                    _ingest_open_pr_item(item, out)
                return out
        for key, value in data.items():
            num = _parse_pr_number(key)
            if isinstance(value, dict):
                state = value.get("state")
                if state is not None and str(state).strip().upper() != "OPEN":
                    continue
                out[num] = str(value.get("title") or "").strip()
            elif isinstance(value, str):
                out[num] = value.strip()
            elif value is True or value is None:
                out[num] = ""
            elif value is False:
                continue
            else:
                raise ValueError(f"unsupported mapping value for PR #{num}")
        return out
    raise ValueError("open-prs JSON must be a list or object")


def _heading_match(line: str) -> re.Match[str] | None:
    match = HEADING_RE.match(line)
    if match is None:
        return None
    hashes = match.group("hashes")
    rest = match.group("rest")
    indent = match.group("indent")
    if len(hashes) == 1:
        if rest[:1].isdigit():
            return None
        if indent and not rest.startswith(" "):
            return None
    return match


def _check_heading_line(
    line_no: int,
    match: re.Match[str],
    *,
    section_name: str,
    allow_h1: bool,
) -> list[Violation]:
    indent = match.group("indent")
    hashes = match.group("hashes")
    rest = match.group("rest")
    level = len(hashes)
    issues: list[Violation] = []
    if indent:
        issues.append(Violation("malformed_heading", section_name, line_no, "indented Markdown heading"))
    if not rest.strip():
        issues.append(Violation("malformed_heading", section_name, line_no, "empty Markdown heading"))
        return issues
    if not rest.startswith(" "):
        issues.append(
            Violation("malformed_heading", section_name, line_no, "missing space after '#' in heading")
        )
    title = rest.strip()
    if title.endswith("#"):
        issues.append(Violation("malformed_heading", section_name, line_no, "trailing '#' in heading"))
    if level == 1 and not allow_h1:
        issues.append(
            Violation("malformed_heading", section_name, line_no, "unexpected level-1 heading inside section")
        )
    elif level == 2:
        if title.endswith(":"):
            issues.append(
                Violation("malformed_heading", section_name, line_no, "trailing colon in H2 release heading")
            )
        elif H2_PLACEHOLDER_RE.search(title) or not VALID_H2_RE.fullmatch(title):
            issues.append(
                Violation(
                    "malformed_heading",
                    section_name,
                    line_no,
                    f"invalid H2 release heading {title!r}; expected 'Unreleased' or a version number",
                )
            )
    elif level >= 4:
        issues.append(
            Violation("malformed_heading", section_name, line_no, "heading depth past H3 is not allowed")
        )
    return issues


def _normalize_h2_name(rest: str) -> str:
    return rest.strip().rstrip("#").rstrip(":").strip()


def _parse_sections(text: str) -> tuple[list[Section], list[Violation]]:
    lines = text.splitlines()
    sections: list[Section] = []
    heading_violations: list[Violation] = []
    fence_char: str | None = None
    fence_len = 0
    seen_h2: dict[str, int] = {}
    current: Section | None = None
    for idx, line in enumerate(lines, 1):
        fence = FENCE_RE.match(line)
        if fence is not None:
            token = fence.group(1)
            if fence_char is None:
                fence_char, fence_len = token[0], len(token)
            elif token[0] == fence_char and len(token) >= fence_len:
                fence_char, fence_len = None, 0
            if current is not None:
                current.lines.append((idx, line))
            continue
        if fence_char is not None:
            if current is not None:
                current.lines.append((idx, line))
            continue
        hmatch = _heading_match(line)
        if hmatch is not None and len(hmatch.group("hashes")) == 2:
            if current is not None:
                current.end_line = idx - 1
                sections.append(current)
            name = _normalize_h2_name(hmatch.group("rest")) or "<empty>"
            heading_violations.extend(_check_heading_line(idx, hmatch, section_name=name, allow_h1=False))
            key = name.lower()
            if name != "<empty>" and key in seen_h2:
                heading_violations.append(
                    Violation(
                        "malformed_heading",
                        name,
                        idx,
                        f"duplicate H2 section heading {name!r} (first seen on line {seen_h2[key]})",
                        extra=(("first_line", seen_h2[key]),),
                    )
                )
            elif name != "<empty>":
                seen_h2[key] = idx
            current = Section(name=name, raw_heading=line, start_line=idx, end_line=idx, lines=[])
            continue
        if current is None:
            if hmatch is not None:
                heading_violations.extend(
                    _check_heading_line(idx, hmatch, section_name="<preamble>", allow_h1=True)
                )
            continue
        current.lines.append((idx, line))
    if current is not None:
        current.end_line = len(lines)
        sections.append(current)
    return sections, heading_violations


def extract_pr_numbers(line: str) -> list[int]:
    """Return positive PR numbers tagged inside parenthesized groups on one changelog line."""
    found: list[int] = []
    for group in PAREN_GROUP_RE.findall(line):
        for part in re.split(r"[,;]", group):
            match = PR_TOKEN_RE.match(part)
            if match is None:
                continue
            kw = " ".join((match.group("kw") or "").lower().split())
            if kw not in PR_KEYWORDS:
                continue
            num = int(match.group("num"))
            if num > 0:
                found.append(num)
    return found


def find_unnumbered_placeholders(line: str) -> list[str]:
    """Return unnumbered PR placeholder tokens such as (#N), (#NNN), (#0), or (#TBD)."""
    found: list[str] = []
    for group in PAREN_GROUP_RE.findall(line):
        for part in re.split(r"[,;]", group):
            cleaned = part.strip()
            if cleaned and PLACEHOLDER_TOKEN_RE.fullmatch(cleaned):
                found.append(cleaned)
    for match in BARE_PLACEHOLDER_RE.finditer(line):
        found.append(match.group(0))
    return found


def _audit_section(
    section: Section,
    *,
    open_prs: dict[int, str],
    max_blank_run: int,
    check_legacy_tags: bool,
) -> list[Violation]:
    violations: list[Violation] = []
    seen_prs: dict[int, int] = {}
    blank_start: int | None = None
    blank_count = 0
    fence_char: str | None = None
    fence_len = 0

    def flush_blank_run() -> None:
        nonlocal blank_start, blank_count
        if blank_start is not None and blank_count > max_blank_run:
            violations.append(
                Violation(
                    "blank_run",
                    section.name,
                    blank_start,
                    f"run of {blank_count} consecutive blank lines (max allowed: {max_blank_run})",
                    extra=(("count", blank_count), ("max_allowed", max_blank_run)),
                )
            )
        blank_start, blank_count = None, 0

    for line_no, line in section.lines:
        fence = FENCE_RE.match(line)
        if fence is not None:
            flush_blank_run()
            token = fence.group(1)
            if fence_char is None:
                fence_char, fence_len = token[0], len(token)
            elif token[0] == fence_char and len(token) >= fence_len:
                fence_char, fence_len = None, 0
            continue
        if fence_char is not None:
            continue
        if not line.strip():
            if blank_start is None:
                blank_start = line_no
            blank_count += 1
            continue
        flush_blank_run()
        hmatch = _heading_match(line)
        if hmatch is not None:
            violations.extend(_check_heading_line(line_no, hmatch, section_name=section.name, allow_h1=False))
            continue
        for token in find_unnumbered_placeholders(line):
            violations.append(
                Violation(
                    "unnumbered_placeholder",
                    section.name,
                    line_no,
                    f"unnumbered PR placeholder {token!r} must be replaced with a merged PR number",
                    extra=(("token", token),),
                )
            )
        for pr_num in extract_pr_numbers(line):
            if pr_num in seen_prs:
                violations.append(
                    Violation(
                        "duplicate_pr",
                        section.name,
                        line_no,
                        f"duplicate PR reference #{pr_num} (first seen on line {seen_prs[pr_num]})",
                        extra=(("pr", pr_num), ("first_line", seen_prs[pr_num])),
                    )
                )
            else:
                seen_prs[pr_num] = line_no
            if pr_num in open_prs:
                title = open_prs[pr_num]
                suffix = f" ({title})" if title else ""
                violations.append(
                    Violation(
                        "open_pr_reference",
                        section.name,
                        line_no,
                        f"bullet references open PR #{pr_num}{suffix}; skipped rider leaked into changelog",
                        extra=(("pr", pr_num), ("open_pr_title", title)),
                    )
                )
        if check_legacy_tags:
            seen_tags: set[str] = set()
            for match in LEGACY_TAG_RE.finditer(line):
                tag = match.group(1).upper()
                if tag in seen_tags:
                    continue
                seen_tags.add(tag)
                violations.append(
                    Violation(
                        "legacy_format_tag",
                        section.name,
                        line_no,
                        f"legacy internal format tag {tag!r} in public bullet; use public 'TFQ' naming",
                        extra=(("tag", tag), ("recommended", "TFQ")),
                    )
                )
    flush_blank_run()
    return violations


def _section_matches(section_name: str, target: str) -> bool:
    if section_name.lower() == target.lower():
        return True
    base = section_name.split(" ", 1)[0].lower()
    return base == target.lower()


def audit_changelog_text(
    text: str,
    *,
    section: str = "Unreleased",
    all_sections: bool = False,
    open_prs: dict[int, str] | None = None,
    max_blank_run: int = 1,
    check_legacy_tags: bool = True,
) -> dict[str, object]:
    """Audit changelog Markdown text and return a JSON-serializable report dictionary."""
    if max_blank_run < 0:
        raise ValueError("max_blank_run must be non-negative")
    open_map = open_prs or {}
    sections, heading_violations = _parse_sections(text)
    violations: list[Violation] = []
    if all_sections:
        selected = sections
        violations.extend(heading_violations)
    else:
        selected = [sec for sec in sections if _section_matches(sec.name, section)]
        violations.extend(heading_violations)
        if not selected:
            violations.append(
                Violation(
                    "missing_section",
                    section,
                    1,
                    f"target section '## {section}' not found in changelog",
                )
            )
    for sec in selected:
        violations.extend(
            _audit_section(
                sec,
                open_prs=open_map,
                max_blank_run=max_blank_run,
                check_legacy_tags=check_legacy_tags,
            )
        )
    violations.sort(key=lambda item: (item.line, item.code, item.message))
    counts = Counter(item.code for item in violations)
    return {
        "ok": len(violations) == 0,
        "sections_audited": [sec.name for sec in selected],
        "summary": {
            "total_violations": len(violations),
            "by_code": dict(sorted(counts.items())),
        },
        "violations": [item.to_dict() for item in violations],
    }


def _format_text(report: dict[str, object], changelog_label: str) -> str:
    lines: list[str] = []
    violations = report["violations"]
    assert isinstance(violations, list)
    for item in violations:
        lines.append(
            f"{changelog_label}:{item['line']}: [{item['code']}] ({item['section']}) {item['message']}"
        )
    sections = report["sections_audited"]
    assert isinstance(sections, list)
    summary = report["summary"]
    assert isinstance(summary, dict)
    total = summary["total_violations"]
    sec_text = ", ".join(sections) if sections else "none"
    status = "CLEAN" if report["ok"] else "FAILED"
    lines.append(f"{status}: {changelog_label} (sections: {sec_text}; {total} violation(s))")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 when clean, 1 on audit violations, and 2 on input errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("changelog", nargs="?", default="CHANGELOG.md", help="path to CHANGELOG.md")
    parser.add_argument("--section", default="Unreleased", help="target H2 section name (default: Unreleased)")
    parser.add_argument("--all-sections", action="store_true", help="audit every H2 section in the file")
    parser.add_argument("--open-prs-json", help="JSON file of currently open PRs to guard against leaked bullets")
    parser.add_argument(
        "--allow-legacy-tags",
        action="store_true",
        help="do not flag legacy internal format tags (TFQ3/TFQ5/TFQ6/TFP6)",
    )
    parser.add_argument(
        "--max-blank-run",
        type=int,
        default=1,
        help="maximum allowed consecutive blank lines inside a section (default: 1)",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    args = parser.parse_args(argv)
    if args.max_blank_run < 0:
        parser.error("--max-blank-run must be non-negative")
    changelog_path = Path(args.changelog)
    try:
        text = changelog_path.read_text(encoding="utf-8")
        open_prs = load_open_prs(Path(args.open_prs_json)) if args.open_prs_json else {}
        report = audit_changelog_text(
            text,
            section=args.section,
            all_sections=args.all_sections,
            open_prs=open_prs,
            max_blank_run=args.max_blank_run,
            check_legacy_tags=not args.allow_legacy_tags,
        )
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    report["changelog"] = str(changelog_path)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_text(report, str(changelog_path)))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
