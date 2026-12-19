#!/usr/bin/env python3
"""Verify carried git commits preserve contributor author name, noreply email, date/tz, subject, and diff."""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import email.message
import email.parser
import email.policy
import email.utils
import json
from pathlib import Path
import re
import subprocess
import sys

MAX_PATCH_BYTES = 64 * 1024 * 1024
MBOX_FROM_RE = re.compile(
    r"^From (?:[0-9a-f]{7,64}|\S+) [A-Z][a-z]{2} [A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d \d{4}\r?$",
    re.M,
)
PATCH_PREFIX_RE = re.compile(r"^\[[^\]]*\bPATCH\b[^\]]*\]\s*")
RAW_GIT_DATE_RE = re.compile(r"^(-?\d+)\s+([+-]\d{4})$")
RFC2822_MINUS_ZERO_RE = re.compile(r"(?:^|\s)-0000(?:\s*\([^)]*\))?$")
IN_BODY_HEADER_RE = re.compile(r"^(From|Date|Subject):\s*(.+?)\s*$")
NOREPLY_EMAIL_RE = re.compile(
    r"^(?:\d+\+)?[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?@users\.noreply\.github\.com$"
)


@dataclass(frozen=True)
class PatchHeader:
    """Expected contributor commit metadata extracted from one patch or mbox entry."""

    index: int
    source: str
    author_name: str
    author_email: str
    author_timestamp: int
    author_tz: str
    author_date_raw: str
    subject: str


@dataclass(frozen=True)
class CommitRecord:
    """Actual commit metadata loaded from a local git range."""

    sha: str
    author_name: str
    author_email: str
    author_timestamp: int
    author_tz: str
    author_date_iso: str
    committer_name: str
    committer_email: str
    subject: str
    empty: bool


@dataclass(frozen=True)
class Violation:
    """One structured carry-credit audit violation."""

    code: str
    commit: str
    index: int
    message: str
    extra: tuple[tuple[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "code": self.code,
            "commit": self.commit,
            "index": self.index,
            "message": self.message,
        }
        for key, value in self.extra:
            payload[key] = value
        return payload


def is_noreply_email(address: str) -> bool:
    """Return True when address is a valid GitHub users.noreply.github.com email."""
    return NOREPLY_EMAIL_RE.fullmatch(address.strip()) is not None


def parse_git_date(raw: str) -> tuple[int, str]:
    """Parse an RFC 2822, ISO 8601, or raw git date into (unix_seconds, +-HHMM offset)."""
    text = raw.strip()
    if not text:
        raise ValueError("empty author date")
    raw_match = RAW_GIT_DATE_RE.fullmatch(text)
    if raw_match is not None:
        return int(raw_match.group(1)), raw_match.group(2)
    dt: datetime | None = None
    try:
        dt = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError):
        dt = None
    if dt is None:
        try:
            iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
            dt = datetime.fromisoformat(iso_text)
        except ValueError as error:
            raise ValueError(f"unparseable author date: {raw!r}") from error
    if dt.tzinfo is None or dt.utcoffset() is None:
        if RFC2822_MINUS_ZERO_RE.search(text) is not None:
            dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp()), "-0000"
        raise ValueError(f"author date is missing an explicit timezone offset: {raw!r}")
    tz = "-0000" if text.endswith("-00:00") else dt.strftime("%z")
    if not re.fullmatch(r"[+-]\d{4}", tz):
        raise ValueError(f"invalid timezone offset parsed from date: {raw!r}")
    return int(dt.timestamp()), tz


def clean_patch_subject(raw_subject: str) -> str:
    """Unfold a patch Subject header and strip one outer git format-patch [PATCH ...] prefix."""
    subject = re.sub(r"\r?\n[ \t]+", " ", raw_subject).strip()
    return PATCH_PREFIX_RE.sub("", subject, count=1)


def _same_tz_offset(actual_tz: str, expected_tz: str) -> bool:
    if actual_tz == expected_tz:
        return True
    return {actual_tz, expected_tz} == {"+0000", "-0000"}


def _decode_message_body(msg: email.message.Message) -> str:
    """Decode a single-part or first text/plain payload, handling quoted-printable and base64."""
    part: email.message.Message | None = msg
    if msg.is_multipart():
        part = next(
            (sub for sub in msg.walk() if not sub.is_multipart() and sub.get_content_type() == "text/plain"),
            None,
        )
        if part is None:
            return ""
    cte = str(part.get("Content-Transfer-Encoding") or "").strip().lower()
    if cte in ("quoted-printable", "base64"):
        raw_bytes = part.get_payload(decode=True)
        if not isinstance(raw_bytes, bytes):
            return ""
        charset = part.get_content_charset() or "utf-8"
        try:
            return raw_bytes.decode(charset, errors="replace")
        except LookupError:
            return raw_bytes.decode("utf-8", errors="replace")
    payload = part.get_payload(decode=False)
    return payload if isinstance(payload, str) else ""


def _parse_from_value(raw_from: str) -> tuple[str, str]:
    parser = email.parser.Parser(policy=email.policy.default)
    msg = parser.parsestr(f"From: {raw_from}\n\n")
    header = msg["From"]
    addresses = getattr(header, "addresses", ())
    if len(addresses) != 1:
        raise ValueError(f"expected one author address in From header, got {len(addresses)}")
    addr = addresses[0]
    name = str(addr.display_name or "").strip()
    mail = str(addr.addr_spec or "").strip()
    if not name or not mail:
        raise ValueError(f"From header must include both author name and email: {raw_from!r}")
    return name, mail


def _extract_in_body_overrides(body: str) -> dict[str, object]:
    """Extract validated in-body From/Date/Subject overrides matching git mailinfo semantics."""
    parsed_from: tuple[str, str] | None = None
    parsed_date: tuple[int, str, str] | None = None
    pending_subject: str | None = None
    saw_line = False
    for line in body.splitlines():
        if not line.strip():
            if saw_line:
                break
            continue
        match = IN_BODY_HEADER_RE.match(line)
        if match is None:
            break
        key = match.group(1).lower()
        val = match.group(2)
        if key == "from":
            try:
                parsed_from = _parse_from_value(val)
            except ValueError:
                break
            saw_line = True
        elif key == "date":
            try:
                ts, tz = parse_git_date(val)
            except ValueError:
                break
            parsed_date = (ts, tz, val.strip())
            saw_line = True
        elif key == "subject":
            pending_subject = val
            saw_line = True
    overrides: dict[str, object] = {}
    if parsed_from is not None:
        overrides["from"] = parsed_from
    if parsed_date is not None:
        overrides["date"] = parsed_date
    if pending_subject is not None:
        has_header_block = parsed_from is not None or parsed_date is not None
        if has_header_block or PATCH_PREFIX_RE.match(pending_subject) is not None:
            overrides["subject"] = pending_subject
    return overrides


def _split_mbox_messages(text: str) -> list[str]:
    matches = list(MBOX_FROM_RE.finditer(text))
    if not matches:
        stripped = text.lstrip()
        return [stripped] if stripped else []
    chunks: list[str] = []
    for idx, match in enumerate(matches):
        start = match.end()
        if start < len(text) and text[start] == "\n":
            start += 1
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def parse_patch_text(text: str, source: str = "<patch>", start_index: int = 0) -> list[PatchHeader]:
    """Parse one or more git format-patch / mbox messages into expected PatchHeader records."""
    chunks = _split_mbox_messages(text)
    if not chunks:
        raise ValueError(f"no patch messages found in {source}")
    parser = email.parser.Parser(policy=email.policy.default)
    headers: list[PatchHeader] = []
    for offset, chunk in enumerate(chunks):
        msg = parser.parsestr(chunk)
        body = _decode_message_body(msg)
        overrides = _extract_in_body_overrides(body)
        if "from" in overrides:
            from_pair = overrides["from"]
            assert isinstance(from_pair, tuple)
            author_name, author_email = from_pair
        else:
            from_header = msg["From"]
            if from_header is None:
                raise ValueError(f"{source} patch #{start_index + offset + 1} is missing From header")
            addresses = getattr(from_header, "addresses", ())
            if len(addresses) != 1:
                raise ValueError(f"{source} patch #{start_index + offset + 1} has invalid From header")
            author_name = str(addresses[0].display_name or "").strip()
            author_email = str(addresses[0].addr_spec or "").strip()
            if not author_name or not author_email:
                raise ValueError(
                    f"{source} patch #{start_index + offset + 1} From header must have name and email"
                )
        if "date" in overrides:
            date_triple = overrides["date"]
            assert isinstance(date_triple, tuple)
            author_ts, author_tz, raw_date = date_triple
        else:
            raw_date = str(msg["Date"]) if msg["Date"] is not None else ""
            if not raw_date.strip():
                raise ValueError(f"{source} patch #{start_index + offset + 1} is missing Date header")
            author_ts, author_tz = parse_git_date(raw_date)
        subj_override = overrides.get("subject")
        raw_subject = (
            str(subj_override)
            if isinstance(subj_override, str)
            else (str(msg["Subject"]) if msg["Subject"] is not None else "")
        )
        subject = clean_patch_subject(raw_subject)
        if not subject:
            raise ValueError(f"{source} patch #{start_index + offset + 1} is missing Subject header")
        headers.append(
            PatchHeader(
                index=start_index + offset,
                source=source,
                author_name=author_name,
                author_email=author_email,
                author_timestamp=author_ts,
                author_tz=author_tz,
                author_date_raw=raw_date.strip(),
                subject=subject,
            )
        )
    return headers


def load_patches(paths: list[Path]) -> list[PatchHeader]:
    """Load and concatenate expected contributor commit headers from one or more patch/mbox files."""
    expected: list[PatchHeader] = []
    for path in paths:
        raw = path.read_bytes()
        if len(raw) > MAX_PATCH_BYTES:
            raise ValueError(f"patch file {path} exceeds {MAX_PATCH_BYTES} bytes")
        text = raw.decode("utf-8", errors="replace")
        expected.extend(parse_patch_text(text, source=str(path), start_index=len(expected)))
    return expected


def _run_git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "--no-pager", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise ValueError(f"git {' '.join(args[:2])} failed: {detail}")
    return proc.stdout


def validate_rev_range(rev_range: str) -> str:
    """Validate that rev_range is a non-flag two-dot git commit range (BASE..HEAD)."""
    cleaned = rev_range.strip()
    if not cleaned or "\0" in cleaned or cleaned.startswith("-"):
        raise ValueError(f"invalid git revision range: {rev_range!r}")
    if "..." in cleaned or cleaned.count("..") != 1:
        raise ValueError(f"revision range must use two-dot BASE..HEAD syntax: {rev_range!r}")
    return cleaned


def load_git_commits(repo: Path, rev_range: str) -> list[CommitRecord]:
    """Load commit headers and empty-commit status in chronological order for rev_range."""
    safe_range = validate_rev_range(rev_range)
    fmt = "%H%x1f%T%x1f%P%x1f%an%x1f%ae%x1f%ad%x1f%aI%x1f%cn%x1f%ce%x1f%s%x1e"
    out = _run_git(repo, "log", "--reverse", "--date=raw", f"--format={fmt}", safe_range, "--")
    entries = [row for row in out.split("\x1e") if row.strip("\n")]
    if not entries:
        return []
    parsed_rows: list[tuple[str, str, list[str], str, str, int, str, str, str, str, str]] = []
    first_parents: set[str] = set()
    for row in entries:
        fields = row.lstrip("\n").split("\x1f")
        if len(fields) != 10:
            raise ValueError("unexpected git log record layout")
        sha, tree, parents_str, an, ae, ad_raw, a_iso, cn, ce, subj = fields
        parents = parents_str.split() if parents_str else []
        if parents:
            first_parents.add(parents[0])
        ts, tz = parse_git_date(ad_raw)
        parsed_rows.append((sha, tree, parents, an, ae, ts, tz, a_iso, cn, ce, subj))
    parent_trees: dict[str, str] = {}
    if first_parents:
        ordered = sorted(first_parents)
        tree_out = _run_git(repo, "show", "-s", "--format=%H %T", *ordered)
        for line in tree_out.splitlines():
            parts = line.split()
            if len(parts) == 2:
                parent_trees[parts[0]] = parts[1]
    commits: list[CommitRecord] = []
    for sha, tree, parents, an, ae, ts, tz, a_iso, cn, ce, subj in parsed_rows:
        if parents:
            is_empty = tree == parent_trees.get(parents[0], "")
        else:
            is_empty = not _run_git(repo, "ls-tree", sha).strip()
        commits.append(
            CommitRecord(
                sha=sha,
                author_name=an,
                author_email=ae,
                author_timestamp=ts,
                author_tz=tz,
                author_date_iso=a_iso,
                committer_name=cn,
                committer_email=ce,
                subject=subj,
                empty=is_empty,
            )
        )
    return commits


def audit_carry_commits(
    commits: list[CommitRecord],
    expected: list[PatchHeader],
    *,
    allow_extra_commits: bool = False,
    check_committer_noreply: bool = False,
) -> dict[str, object]:
    """Compare git commits against expected contributor patch headers and return a report."""
    violations: list[Violation] = []

    def add(code: str, sha: str, idx: int, msg: str, **extra: object) -> None:
        violations.append(Violation(code, sha, idx, msg, extra=tuple(extra.items())))

    if not commits:
        add("empty_range", "", 0, "git commit range contains 0 commits")
    elif len(commits) < len(expected):
        msg = f"range has {len(commits)} commit(s), fewer than {len(expected)} expected contributor patch(es)"
        add(
            "commit_count_mismatch",
            commits[-1].sha,
            len(commits) - 1,
            msg,
            actual=len(commits),
            expected=len(expected),
        )
    elif len(commits) > len(expected) and not allow_extra_commits:
        msg = f"range has {len(commits)} commit(s), exceeding {len(expected)} expected contributor patch(es)"
        add(
            "commit_count_mismatch",
            commits[len(expected)].sha,
            len(expected),
            msg,
            actual=len(commits),
            expected=len(expected),
        )
    commit_reports: list[dict[str, object]] = []
    for idx, commit in enumerate(commits):
        short_sha = commit.sha[:12]
        matched = True
        if commit.empty:
            matched = False
            add("empty_commit", commit.sha, idx, f"commit {short_sha} introduces no tree changes (empty commit)")
        if check_committer_noreply and not is_noreply_email(commit.committer_email):
            matched = False
            msg = f"commit {short_sha} committer email {commit.committer_email!r} is not a GitHub noreply"
            add("non_noreply_committer_email", commit.sha, idx, msg, actual=commit.committer_email)
        if idx < len(expected):
            patch = expected[idx]
            checks = (
                ("author_name_mismatch", commit.author_name == patch.author_name,
                 "author name", commit.author_name, patch.author_name),
                ("author_email_mismatch", commit.author_email == patch.author_email,
                 "author email", commit.author_email, patch.author_email),
                ("author_date_mismatch", commit.author_timestamp == patch.author_timestamp,
                 "author timestamp", commit.author_timestamp, patch.author_timestamp),
                ("author_timezone_mismatch", _same_tz_offset(commit.author_tz, patch.author_tz),
                 "author timezone", commit.author_tz, patch.author_tz),
                ("subject_mismatch", commit.subject == patch.subject,
                 "subject", commit.subject, patch.subject),
            )
            for code, ok, label, actual_val, expected_val in checks:
                if not ok:
                    matched = False
                    detail = f"commit {short_sha} {label} {actual_val!r} != {expected_val!r}"
                    add(code, commit.sha, idx, detail, actual=actual_val, expected=expected_val)
            if not is_noreply_email(commit.author_email):
                matched = False
                msg = f"commit {short_sha} author email {commit.author_email!r} is not users.noreply.github.com"
                add("non_noreply_author_email", commit.sha, idx, msg, actual=commit.author_email)
        commit_reports.append({
            "index": idx,
            "sha": commit.sha,
            "author_name": commit.author_name,
            "author_email": commit.author_email,
            "author_date": commit.author_date_iso,
            "author_tz": commit.author_tz,
            "subject": commit.subject,
            "empty": commit.empty,
            "matched_expected": matched if idx < len(expected) else None,
        })
    counts = Counter(item.code for item in violations)
    return {
        "ok": len(violations) == 0,
        "expected_commits": len(expected),
        "actual_commits": len(commits),
        "empty_commits": sum(1 for item in commits if item.empty),
        "commits": commit_reports,
        "summary": {"total_violations": len(violations), "by_code": dict(sorted(counts.items()))},
        "violations": [item.to_dict() for item in violations],
    }


def _format_text(report: dict[str, object]) -> str:
    lines: list[str] = []
    violations = report["violations"]
    assert isinstance(violations, list)
    for item in violations:
        prefix = f"{item['commit'][:12]} " if item["commit"] else ""
        lines.append(f"[{item['code']}] {prefix}(#{item['index'] + 1}) {item['message']}")
    summary = report["summary"]
    assert isinstance(summary, dict)
    status = "CLEAN" if report["ok"] else "FAILED"
    lines.append(
        f"{status}: {report['range']} ({report['actual_commits']} commit(s), "
        f"{report['expected_commits']} expected, {report['empty_commits']} empty, "
        f"{summary['total_violations']} violation(s))"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 when clean, 1 on credit violations, and 2 on input/git errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rev_range", help="git commit range to audit (BASE..HEAD)")
    parser.add_argument(
        "--patch",
        dest="patches",
        action="append",
        required=True,
        help="original contributor patch or mbox file (repeatable)",
    )
    parser.add_argument("--repo", default=".", help="path to local git repository (default: .)")
    parser.add_argument(
        "--allow-extra-commits",
        action="store_true",
        help="allow additional follow-up commits after the carried contributor commits",
    )
    parser.add_argument(
        "--check-committer-noreply",
        action="store_true",
        help="also require every committer email in BASE..HEAD to use users.noreply.github.com",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    args = parser.parse_args(argv)
    repo = Path(args.repo)
    patch_paths = [Path(item) for item in args.patches]
    try:
        expected = load_patches(patch_paths)
        commits = load_git_commits(repo, args.rev_range)
        report = audit_carry_commits(
            commits,
            expected,
            allow_extra_commits=args.allow_extra_commits,
            check_committer_noreply=args.check_committer_noreply,
        )
    except (OSError, ValueError, UnicodeDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    report["repo"] = str(repo)
    report["range"] = args.rev_range
    report["patches"] = [str(item) for item in patch_paths]
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_text(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
