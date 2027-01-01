#!/usr/bin/env python3
"""5-source release contributor credit generator and verifier for TensorFold.

Computes the case-insensitive union of human community contributors across:
  1. Git commit authors in base..head (noreply + GitHub Commit API resolution).
  2. Git Co-authored-by and Signed-off-by trailers (noreply + email resolution).
  3. Merged PR authors, PR commits, carried PRs, PR-body thanks, and CHANGELOG thanks.
  4. External PR reviewers on merged PRs in the release range.
  5. Community issue reporters (COMPLETED issues in window + fixes/closes/refs targets).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

DEFAULT_REPO = "ashhart/TensorFold"
DEFAULT_EXCLUDED = frozenset({"ashhart", "claude", "copilot", "dependabot", "github-actions"})

NOREPLY_RE = re.compile(
    r"^(?:\d+\+)?([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)@users\.noreply\.github\.com$", re.I
)
TRAILER_RE = re.compile(r"(?im)^(Co-authored-by|Signed-off-by):\s*([^<\r\n]+?)\s*<([^>\r\n]+)>")
PR_NUM_SUBJECT_RE = re.compile(
    r"(?:\(#(\d+)\)|Merge pull request #(\d+)\b|changelog:\s*#(\d+)\s+under\s+Unreleased)", re.I
)
CARRIED_PR_RE = re.compile(
    r"(?i)\b(?:carries|carrying|carried|supersedes|adopts|ports|replaces|follow[- ]up\s+to)\s+#(\d+)\b"
)
ISSUE_REF_GROUP_RE = re.compile(
    r"(?i)\b(fix(?:es|ed)?|close[sd]?|resolve[sd]?|ref(?:s|erences?)?)\s*:?\s*(#\d+(?:\s*(?:,|&|\band\b)\s*#\d+)*)"
)
NUM_RE = re.compile(r"#(\d+)")
THANKS_HANDLE_RE = re.compile(
    r"(?i)(?:thanks\s+to|credit(?:ed)?\s+to|co-authored\s+by|authored\s+by)[^.\n]*?"
    r"(?<![A-Za-z0-9._%+-/])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)"
    r"(?!(?:[A-Za-z0-9_-]|\.[A-Za-z0-9]))"
)
INLINE_THANKS_LIST_RE = re.compile(r"(?i)thanks\s+to\s+((?:`?@[A-Za-z0-9-]+`?(?:,\s*(?:and\s+)?|\s+and\s+)?)+)")
HANDLE_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-/])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)"
    r"(?!(?:[A-Za-z0-9_-]|\.[A-Za-z0-9]))"
)


@dataclass
class CommitInfo:
    sha: str
    author_name: str
    author_email: str
    subject: str
    body: str


@dataclass
class CreditReport:
    base: str
    head: str
    commits: int
    merged_prs: list[int]
    contributors: dict[str, set[str]] = field(default_factory=dict)
    canonical: dict[str, str] = field(default_factory=dict)
    pr_authors_only: set[str] = field(default_factory=set)
    unresolved_emails: list[str] = field(default_factory=list)
    excluded_seen: set[str] = field(default_factory=set)
    closed_issues: list[int] = field(default_factory=list)

    def add(self, login: str, source: str, excluded: frozenset[str] = DEFAULT_EXCLUDED) -> None:
        handle = login.strip().lstrip("@")
        if not handle or is_bot_or_excluded(handle, excluded):
            if handle:
                self.excluded_seen.add(handle)
            return
        key = handle.lower()
        prev = self.canonical.get(key)
        if prev is None or (prev.islower() and not handle.islower()):
            self.canonical[key] = handle
        self.contributors.setdefault(key, set()).add(source)

    def sorted_handles(self) -> list[str]:
        return sorted((self.canonical[k] for k in self.contributors), key=str.lower)

    def missed_by_pr_author_only(self) -> list[str]:
        return sorted((self.canonical[k] for k in self.contributors if k not in self.pr_authors_only), key=str.lower)

    def format_markdown_list(self) -> str:
        handles = self.sorted_handles()
        return (", ".join(f"`@{h}`" for h in handles) + ".") if handles else ""


def parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def is_bot_or_excluded(login: str, excluded: frozenset[str] = DEFAULT_EXCLUDED) -> bool:
    low = login.strip().lstrip("@").lower()
    return (not low) or low in excluded or low.endswith("[bot]") or low.endswith("-bot")


def _is_automated_trailer_email(email: str) -> bool:
    local, sep, domain = email.strip().lower().partition("@")
    if not sep:
        return False
    return "[bot]" in local or (local == "noreply" and domain == "anthropic.com")


def parse_noreply_login(email: str) -> str | None:
    m = NOREPLY_RE.match(email.strip())
    return m.group(1) if m else None


def parse_trailers(text: str) -> list[tuple[str, str, str]]:
    return [(m.group(1).lower(), m.group(2).strip(), m.group(3).strip()) for m in TRAILER_RE.finditer(text)]


def extract_thanks_handles(text: str) -> set[str]:
    found = {hm.group(1) for m in INLINE_THANKS_LIST_RE.finditer(text) for hm in HANDLE_RE.finditer(m.group(1))}
    return found | {m.group(1) for m in THANKS_HANDLE_RE.finditer(text)}


def extract_issue_refs(text: str) -> list[tuple[str, int]]:
    return [(m.group(1).lower(), int(nm.group(1))) for m in ISSUE_REF_GROUP_RE.finditer(text) for nm in NUM_RE.finditer(m.group(2))]


def extract_carried_prs(text: str) -> set[int]:
    return {int(m.group(1)) for m in CARRIED_PR_RE.finditer(text)}


def extract_pr_numbers_from_commits(commits: list[CommitInfo]) -> set[int]:
    nums: set[int] = set()
    for c in commits:
        for m in PR_NUM_SUBJECT_RE.finditer(c.subject):
            raw = m.group(1) or m.group(2) or m.group(3)
            if raw:
                nums.add(int(raw))
    return nums


def extract_changelog_section(text: str, section: str) -> str:
    target = f"## {section.strip()}"
    lines = text.splitlines()
    start = next((i + 1 for i, ln in enumerate(lines) if ln.strip() == target), None)
    if start is None:
        return ""
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


def extract_credited_handles_from_notes(notes_text: str) -> list[str]:
    for para in re.split(r"\n\s*\n", notes_text):
        if re.search(r"(?i)\b(?:thank you|thanks)\b.*contributor", para):
            seen: dict[str, str] = {}
            for m in HANDLE_RE.finditer(para):
                seen.setdefault(m.group(1).lower(), m.group(1))
            return sorted(seen.values(), key=str.lower)
    seen = {}
    for m in HANDLE_RE.finditer(notes_text):
        seen.setdefault(m.group(1).lower(), m.group(1))
    return sorted(seen.values(), key=str.lower)


def compare_notes_credits(report: CreditReport, notes_text: str) -> dict[str, list[str]]:
    expected = {h.lower(): h for h in report.sorted_handles()}
    listed = {h.lower(): h for h in extract_credited_handles_from_notes(notes_text)}
    return {
        "missing": sorted((expected[k] for k in expected if k not in listed), key=str.lower),
        "extra": sorted((listed[k] for k in listed if k not in expected), key=str.lower),
        "listed": sorted(listed.values(), key=str.lower),
    }


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}")
    return proc.stdout


def git_commits_in_range(repo_dir: Path, base: str, head: str) -> list[CommitInfo]:
    raw = _run(["git", "log", "--format=%H%x1f%an%x1f%ae%x1f%s%x1f%B%x1e", f"{base}..{head}"], cwd=repo_dir)
    commits: list[CommitInfo] = []
    for rec in raw.split("\x1e"):
        parts = rec.strip("\n").split("\x1f", 4)
        if len(parts) == 5:
            commits.append(CommitInfo(parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip(), parts[4]))
    return commits


def git_merge_base_iso(repo_dir: Path, base: str, head: str) -> str:
    mb = _run(["git", "merge-base", f"{base}^{{commit}}", f"{head}^{{commit}}"], cwd=repo_dir).strip()
    return _run(["git", "show", "-s", "--format=%cI", mb], cwd=repo_dir).strip()


def git_commit_iso(repo_dir: Path, ref: str) -> str:
    return _run(["git", "show", "-s", "--format=%cI", f"{ref}^{{commit}}"], cwd=repo_dir).strip()


def git_show_file(repo_dir: Path, ref: str, rel_path: str) -> str:
    proc = subprocess.run(["git", "show", f"{ref}:{rel_path}"], cwd=str(repo_dir), capture_output=True, text=True)
    return proc.stdout if proc.returncode == 0 else ""


def gh_graphql(query: str) -> dict[str, Any]:
    payload = json.loads(_run(["gh", "api", "graphql", "-f", f"query={query}"]))
    if payload.get("errors"):
        raise RuntimeError(f"GraphQL errors: {payload['errors']}")
    return payload["data"]


def resolve_commit_authors_gh(repo: str, shas: list[str]) -> dict[str, str]:
    owner, name = repo.split("/", 1)
    resolved: dict[str, str] = {}
    for i in range(0, len(shas), 50):
        chunk = shas[i : i + 50]
        fields = " ".join(
            f'c{idx}: object(oid: "{sha}") {{ ... on Commit {{ author {{ user {{ login }} }} }} }}'
            for idx, sha in enumerate(chunk)
        )
        repo_node = gh_graphql(f'query {{ repository(owner: "{owner}", name: "{name}") {{ {fields} }} }}')["repository"]
        for idx, sha in enumerate(chunk):
            login = ((((repo_node.get(f"c{idx}") or {}).get("author") or {}).get("user") or {}).get("login")) or ""
            if login:
                resolved[sha] = login
    return resolved


def fetch_items_gh(repo: str, numbers: list[int]) -> dict[int, dict[str, Any]]:
    owner, name = repo.split("/", 1)
    items: dict[int, dict[str, Any]] = {}
    unique = sorted(set(numbers))
    for i in range(0, len(unique), 35):
        chunk = unique[i : i + 35]
        fields = " ".join(
            f"n{n}: issueOrPullRequest(number: {n}) {{ __typename "
            "... on PullRequest { number state title body mergedAt mergeCommit { oid } author { login } "
            "commits(first: 100) { nodes { commit { oid author { email user { login } } } } } "
            "reviews(first: 50) { nodes { state author { login } } } } "
            "... on Issue { number state stateReason closedAt title author { login } } }"
            for n in chunk
        )
        repo_node = gh_graphql(f'query {{ repository(owner: "{owner}", name: "{name}") {{ {fields} }} }}')["repository"]
        for n in chunk:
            if repo_node.get(f"n{n}"):
                items[n] = repo_node[f"n{n}"]
    return items


def _gh_search_paginated(search_query: str, node_fields: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    cursor: str | None = None
    escaped = search_query.replace("\\", "\\\\").replace('"', '\\"')
    for _ in range(20):
        after = f', after: "{cursor}"' if cursor else ""
        q = f'query {{ search(query: "{escaped}", type: ISSUE, first: 100{after}) {{ pageInfo {{ hasNextPage endCursor }} nodes {{ {node_fields} }} }} }}'
        s = gh_graphql(q)["search"]
        results.extend(n for n in (s.get("nodes") or []) if n)
        pi = s.get("pageInfo") or {}
        if not pi.get("hasNextPage") or not pi.get("endCursor"):
            break
        cursor = pi["endCursor"]
    return results


def fetch_merged_prs_in_window(repo: str, since_dt: datetime, until_dt: datetime) -> list[int]:
    lo = (since_dt - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    hi = (until_dt + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    nodes = _gh_search_paginated(f"repo:{repo} is:pr is:merged merged:{lo}..{hi}", "... on PullRequest { number mergedAt }")
    return sorted({int(n["number"]) for n in nodes if "number" in n and n.get("mergedAt") and since_dt <= parse_iso_utc(n["mergedAt"]) <= until_dt})


def fetch_completed_issues_in_window(repo: str, since_dt: datetime, until_dt: datetime) -> list[dict[str, Any]]:
    lo = since_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    hi = until_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    nodes = _gh_search_paginated(
        f"repo:{repo} is:issue is:closed closed:{lo}..{hi}",
        "... on Issue { number stateReason closedAt title author { login } }",
    )
    return [
        n for n in nodes
        if "number" in n and n.get("closedAt") and (n.get("stateReason") or "").upper() == "COMPLETED"
        and since_dt < parse_iso_utc(n["closedAt"]) <= until_dt
    ]


def build_report(
    repo_dir: Path,
    base: str,
    head: str,
    repo: str = DEFAULT_REPO,
    changelog_section: str | None = None,
    since_iso: str | None = None,
    until_iso: str | None = None,
    email_map: dict[str, str] | None = None,
    excluded: frozenset[str] = DEFAULT_EXCLUDED,
    fixture_data: dict[str, Any] | None = None,
) -> CreditReport:
    """Collect the complete 5-source contributor credit union for base..head."""
    mapping = {k.lower(): v for k, v in (email_map or {}).items()}
    if fixture_data is not None:
        commits = [CommitInfo(**c) for c in fixture_data["commits"]]
        since_dt = parse_iso_utc(since_iso or fixture_data["since_iso"])
        until_dt = parse_iso_utc(until_iso or fixture_data["until_iso"])
        changelog_text = fixture_data.get("changelog_section", "")
        gh_commit_authors: dict[str, str] = fixture_data.get("commit_authors", {})
        gh_items: dict[int, dict[str, Any]] = {int(k): v for k, v in fixture_data.get("items", {}).items()}
        completed_issues = [
            it for it in fixture_data.get("completed_issues", [])
            if (it.get("stateReason") or "").upper() == "COMPLETED" and since_dt < parse_iso_utc(it["closedAt"]) <= until_dt
        ]
        extra_pr_nums = {int(x) for x in fixture_data.get("window_prs", [])}
    else:
        commits = git_commits_in_range(repo_dir, base, head)
        since_dt = parse_iso_utc(since_iso or git_merge_base_iso(repo_dir, base, head))
        until_dt = parse_iso_utc(until_iso or git_commit_iso(repo_dir, head))
        changelog_text = extract_changelog_section(git_show_file(repo_dir, head, "CHANGELOG.md"), changelog_section) if changelog_section else ""
        need_shas = [c.sha for c in commits if not parse_noreply_login(c.author_email) and c.author_email.lower() not in mapping]
        gh_commit_authors = resolve_commit_authors_gh(repo, need_shas) if need_shas else {}
        extra_pr_nums = set(fetch_merged_prs_in_window(repo, since_dt, until_dt))
        completed_issues = fetch_completed_issues_in_window(repo, since_dt, until_dt)
        gh_items = {}

    commit_shas = {c.sha for c in commits}
    report = CreditReport(base=base, head=head, commits=len(commits), merged_prs=[])
    email_to_login: dict[str, str] = dict(mapping)
    for c in commits:
        login = parse_noreply_login(c.author_email) or mapping.get(c.author_email.lower()) or gh_commit_authors.get(c.sha)
        if login:
            email_to_login.setdefault(c.author_email.lower(), login)

    # Source 1 & 2: Git commit authors + Co-authored-by / Signed-off-by trailers.
    unresolved: set[str] = set()
    for c in commits:
        login = parse_noreply_login(c.author_email) or email_to_login.get(c.author_email.lower()) or gh_commit_authors.get(c.sha)
        if login:
            report.add(login, f"commit:{c.sha[:10]}", excluded)
        elif not is_bot_or_excluded(c.author_name, excluded) and "[bot]" not in c.author_email.lower():
            unresolved.add(f"commit {c.sha[:10]}: {c.author_name} <{c.author_email}>")
        for kind, name, email in parse_trailers(c.body):
            t_login = parse_noreply_login(email) or email_to_login.get(email.lower())
            if t_login:
                report.add(t_login, f"trailer:{kind}:{c.sha[:10]}", excluded)
            elif not is_bot_or_excluded(name, excluded) and not _is_automated_trailer_email(email):
                unresolved.add(f"trailer {kind} in {c.sha[:10]}: {name} <{email}>")

    subject_prs = extract_pr_numbers_from_commits(commits)
    pr_candidates = subject_prs | extra_pr_nums
    if changelog_text:
        for h in extract_thanks_handles(changelog_text):
            report.add(h, "changelog:thanks", excluded)
        pr_candidates |= {int(m.group(1)) for m in NUM_RE.finditer(changelog_text)}

    if fixture_data is None and pr_candidates:
        gh_items.update(fetch_items_gh(repo, sorted(pr_candidates)))

    landed_prs: list[int] = []
    carried_pr_nums: set[int] = set()
    issue_ref_map: dict[int, set[str]] = {}
    for c in commits:
        for verb, num in extract_issue_refs(c.body):
            issue_ref_map.setdefault(num, set()).add(verb)
        carried_pr_nums |= extract_carried_prs(c.body)
    if changelog_text:
        for verb, num in extract_issue_refs(changelog_text):
            issue_ref_map.setdefault(num, set()).add(verb)

    # Source 3 & 4: Merged PR authors, PR commits, carried PRs, PR thanks, external reviewers.
    for num in sorted(pr_candidates):
        node = gh_items.get(num)
        if not node or node.get("__typename") != "PullRequest" or (node.get("state") or "").upper() != "MERGED":
            continue
        mc_oid = (node.get("mergeCommit") or {}).get("oid") or ""
        pr_oids = {((cn.get("commit") or {}).get("oid") or "") for cn in ((node.get("commits") or {}).get("nodes") or [])}
        if not (num in subject_prs or mc_oid in commit_shas or bool(pr_oids & commit_shas)):
            continue
        landed_prs.append(num)
        author = (node.get("author") or {}).get("login") or ""
        if author:
            if not is_bot_or_excluded(author, excluded):
                report.pr_authors_only.add(author.lower())
            report.add(author, f"pr:#{num}", excluded)
        for cn in ((node.get("commits") or {}).get("nodes") or []):
            au = (cn.get("commit") or {}).get("author") or {}
            c_login = ((au.get("user") or {}).get("login")) or parse_noreply_login(au.get("email") or "") or ""
            if c_login:
                report.add(c_login, f"pr-commit:#{num}", excluded)
        body_text = f"{node.get('title') or ''}\n{node.get('body') or ''}"
        carried_pr_nums |= extract_carried_prs(body_text)
        for h in extract_thanks_handles(body_text):
            report.add(h, f"pr-body-thanks:#{num}", excluded)
        for verb, inum in extract_issue_refs(body_text):
            issue_ref_map.setdefault(inum, set()).add(verb)
        for rev in ((node.get("reviews") or {}).get("nodes") or []):
            r_login = (rev.get("author") or {}).get("login") or ""
            if r_login and r_login.lower() != author.lower():
                report.add(r_login, f"pr-review:#{num}", excluded)

    report.merged_prs = sorted(set(landed_prs))
    extra_lookup = (carried_pr_nums | set(issue_ref_map)) - set(gh_items)
    if fixture_data is None and extra_lookup:
        gh_items.update(fetch_items_gh(repo, sorted(extra_lookup)))

    for cpr in sorted(carried_pr_nums):
        node = gh_items.get(cpr)
        if node and node.get("__typename") == "PullRequest" and (node.get("author") or {}).get("login"):
            report.add(node["author"]["login"], f"carried-pr:#{cpr}", excluded)

    # Source 5: COMPLETED closed issues in window + fixes/closes/resolves/refs issue targets.
    for item in completed_issues:
        report.closed_issues.append(int(item["number"]))
        if (item.get("author") or {}).get("login"):
            report.add(item["author"]["login"], f"closed-issue:#{item['number']}", excluded)
    for inum in sorted(issue_ref_map):
        node = gh_items.get(inum)
        if node and node.get("__typename") == "Issue" and (node.get("stateReason") or "").upper() != "NOT_PLANNED":
            if (node.get("author") or {}).get("login"):
                report.add(node["author"]["login"], f"ref-issue:#{inum}", excluded)

    report.closed_issues = sorted(set(report.closed_issues))
    report.unresolved_emails = sorted(unresolved)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate and verify 5-source TensorFold release contributor credits.")
    ap.add_argument("--repo-dir", type=Path, default=Path("."), help="Local git repository path.")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/name.")
    ap.add_argument("--base", required=True, help="Base git ref (previous release tag).")
    ap.add_argument("--head", default="HEAD", help="Head git ref (release tip or origin/main).")
    ap.add_argument("--changelog-section", default=None, help="Optional CHANGELOG.md section heading.")
    ap.add_argument("--since", default=None, help="Optional ISO-8601 window start override.")
    ap.add_argument("--until", default=None, help="Optional ISO-8601 window end override.")
    ap.add_argument("--verify-notes", type=Path, default=None, help="Release notes file to verify against the 5-source union.")
    ap.add_argument("--strict-extra", action="store_true", help="Fail if notes list handles outside the 5-source union.")
    ap.add_argument("--json", action="store_true", help="Print structured JSON output.")
    args = ap.parse_args(argv)

    report = build_report(
        repo_dir=args.repo_dir, base=args.base, head=args.head, repo=args.repo,
        changelog_section=args.changelog_section, since_iso=args.since, until_iso=args.until,
    )
    notes_cmp = compare_notes_credits(report, args.verify_notes.read_text(encoding="utf-8")) if args.verify_notes else None
    ok = (not report.unresolved_emails) and (
        notes_cmp is None or (not notes_cmp["missing"] and (not args.strict_extra or not notes_cmp["extra"]))
    )
    if args.json:
        print(json.dumps({
            "ok": ok, "base": report.base, "head": report.head, "commits": report.commits,
            "merged_prs_count": len(report.merged_prs), "closed_issues_count": len(report.closed_issues),
            "contributors_count": len(report.contributors), "contributors": report.sorted_handles(),
            "missed_by_pr_author_only": report.missed_by_pr_author_only(),
            "unresolved_emails": report.unresolved_emails,
            "provenance": {report.canonical[k]: sorted(v) for k, v in sorted(report.contributors.items())},
            "notes_verification": notes_cmp,
        }, indent=2))
        return 0 if ok else 1

    handles = report.sorted_handles()
    print(f"Range: {report.base}..{report.head} ({report.commits} commits, {len(report.merged_prs)} merged PRs, {len(report.closed_issues)} completed issues)")
    print(f"Verified 5-source contributors ({len(handles)}): {report.format_markdown_list()}")
    missed_only = report.missed_by_pr_author_only()
    print(f"Would be missed by PR-author-only scan ({len(missed_only)}): {', '.join('@' + h for h in missed_only) or 'none'}")
    for u in report.unresolved_emails:
        print(f"UNRESOLVED EMAIL: {u}", file=sys.stderr)
    if notes_cmp is not None:
        print(f"Notes verification ({args.verify_notes}): listed={len(notes_cmp['listed'])}, missing={len(notes_cmp['missing'])}, extra={len(notes_cmp['extra'])}")
        if notes_cmp["missing"]:
            print(f"  MISSING FROM NOTES: {', '.join('@' + h for h in notes_cmp['missing'])}", file=sys.stderr)
        if notes_cmp["extra"]:
            print(f"  EXTRA IN NOTES: {', '.join('@' + h for h in notes_cmp['extra'])}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
