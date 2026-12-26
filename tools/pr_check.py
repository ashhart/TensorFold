#!/usr/bin/env python3
"""Check local contributor changes against their merge base before pushing; never fetch or publish."""
import argparse
from collections import Counter
import functools
import importlib.util
import ipaddress
from pathlib import Path
import re
import runpy
import subprocess
import sys

from pr_check_exact import Moves, served_tests, zero_lossy_additions
from pr_check_lexer import kind_of
from unwired_island_check import BASELINE_UNWIRED_ISLANDS, compare as compare_unwired_islands

SOURCE_SUFFIXES = {'.zig', '.py', '.c', '.h', '.cpp', '.hpp', '.cu', '.cuh', '.hip', '.cl', '.metal',
                   '.sh', '.js', '.jsx', '.ts', '.tsx', '.swift', '.m', '.mm', '.rs', '.go', '.java', '.kt'}
HOME_PATH = re.compile(r'(?:/(?:Users|home)/[^/\s]+|/root(?:/|$)|[A-Za-z]:[\\/]Users[\\/][^\\/\s]+)')
PATCH_PATH = re.compile(r'\.\./[^\s\"\'<>]*\.patch\b')
IPV4 = re.compile(r'(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])')


def git(root, *args, data=None):
    """Use local Git objects only, with neither external diff helpers nor text conversion."""
    return subprocess.run(['git', '-C', str(root), *args], input=data, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=True).stdout


def merge_base(root, requested=None):
    """Pin the comparison to the common ancestor, not the other branch's latest tree."""
    if requested is None:
        for candidate in ('refs/remotes/origin/main', 'refs/heads/main'):
            try:
                git(root, 'rev-parse', '--verify', candidate)
                requested = candidate
                break
            except subprocess.CalledProcessError:
                pass
    if requested is None:
        raise ValueError('No local main ref; pass --base with the intended local base revision')
    return git(root, 'merge-base', '--', requested, 'HEAD').decode().strip()


def added_lines(diff):
    """Yield added line numbers and text from one file's zero-context Git diff."""
    number = None
    # Git ends a diff line only at a newline: splitlines() would also split at a form feed or U+2028 in a line
    for line in diff.split('\n'):
        if line.startswith('@@ '):
            match = re.search(r'\+(\d+)(?:,\d+)? @@', line)
            number = int(match[1]) if match else None
        elif number is not None:
            if line.startswith('+'):
                yield number, line[1:]
                number += 1
            elif line.startswith(' '):
                number += 1
            elif not line.startswith(('-', '\\')):
                number = None


def private_additions(path, lines):
    """Report categories and locations without echoing the private-looking value."""
    found = []
    for number, line in lines:
        for pattern, message in ((HOME_PATH, 'home-directory path'), (PATCH_PATH, 'parent-relative patch path')):
            if pattern.search(line):
                found.append(('WARN', f'{path}:{number}: added {message}'))
        for match in IPV4.finditer(line):
            try:
                address = ipaddress.IPv4Address(match[0])
            except ipaddress.AddressValueError:
                continue
            if str(address) != '127.0.0.1':
                found.append(('WARN', f'{path}:{number}: added non-loopback IPv4 address'))
    return found


@functools.lru_cache(maxsize=1)
def _metal_msl3_checker():
    """Load tools/zig/metal_msl3_check.py directly so top-level zig/ never shadows it."""
    path = Path(__file__).resolve().parent / 'zig/metal_msl3_check.py'
    spec = importlib.util.spec_from_file_location('tf_metal_msl3_check', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_changes


def metal_msl3_changes(current, changes):
    """Unqualified reference types in touched .metal files break Metal 3.1/3.2 and are ERRORs."""
    if not any(Path(name).suffix == '.metal' for name in changes):
        return []
    return _metal_msl3_checker()(current, changes)


def change_checks(base_files, current, changes, additions, pr=None, removed=frozenset()):
    """Check touched source, added lossy or fast-math paths, and advisory text/documentation findings."""
    found, served = [], served_tests(current, changes)
    for name in sorted(changes):
        if name in current and Path(name).suffix in SOURCE_SUFFIXES and len(current[name].splitlines()) > 600:
            found.append(('ERROR', f'{name}: touched source exceeds 600 lines'))
        found.extend(private_additions(name, additions.get(name, [])))
        found.extend(zero_lossy_additions(name, additions.get(name, []), current.get(name), removed,
                                         base_files.get(name), name in served))
        if name not in base_files and '/' not in name and Path(name).suffix.lower() == '.md':
            found.append(('WARN', f'{name}: new top-level Markdown file; prefer the existing documentation tree'))
    if isinstance(removed, Moves):
        found.extend(removed.cross_file())
    found.extend(metal_msl3_changes(current, changes))
    if any(name.startswith('zig/') for name in changes):
        changelog = current.get('CHANGELOG.md', '')
        unreleased = re.search(r'^## Unreleased[^\n]*\n(.*?)(?=^## |\Z)', changelog, re.M | re.S)
        lines = unreleased[1].splitlines() if unreleased else []
        pattern = re.compile(r'(?<!\w)#' + re.escape(str(pr)) + r'\b') if pr else None
        if pattern is None:
            found.append(('WARN', 'Zig changed: pass --pr NUMBER to check its Unreleased line'))
        elif not any(line.lstrip().startswith('- ') and pattern.search(line) for line in lines):
            found.append(('WARN', 'Zig changed: no Unreleased bullet naming this PR'))
    return found


class TextFile:
    """Give the existing lean checker file text without extracting or changing the checkout."""
    def __init__(self, name, text):
        self.path, self.text = Path(name), text
        self.name, self.suffix = self.path.name, self.path.suffix

    def relative_to(self, _):
        return self.path

    def read_text(self, **_):
        return self.text


def lean_counts(files, checker):
    """Use the same current checker on both trees, ignoring finding line-number movement."""
    result = Counter()
    for name, text in files.items():
        if not name.startswith(('zig/', 'tools/zig/')) or Path(name).suffix not in checker['COMMENT']:
            continue
        for finding in checker['problems'](TextFile(name, text)):
            parts = finding.split(':', 2)
            reason = parts[2].strip() if len(parts) == 3 and parts[1].strip().isdigit() else 'over 600 lines'
            result[(name, reason)] += 1
    return result


def new_lean(base, head):
    """A moved inherited finding stays inherited; duplicate new findings still count."""
    return [('ERROR', f'{name}: {reason} ({count} new lean finding(s))')
            for (name, reason), count in sorted((head - base).items())]


def base_text(root, revision):
    """Read local blobs in one batch, avoiding one subprocess per source file."""
    entries = git(root, 'ls-tree', '-rz', revision).split(b'\0')
    names, ids = [], []
    for entry in entries:
        if not entry:
            continue
        metadata, raw = entry.split(b'\t', 1)
        mode, kind, oid = metadata.split()
        name = raw.decode('utf-8', 'surrogateescape')
        if kind == b'blob' and (name == 'CHANGELOG.md' or Path(name).suffix in SOURCE_SUFFIXES or ('/' not in name and Path(name).suffix.lower() == '.md')):
            names.append(name)
            ids.append(oid)
    if not ids:
        return {}
    output = git(root, 'cat-file', '--batch', data=b'\n'.join(ids) + b'\n')
    files, at = {}, 0
    for name in names:
        end = output.index(b'\n', at)
        header = output[at:end].split()
        if len(header) != 3 or header[1] != b'blob':
            raise ValueError('A local baseline blob could not be read')
        size = int(header[2])
        at = end + 1
        files[name] = output[at:at + size].decode('utf-8', 'replace')
        at += size + 1
    return files


def worktree_text(root, needed=(), base=None):
    """Include staged, unstaged and untracked files; never read through a symlink; take unchanged text from base."""
    listed = git(root, 'ls-files', '-z', '-v', '--cached', '--others', '--exclude-standard').split(b'\0')
    tags = {raw[2:].decode('utf-8', 'surrogateescape'): raw[:1] for raw in listed if raw}
    base, result = base or {}, {}
    for name, tag in tags.items():
        if name not in needed and name != 'CHANGELOG.md' and Path(name).suffix not in SOURCE_SUFFIXES and not ('/' not in name and Path(name).suffix.lower() == '.md'):
            continue
        path = root / name
        if path.is_symlink():
            result[name] = str(path.readlink())
        elif path.is_file():
            # Git diffs every H entry (no assume-unchanged or skip-worktree); a text read turns a CR into a newline
            unchanged = tag == b'H' and name not in needed and name in base and '\r' not in base[name]
            result[name] = base[name] if unchanged else path.read_text(encoding='utf-8', errors='replace')
    return result


def changed_base(root, revision, changes, base):
    """Base text of changed files the gates lex that base_text skips (a .inl header, YAML, a C baseline .txt)."""
    wanted = sorted(name for name in changes if name not in base and kind_of(name) is not None and
                    Path(name).suffix not in SOURCE_SUFFIXES)
    if not wanted:
        return {}
    listed = git(root, 'ls-tree', '-z', revision, '--', *wanted).split(b'\0')
    entries = [entry.split(b'\t', 1) for entry in listed if entry]
    blobs = [(raw.decode('utf-8', 'surrogateescape'), meta.split()[2]) for meta, raw in entries
             if meta.split()[1] == b'blob']
    if not blobs:
        return {}
    output = git(root, 'cat-file', '--batch', data=b'\n'.join(oid for _, oid in blobs) + b'\n')
    files, at = {}, 0
    for name, _ in blobs:
        end = output.index(b'\n', at)
        size = int(output[at:end].split()[2])
        files[name] = output[end + 1:end + 1 + size].decode('utf-8', 'replace')
        at = end + 1 + size + 1
    return files


def check(root, requested=None, pr=None):
    """Return local findings and counts without mutating the repository or its index."""
    revision = merge_base(root, requested)
    base = base_text(root, revision)
    changes = {p.decode('utf-8', 'surrogateescape') for p in
               git(root, 'diff', '--name-only', '-z', '--no-ext-diff', revision, '--').split(b'\0') if p}
    changes.update(p.decode('utf-8', 'surrogateescape') for p in
                   git(root, 'ls-files', '-z', '--others', '--exclude-standard').split(b'\0') if p)
    base.update(changed_base(root, revision, changes, base))
    current = worktree_text(root, changes, base)
    tracked = {p.decode('utf-8', 'surrogateescape') for p in git(root, 'ls-files', '-z').split(b'\0') if p}
    additions, moves = {}, Moves()
    for name in sorted(changes):
        if name not in tracked:
            additions[name] = list(enumerate(current.get(name, '').split('\n'), 1))
            moves.add(name, '', None, current.get(name))
        else:
            # --text: an attribute such as -diff or a NUL byte must not hide the added lines from the gates
            patch = git(root, 'diff', '--no-ext-diff', '--no-textconv', '--text', '--unified=0', revision, '--',
                        name)
            additions[name] = list(added_lines(patch.decode('utf-8', 'replace')))
            moves.add(name, patch.decode('utf-8', 'replace'), base.get(name), current.get(name))
    findings = change_checks(base, current, changes, additions, pr, moves)
    checker = runpy.run_path(str(root / 'tools/zig/lean_check.py'))
    before, after = lean_counts(base, checker), lean_counts(current, checker)
    findings.extend(new_lean(before, after))
    structure_findings, structure = import_cycles(root, base, current)
    findings.extend(structure_findings)
    island_findings, islands = unwired_islands(base, current)
    findings.extend(island_findings)
    findings.extend(portability_issues(base, current, changes, additions))
    return findings, dict(merge_base=revision,changed_files=len(changes),lean_base=sum(before.values()),
                          lean_head=sum(after.values()),new_lean=sum((after - before).values()),
                          **structure, **islands)


def import_cycles(root, base, current):
    """New closing cycles, core imports and unapproved cross-family edges are ERRORs."""
    return runpy.run_path(str(root / 'tools/zig/structure_check.py'))['compare'](base, current)


def unwired_islands(base, current):
    """New unwired core/ or formats/ modules outside zig/src/experimental/ are ERRORs."""
    return compare_unwired_islands(base, current, baseline=BASELINE_UNWIRED_ISLANDS)


def portability_issues(base, current, changes, additions):
    """Windows/Metal 4/macOS core-export/common-env portability guards are ERRORs."""
    mod = getattr(portability_issues, '_mod', None)
    if mod is None:
        import importlib.util
        path = Path(__file__).resolve().parent / 'zig/portability_check.py'
        spec = importlib.util.spec_from_file_location('tf_portability_check', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        portability_issues._mod = mod
    return mod.check_changes(base, current, changes, additions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', help='local base ref; defaults to origin/main, then main; nothing is fetched')
    parser.add_argument('--pr', type=int, help='PR number to find in an Unreleased bullet (advisory)')
    args = parser.parse_args(argv)
    if args.pr is not None and args.pr <= 0:
        parser.error('--pr must be a positive number')
    root = Path(__file__).resolve().parents[1]
    try:
        findings, counts = check(root, args.base, args.pr)
    except ValueError as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        return 2
    except (OSError,subprocess.CalledProcessError) as error:
        print('ERROR: local check could not complete; check --base, local Git objects and file access (' +
              type(error).__name__ + ')', file=sys.stderr)
        return 2
    for level, message in findings:
        print(level + ': ' + message)
    print(f"merge base {counts['merge_base']}; {counts['changed_files']} changed files; "
          f"lean {counts['lean_head']} vs {counts['lean_base']}, {counts['new_lean']} new; "
          f"import cycle edges {counts['cycle_head']} vs {counts['cycle_base']}, {counts['new_cycle']} new "
          f"({counts['closing_cycle']} closing on their own), {counts['removed_cycle']} removed; "
          f"cross-family edges {counts['family_head']} vs {counts['family_base']}, "
          f"{counts['new_family']} new, {counts['removed_family']} removed, "
          f"{counts['allowed_family']} allowed; "
          f"unwired islands {counts.get('island_head', 0)} vs {counts.get('island_base', 0)}, "
          f"{counts.get('new_island', 0)} new, {counts.get('removed_island', 0)} removed")
    errors = sum(level == 'ERROR' for level, _ in findings)
    warnings = sum(level == 'WARN' for level, _ in findings)
    print(f'{errors} error(s), {warnings} warning(s); warnings are advisory')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
