#!/usr/bin/env python3
"""Classify changed repository paths into CI scopes; unrecognized paths fail open to full checks."""
import argparse
from pathlib import Path
import subprocess
import sys

ALL_SCOPES = (
    "zig", "pytest", "bench", "comfyui", "app", "web", "pack_compare", "runtime_release",
    "metal", "release_paths",
)
DOC_ONLY_ROOT = {
    "AGENTS.md", "CHANGELOG.md", "CONTRIBUTING.md", "LICENSE", "NOTICE", "README.md",
    "RUNBOOK.md", "SECURITY.md", "THIRD_PARTY_NOTICES.md", ".dockerignore", ".gitattributes", ".gitignore",
}
ZIG_SENSITIVE_DOCS = {"docs/environment.md", "docs/environment-names.md"}
ZIG_SENSITIVE_TOOLS_TESTS = (
    "tools/tests/test_draft_parity.py",
    "tools/tests/test_cuda_prefill_",
    "tools/tests/fixtures/proposal-vocab-",
)
EVIDENCE_DOCS = {"docs/optimization-ledger.md", "docs/recipes/lfm3-native.md", "docs/known-issues.md"}
BENCH_SUPPORT_TOOLS = {
    "tools/adaptive_protocol.py",
    "tools/bulk_http.py",
    "tools/bulk_json.py",
    "tools/cache_pool.py",
    "tools/conformance.py",
    "tools/conformance_lifecycle.py",
    "tools/leaderboard_verify.py",
    "tools/quality_suite.py",
}
NON_ZIG_WORKFLOWS = {
    ".github/workflows/app.yml",
    ".github/workflows/container-release.yml",
    ".github/workflows/pack-compare.yml",
    ".github/workflows/pr-ci-labeled.yml",
    ".github/workflows/pr-fast.yml",
    ".github/workflows/runtime-feed-checks.yml",
    ".github/workflows/runtime-feed.yml",
    ".github/workflows/runtime-release-trigger.yml",
    ".github/workflows/verify-perf-golden.yml",
    ".github/workflows/verify-perf-receipt.yml",
    ".github/workflows/web.yml",
}
NON_ZIG_TOOLS = {
    "tools/ci_local.py",
    "tools/perf_receipt.py",
    "tools/pr_check.py",
    "tools/pr_check_exact.py",
    "tools/pr_check_lexer.py",
    "tools/pr_check_pins.py",
    "tools/receipt_prompts.json",
    "tools/test_ci_container_docs.py",
    "tools/test_ci_local.py",
    "tools/test_ci_perf_golden.py",
    "tools/test_ci_scope.py",
    "tools/test_ci_workflow_conditions.py",
    "tools/test_perf_receipt.py",
    "tools/test_pr_check.py",
    "tools/test_zero_lossy_bypasses.py",
    "tools/test_zero_lossy_gate.py",
    "tools/verify_perf_golden.py",
}
NON_ZIG_GITHUB = {".github/FUNDING.yml", ".github/pull_request_template.md",
                  ".github/atc.json", ".github/atc-exchange.json", ".github/atc-presence.json"}


def all_scopes():
    """Return every scope enabled, used when no diff filter applies or an unknown input appears."""
    return {name: True for name in ALL_SCOPES}


def _is_non_zig_path(path):
    """Return True only when a changed path is proven unable to affect Zig builds or host tests."""
    if path in ZIG_SENSITIVE_DOCS or path.startswith(ZIG_SENSITIVE_TOOLS_TESTS):
        return False
    if path in DOC_ONLY_ROOT or path in NON_ZIG_WORKFLOWS or path in NON_ZIG_GITHUB or path in NON_ZIG_TOOLS:
        return True
    if path.startswith(("docs/", "assets/", "app/", "web/", "LICENSES/", ".github/ISSUE_TEMPLATE/")):
        return True
    if path.startswith((
        "tools/comfyui_runtime/",
        "tools/runtime_release/",
        "tools/bench/",
        "tools/bench_",
        "tools/evidence_",
        "tools/quality_receipt/",
        "tools/tests/",
    )):
        return True
    if path in ("packaging/runtime-trust.json", "packaging/DESKTOP_RUNTIME.md", "packaging/RUNTIME.md"):
        return True
    return False


def _is_non_pytest_path(path):
    """Return True only when a changed path is proven unable to affect root pytest."""
    if path in ZIG_SENSITIVE_DOCS or path in EVIDENCE_DOCS or path.startswith("docs/receipts/"):
        return False
    if path in DOC_ONLY_ROOT or path in NON_ZIG_GITHUB:
        return True
    if path.startswith(("docs/", "assets/", "app/", "web/", "LICENSES/", ".github/ISSUE_TEMPLATE/")):
        return True
    if path in ("packaging/runtime-trust.json", "packaging/DESKTOP_RUNTIME.md", "packaging/RUNTIME.md"):
        return True
    return False


def _is_metal_compile_path(path):
    """Return True when a changed path affects macOS Metal runtime shader compilation."""
    if path.endswith(".metal"):
        return True
    if path.startswith(("zig/kernels/metal/", "zig/runtime_sources/", "zig/metal_runtime_",
                        "zig/lfm2_recording_metal.zig", "tools/zig/metal_")):
        return True
    return path.startswith("zig/build/") and "metal" in Path(path).name.lower()


def _is_release_paths_path(path):
    """Return True when a changed path affects check-release-paths across platforms."""
    return path.startswith((
        "zig/build/release_paths",
        "zig/build/check_release_paths",
        "zig/build/cuda_release_paths",
        "zig/build/cuda_release_flags",
    ))


def classify(paths):
    """Map changed repository-relative paths to CI scopes, failing open on empty or unknown changes."""
    cleaned = [p.strip().removeprefix("./") for p in paths if p and p.strip()]
    if not cleaned:
        return all_scopes()
    scopes = {name: False for name in ALL_SCOPES}
    for path in cleaned:
        if path in ("tools/ci_scope.py", ".github/workflows/no-gpu.yml"):
            return all_scopes()
        if not _is_non_zig_path(path):
            scopes["zig"] = True
        if not _is_non_pytest_path(path):
            scopes["pytest"] = True
        if (path.startswith(("tools/bench", "tools/tests/", "tools/evidence_", "tools/quality_receipt/",
                             "tools/conformance_profiles/", "docs/receipts/"))
                or path in EVIDENCE_DOCS or path in BENCH_SUPPORT_TOOLS):
            scopes["bench"] = True
        if _is_metal_compile_path(path):
            scopes["metal"] = True
        if _is_release_paths_path(path):
            scopes["release_paths"] = True
        if path.startswith("tools/comfyui_runtime/"):
            scopes["comfyui"] = True
        if path.startswith("app/") or path in ("README.md", ".github/workflows/app.yml"):
            scopes["app"] = True
        if path.startswith("web/") or path in ("build.zig.zon", ".github/workflows/web.yml"):
            scopes["web"] = True
        if path in ("tools/zig/pack_compare.py", "tools/zig/pack_compare_test.py", ".github/workflows/pack-compare.yml"):
            scopes["pack_compare"] = True
        if (path.startswith("tools/runtime_release/")
                or path in ("packaging/runtime-trust.json", ".github/workflows/runtime-feed-checks.yml",
                            ".github/workflows/runtime-feed.yml", ".github/workflows/runtime-release-trigger.yml")):
            scopes["runtime_release"] = True
    return scopes


def changed_paths(root, base=None, include_untracked=False):
    """Return paths changed since merge-base with base, optionally including untracked files."""
    ref = base
    if ref is None:
        for candidate in ("refs/remotes/origin/main", "refs/heads/main"):
            probe = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", candidate],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if probe.returncode == 0:
                ref = candidate
                break
    if ref is None:
        return []
    mb = subprocess.run(["git", "-C", str(root), "merge-base", "--", ref, "HEAD"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout.decode().strip()
    diff = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "--no-renames", "-z", "--no-ext-diff",
                           mb, "--"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
    paths = [p.decode("utf-8", "surrogateescape") for p in diff.split(b"\0") if p]
    if include_untracked:
        extra = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--others", "--exclude-standard"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
        paths.extend(p.decode("utf-8", "surrogateescape") for p in extra.split(b"\0") if p)
    return sorted(set(paths))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="base ref or commit to diff against (fail open when omitted and no main ref)")
    parser.add_argument("--all", action="store_true", help="force every scope to true (main, nightly, manual runs)")
    parser.add_argument("--github-output", help="append key=true|false lines to this GITHUB_OUTPUT path")
    parser.add_argument("paths", nargs="*", help="explicit changed paths instead of running git diff")
    args = parser.parse_args(argv)
    if args.all:
        scopes = all_scopes()
    elif args.paths:
        scopes = classify(args.paths)
    else:
        try:
            scopes = classify(changed_paths(Path.cwd(), args.base))
        except (OSError, subprocess.CalledProcessError):
            scopes = all_scopes()
    lines = [f"{name}={'true' if scopes[name] else 'false'}" for name in ALL_SCOPES]
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
