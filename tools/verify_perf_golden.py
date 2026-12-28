#!/usr/bin/env python3
"""Verify PR performance receipts from trusted git objects and publish the commit status."""
import argparse
from fnmatch import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile

SHA40 = re.compile(r"^[0-9a-f]{40}$")
RECEIPT_PATHSPECS = ("docs/receipts/perf-receipt*.json", "docs/receipts/**/perf-receipt*.json")
MAX_RECEIPTS = 32
MAX_RECEIPT_BYTES = 1_048_576
MAX_COMMITTED_RECEIPTS = 4096
STATUS_CONTEXT = "ci/perf-golden-hash"
PERF_RECEIPT_SCRIPT = Path(__file__).resolve().parent / "perf_receipt.py"


def _git(repo, *args, check=False, text=True):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
        check=check,
    )


def run_fingerprint(doc):
    """What only a fresh measurement produces: the timed rounds, their order and the planted control."""
    run = {key: doc.get(key) for key in ("rounds", "order", "control")}
    return hashlib.sha256(json.dumps(run, sort_keys=True).encode("utf-8")).hexdigest()


def committed_runs(repo, base_sha):
    """Fingerprints of every perf receipt already in the base tree, or None when the tree cannot be read."""
    listing = _git(repo, "ls-tree", "-r", "-z", "--name-only", base_sha, "--", "docs/receipts")
    if listing.returncode != 0:
        return None
    paths = [p for p in listing.stdout.split("\0") if p and fnmatch(PurePosixPath(p).name, "perf-receipt*.json")]
    runs = set()
    for rel in paths[:MAX_COMMITTED_RECEIPTS]:
        blob = _git(repo, "show", f"{base_sha}:{rel}", text=False)
        if blob.returncode != 0 or len(blob.stdout) > MAX_RECEIPT_BYTES:
            continue
        try:
            doc = json.loads(blob.stdout)
        except ValueError:
            continue
        if isinstance(doc, dict):
            runs.add(run_fingerprint(doc))
    return runs


def evaluate_golden_bundle(
    repo,
    bundle_dir,
    head_sha,
    *,
    base_ref="origin/main",
    fetch_head=True,
    golden_env=None,
    verifier_script=PERF_RECEIPT_SCRIPT,
    attest_pubkey=None,
):
    """Evaluate changed receipts on head_sha without trusting artifact metadata or checking out PR code.

    Returns (action, description) where action is 'skip' (nothing to compare with), 'success', or 'failure'.
    """
    bundle = Path(bundle_dir)
    if not (bundle / "meta.json").is_file():
        return "skip", "No perf-receipt-bundle artifact in triggering run; skipping."

    if golden_env is None:
        golden_env = os.environ.get("TF_GOLDEN_TOKEN_HASHES", "")
    if not str(golden_env).strip():
        return "skip", "TF_GOLDEN_TOKEN_HASHES secret is not configured; skipping commit status."

    if not SHA40.fullmatch(str(head_sha or "")):
        return "failure", "Invalid trusted head SHA format"

    if fetch_head:
        _git(repo, "fetch", "--no-tags", "origin", head_sha)

    if _git(repo, "cat-file", "-e", f"{head_sha}^{{commit}}").returncode != 0:
        return "failure", "PR head commit could not be fetched for golden verification"

    merge_base = _git(repo, "merge-base", head_sha, base_ref)
    if merge_base.returncode != 0:
        return "failure", f"Could not compute merge-base against {base_ref}"
    base_sha = merge_base.stdout.strip()
    if not SHA40.fullmatch(base_sha):
        return "failure", "Invalid merge-base SHA computed from trusted git state"

    diff = _git(
        repo,
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        "--diff-filter=AM",
        base_sha,
        head_sha,
        "--",
        *RECEIPT_PATHSPECS,
    )
    if diff.returncode != 0:
        return "failure", "Could not list changed receipts from trusted git diff"
    receipt_paths = [p for p in diff.stdout.split("\0") if p]
    if not receipt_paths:
        return "failure", "No performance receipts found in PR diff"
    if len(receipt_paths) > MAX_RECEIPTS:
        return "failure", f"Too many performance receipts in PR diff (limit {MAX_RECEIPTS})"

    committed = committed_runs(repo, base_sha)
    if committed is None:
        return "failure", "Could not read the receipts already committed on the base"
    if attest_pubkey is None:
        attest_pubkey = os.environ.get("TF_PERF_ATTEST_PUBKEY", "")
    env = dict(os.environ)
    env["TF_GOLDEN_TOKEN_HASHES"] = str(golden_env)
    checkpoints = []
    with tempfile.TemporaryDirectory(prefix="tf-golden-receipts-") as tmp_dir:
        signed = []
        if str(attest_pubkey).strip():
            key_path = Path(tmp_dir) / "attest.pem"
            key_path.write_text(str(attest_pubkey).strip() + "\n", encoding="utf-8")
            signed = ["--pubkey", str(key_path), "--require-signed"]
        for idx, rel_path in enumerate(receipt_paths):
            blob = _git(repo, "show", f"{head_sha}:{rel_path}", text=False)
            if blob.returncode != 0 or len(blob.stdout) > MAX_RECEIPT_BYTES:
                continue
            try:
                doc = json.loads(blob.stdout)
            except ValueError:
                continue
            if not isinstance(doc, dict):
                continue
            if run_fingerprint(doc) in committed:
                return "failure", "A receipt repeats the measured rounds of a receipt already on main; rerun it"
            out_path = Path(tmp_dir) / f"{idx:04d}_receipt.json"
            out_path.write_bytes(blob.stdout)
            res = subprocess.run(
                [
                    sys.executable,
                    str(verifier_script),
                    "verify",
                    str(out_path),
                    "--expect-base",
                    base_sha,
                    "--expect-head",
                    head_sha,
                    *signed,
                ],
                cwd=str(repo),
                env=env,
            )
            if res.returncode == 0:
                checkpoints.append((doc.get("environment") or {}).get("checkpoint_id", ""))

    if len(checkpoints) != len(receipt_paths):
        return "failure", "Receipt failed golden token_sha256 verification"
    golden = json.loads(golden_env)
    if missing := sorted({repr(c) for c in checkpoints if not golden.get(c)}):
        return "skip", f"No golden token_sha256 reference for {', '.join(missing)}; skipping commit status."
    proof = " with a signed hardware attestation" if signed else ""
    return "success", f"Receipt schema and golden token_sha256 verified{proof}"


def publish_status(repo_slug, head_sha, state, description, run_url):
    cmd = [
        "gh",
        "api",
        "-X",
        "POST",
        f"repos/{repo_slug}/statuses/{head_sha}",
        "-f",
        f"state={state}",
        "-f",
        f"context={STATUS_CONTEXT}",
        "-f",
        f"description={description}",
        "-f",
        f"target_url={run_url}",
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument("--github-repo", required=True)
    parser.add_argument("--run-url", required=True)
    args = parser.parse_args(argv)

    action, desc = evaluate_golden_bundle(
        args.repo_dir,
        args.bundle_dir,
        args.head_sha,
        base_ref=args.base_ref,
        fetch_head=True,
    )
    if action == "skip":
        print(desc)
        return 0
    if SHA40.fullmatch(args.head_sha):
        publish_status(args.github_repo, args.head_sha, action, desc, args.run_url)
    else:
        print(desc, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
