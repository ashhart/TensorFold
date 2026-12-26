"""Content fingerprints and the pass ledger behind zig_test_graph's cache reuse."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

from zig_test_graph_parse import safe_repo_path


def fingerprint_step(root, step_name, files, zig_version, digests=None):
    """SHA-256 over the step name, the Zig version and each sorted (path, SHA-256 of its bytes) pair."""
    digests, root_real = {} if digests is None else digests, os.path.realpath(str(root))
    outer = hashlib.sha256(json.dumps([step_name, zig_version]).encode())
    for rel in sorted(files):
        if rel not in digests:
            real = safe_repo_path(root_real, rel)
            if real is None:
                digests[rel] = "outside the repository"
            elif os.path.isfile(real):
                digests[rel] = hashlib.sha256(Path(real).read_bytes()).hexdigest()
            else:
                digests[rel] = "missing"
        outer.update(f"\n{json.dumps(rel)} {digests[rel]}".encode())
    return outer.hexdigest()


def load_ledger(path):
    """The ledger's entries; a missing or unreadable ledger is empty, so every step runs."""
    try:
        entries = json.loads(Path(path).read_text(encoding="utf-8")).get("entries")
    except (OSError, ValueError, AttributeError):
        return {}
    return entries if isinstance(entries, dict) else {}


def plan_cached(steps, ledger_path):
    """Split {step: fingerprint} into (run, skip_cached); only an exact recorded pass is skipped."""
    entries = load_ledger(ledger_path) if ledger_path else {}
    hit = {n for n, fp in steps.items() if fp and isinstance(entries.get(n), dict)
           and entries[n].get("status") == "pass" and entries[n].get("fingerprint") == fp}
    return sorted(set(steps) - hit), sorted(hit)


def record_pass(ledger_path, fingerprints):
    """Record each step's fingerprint as a pass, writing a temporary file and replacing the ledger atomically."""
    for name in (n for n, fp in sorted(fingerprints.items()) if not fp):
        raise ValueError(f"{name} is conservative and has no fingerprint to record")
    entries = load_ledger(ledger_path)
    entries.update({n: {"fingerprint": fp, "status": "pass"} for n, fp in fingerprints.items()})
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps({"version": 1, "entries": entries}, indent=1, sort_keys=True) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
