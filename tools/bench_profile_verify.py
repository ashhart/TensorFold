"""What a stable-versus-candidate bundle must prove before one opt-in switch can be called qualified.

The rules are fail-closed: a missing, malformed, vacuous, planted or mismatched receipt is a named failure, full
token digests are required on both sides, and no aggregate may hide a cell that measured slower than stable.
Family, backend and checkpoint identity is what the receipts' own profile text claims; this module records that
distinction rather than proving it, and it never qualifies a device, a checkpoint or the switch itself.
tools/bench_profile_qualify.py is the CLI and the live runner; the rules live in bench_profile_exactness.py (the
conformance receipt), bench_profile_speed.py (the concurrent, solo and warm-turn ones) and bench_profile_guards.py
(the type checks all of them share).

  import bench_profile_verify
  verdict = bench_profile_verify.verify_bundle(meta, receipts, extra)
"""
import sys

from bench_profile_exactness import conformance_check, metadata_check, profile_family
from bench_profile_guards import CHECKS, PUBLISHED, REQUIRED_LEVELS, Verdict, block_of, private_problem, publishable
from bench_profile_speed import concurrent_check, resumed_check, solo_check

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (this is {sys.version.split()[0]}); "
             "run python3.12 tools/bench_profile_qualify.py instead")

SCHEMA = "tf-profile-qualify-v1"
NOTE = ("the family, backend and checkpoint are the receipts' own profile text; nothing here proves them "
        "independently of the producers that wrote them")
HARDWARE = ("hardware: no receipt qualifies a device, checkpoint or switch; --profile fast-exact stays refused "
            "until the maintainers run the arm on the target hardware")


def extra_pairs(extra) -> list:
    """The caller's own findings as (check, message) pairs; one that is not a pair is reported as a producer problem."""
    pairs = []
    for entry in extra or ():
        pair = entry if isinstance(entry, (tuple, list)) and len(entry) == 2 else ("producer", entry)
        if isinstance(pair[0], str) and isinstance(pair[1], str) and pair[1]:
            pairs.append((pair[0], pair[1]))
    return pairs


def public_supplied(meta: dict) -> dict:
    """Only nonblank, bounded public scalar strings from the supplied identity may reach the verdict JSON."""
    out = {}
    for key in ("family", "backend", "checkpoint", "switch"):
        value = meta.get(key)
        valid = isinstance(value, str) and bool(value.strip()) and not private_problem([(key, value)])
        out[key] = value[:PUBLISHED] if valid else None
    return out


def verify_bundle(meta, receipts, extra=()) -> dict:
    """The whole verdict: metadata, exactness, per-cell speed and the coverage this bundle does not measure."""
    meta, receipts, verdict = block_of(meta), block_of(receipts), Verdict()
    metadata_check(meta, verdict)
    conformance_check(meta, receipts.get("stable_conformance"), receipts.get("candidate_conformance"), verdict)
    speeds = concurrent_check(receipts.get("stable_concurrent"), receipts.get("candidate_concurrent"), verdict)
    unmeasured, measured = [], set()
    for check, names, missing in (
            ("solo", ("stable_solo", "candidate_solo"),
             "solo speed: no --stable-solo/--candidate-solo receipts, so only the concurrent cells carry speed "
             "evidence"),
            ("resumed", ("stable_resumed", "candidate_resumed"),
             "resumed timing: no --stable-resumed/--candidate-resumed receipts, so resumed turns are checked for "
             "exact tokens and cache reuse only")):
        if all(receipts.get(name) is None for name in names):
            unmeasured.append(missing)
        else:
            measured.add(check)
            function = solo_check if check == "solo" else resumed_check
            speeds += function(receipts.get(names[0]), receipts.get(names[1]), verdict)
    unmeasured.append(HARDWARE)
    for check, message in extra_pairs(extra):  # what the caller already found wrong: a producer crash or a bad file
        verdict.fail(check, message)
    profile = block_of(block_of(receipts.get("stable_conformance")).get("profile"))
    pair = profile_family(profile)
    # Publishability runs before ``passed`` is read, so an unpublishable profile fails the verdict on its own.
    matched = {
        "family_on_backend": publishable("the conformance receipt's family",
                                         f"{pair[0]} on {pair[1]}" if pair else None, verdict),
        "profile": publishable("the conformance receipt's profile name", profile.get("name"), verdict),
        "checkpoint": publishable("the conformance receipt's checkpoint", profile.get("checkpoint"), verdict),
    }
    return {
        "schema": SCHEMA,
        "passed": not verdict.failures,
        "fast_exact_enabled": False,
        "device_qualified": False,
        "scope": "receipt_verification_only",
        "evidence_scope": "fixture" if meta.get("fixture") else "supplied_receipts",
        "required_levels": list(REQUIRED_LEVELS),
        "metadata": {"supplied": public_supplied(meta), "matched_in_receipts": matched, "note": NOTE},
        "checks": {name: {**verdict.checks.get(name, {"passed": True, "failures": []}),
                          "measured": name not in ("solo", "resumed") or name in measured} for name in CHECKS},
        "failures": verdict.failures,
        "unmeasured": unmeasured,
        "speed_cells": speeds,
    }
