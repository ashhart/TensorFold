"""What a conformance.py receipt must prove: the arm's identity, every exactness gate, and the rows behind them.

A receipt's gate records and its reply rows are checked separately, because a tampered receipt can write
``passed: true`` over rows that disagree. Every key one arm covers must be covered by the other, every reply needs
its own HTTP status and a full digest, a batched reply must carry the solo reply's digest and a drafted reply the
plain one's. Standard library only; the shared guards live in tools/bench_profile_guards.py.
"""
from collections import defaultdict
import re

from bench_profile_guards import (BACKENDS, REQUIRED_LEVELS, Verdict, compare_keys, compare_rows, count, described,
                                  private_problem, redacted, words)
import perf_receipt_server as exact_guard

EXACTNESS_GATES = ("drafted == plain", "repeat == first", "concurrent == solo", "resumed == fresh")
BINDING_KEYS = ("name", "family", "checkpoint", "prompts", "conversation", "sampled", "tokens", "seed", "levels",
                "ignore_eos")
FAMILY_ON_BACKEND = re.compile(r"^\s*(\S+)\s+on\s+(\S.*)$")  # tools/evidence_index.py's "<family> on <backend>"
BACKEND_ALIASES = {"nvidia": "cuda", "mps": "metal", "apple": "metal", "rocm": "hip", "amd": "hip", "intel": "xpu",
                   "oneapi": "xpu"}


def backend_word(text: str) -> str | None:
    """The backend a profile's text names: canonical names win over vendor names ("Intel CPU" is cpu, not xpu)."""
    tokens = [word.lower() for word in re.findall(r"[A-Za-z]+", text)]
    for token in tokens:
        if token in BACKENDS:
            return token
    for token in tokens:
        found = BACKEND_ALIASES.get(token)
        if found:
            return found
    return None


def profile_family(profile) -> tuple[str, str] | None:
    """The "<family> on <backend>" pair a conformance profile names, the backend normalized to a known device."""
    family = profile.get("family") if isinstance(profile, dict) else None
    match = FAMILY_ON_BACKEND.match(family) if isinstance(family, str) else None
    if match is None:
        return None
    named = match.group(2).strip()
    return match.group(1), backend_word(named) or named.split()[0]


def has_level(levels, level: int) -> bool:
    """Whether a profile's levels list holds this level as an integer (``True`` is never level 1)."""
    return isinstance(levels, list) and any(type(value) is int and value == level for value in levels)


def supplied_value(meta, key: str):
    """One supplied metadata field exactly as given, for a message about a value that is not text at all."""
    return meta.get(key) if isinstance(meta, dict) else None


def supplied(meta, key: str) -> str:
    """One supplied metadata field as text; an empty string when the caller gave nothing to match."""
    value = supplied_value(meta, key)
    return value if isinstance(value, str) else ""


def metadata_check(meta, verdict: Verdict) -> None:
    """The arm's supplied identity: present, publishable, and about an opt-in switch rather than a profile."""
    named = tuple((f"--{key}", supplied_value(meta, key)) for key in ("family", "backend", "checkpoint", "switch"))
    for name, value in named:
        if not words(value):
            verdict.fail("metadata", f"{name} is empty")
    backend = supplied_value(meta, "backend")
    if backend not in BACKENDS:
        verdict.fail("metadata", f"--backend {described(backend)} is not one of {', '.join(BACKENDS)}")
    problem = private_problem([(name, value) for name, value in named if isinstance(value, str)])
    if problem:
        verdict.fail("metadata", f"supplied metadata is not publishable: {problem}")
    switch = supplied(meta, "switch")
    if "fast-exact" in switch.lower() or "profile" in switch.lower():
        verdict.fail("metadata", "--switch names a profile; name the opt-in switch it would enable (a TF_* switch "
                                 "or an option), never a profile the project refuses")
    try:
        exact_guard.reject_non_exact_switch(switch)
    except ValueError as err:
        verdict.fail("metadata", f"--switch {err}")


def arm_binding(meta, profile, arm: str, verdict: Verdict) -> None:
    """One arm's profile must name the family, backend and checkpoint supplied, and require every level."""
    family = profile.get("family")
    pair = profile_family(profile)
    if pair is None:
        verdict.fail("conformance", f"{arm}: profile family {described(family)} does not read "
                                    "\"<family> on <backend>\", so it cannot be matched to --family and --backend")
    elif pair[0].lower() != supplied(meta, "family").strip().lower() \
            or pair[1].lower() != supplied(meta, "backend").lower():
        verdict.fail("conformance", f"{arm}: the profile names {redacted(pair[0])} on {redacted(pair[1])}, not "
                                    f"{redacted(supplied(meta, 'family'))} on {redacted(supplied(meta, 'backend'))}")
    claimed = profile.get("checkpoint")
    if not isinstance(claimed, str) or not claimed.strip():
        verdict.fail("conformance", f"{arm}: the profile names no checkpoint")
    elif " ".join(supplied(meta, "checkpoint").split()).lower() not in " ".join(claimed.split()).lower():
        verdict.fail("conformance", f"{arm}: the profile checkpoint {described(claimed)} does not name "
                                    f"--checkpoint {described(supplied(meta, 'checkpoint'))}")
    levels = profile.get("levels")
    lost = [level for level in REQUIRED_LEVELS if not has_level(levels, level)]
    if lost:
        verdict.fail("conformance", f"{arm}: profile levels {described(levels)} miss {lost}")
    try:
        exact_guard.reject_non_exact_args(profile.get("serve", []))
        exact_guard.reject_non_exact_env(profile.get("fresh_env", {}))
    except ValueError as err:
        verdict.fail("conformance", f"{arm}: profile {err}")


def conformance_shape(doc, arm: str, verdict: Verdict) -> bool:
    """A conformance receipt is this producer's JSON with a profile, its gate records and its reply rows."""
    if not isinstance(doc, dict):
        verdict.fail("conformance", f"{arm}: the receipt is not a JSON object")
        return False
    for field, kind in (("profile", dict), ("gates", list), ("rows", list)):
        if not isinstance(doc.get(field), kind):
            verdict.fail("conformance", f"{arm}: the receipt has no {field}")
            return False
    if doc.get("plant") is not None:
        verdict.fail("conformance", f"{arm}: the receipt is a planted negative control (plant {described(doc['plant'])})")
    if not doc["rows"]:
        verdict.fail("conformance", f"{arm}: the receipt has no reply rows")
        return False
    return True


def gates_check(doc: dict, arm: str, verdict: Verdict) -> None:
    """Every exactness gate must have run and passed; a skipped or missing gate proves nothing."""
    recorded = {}
    for gate in doc["gates"]:
        if not isinstance(gate, dict) or not isinstance(gate.get("gate"), str):
            verdict.fail("conformance", f"{arm}: a gate record is not an object with a string gate name")
            continue
        name = gate["gate"]
        if name in recorded:
            verdict.fail("conformance", f"{arm}: duplicate {described(name)} gate record")
            continue
        recorded[name] = gate
    for name in EXACTNESS_GATES:
        gate = recorded.get(name)
        if gate is None:
            verdict.fail("conformance", f"{arm}: no {described(name)} gate record")
        elif gate.get("skipped"):
            verdict.fail("conformance", f"{arm}: {described(name)} was skipped ({described(gate.get('line') or gate.get('counts'))})")
        elif gate.get("passed") is not True:
            verdict.fail("conformance", f"{arm}: {described(name)} did not pass ({described(gate.get('line') or gate.get('counts'))})")


def keyed(rows, kind: str, label: str, verdict: Verdict) -> dict | None:
    """One row kind grouped by its key, keeping repeats; None when a row carries no usable key."""
    groups: dict[tuple, list] = defaultdict(list)
    seen_types: dict[tuple, tuple[type, ...]] = {}
    for row in rows:
        key = row.get("key") if isinstance(row, dict) else None
        if not isinstance(key, list) or not key or any(type(part) not in (str, int, bool) for part in key):
            verdict.fail("conformance", f"{label}: {kind} row has no usable key ({described(key)})")
            return None
        tuple_key = tuple(key)
        part_types = tuple(type(part) for part in key)
        if tuple_key in seen_types and seen_types[tuple_key] != part_types:
            verdict.fail("conformance", f"{label}: {kind} key {list(key)} collides across int and bool types")
            return None
        seen_types[tuple_key] = part_types
        groups[tuple_key].append(row)
    return groups


def exactness_rows(doc: dict, arm: str, verdict: Verdict) -> dict:
    """This arm's solo, concurrent, mixed, fresh and resumed rows grouped by key, plus its overlap peaks."""
    if any(not isinstance(row, dict) for row in doc["rows"]):
        verdict.fail("conformance", f"{arm}: a reply row is not an object")
    rows = [row for row in doc["rows"] if isinstance(row, dict)]
    kinds = {}
    for kind in ("solo", "fresh", "resumed", "mixed", *[f"concurrent{n}" for n in REQUIRED_LEVELS]):
        groups = keyed([row for row in rows if row.get("kind") == kind], kind, arm, verdict)
        if not groups:
            verdict.fail("conformance", f"{arm}: no {kind} rows")
        kinds[kind] = groups
    peaks = []
    for row in (row for row in rows if row.get("kind") == "overlap"):
        found = row.get("peaks")
        if not isinstance(found, list):
            verdict.fail("conformance", f"{arm}: the overlap row's peaks {described(found)} is not a list")
            continue
        peaks += found
    if not peaks:
        verdict.fail("conformance", f"{arm}: no overlap row with GET /v1/load peaks")
    elif any(type(peak) is not int or peak < 2 for peak in peaks):
        verdict.fail("conformance", f"{arm}: overlap peaks {described(peaks)} never show two requests open at once")
    return kinds


def cache_check(arm: str, kinds: dict, verdict: Verdict) -> None:
    """A fresh turn reports no cached tokens, every later resumed turn some, and every turn pairs up."""
    fresh, resumed = kinds["fresh"] or {}, kinds["resumed"] or {}
    for key, rows in fresh.items():
        for row in rows:
            if count(row.get("cached")) != 0:
                verdict.fail("conformance", f"{arm}: fresh turn {list(key)} reports cached {described(row.get('cached'))}, "
                                            "so it did not run cold")
    for side_keys in (fresh, resumed):
        for key in sorted(side_keys, key=repr):
            if type(key[-1]) is not int or key[-1] < 0:
                verdict.fail("conformance", f"{arm}: turn {list(key)} has no nonnegative turn index")
    unpaired = sorted(set(fresh) ^ set(resumed), key=repr)
    for key in unpaired[:3]:
        side = "fresh" if key in fresh else "resumed"
        verdict.fail("conformance", f"{arm}: turn {list(key)} is {side} only, so it has no counterpart to pair with")
    if len(unpaired) > 3:
        verdict.fail("conformance", f"{arm}: {len(unpaired)} turns are unpaired")
    for key, rows in resumed.items():
        if key not in fresh or type(key[-1]) is not int:
            continue
        if key[-1] > 0 and any(not (count(row.get("cached")) or 0) for row in rows):
            verdict.fail("conformance", f"{arm}: resumed turn {list(key)} reports cached "
                                        f"{described([row.get('cached') for row in rows])}, so it reused no prompt")
        compare_rows("conformance", f"{arm} fresh/resumed {list(key)}", fresh[key], rows, verdict)
    later = [key for key in resumed if type(key[-1]) is int and key[-1] > 0]
    for mode in sorted({key[:-1] for key in fresh}, key=repr):
        if not any(key[:-1] == mode for key in later):
            verdict.fail("conformance", f"{arm}: mode {list(mode)} has no resumed turn after the first")
    if not later:
        verdict.fail("conformance", f"{arm}: no resumed turn after the first, so resumption is unproven")


def rows_check(arm: str, kinds: dict, verdict: Verdict) -> None:
    """One arm's rows, not its gate records: a batched reply carries the solo digest, a drafted one the plain's.

    conformance.py pairs every concurrent row with the solo request of the same key and every drafted solo reply with
    its plain twin, so the pairing is repeated here: a gate record that says ``passed: true`` over rows that disagree
    is not exactness.
    """
    solo = kinds["solo"] or {}
    for key, rows in solo.items():
        if len(rows) > 1 and any(row.get("sha") != rows[0].get("sha") for row in rows if isinstance(row, dict)):
            verdict.fail("conformance", f"{arm}: solo {list(key)} carries conflicting digests across its rows")
    for kind in ("mixed", *[f"concurrent{n}" for n in REQUIRED_LEVELS]):
        for key, rows in (kinds[kind] or {}).items():
            twins = solo.get(key)
            if twins is None:
                verdict.fail("conformance", f"{arm}: {kind} {list(key)} has no solo row, so its reply is unverified")
                continue
            if not isinstance(twins[0], dict):
                continue  # the reply check already named the row
            for row in rows:
                if isinstance(row, dict) and row.get("sha") != twins[0].get("sha"):
                    verdict.fail("conformance", f"{arm}: {kind} {list(key)} answers {described(row.get('sha'))} where the "
                                                f"solo row answers {described(twins[0].get('sha'))}")
    drafts: dict[bool, dict] = {True: {}, False: {}}
    bad_flag = False
    for key, rows in solo.items():
        if len(key) < 2 or type(key[-1]) is not bool:
            verdict.fail("conformance", f"{arm}: solo {list(key)} has no boolean draft flag")
            bad_flag = True
            continue
        drafts[key[-1]][key[:-1]] = rows
    if bad_flag:
        return
    if not drafts[True] or not drafts[False]:
        verdict.fail("conformance", f"{arm}: no solo row carries both a drafted and a plain reply, so the drafted "
                                    "gate certifies nothing")
        return
    for name in sorted(set(drafts[False]) - set(drafts[True]), key=repr):
        verdict.fail("conformance", f"{arm}: the plain solo row {list(name)} has no drafted twin")
    for name, rows in drafts[True].items():
        twin = drafts[False].get(name)
        if twin is None:
            verdict.fail("conformance", f"{arm}: the drafted solo row {list(name)} has no plain twin")
            continue
        if not isinstance(twin[0], dict):
            continue
        for row in rows:
            if isinstance(row, dict) and row.get("sha") != twin[0].get("sha"):
                verdict.fail("conformance", f"{arm}: drafted solo {list(name)} answers {described(row.get('sha'))} where the "
                                            f"plain reply answers {described(twin[0].get('sha'))}, so drafting changed the "
                                            "tokens")


def compare_kinds(kind: str, kinds: dict, verdict: Verdict) -> None:
    """One row kind across the arms: the same keys, and the same full digests for every reply of each key."""
    left, right = kinds["stable"].get(kind), kinds["candidate"].get(kind)
    if left is None and right is None:
        return
    if left is None or right is None:
        verdict.fail("conformance", f"only one arm carries {kind} rows")
        return
    for key in compare_keys("conformance", kind, left, right, verdict):
        compare_rows("conformance", f"{kind} {list(key)}", left[key], right[key], verdict)


def conformance_check(meta, stable, candidate, verdict: Verdict) -> None:
    """Both arms: the same profile identity, all four exactness gates, equal replies for every request."""
    docs = {}
    for arm, doc in (("stable", stable), ("candidate", candidate)):
        if doc is None:
            verdict.fail("conformance", f"{arm}: no conformance receipt was supplied or produced")
            return
        if not conformance_shape(doc, arm, verdict):
            return
        docs[arm] = doc
    for key in BINDING_KEYS:
        if docs["stable"]["profile"].get(key) != docs["candidate"]["profile"].get(key):
            verdict.fail("conformance", f"profile {described(key)} differs between the arms, so they measured different "
                                        "workloads")
    for arm, doc in docs.items():
        arm_binding(meta, doc["profile"], arm, verdict)
        gates_check(doc, arm, verdict)
    kinds = {arm: exactness_rows(doc, arm, verdict) for arm, doc in docs.items()}
    for arm in docs:
        cache_check(arm, kinds[arm], verdict)
        rows_check(arm, kinds[arm], verdict)
    for kind in ("solo", "fresh", "resumed", "mixed", *[f"concurrent{n}" for n in REQUIRED_LEVELS]):
        compare_kinds(kind, kinds, verdict)
