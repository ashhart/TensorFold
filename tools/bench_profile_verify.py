"""What a stable-versus-candidate bundle must prove before one opt-in switch can be called qualified.

The rules are fail-closed: a missing, malformed, vacuous, planted or mismatched receipt is a named failure, full
token digests are required on both sides, and no aggregate may hide a cell that measured slower than stable.
Family, backend and checkpoint identity is what the receipts' own profile text claims; this module records that
distinction rather than proving it, and it never qualifies a device, a checkpoint or the switch itself.
tools/bench_profile_qualify.py is the CLI and the live runner; this module holds the rules it applies.

  import bench_profile_verify
  verdict = bench_profile_verify.verify_bundle(meta, receipts, extra)
"""
from collections import defaultdict
import ipaddress
import math
import re
import sys

from bench_evidence import token_equal

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (this is {sys.version.split()[0]}); "
             "run python3.12 tools/bench_profile_qualify.py instead")

SCHEMA = "tf-profile-qualify-v1"
REQUIRED_LEVELS = (1, 2, 4, 8)  # #1660 names solo, concurrent 1/2/4/8 and resumed, so all four are required
EXACTNESS_GATES = ("drafted == plain", "repeat == first", "concurrent == solo", "resumed == fresh")
BINDING_KEYS = ("name", "family", "checkpoint", "prompts", "conversation", "sampled", "tokens", "seed", "levels",
                "ignore_eos")
RESUMED_BINDING = ("case_id", "model", "prompt_fixture_sha256", "temperature", "seed")
CHECKS = ("metadata", "conformance", "concurrent", "solo", "resumed", "producer")
BACKENDS = ("cuda", "metal", "hip", "xpu", "cpu")
SHA256 = re.compile(r"[0-9a-f]{64}")
HOME_PATH = re.compile(r"(?:/(?:Users|home)/[^/\s]+|/root(?:/|$)|[A-Za-z]:[\\/]Users[\\/][^\\/\s]+)")
IPV4 = re.compile(r"(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])")
FAMILY_ON_BACKEND = re.compile(r"^\s*(\S+)\s+on\s+(\S+)")  # tools/evidence_index.py's "<family> on <backend>"


def number(value) -> bool:
    """Whether a receipt value is a finite number a comparison may use (booleans never are)."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def rate(value) -> bool:
    """Whether a receipt value is a finite positive rate or duration; zero or negative measures nothing."""
    return number(value) and value > 0


def digest(value) -> bool:
    """A full 64-hex SHA-256; a 12-character token_sha prefix or an uppercase digest is not evidence."""
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def words(value) -> bool:
    """A string with a non-space character."""
    return isinstance(value, str) and bool(value.strip())


def count(value):
    """A server-reported nonnegative integer, else None (booleans and floats never count)."""
    return value if type(value) is int and value >= 0 else None


def private_problem(values) -> str | None:
    """Why supplied text cannot be published: a home-directory path or a non-loopback IPv4 address."""
    for name, value in values:
        if HOME_PATH.search(value):
            return f"{name} contains a home-directory path"
        for match in IPV4.finditer(value):
            try:
                address = ipaddress.IPv4Address(match.group(0))
            except ipaddress.AddressValueError:
                continue
            if str(address) != "127.0.0.1":
                return f"{name} contains a non-loopback IPv4 address"
    return None


class Verdict:
    """Named checks, each collecting the reasons it failed; one failure anywhere fails the whole verdict."""

    def __init__(self):
        self.checks: dict[str, dict] = {}
        self.failures: list[str] = []

    def fail(self, check: str, message: str) -> None:
        """Record one reason, under its check and in the flat list the CLI prints."""
        group = self.checks.setdefault(check, {"passed": True, "failures": []})
        group["passed"] = False
        group["failures"].append(message)
        self.failures.append(f"{check}: {message}")


def reply_problem(row, field: str = "sha") -> str | None:
    """Why one reply's evidence is not a complete, counted reply with a full token digest."""
    if not isinstance(row, dict):
        return "not an object"
    if row.get("status", 200) != 200 or row.get("error"):
        return f"status {row.get('status')!r} error {row.get('error')!r}"
    if row.get("complete", True) is not True:
        return f"complete {row.get('complete')!r}"
    if not digest(row.get(field)):
        return f"token_sha256 {row.get(field)!r} is not a full 64-hex digest"
    if not (type(row.get("tokens")) is int and row["tokens"] > 0):
        return f"tokens {row.get('tokens')!r} is not a positive integer"
    return None


def keyed(rows, kind: str, label: str, verdict: Verdict) -> dict | None:
    """One row kind grouped by its key, keeping repeats; None when a row carries no usable key."""
    groups: dict[tuple, list] = defaultdict(list)
    for row in rows:
        key = row.get("key") if isinstance(row, dict) else None
        if not isinstance(key, list) or not key or any(type(part) not in (str, int, bool) for part in key):
            verdict.fail("conformance", f"{label}: {kind} row has no usable key ({key!r})")
            return None
        groups[tuple(key)].append(row)
    return groups


def compare_keys(check: str, label: str, stable: dict, candidate: dict, verdict: Verdict) -> list:
    """The keys both arms cover, after recording every key only one arm covers: that fails closed."""
    for side, mine, other in (("stable", stable, candidate), ("candidate", candidate, stable)):
        only = sorted(set(mine) - set(other), key=repr)
        for key in only[:3]:
            verdict.fail(check, f"{label}: only {side} has {list(key)}")
        if len(only) > 3:
            verdict.fail(check, f"{label}: only {side} has {len(only)} keys")
    return [key for key in sorted(stable, key=repr) if key in candidate]


def compare_rows(check: str, label: str, stable: list, candidate: list, verdict: Verdict,
                 field: str = "sha") -> None:
    """Both arms' replies for one key: valid, the same number of them, and the same full token digests."""
    bad = False
    for arm, rows in (("stable", stable), ("candidate", candidate)):
        for row in rows:
            reason = reply_problem(row, field)
            if reason:
                verdict.fail(check, f"{label}: {arm} {reason}")
                bad = True
    if bad or not stable:
        return
    if len(stable) != len(candidate):
        verdict.fail(check, f"{label}: {len(stable)} stable replies against {len(candidate)} candidate replies")
        return
    left = sorted(row.get(field) for row in stable)
    right = sorted(row.get(field) for row in candidate)
    if left != right:
        verdict.fail(check, f"{label}: token_sha256 {left[0]} != {right[0]}")


def compare_metric(check: str, name: str, metric: str, stable, candidate, verdict: Verdict, cells: list,
                   worse: str = "lower") -> None:
    """One metric of one cell may not regress: a strict per-cell floor leaves no aggregate to hide it."""
    if not rate(stable) or not rate(candidate):
        verdict.fail(check, f"{name}: {metric} stable {stable!r} and candidate {candidate!r} are not both "
                            "finite positive numbers")
        return
    change = (candidate / stable - 1.0) * 100.0
    cells.append({"cell": name, "metric": metric, "stable": stable, "candidate": candidate,
                  "change_pct": round(change, 3)})
    if (candidate < stable) if worse == "lower" else (candidate > stable):
        verdict.fail(check, f"{name}: {metric} {candidate:g} is worse than stable {stable:g} ({change:+.2f}%)")


def profile_family(profile) -> tuple[str, str] | None:
    """The "<family> on <backend>" pair a conformance profile names, when its text follows that convention."""
    match = FAMILY_ON_BACKEND.match(profile.get("family") or "") if isinstance(profile, dict) else None
    return (match.group(1), match.group(2)) if match else None


def metadata_check(meta: dict, verdict: Verdict) -> None:
    """The arm's supplied identity: present, publishable, and about an opt-in switch rather than a profile."""
    named = tuple((f"--{key}", meta.get(key)) for key in ("family", "backend", "checkpoint", "switch"))
    for name, value in named:
        if not words(value):
            verdict.fail("metadata", f"{name} is empty")
    if meta.get("backend") not in BACKENDS:
        verdict.fail("metadata", f"--backend {meta.get('backend')!r} is not one of {', '.join(BACKENDS)}")
    problem = private_problem([(name, value) for name, value in named if isinstance(value, str)])
    if problem:
        verdict.fail("metadata", f"supplied metadata is not publishable: {problem}")
    switch = meta.get("switch") or ""
    if "fast-exact" in switch.lower() or "profile" in switch.lower():
        verdict.fail("metadata", "--switch names a profile; name the opt-in switch it would enable (a TF_* switch "
                                 "or an option), never a profile the project refuses")


def arm_binding(meta: dict, profile: dict, arm: str, verdict: Verdict) -> None:
    """One arm's profile must name the family, backend and checkpoint supplied, and require every level."""
    pair = profile_family(profile)
    if pair is None:
        verdict.fail("conformance", f"{arm}: profile family {profile.get('family')!r} does not read "
                                    "\"<family> on <backend>\", so it cannot be matched to --family and --backend")
    elif pair[0].lower() != meta["family"].strip().lower() or pair[1].lower() != meta["backend"].lower():
        verdict.fail("conformance", f"{arm}: the profile names {pair[0]} on {pair[1]}, not {meta['family']} on "
                                    f"{meta['backend']}")
    claimed = profile.get("checkpoint")
    if not isinstance(claimed, str) or not claimed.strip():
        verdict.fail("conformance", f"{arm}: the profile names no checkpoint")
    elif " ".join(meta["checkpoint"].split()).lower() not in " ".join(claimed.split()).lower():
        verdict.fail("conformance", f"{arm}: the profile checkpoint {claimed[:120]!r} does not name --checkpoint "
                                    f"{meta['checkpoint']!r}")
    levels = profile.get("levels")
    lost = [n for n in REQUIRED_LEVELS if not isinstance(levels, list) or n not in levels]
    if lost:
        verdict.fail("conformance", f"{arm}: profile levels {levels!r} miss {lost}")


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
        verdict.fail("conformance", f"{arm}: the receipt is a planted negative control (plant {doc['plant']!r})")
    if not doc["rows"]:
        verdict.fail("conformance", f"{arm}: the receipt has no reply rows")
        return False
    return True


def gates_check(doc: dict, arm: str, verdict: Verdict) -> None:
    """Every exactness gate must have run and passed; a skipped or missing gate proves nothing."""
    recorded = {gate.get("gate"): gate for gate in doc["gates"] if isinstance(gate, dict)}
    for name in EXACTNESS_GATES:
        gate = recorded.get(name)
        if gate is None:
            verdict.fail("conformance", f"{arm}: no {name!r} gate record")
        elif gate.get("skipped"):
            verdict.fail("conformance", f"{arm}: {name!r} was skipped ({gate.get('line') or gate.get('counts')})")
        elif gate.get("passed") is not True:
            verdict.fail("conformance", f"{arm}: {name!r} did not pass ({gate.get('line') or gate.get('counts')})")


def exactness_rows(doc: dict, arm: str, verdict: Verdict) -> dict:
    """This arm's solo, concurrent, mixed, overlap, fresh and resumed rows, grouped by their keys."""
    rows = [row for row in doc["rows"] if isinstance(row, dict)]
    kinds = {}
    for kind in ("solo", "fresh", "resumed", *[f"concurrent{n}" for n in REQUIRED_LEVELS]):
        groups = keyed([row for row in rows if row.get("kind") == kind], kind, arm, verdict)
        if not groups:
            verdict.fail("conformance", f"{arm}: no {kind} rows")
        kinds[kind] = groups
    mixed = [row for row in rows if row.get("kind") == "mixed"]
    kinds["mixed"] = keyed(mixed, "mixed", arm, verdict) if mixed else None
    peaks = [peak for row in rows if row.get("kind") == "overlap" for peak in (row.get("peaks") or [])]
    if not peaks:
        verdict.fail("conformance", f"{arm}: no overlap row with GET /v1/load peaks")
    elif any(type(peak) is not int or peak < 2 for peak in peaks):
        verdict.fail("conformance", f"{arm}: overlap peaks {peaks} never show two requests open at once")
    return kinds


def cache_check(arm: str, kinds: dict, verdict: Verdict) -> None:
    """A fresh turn reports no cached tokens, every later resumed turn some, and each turn pairs up."""
    fresh, resumed = kinds["fresh"] or {}, kinds["resumed"] or {}
    for key, rows in fresh.items():
        for row in rows:
            if count(row.get("cached")) != 0:
                verdict.fail("conformance", f"{arm}: fresh turn {list(key)} reports cached {row.get('cached')!r}, "
                                            "so it did not run cold")
    for key in resumed:
        if type(key[-1]) is not int or (key[-1] == 0 and key not in fresh):
            verdict.fail("conformance", f"{arm}: resumed turn {list(key)} has no first turn to pair with")
        elif key[-1] > 0 and any(not (count(row.get("cached")) or 0) for row in resumed[key]):
            verdict.fail("conformance", f"{arm}: resumed turn {list(key)} reports cached "
                                        f"{[row.get('cached') for row in resumed[key]]!r}, so it reused no prompt")
    if not [key for key in resumed if type(key[-1]) is int and key[-1] > 0]:
        verdict.fail("conformance", f"{arm}: no resumed turn after the first, so resumption is unproven")
    for key, rows in resumed.items():
        if key in fresh:
            compare_rows("conformance", f"{arm} fresh/resumed {list(key)}", fresh[key], rows, verdict)


def conformance_check(meta: dict, stable, candidate, verdict: Verdict) -> None:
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
            verdict.fail("conformance", f"profile {key!r} differs between the arms, so they measured different "
                                        "workloads")
    for arm, doc in docs.items():
        arm_binding(meta, doc["profile"], arm, verdict)
        gates_check(doc, arm, verdict)
    kinds = {arm: exactness_rows(doc, arm, verdict) for arm, doc in docs.items()}
    for arm in docs:
        cache_check(arm, kinds[arm], verdict)
    for kind in ("solo", "fresh", "resumed", *[f"concurrent{n}" for n in REQUIRED_LEVELS], "mixed"):
        left, right = kinds["stable"].get(kind), kinds["candidate"].get(kind)
        if left is None and right is None:
            continue
        if left is None or right is None:
            verdict.fail("conformance", f"only one arm carries {kind} rows")
            continue
        for key in compare_keys("conformance", kind, left, right, verdict):
            compare_rows("conformance", f"{kind} {list(key)}", left[key], right[key], verdict)


def cell_key(cell) -> tuple | None:
    """A concurrent receipt cell's identity: prompt, temperature, streams and thinking mode."""
    if not isinstance(cell, dict):
        return None
    prompt, temperature, streams = cell.get("prompt"), cell.get("temperature"), cell.get("streams")
    thinking = cell.get("thinking")
    if not words(prompt) or not number(temperature) or type(streams) is not int or streams < 1:
        return None
    return None if thinking is not None and not isinstance(thinking, str) else (prompt, temperature, streams, thinking)


def concurrent_cells(doc, arm: str, verdict: Verdict) -> dict | None:
    """A bench_concurrent receipt's cells by key; the receipt must carry the workload it measured."""
    if not isinstance(doc, dict):
        verdict.fail("concurrent", f"{arm}: the receipt is not a JSON object")
        return None
    if not isinstance(doc.get("cells"), list) or not doc["cells"]:
        verdict.fail("concurrent", f"{arm}: the receipt has no cells")
        return None
    if not (type(doc.get("tokens")) is int and doc["tokens"] > 0):
        verdict.fail("concurrent", f"{arm}: receipt tokens {doc.get('tokens')!r} is not a positive integer")
    if type(doc.get("mixed")) is not bool:
        verdict.fail("concurrent", f"{arm}: receipt mixed {doc.get('mixed')!r} is not a boolean")
    cells: dict[tuple, dict] = {}
    for cell in doc["cells"]:
        key = cell_key(cell)
        if key is None:
            verdict.fail("concurrent", f"{arm}: a cell has no prompt, temperature or stream count")
            return None
        if key in cells:
            verdict.fail("concurrent", f"{arm}: cell {list(key)} appears twice")
            return None
        cells[key] = cell
    return cells


def cell_check(cell: dict, key: tuple, arm: str, verdict: Verdict) -> list:
    """Every streamed reply of every repetition: measured, complete, hashed and overlapped with another stream."""
    name = f"{arm} cell {list(key)}"
    for field in ("failed", "unmeasured"):
        if cell.get(field) != 0:
            verdict.fail("concurrent", f"{name}: {field} {cell.get(field)!r}, so the cell is not fully measured")
    if cell.get("timing_valid") is not True:
        verdict.fail("concurrent", f"{name}: timing_valid {cell.get('timing_valid')!r}")
    for part in ("alone", "serial"):
        block = cell.get(part)
        if block is None and part == "serial":
            continue
        if not isinstance(block, dict):
            verdict.fail("concurrent", f"{name}: no {part} check, so no reply was compared with its own run")
            continue
        if [field for field in ("unequal", "failed") if block.get(field) != 0] \
                or not (type(block.get("equal")) is int and block["equal"] > 0):
            verdict.fail("concurrent", f"{name}: {part} {block!r} compared no reply as equal")
        elif "vacuous" in block and (part == "serial" or key[2] >= 2):
            verdict.fail("concurrent", f"{name}: {part} checks are vacuous ({block['vacuous']})")
    reps = cell.get("reps")
    if not isinstance(reps, list) or not reps:
        verdict.fail("concurrent", f"{name}: no repetitions")
        return []
    out = []
    for index, rep in enumerate(reps):
        rows = rep.get("evidence") if isinstance(rep, dict) else None
        if not isinstance(rows, list) or len(rows) != key[2]:
            verdict.fail("concurrent", f"{name} rep {index}: {len(rows) if isinstance(rows, list) else 'no'} "
                                        f"evidence rows for {key[2]} streams")
            continue
        for stream, row in enumerate(rows):
            reason = reply_problem(row, "token_sha256")
            if reason:
                verdict.fail("concurrent", f"{name} rep {index} stream {stream}: {reason}")
        if key[2] >= 2 and rep.get("overlapped") is not True:
            verdict.fail("concurrent", f"{name} rep {index}: the streams never decoded at once (overlapped "
                                        f"{rep.get('overlapped')!r})")
        out.append(rows)
    return out


def compare_evidence(stable: list, candidate: list, key: tuple, verdict: Verdict) -> None:
    """The same repetition and stream must produce the same token ids in both arms."""
    name = f"cell {list(key)}"
    if len(stable) != len(candidate):
        verdict.fail("concurrent", f"{name}: {len(stable)} stable repetitions against {len(candidate)} candidate")
        return
    for index, (left, right) in enumerate(zip(stable, candidate)):
        for stream, (a, b) in enumerate(zip(left, right)):
            if token_equal(a, b) is not True:
                verdict.fail("concurrent", f"{name} rep {index} stream {stream}: token_sha256 "
                                            f"{a.get('token_sha256')!r} != {b.get('token_sha256')!r}")


def compare_references(stable: list, candidate: list, key: tuple, verdict: Verdict) -> None:
    """Each repetition's own solo and plain reference replies must match across the arms too."""
    for index, (left, right) in enumerate(zip(stable, candidate)):
        if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
            continue
        for request, (a, b) in enumerate(zip(left, right)):
            for part in ("alone", "serial"):
                one, other = (a or {}).get(part), (b or {}).get(part)
                if one and other and token_equal(one, other) is not True:
                    verdict.fail("concurrent", f"cell {list(key)} rep {index} request {request} {part}: token_sha256 "
                                                f"{one.get('token_sha256')!r} != {other.get('token_sha256')!r}")


def concurrent_check(stable, candidate, verdict: Verdict) -> list:
    """Both arms: the same cells, measured and overlapped, equal tokens, and no cell slower than stable."""
    arms = {}
    for arm, doc in (("stable", stable), ("candidate", candidate)):
        if doc is None:
            verdict.fail("concurrent", f"{arm}: no concurrent receipt was supplied or produced")
            return []
        cells = concurrent_cells(doc, arm, verdict)
        if cells is None:
            return []
        arms[arm] = (doc, cells)
    (stable_doc, stable_cells), (candidate_doc, candidate_cells) = arms["stable"], arms["candidate"]
    for field in ("tokens", "mixed", "prompts"):
        if (field != "prompts" or "prompts" in stable_doc or "prompts" in candidate_doc) \
                and stable_doc.get(field) != candidate_doc.get(field):
            verdict.fail("concurrent", f"receipt {field!r} differs between the arms ({stable_doc.get(field)!r} "
                                        f"against {candidate_doc.get(field)!r})")
    levels = {key[2] for key in stable_cells}
    lost = [n for n in REQUIRED_LEVELS if n not in levels]
    if lost:
        verdict.fail("concurrent", f"stable cells cover {sorted(levels)} and miss levels {lost}")
    speeds: list = []
    for key in compare_keys("concurrent", "cell", stable_cells, candidate_cells, verdict):
        left, right = stable_cells[key], candidate_cells[key]
        name = f"cell {list(key)}"
        compare_evidence(cell_check(left, key, "stable", verdict), cell_check(right, key, "candidate", verdict),
                         key, verdict)
        compare_references([rep.get("comparisons") for rep in left.get("reps") or [] if isinstance(rep, dict)],
                           [rep.get("comparisons") for rep in right.get("reps") or [] if isinstance(rep, dict)],
                           key, verdict)
        for metric in ("aggregate_tps", "per_stream_tps"):
            compare_metric("concurrent", name, metric, left.get(metric), right.get(metric), verdict, speeds)
        left_request, right_request = left.get("request") or {}, right.get("request") or {}
        if "decode_tps" in left_request or "decode_tps" in right_request:
            compare_metric("concurrent", name, "request.decode_tps", left_request.get("decode_tps"),
                           right_request.get("decode_tps"), verdict, speeds)
    return speeds


def solo_check(stable, candidate, verdict: Verdict) -> list:
    """Optional single-stream receipts: the same rows, equal tokens, and no row slower than stable."""
    if stable is None or candidate is None:
        verdict.fail("solo", "only one arm carries a solo receipt; pass both or none")
        return []
    cells: dict[str, dict] = {}
    for arm, doc in (("stable", stable), ("candidate", candidate)):
        if not isinstance(doc, list) or not doc:
            verdict.fail("solo", f"{arm}: the receipt is not a non-empty JSON list of rows")
            return []
        cells[arm] = {}
        for row in doc:
            if not isinstance(row, dict) or not words(row.get("prompt")) or not number(row.get("temperature")):
                verdict.fail("solo", f"{arm}: a row has no prompt or temperature")
                return []
            key = (row["prompt"], row["temperature"], row.get("tokens"), row.get("thinking"))
            if key in cells[arm]:
                verdict.fail("solo", f"{arm}: row {list(key)} appears twice")
                return []
            cells[arm][key] = row
    speeds: list = []
    for key in compare_keys("solo", "row", cells["stable"], cells["candidate"], verdict):
        name = f"row {list(key)}"
        evidence = {arm: cells[arm][key].get("evidence") for arm in ("stable", "candidate")}
        for arm, rows in evidence.items():
            if not isinstance(rows, list) or not rows:
                verdict.fail("solo", f"{name}: {arm} has no evidence rows")
        if not all(isinstance(rows, list) and rows for rows in evidence.values()):
            continue
        compare_rows("solo", name, evidence["stable"], evidence["candidate"], verdict, "token_sha256")
        compare_metric("solo", name, "decode_tps_median", cells["stable"][key].get("decode_tps_median"),
                       cells["candidate"][key].get("decode_tps_median"), verdict, speeds)
    return speeds


def resumed_check(stable, candidate, verdict: Verdict) -> list:
    """Optional warm-pass receipts: the same case, equal tokens on both turns, no slower continuation."""
    if stable is None or candidate is None:
        verdict.fail("resumed", "only one arm carries a resumed receipt; pass both or none")
        return []
    turns: dict[str, dict] = {}
    for arm, doc in (("stable", stable), ("candidate", candidate)):
        if not isinstance(doc, dict):
            verdict.fail("resumed", f"{arm}: the receipt is not a JSON object")
            return []
        if doc.get("qualified") is not True:
            failed = [name for name, value in (doc.get("assertions") or {}).items() if value is not True]
            verdict.fail("resumed", f"{arm}: the receipt is not qualified ({', '.join(failed) or 'no assertions'})")
        if doc.get("phase") == "cold":
            verdict.fail("resumed", f"{arm}: --phase cold runs no warm pass, so it has no resumed turn")
        elif not words(doc.get("phase")):
            verdict.fail("resumed", f"{arm}: the receipt names no phase")
        parts = {name: doc.get(name) for name in ("first_turn", "continuation")}
        for name, part in parts.items():
            if not isinstance(part, dict) or part.get("complete") is not True:
                verdict.fail("resumed", f"{arm}: the {name} is not complete")
                return []
            if not digest(part.get("token_sha256")):
                verdict.fail("resumed", f"{arm}: the {name}'s token_sha256 {part.get('token_sha256')!r} is not a "
                                        "full 64-hex digest")
            if not (type(part.get("completion_tokens")) is int and part["completion_tokens"] > 0):
                verdict.fail("resumed", f"{arm}: the {name} reports completion_tokens "
                                        f"{part.get('completion_tokens')!r}")
        if count(parts["first_turn"].get("cached_tokens")) != 0:
            verdict.fail("resumed", f"{arm}: the first turn reports cached "
                                    f"{parts['first_turn'].get('cached_tokens')!r}, so it did not run cold")
        cached = count(parts["continuation"].get("cached_tokens"))
        if cached is None or cached < 1:
            verdict.fail("resumed", f"{arm}: the continuation reports cached "
                                    f"{parts['continuation'].get('cached_tokens')!r}, so it reused no prompt")
        turns[arm] = {name: part for name, part in parts.items() if isinstance(part, dict)}
    for key in RESUMED_BINDING:
        if stable.get(key) != candidate.get(key) or stable.get(key) in (None, ""):
            verdict.fail("resumed", f"receipt {key!r} differs between the arms ({stable.get(key)!r} against "
                                    f"{candidate.get(key)!r})")
    for name in ("first_turn", "continuation"):
        one, other = turns["stable"].get(name, {}), turns["candidate"].get(name, {})
        if token_equal(one, other) is not True:
            verdict.fail("resumed", f"{name}: token_sha256 {one.get('token_sha256')!r} != "
                                    f"{other.get('token_sha256')!r}")
    speeds: list = []
    for metric in ("client_end_to_end_seconds", "client_ttft_seconds"):
        compare_metric("resumed", "continuation", metric, turns["stable"].get("continuation", {}).get(metric),
                       turns["candidate"].get("continuation", {}).get(metric), verdict, speeds, worse="higher")
    return speeds


def verify_bundle(meta: dict, receipts: dict, extra=()) -> dict:
    """The whole verdict: metadata, exactness, per-cell speed and the coverage this bundle does not measure."""
    verdict = Verdict()
    metadata_check(meta, verdict)
    conformance_check(meta, receipts.get("stable_conformance"), receipts.get("candidate_conformance"), verdict)
    speeds = concurrent_check(receipts.get("stable_concurrent"), receipts.get("candidate_concurrent"), verdict)
    unmeasured = []
    measured = set()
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
            speeds += function(receipts[names[0]], receipts[names[1]], verdict)
    unmeasured.append("hardware: no receipt qualifies a device, checkpoint or switch; --profile fast-exact stays "
                      "refused until the maintainers run the arm on the target hardware")
    for check, message in extra:  # what the caller already found wrong: a producer crash or an unreadable file
        verdict.fail(check, message)
    profile = (receipts.get("stable_conformance") or {}).get("profile") or {}
    pair = profile_family(profile)
    return {
        "schema": SCHEMA,
        "passed": not verdict.failures,
        "fast_exact_enabled": False,
        "device_qualified": False,
        "scope": "receipt_verification_only",
        "evidence_scope": "fixture" if meta.get("fixture") else "supplied_receipts",
        "required_levels": list(REQUIRED_LEVELS),
        "metadata": {"supplied": {key: meta.get(key) for key in ("family", "backend", "checkpoint", "switch")},
                     "matched_in_receipts": {
                         "family_on_backend": f"{pair[0]} on {pair[1]}" if pair else None,
                         "profile": profile.get("name"),
                         "checkpoint": (profile.get("checkpoint") or "")[:160] or None},
                     "note": "the family, backend and checkpoint are the receipts' own profile text; nothing here "
                             "proves them independently of the producers that wrote them"},
        "checks": {name: {**verdict.checks.get(name, {"passed": True, "failures": []}),
                          "measured": name not in ("solo", "resumed") or name in measured} for name in CHECKS},
        "failures": verdict.failures,
        "unmeasured": unmeasured,
        "speed_cells": speeds,
    }
