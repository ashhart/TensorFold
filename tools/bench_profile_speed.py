"""What the speed and warm-turn receipts must prove: measured cells, equal tokens in order, no slower cell.

tools/bench_concurrent.py's receipt is checked cell by cell: every repetition and stream is measured, complete and
hashed, its own solo (``alone``) and plain (``serial``) reference replies match across the arms, and no metric of any
cell may regress. tools/bench_openai.py's single-stream receipt and tools/bench_warm_turns.py's warm pass are
optional, and are checked the same way. Standard library only; the shared guards live in bench_profile_guards.py.
"""
import math

from bench_evidence import token_equal
from bench_profile_guards import (REQUIRED_LEVELS, Verdict, block_of, compare_in_order, compare_keys, count,
                                  described, digest, number, rate, redacted, reply_problem, sha_of, words)

RESUMED_BINDING = ("case_id", "model", "prompt_fixture_sha256", "temperature", "phase", "seed")
RESUMED_PHASES = ("ready", "yield")  # tools/bench_warm_turns.py --phase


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
        verdict.fail("concurrent", f"{arm}: receipt tokens {described(doc.get('tokens'))} is not a positive integer")
    if type(doc.get("mixed")) is not bool:
        verdict.fail("concurrent", f"{arm}: receipt mixed {described(doc.get('mixed'))} is not a boolean")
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
    """Every streamed reply of every repetition: measured, complete, hashed and overlapped with another stream.

    Only a repetition whose every reply row passed comes back, so a malformed row is a named failure and never
    reaches ``token_equal``.
    """
    name = f"{arm} cell {list(key)}"
    for field in ("failed", "unmeasured"):
        if count(cell.get(field)) != 0:
            verdict.fail("concurrent", f"{name}: {field} {described(cell.get(field))}, so the cell is not fully measured")
    if cell.get("timing_valid") is not True:
        verdict.fail("concurrent", f"{name}: timing_valid {described(cell.get('timing_valid'))}")
    if cell.get("request") is not None and not isinstance(cell.get("request"), dict):
        verdict.fail("concurrent", f"{name}: request {described(cell.get('request'))} is not an object")
    for part in ("alone", "serial"):
        block = cell.get(part)
        if block is None and part == "serial":
            continue
        if not isinstance(block, dict):
            verdict.fail("concurrent", f"{name}: no {part} check, so no reply was compared with its own run")
            continue
        if [field for field in ("unequal", "failed") if count(block.get(field)) != 0] \
                or not (type(block.get("equal")) is int and block["equal"] > 0):
            verdict.fail("concurrent", f"{name}: {part} {described(block)} compared no reply as equal")
        elif "vacuous" in block and (part == "serial" or key[2] >= 2):
            verdict.fail("concurrent", f"{name}: {part} checks are vacuous ({described(block['vacuous'])})")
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
        reasons = [(stream, reason) for stream, row in enumerate(rows)
                   if (reason := reply_problem(row, "token_sha256"))]
        for stream, reason in reasons:
            verdict.fail("concurrent", f"{name} rep {index} stream {stream}: {reason}")
        if key[2] >= 2 and rep.get("overlapped") is not True:
            verdict.fail("concurrent", f"{name} rep {index}: the streams never decoded at once (overlapped "
                                        f"{described(rep.get('overlapped'))})")
        if not reasons:
            out.append(rows)
    return out


def compare_evidence(stable: list, candidate: list, key: tuple, verdict: Verdict) -> None:
    """The same repetition and stream must produce the same token ids in both arms."""
    name = f"cell {list(key)}"
    if len(stable) != len(candidate):
        verdict.fail("concurrent", f"{name}: {len(stable)} stable repetitions against {len(candidate)} candidate")
        return
    for index, (left, right) in enumerate(zip(stable, candidate)):
        for stream, (one, other) in enumerate(zip(left, right)):
            if one.get("complete") is True and other.get("complete") is True and token_equal(one, other) is True:
                continue
            first, second = sha_of(one), sha_of(other)
            if first == second:
                verdict.fail("concurrent", f"{name} rep {index} stream {stream}: the reply is unverified "
                                            f"(complete {described(block_of(one).get('complete'))} against "
                                            f"{described(block_of(other).get('complete'))})")
            else:
                verdict.fail("concurrent", f"{name} rep {index} stream {stream}: token_sha256 {described(first)} != "
                                            f"{described(second)}")


def own_references(cell: dict, key: tuple, arm: str, verdict: Verdict) -> None:
    """Reconcile each measured reply with its comparison row, own solo/plain replies and producer summaries."""
    name = f"{arm} cell {list(key)}"
    reps = cell.get("reps")
    if not isinstance(reps, list) or not reps:
        return
    parts = ("concurrent", "alone", "serial") if carries(cell, "serial") else ("concurrent", "alone")
    for index, rep in enumerate(reps):
        if not isinstance(rep, dict):
            continue
        evidence, compared = rep.get("evidence"), rep.get("comparisons")
        if not isinstance(evidence, list) or not isinstance(compared, list):
            continue
        if len(evidence) != key[2] or len(compared) != key[2]:
            continue
        results = []
        for request, (measured, item) in enumerate(zip(evidence, compared)):
            label = f"{name} rep {index} request {request}"
            if not isinstance(item, dict):
                continue
            values, valid = {}, True
            for part in ("measured", *parts):
                value = measured if part == "measured" else item.get(part)
                reason = reply_problem(value, "token_sha256")
                if reason:
                    verdict.fail("concurrent", f"{label}: own {part} reply {reason}")
                    valid = False
                values[part] = value
            if not valid:
                results.append(None)
                continue
            for part in parts:
                value = values[part]
                if token_equal(measured, value) is not True or measured["tokens"] != value["tokens"]:
                    verdict.fail("concurrent", f"{label}: measured reply disagrees with its own {part} reply")
            results.append(token_equal(measured, values["alone"]) and measured["tokens"] == values["alone"]["tokens"])
        reported = rep.get("equal_alone")
        if "equal_alone" in rep and (not isinstance(reported, list) or
                                     any(type(v) not in (bool, type(None)) for v in reported) or reported != results):
            verdict.fail("concurrent", f"{name} rep {index}: equal_alone disagrees with the measured replies")
    total = len(reps) * key[2]
    if count(block_of(cell.get("alone")).get("equal")) != total:
        verdict.fail("concurrent", f"{name}: alone summary must count all {total} measured comparisons")
    if carries(cell, "serial"):
        equal = count(block_of(cell.get("serial")).get("equal"))
        # The producer deduplicates serial request keys, which are not serialized in comparison rows.
        if equal is None or not 1 <= equal <= key[2]:
            verdict.fail("concurrent", f"{name}: serial summary must count 1..{key[2]} distinct requests")


def has_reply(entry) -> bool:
    """Whether a comparison entry carries any non-null field (bench_concurrent writes all-None when --serial is off)."""
    return isinstance(entry, dict) and any(value is not None for value in entry.values())


def carries(cell, part: str) -> bool:
    """Whether one arm measured this reference at all: its cell summary block, or a populated comparison entry."""
    if isinstance(cell.get(part), dict):
        return True
    reps = cell.get("reps")
    for rep in reps if isinstance(reps, list) else []:
        if not isinstance(rep, dict) or not isinstance(rep.get("comparisons"), list):
            continue
        for item in rep["comparisons"]:
            if isinstance(item, dict) and has_reply(item.get(part)):
                return True
    return False


def reference_pair(name: str, index: int, left, right, part: str, streams: int, verdict: Verdict) -> None:
    """One repetition's own reference replies on both arms: present for every request, and the same tokens."""
    for arm, rep in (("stable", left), ("candidate", right)):
        if not isinstance(rep, dict):
            verdict.fail("concurrent", f"{name} rep {index}: the {arm} repetition is not an object")
            return
        rows = rep.get("comparisons")
        if not isinstance(rows, list) or len(rows) != streams:
            verdict.fail("concurrent", f"{name} rep {index}: the {arm} repetition carries "
                                        f"{len(rows) if isinstance(rows, list) else 'no'} comparisons for {streams} "
                                        "streams")
            return
    for request, (one, other) in enumerate(zip(left["comparisons"], right["comparisons"])):
        for arm, item in (("stable", one), ("candidate", other)):
            if not isinstance(item, dict):
                verdict.fail("concurrent", f"{name} rep {index} request {request}: the {arm} comparison is "
                                            f"{described(item)}, not an object")
        if not isinstance(one, dict) or not isinstance(other, dict):
            continue
        mine, theirs = one.get(part), other.get(part)
        for arm, value in (("stable", mine), ("candidate", theirs)):
            if not isinstance(value, dict):
                verdict.fail("concurrent", f"{name} rep {index} request {request}: the {arm} {part} reference is "
                                            f"{described(value)}, not an object")
        if not isinstance(mine, dict) or not isinstance(theirs, dict):
            continue
        if not has_reply(mine) or not has_reply(theirs):
            missing = "stable" if not has_reply(mine) else "candidate"
            verdict.fail("concurrent", f"{name} rep {index} request {request}: the {missing} {part} reference reply "
                                        "is missing, so the comparison cannot be made")
            continue
        if mine.get("complete") is not True or theirs.get("complete") is not True \
                or token_equal(mine, theirs) is not True:
            verdict.fail("concurrent", f"{name} rep {index} request {request} {part}: token_sha256 "
                                        f"{described(mine.get('token_sha256'))} != {described(theirs.get('token_sha256'))}")


def compare_references(stable: dict, candidate: dict, key: tuple, verdict: Verdict) -> None:
    """Each repetition's own solo (``alone``) and plain (``serial``) reference replies must match across the arms.

    ``alone`` is always required and ``serial`` whenever either arm measured it; a dropped, emptied or non-object
    reference fails closed instead of skipping the comparison.
    """
    name = f"cell {list(key)}"
    left, right = stable.get("reps"), candidate.get("reps")
    left = left if isinstance(left, list) else []
    right = right if isinstance(right, list) else []
    if len(left) != len(right):
        verdict.fail("concurrent", f"{name}: {len(left)} stable repetitions against {len(right)} candidate")
        return
    parts = ["alone"] + (["serial"] if any(carries(cell, "serial") for cell in (stable, candidate)) else [])
    for index, (one, other) in enumerate(zip(left, right)):
        for part in parts:
            reference_pair(name, index, one, other, part, key[2], verdict)


def percent(change) -> str:
    """A signed percentage for a failure message; a ratio too large to be finite says so instead."""
    return f"{change:+.2f}%" if math.isfinite(change) else "an unmeasurable ratio"


def compare_metric(check: str, name: str, metric: str, stable, candidate, verdict: Verdict, cells: list,
                   worse: str = "lower") -> None:
    """One metric of one cell may not regress: a strict per-cell floor leaves no aggregate to hide it."""
    if not rate(stable) or not rate(candidate):
        verdict.fail(check, f"{name}: {metric} stable {described(stable)} and candidate {described(candidate)} are not both "
                            "finite positive numbers")
        return
    change = (candidate / stable - 1.0) * 100.0
    public_name = redacted(name, 160)
    if public_name == "<not publishable>":
        verdict.fail(check, "the cell identity is not publishable")
    cells.append({"cell": public_name, "metric": metric, "stable": stable, "candidate": candidate,
                  "change_pct": round(change, 3) if math.isfinite(change) else None})
    if (candidate < stable) if worse == "lower" else (candidate > stable):
        verdict.fail(check, f"{name}: {metric} {candidate:g} is worse than stable {stable:g} ({percent(change)})")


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
            verdict.fail("concurrent", f"receipt {described(field)} differs between the arms ({described(stable_doc.get(field))} "
                                        f"against {described(candidate_doc.get(field))})")
    levels = {key[2] for key in stable_cells}
    lost = [level for level in REQUIRED_LEVELS if level not in levels]
    if lost:
        verdict.fail("concurrent", f"stable cells cover {sorted(levels)} and miss levels {lost}")
    speeds: list = []
    for key in compare_keys("concurrent", "cell", stable_cells, candidate_cells, verdict):
        left, right = stable_cells[key], candidate_cells[key]
        name = f"cell {list(key)}"
        compare_evidence(cell_check(left, key, "stable", verdict), cell_check(right, key, "candidate", verdict),
                         key, verdict)
        own_references(left, key, "stable", verdict)
        own_references(right, key, "candidate", verdict)
        compare_references(left, right, key, verdict)
        for metric in ("aggregate_tps", "per_stream_tps"):
            compare_metric("concurrent", name, metric, left.get(metric), right.get(metric), verdict, speeds)
        left_request, right_request = block_of(left.get("request")), block_of(right.get("request"))
        if "decode_tps" in left_request or "decode_tps" in right_request:
            compare_metric("concurrent", name, "request.decode_tps", left_request.get("decode_tps"),
                           right_request.get("decode_tps"), verdict, speeds)
    return speeds


def solo_key(row) -> tuple | None:
    """A bench_openai row's identity: prompt, temperature, token count and thinking label, typed and hashable."""
    if not isinstance(row, dict) or not words(row.get("prompt")) or not number(row.get("temperature")):
        return None
    tokens, thinking = row.get("tokens"), row.get("thinking")
    if type(tokens) is not int or tokens < 1 or not (thinking is None or isinstance(thinking, str)):
        return None
    return row["prompt"], row["temperature"], tokens, thinking


def solo_check(stable, candidate, verdict: Verdict) -> list:
    """Optional single-stream receipts: the same rows, equal tokens in order, and no row slower than stable."""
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
            key = solo_key(row)
            if key is None:
                verdict.fail("solo", f"{arm}: a row has no prompt, temperature, positive token count or thinking "
                                     "label, so its key is not comparable")
                return []
            if key in cells[arm]:
                verdict.fail("solo", f"{arm}: row {list(key)} appears twice")
                return []
            cells[arm][key] = row
    speeds: list = []
    for key in compare_keys("solo", "row", cells["stable"], cells["candidate"], verdict):
        name = f"row {list(key)}"
        max_tokens = key[2]  # bench_openai requests ignore_eos, but a backend can still stop early.
        evidence = {arm: cells[arm][key].get("evidence") for arm in ("stable", "candidate")}
        for arm, rows in evidence.items():
            if not isinstance(rows, list) or not rows:
                verdict.fail("solo", f"{name}: {arm} has no evidence rows")
                continue
            for index, row in enumerate(rows):
                reason = reply_problem(row, "token_sha256")
                if not reason and row["tokens"] > max_tokens:
                    reason = f"reports {described(row['tokens'])} tokens above max_tokens {described(max_tokens)}"
                if reason:
                    verdict.fail("solo", f"{name}: {arm} rep {index} {reason}")
        if not all(isinstance(rows, list) and rows for rows in evidence.values()):
            continue
        compare_in_order("solo", name, evidence["stable"], evidence["candidate"], verdict)
        for index, pair in enumerate(zip(evidence["stable"], evidence["candidate"])):
            left, right = (block_of(rep).get("tokens") for rep in pair)
            if type(left) is int and type(right) is int and left != right:
                verdict.fail("solo", f"{name} rep {index}: stable tokens {described(left)} != "
                                     f"candidate tokens {described(right)}")
        compare_metric("solo", name, "decode_tps_median", cells["stable"][key].get("decode_tps_median"),
                       cells["candidate"][key].get("decode_tps_median"), verdict, speeds)
    return speeds


def bound_equal(one, other) -> bool:
    """Whether both receipts bind one scalar value with one type: no booleans, no NaN, no blank text."""
    if type(one) is not type(other):
        return False
    if isinstance(one, str):
        return words(one) and one == other
    return number(one) and one == other


def resumed_check(stable, candidate, verdict: Verdict) -> list:
    """Optional warm-pass receipts: the same case and phase, equal tokens on both turns, no slower continuation."""
    if stable is None or candidate is None:
        verdict.fail("resumed", "only one arm carries a resumed receipt; pass both or none")
        return []
    turns: dict[str, dict] = {}
    for arm, doc in (("stable", stable), ("candidate", candidate)):
        if not isinstance(doc, dict):
            verdict.fail("resumed", f"{arm}: the receipt is not a JSON object")
            return []
        if doc.get("phase") not in RESUMED_PHASES:
            verdict.fail("resumed", f"{arm}: phase {described(doc.get('phase'))} is not one of {', '.join(RESUMED_PHASES)}, "
                                    "so its resumed turn was measured in another mode")
        assertions = doc.get("assertions")
        if not isinstance(assertions, dict):
            verdict.fail("resumed", f"{arm}: the receipt carries no assertions object")
        else:
            failed = [name for name, value in assertions.items() if value is not True]
            if failed or not assertions or doc.get("qualified") is not True:
                named = ", ".join(failed) or ("no assertion is recorded" if not assertions
                                              else "its qualified flag is not true")
                verdict.fail("resumed", f"{arm}: the receipt is not qualified ({named})")
        parts = {name: doc.get(name) for name in ("first_turn", "continuation")}
        for name, part in parts.items():
            if not isinstance(part, dict) or part.get("complete") is not True:
                verdict.fail("resumed", f"{arm}: the {name} is not complete")
                return []
            if not digest(part.get("token_sha256")):
                verdict.fail("resumed", f"{arm}: the {name}'s token_sha256 {described(part.get('token_sha256'))} is not a "
                                        "full 64-hex digest")
            if not (type(part.get("completion_tokens")) is int and part["completion_tokens"] > 0):
                verdict.fail("resumed", f"{arm}: the {name} reports completion_tokens "
                                        f"{described(part.get('completion_tokens'))}")
        if count(parts["first_turn"].get("cached_tokens")) != 0:
            verdict.fail("resumed", f"{arm}: the first turn reports cached "
                                    f"{described(parts['first_turn'].get('cached_tokens'))}, so it did not run cold")
        continuation = parts["continuation"]
        cached = count(continuation.get("cached_tokens"))
        if cached is None or cached < 1:
            verdict.fail("resumed", f"{arm}: the continuation reports cached "
                                    f"{described(continuation.get('cached_tokens'))}, so it reused no prompt")
        elif "prompt_tokens" not in continuation and "continuation_prompt_tokens_tokenizer" not in doc:
            verdict.fail("resumed", f"{arm}: continuation reports cached_tokens but no prompt length")
        else:
            for source, record, key in (("usage", continuation, "prompt_tokens"),
                                        ("tokenizer", doc, "continuation_prompt_tokens_tokenizer")):
                if key not in record:
                    continue
                length = count(record[key])
                if length is None or cached > length:
                    verdict.fail("resumed", f"{arm}: continuation cached_tokens {described(cached)} cannot fit "
                                            f"the {source} prompt length {described(record[key])}")
        turns[arm] = parts
    for key in RESUMED_BINDING:
        if not bound_equal(stable.get(key), candidate.get(key)):
            verdict.fail("resumed", f"receipt {described(key)} differs between the arms ({described(stable.get(key))} against "
                                    f"{described(candidate.get(key))})")
    for name in ("first_turn", "continuation"):
        one, other = turns["stable"].get(name) or {}, turns["candidate"].get(name) or {}
        if token_equal(one, other) is not True:
            verdict.fail("resumed", f"{name}: token_sha256 {described(sha_of(one))} != {described(sha_of(other))}")
        left, right = one.get("completion_tokens"), other.get("completion_tokens")
        if left != right:
            verdict.fail("resumed", f"{name}: completion_tokens differ (stable {described(left)}, "
                                    f"candidate {described(right)})")
    speeds: list = []
    for metric in ("client_end_to_end_seconds", "client_ttft_seconds"):
        compare_metric("resumed", "continuation", metric, turns["stable"].get("continuation", {}).get(metric),
                       turns["candidate"].get("continuation", {}).get(metric), verdict, speeds, worse="higher")
    return speeds
