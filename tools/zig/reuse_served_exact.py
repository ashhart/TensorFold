"""Strict serving comparisons for exact PLE optimisations."""
import json
import re

def compare_arms(rows_path: str, candidate_path: str) -> int:
    rows = {r["i"]: r for r in map(json.loads, open(rows_path))}
    candidate = {r["i"]: r["got"] for r in map(json.loads, open(candidate_path))}
    bad = int(set(rows) != set(candidate))
    if bad:
        print("FAIL: record and replay request identifiers differ")
    drafted_ids = rejected_ids = cached_rows = concurrent_rows = 0
    cancel_followups = cancel_followups_cached = 0
    canceled_conversations: set[str] = set()
    messages: dict[tuple, set] = {}
    for i, row in sorted(rows.items()):
        got = candidate.get(i)
        problems = []
        if not row.get("ok"):
            problems.append("reference request failed")
        if got is None:
            problems.append("no candidate reply")
        elif row["arm"] == "cancel":
            if got.get("error") or got.get("disconnects") != 1:
                problems.append(f"candidate cancellation did not settle: {got}")
            canceled_conversations.add(row["conv"])
        else:
            expected = row["got"]
            if expected.get("sha") is None or got.get("sha") is None or expected.get("sha") != got.get("sha"):
                problems.append("token SHA-256 differs or is missing")
            if not isinstance(expected.get("token_ids"), list) or not isinstance(got.get("token_ids"), list):
                problems.append("ordered token IDs missing")
            elif expected["token_ids"] != got["token_ids"]:
                problems.append("ordered token IDs differ")
            if got.get("prompt") != expected.get("prompt"):
                problems.append(f"prompt token count differs: {expected.get('prompt')} != {got.get('prompt')}")
            if got.get("cached") != expected.get("cached"):
                problems.append(f"restored prefix token count differs: {expected.get('cached')} != {got.get('cached')}")
            if row["conv"] in canceled_conversations:
                cancel_followups += 1
                if got.get("cached", 0):
                    cancel_followups_cached += 1
            if got.get("cached", 0):
                cached_rows += 1
            if row.get("group") == "concurrent":
                concurrent_rows += 1
            if row["arm"] == "drafted":
                speculative = got.get("speculative") or {}
                drafted = speculative.get("drafted", 0)
                accepted = speculative.get("accepted", 0)
                rounds = speculative.get("rounds")
                if all(type(v) is int for v in (drafted, accepted, rounds)) and 0 <= accepted <= drafted and rounds > 0:
                    drafted_ids += drafted
                    rejected_ids += drafted - accepted
                else:
                    problems.append("invalid speculative counters")
            key = json.dumps({k: v for k, v in row["body"].items() if k != "draft"}, sort_keys=True)
            messages.setdefault(key, set()).add(got.get("sha"))
        bad += bool(problems)
        print(f"{i:3d} {row['conv']:>4} t{row['turn']} {row['arm']:<7} {'SAME' if not problems else 'FAIL ' + '; '.join(problems)}")
    split = sum(len(values) > 1 for values in messages.values())
    ok = (bad == 0 and not split and cached_rows > 0 and concurrent_rows > 0 and cancel_followups_cached > 0
          and drafted_ids > 0 and rejected_ids > 0)
    print(f"candidate cache-hit replies: {cached_rows}; concurrent-lane replies: {concurrent_rows}")
    print(f"candidate cancellation follow-ups: {cancel_followups}; reused a kept lane: {cancel_followups_cached}")
    print(f"candidate speculation: {drafted_ids} proposals, {rejected_ids} rejected (rollback exercised)")
    print(f"drafted/plain output groups with different token digests: {split}")
    return 0 if ok else 1


RECEIPT_MARKERS = ("ple_exact", "qwen4_ple_stage_sha256", "qwen4_ple_saved_rows_sha256", "qwen4_verify_logits_sha256", "qwen4_rollback_state_sha256", "flashnext_ple_lane",
                   "qwen4_snapshot_state_sha256", "qwen4_restored_state_sha256", "qwen4_logits_receipt",
                   "flashnext_ple_receipt", "flashnext_logits_receipt")


def receipts(reference_path: str, *other_paths: str, required_markers: tuple[str, ...] = ()) -> int:
    """Compare exact diagnostic hashes emitted by production CUDA PLE and serving paths."""
    marker_re = re.compile(r"(?:^|\s)(" + "|".join(RECEIPT_MARKERS) + r")\b([^\r\n]*)")
    field_re = re.compile(r"([A-Za-z0-9_]+)=([^\s]+)")

    def read(path: str) -> list[dict]:
        events = []
        with open(path, errors="replace") as source:
            for line in source:
                match = marker_re.search(line)
                if not match:
                    continue
                event = {"event": match.group(1)}
                event.update(dict(field_re.findall(match.group(2))))
                events.append(event)
        return events

    def canonical(events: list[dict]) -> list[tuple]:
        # Preserve each lane's sequence of receipts, and order groups by stable prompt identity.
        lanes = {}
        identities = {}
        other = []
        for event in events:
            fields = tuple(sorted((k, v) for k, v in event.items() if k != "seq"))
            if event["event"] == "flashnext_ple_lane":
                identities[event.get("seq")] = event.get("prompt_sha256")
            elif "seq" in event:
                lanes.setdefault(event["seq"], []).append(fields)
            else:
                other.append(fields)
        groups = [("lane", identities.get(seq, "unidentified"), tuple(records)) for seq, records in lanes.items()]
        return sorted(groups) + [("receipt", fields) for fields in sorted(other)]

    def malformed(events: list[dict]) -> list[str]:
        errors = []
        required = {
            "ple_exact": ("rows", "tokens_sha256", "id_sha256", "staged_sha256", "sums_sha256", "history_before_sha256", "history_after_sha256"),
            "qwen4_ple_stage_sha256": ("rows", "bytes", "offset", "tokens_sha256", "id_sha256", "sha256"),
            "qwen4_ple_saved_rows_sha256": ("rows", "layer", "bytes", "sha256"),
            "qwen4_snapshot_state_sha256": ("kind", "at", "bytes", "tokens_sha256", "sha256"),
            "qwen4_restored_state_sha256": ("kind", "at", "bytes", "tokens_sha256", "sha256"),
            "qwen4_rollback_state_sha256": ("kind", "at", "bytes", "tokens_sha256", "sha256"),
            "qwen4_verify_logits_sha256": ("start", "rows", "bytes", "tokens_sha256", "sha256"),
            "qwen4_logits_receipt": ("kind", "source", "position", "bytes", "tokens_sha256", "sha256"),
            "flashnext_ple_lane": ("seq", "prompt_sha256"),
            "flashnext_ple_receipt": ("kind", "seq", "position", "tail_bytes", "tail_sha256", "history_sha256"),
            "flashnext_logits_receipt": ("kind", "seq", "position", "bytes", "sha256"),
        }
        for event in events:
            for field in required[event["event"]]:
                value = event.get(field, "")
                if not value or (field.endswith("sha256") and not re.fullmatch(r"[0-9a-f]{64}", value)):
                    errors.append(f"invalid {field} in {event['event']}")
        seen = {e.get("seq") for e in events if e["event"] == "flashnext_ple_lane"}
        if any(e.get("seq") not in seen for e in events if "seq" in e):
            errors.append("Flash Next lane receipt lacks stable prompt identity")
        return errors

    def state_receipt_errors(events: list[dict]) -> list[str]:
        errors = malformed(events)
        saved_restore = {(e.get("at"), e.get("tokens_sha256")): (e.get("bytes"), e.get("sha256")) for e in events
                         if e["event"] == "qwen4_snapshot_state_sha256" and e.get("kind") == "restore"}
        restored = [e for e in events if e["event"] == "qwen4_restored_state_sha256"]
        if set(saved_restore) != {(e.get("at"), e.get("tokens_sha256")) for e in restored}:
            errors.append("missing matching restore state receipt")
        for event in restored:
            key = (event.get("at"), event.get("tokens_sha256"))
            if saved_restore.get(key) != (event.get("bytes"), event.get("sha256")):
                errors.append(f"restored state differs from saved payload at={key[0]}")
        snapshot_logits = {(e.get("position"), e.get("bytes"), e.get("tokens_sha256")): e.get("sha256") for e in events
                           if e["event"] == "qwen4_logits_receipt" and e.get("kind") == "restore" and e.get("source") == "snapshot"}
        restored_logits = [e for e in events if e["event"] == "qwen4_logits_receipt" and e.get("kind") == "restore" and e.get("source") == "slot"]
        if set(snapshot_logits) != {(e.get("position"), e.get("bytes"), e.get("tokens_sha256")) for e in restored_logits}:
            errors.append("missing matching restore logits receipt")
        for event in restored_logits:
            key = (event.get("position"), event.get("bytes"), event.get("tokens_sha256"))
            if snapshot_logits.get(key) != event.get("sha256"):
                errors.append(f"restored logits differ from saved payload at={key[0]}")
        return errors

    reference = read(reference_path)
    reference_canonical = canonical(reference)
    if not reference:
        print(f"FAIL: no exactness receipts in {reference_path}")
        return 1
    reference_events = {event["event"] for event in reference}
    required = set(required_markers)
    if "ple_exact" in reference_events:
        required.update(("ple_exact", "flashnext_ple_lane", "flashnext_ple_receipt", "flashnext_logits_receipt"))
        if not {"resume", "verify", "rollback"}.issubset(e.get("kind") for e in reference if e["event"] == "flashnext_ple_receipt"):
            print("FAIL: missing Flash Next resume, verify or rollback receipt")
            return 1
    if "qwen4_ple_stage_sha256" in reference_events:
        required.update(("qwen4_ple_stage_sha256", "qwen4_ple_saved_rows_sha256", "qwen4_snapshot_state_sha256", "qwen4_restored_state_sha256", "qwen4_rollback_state_sha256", "qwen4_verify_logits_sha256", "qwen4_logits_receipt"))
    if not required:
        print("FAIL: no recognised production PLE receipts")
        return 1
    missing_reference = sorted(required - reference_events)
    failed = bool(missing_reference)
    if missing_reference:
        print(f"FAIL: {reference_path}: required receipts missing {missing_reference}")
    reference_errors = state_receipt_errors(reference)
    if reference_errors:
        failed = True
        for error in reference_errors:
            print(f"FAIL: {reference_path}: {error}")
    print("receipt counts: " + ", ".join(f"{name}={sum(e['event'] == name for e in reference)}"
                                           for name in RECEIPT_MARKERS if name in reference_events))
    for path in other_paths:
        candidate = read(path)
        candidate_canonical = canonical(candidate)
        present = {event["event"] for event in candidate}
        missing = sorted(reference_events - present)
        missing_required = sorted(required - present)
        consistency_errors = state_receipt_errors(candidate)
        if consistency_errors:
            failed = True
            for error in consistency_errors:
                print(f"FAIL: {path}: {error}")
        if candidate_canonical != reference_canonical or missing or missing_required or consistency_errors:
            failed = True
            print(f"FAIL: {path}: {len(candidate)} receipts vs {len(reference)} in reference; missing {missing}; required missing {missing_required}")
            first = next((i for i, (a, b) in enumerate(zip(reference_canonical, candidate_canonical)) if a != b), None)
            if first is not None:
                print(f"  event {first}: expected {reference_canonical[first]} got {candidate_canonical[first]}")
        else:
            print(f"SAME: {path}: {len(candidate)} exact receipts")
    return 1 if failed else 0
