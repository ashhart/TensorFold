#!/usr/bin/env python3
"""Compare paired tf-linktest measurements with a same-clock compute capture.

Usage: python3 tools/bench_transport_overlap.py PLAN.json CAPTURE.json

The plan uses schema tensorfold.transport-overlap.v1 and declares the two
ordered ranks (distinct labels, verbs kind, and MTU), direction (mode), message
bytes/count, compute fixture SHA-256, and per-rank compute count and expected
output hash. The capture pins the raw plan bytes and records three independent arms. Each arm
has a distinct run identifier and two rank records in plan order. The harness
assigns these identities and must capture logs from clean exits of both processes.
Link records pin complete, separate tf-linktest stdout logs. Compute records are
external completion observations
on the same host CLOCK_MONOTONIC clock as the matching link log. Keep the raw
compute capture and record hashes and counts only after verifying completed work.

Use one case per transfer direction and message shape. Keep the binary and rank
placement fixed across arms. Capture separate arms on the same boot of each rank
host so that rank-local timestamps establish isolation. See QUALIFICATION and test_bench_transport_overlap.py
for the input fields. The summary proves consistency of supplied observations and link byte
counts. It does not attest host identity, wire payload content or model parity,
or compare absolute clocks between hosts.
"""
import argparse
import hashlib
from pathlib import Path
import re

from bulk_json import dumps, loads

SCHEMA = "tensorfold.transport-overlap.v1"
ARMS = ("transport_only", "compute_only", "concurrent")
RECEIVERS = {"0to1": (1,), "1to0": (0,), "both": (0, 1)}
QUALIFICATION = {
    "plan": "schema ranks mode bytes messages fixture_sha256",
    "plan_rank": "label kind mtu compute_units output_sha256",
    "capture": "plan_sha256 transport_only compute_only concurrent",
    "arm": "run_id ranks",
    "rank": "rank label [link] [compute]",
    "link": "path sha256",
    "compute": "clock fixture_sha256 units output_sha256 start_ns end_ns",
}
MAX_FILE_BYTES = 8 * 1024 * 1024


def fields(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(f"{name}: unexpected or missing fields")
    return value


def positive(value, name):
    if type(value) is not int or not 0 < value <= 2**64 - 1:
        raise ValueError(f"{name}: expected a positive u64")
    return value


def identifier(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", value):
        raise ValueError(f"{name}: invalid identifier")
    return value


def sha256(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name}: invalid SHA-256")
    return value


def read(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("input too large")
    return data


def span(start, end):
    positive(end, "end_ns")
    if positive(start, "start_ns") >= end:
        raise ValueError("timing interval must have positive width")
    return start, end


def duration(interval):
    return interval[1] - interval[0]


def link_sample(path, reference, plan, rank, seen_logs):
    fields(reference, QUALIFICATION["link"], "link log reference")
    pin = sha256(reference["sha256"], "link log hash")
    if pin in seen_logs:
        raise ValueError("link log reused across captures")
    payload = read(path / reference["path"])
    if hashlib.sha256(payload).hexdigest() != pin:
        raise ValueError("link log hash differs from the capture")
    seen_logs.add(pin)
    lines = payload.decode("utf-8").splitlines()
    if not lines or lines[-1] != "DONE" or lines.count("DONE") != 1 or any(
        line.startswith(("R error", "R timeout", "R stream_stalled")) for line in lines
    ):
        raise ValueError("link run did not complete cleanly")
    connections = [line.split() for line in lines if line.startswith("CONNECTED ")]
    expected_rank = plan["ranks"][rank]
    if len(connections) != 1 or connections[0][1:3] != [f"kind={expected_rank['kind']}", f"mtu={expected_rank['mtu']}"]:
        raise ValueError("link QP kind or MTU differs from the plan")
    # Read every bandwidth row's claimed rank, including rows outside the selected shape.
    result = []
    row_pattern = re.compile(
        r"R bandwidth rank=(\d+) mode=(0to1|1to0|both) bytes=(\d+) messages=(\d+)"
        r" received=(\d+) seconds=\S+ GB_s=\S+ Gb_s=\S+ start_ns=(\d+) end_ns=(\d+)"
    )
    for line in lines:
        if not line.startswith("R bandwidth "):
            continue
        match = row_pattern.fullmatch(line)
        if not match:
            raise ValueError("malformed or untimed link bandwidth row")
        actual_rank, mode, size, count, received, start, end = match.groups()
        if int(actual_rank) != rank:
            raise ValueError("link log is for the wrong rank")
        if mode != plan["mode"] or int(size) != plan["bytes"]:
            continue
        expected = plan["bytes"] * plan["messages"] if rank in RECEIVERS[mode] else 0
        if int(count) != plan["messages"] or int(received) != expected:
            raise ValueError("link message or received byte count differs from the plan")
        result.append(span(int(start), int(end)))
    if len(result) != 1:
        raise ValueError("missing or duplicate bandwidth sample for the planned shape")
    return result[0]


def qualify(plan, capture, plan_sha, directory):
    fields(plan, QUALIFICATION["plan"], "plan")
    fields(capture, QUALIFICATION["capture"], "capture")
    if plan["schema"] != SCHEMA or plan_sha != capture["plan_sha256"]:
        raise ValueError("capture does not bind the transport plan")
    if not isinstance(plan["mode"], str) or plan["mode"] not in RECEIVERS:
        raise ValueError("invalid transfer direction")
    for key in ("bytes", "messages"):
        positive(plan[key], key)
    fixture = sha256(plan["fixture_sha256"], "compute fixture")
    if not isinstance(plan["ranks"], list) or len(plan["ranks"]) != 2:
        raise ValueError("plan must name both ranks in order")
    for rank in plan["ranks"]:
        fields(rank, QUALIFICATION["plan_rank"], "plan rank")
        identifier(rank["label"], "rank label")
        if rank["kind"] not in ("rc", "uc"):
            raise ValueError("invalid verbs link kind")
        positive(rank["mtu"], "MTU")
        positive(rank["compute_units"], "compute units")
        sha256(rank["output_sha256"], "expected compute output")
    if plan["ranks"][0]["label"] == plan["ranks"][1]["label"]:
        raise ValueError("rank labels must be distinct")

    observations = {}
    seen_logs, run_ids = set(), set()
    for mode in ARMS:
        arm = fields(capture[mode], QUALIFICATION["arm"], mode)
        run_id = identifier(arm["run_id"], "run ID")
        if run_id in run_ids:
            raise ValueError("arm run identifiers must be distinct")
        run_ids.add(run_id)
        if not isinstance(arm["ranks"], list) or len(arm["ranks"]) != 2:
            raise ValueError(f"{mode}: both rank observations are required")
        rows = []
        for index, (rank, expected) in enumerate(zip(arm["ranks"], plan["ranks"], strict=True)):
            use_link = mode != "compute_only"
            use_compute = mode != "transport_only"
            keys = "rank label" + (" link" if use_link else "") + (" compute" if use_compute else "")
            fields(rank, keys, "capture rank")
            if type(rank["rank"]) is not int or rank["rank"] != index or rank["label"] != expected["label"]:
                raise ValueError("rank order or labels differ from the plan")
            row = {"rank": index}
            if use_link:
                row["link_ns"] = link_sample(directory, rank["link"], plan, index, seen_logs)
                row["link_log_sha256"] = rank["link"]["sha256"]
            if use_compute:
                comp = fields(rank["compute"], QUALIFICATION["compute"], "compute observation")
                if (comp["clock"] != "CLOCK_MONOTONIC" or comp["fixture_sha256"] != fixture
                        or positive(comp["units"], "compute units") != expected["compute_units"]
                        or comp["output_sha256"] != expected["output_sha256"]):
                    raise ValueError("compute clock, workload, units or output differs from the plan")
                row["compute_ns"] = span(comp["start_ns"], comp["end_ns"])
            if use_link and use_compute:
                link, compute = row["link_ns"], row["compute_ns"]
                row["overlap_ns"] = min(link[1], compute[1]) - max(link[0], compute[0])
                if row["overlap_ns"] <= 0:
                    raise ValueError("compute and transport do not overlap on this rank's host clock")
                row["combined_ns"] = max(link[1], compute[1]) - min(link[0], compute[0])
            rows.append(row)
        observations[mode] = rows

    for rank in range(2):
        loaded = observations["concurrent"][rank]
        link, compute = loaded["link_ns"], loaded["compute_ns"]
        windows = sorted((observations["transport_only"][rank]["link_ns"],
                          observations["compute_only"][rank]["compute_ns"],
                          (min(link[0], compute[0]), max(link[1], compute[1]))))
        if any(before[1] > after[0] for before, after in zip(windows, windows[1:])):
            raise ValueError("benchmark arms overlap on a rank's host clock")

    serial_link = max(duration(row["link_ns"]) for row in observations["transport_only"])
    serial_compute = max(duration(row["compute_ns"]) for row in observations["compute_only"])
    loaded_link = max(duration(row["link_ns"]) for row in observations["concurrent"])
    loaded_compute = max(duration(row["compute_ns"]) for row in observations["concurrent"])
    max_span = max(row["combined_ns"] for row in observations["concurrent"])
    return {
        "schema": SCHEMA,
        "plan_sha256": plan_sha,
        "mode": plan["mode"],
        "bytes_per_message": plan["bytes"],
        "received_payload_bytes": plan["bytes"] * plan["messages"] * len(RECEIVERS[plan["mode"]]),
        "observations": observations,
        "transfer_only_ns": serial_link,
        "compute_only_ns": serial_compute,
        "transfer_with_compute_ns": loaded_link,
        "compute_with_transfer_ns": loaded_compute,
        "compute_slowdown_ns": loaded_compute - serial_compute,
        "max_rank_combined_span_ns": max_span,
        "modeled_net_saved_ns": serial_link + serial_compute - max_span,
        "scope": "Matched per-rank timings, received byte counts and declared compute output. "
                 "Modeled savings use rank-local spans. Cross-host clock alignment, actual served elapsed "
                 "time, transport payload content and model parity need independent evidence.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args(argv)
    try:
        raw_plan = read(args.plan)
        raw_capture = read(args.capture)
        result = qualify(loads(raw_plan), loads(raw_capture), hashlib.sha256(raw_plan).hexdigest(), args.capture.parent)
        result["capture_sha256"] = hashlib.sha256(raw_capture).hexdigest()
        print(dumps(result).decode())
    except (OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"transport overlap: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
