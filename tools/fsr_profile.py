#!/usr/bin/env python3
"""Analyze complete native FSR routing traces without loading model weights."""
import argparse
import json
import math
from pathlib import Path


class TraceError(ValueError):
    pass


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TraceError(f"invalid {name}")
    return value


def _ceil_div(num, den):
    return (num + den - 1) // den if num > 0 else 0


def _loads_strict(line):
    def reject(_):
        raise TraceError("nonfinite JSON number")
    return json.loads(line, parse_constant=reject)


def _finite_ratio(num, den):
    if num is None or den is None or den <= 0:
        return None
    try:
        value = num / den
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _serialized_tps(tokens, compute, storage_s, latency_s):
    if compute is None or storage_s is None or latency_s is None:
        return None
    total = compute + storage_s + latency_s
    if not math.isfinite(total) or total <= 0:
        return None
    return _finite_ratio(tokens, total)


def read_requests(jobs, parts):
    count = 0
    for size in parts:
        previous, length = None, 0
        for key, slot in jobs:
            adjacent = previous is not None and key[0] == previous[0][0] and key[1] == previous[0][1] + 1 and slot == previous[1] + 1
            if adjacent and length + size <= 4 * 1024 * 1024:
                length += size
            else:
                count += _ceil_div(length, 4 * 1024 * 1024)
                length = size
            previous = (key, slot)
        count += _ceil_div(length, 4 * 1024 * 1024)
    return count


def analyze(lines, budgets, ssd_bytes_per_second=None, *, tokens=None, resident_tps=None, read_latency_ns=0):
    try:
        records = [_loads_strict(line) for line in lines if line.strip()]
    except (json.JSONDecodeError, RecursionError) as exc:
        raise TraceError("malformed JSON trace line") from exc
    if any(not isinstance(record, dict) for record in records):
        raise TraceError("every trace record must be an object")
    if len(records) < 4 or records[0].get("format") != "tensorfold-fsr-v1":
        raise TraceError("missing FSR header or observations")
    header = records[0]
    layers = integer(header.get("layers"), "layers", 1)
    experts = integer(header.get("experts"), "experts", 1)
    mtp_experts = integer(header.get("mtp_experts", experts), "mtp_experts", 1)
    stride = integer(header.get("slot_bytes"), "slot_bytes", 1)
    parts = header.get("component_bytes")
    if parts is not None:
        if not isinstance(parts, list) or len(parts) not in (6, 9):
            raise TraceError("component_bytes needs six or nine stored widths")
        if sum(integer(n, "component bytes", 1) for n in parts) != stride:
            raise TraceError("component bytes must sum to slot_bytes")
    uncoalesced = sum(_ceil_div(n, 4 * 1024 * 1024) for n in parts) if parts is not None else 9
    if tokens is not None:
        integer(tokens, "generated or prompt tokens", 1)
    integer(read_latency_ns, "read latency ns")
    ssd_rate = integer(ssd_bytes_per_second, "measured SSD bytes/second", 1) if ssd_bytes_per_second is not None else None
    if resident_tps is not None:
        try:
            valid_tps = type(resident_tps) in (int, float) and math.isfinite(resident_tps) and resident_tps > 0
        except OverflowError:
            valid_tps = False
        if not valid_tps:
            raise TraceError("invalid resident tokens/second")
    if (not isinstance(header.get("workload"), str) or not header["workload"].strip()
            or not isinstance(header.get("checkpoint"), str) or not header["checkpoint"].strip()):
        raise TraceError("workload and checkpoint identity are required")
    modes = header.get("modes", {})
    if not isinstance(modes, dict) or not modes:
        raise TraceError("missing complete layer sets per execution mode")
    for mode, indices in modes.items():
        if (not isinstance(mode, str) or not isinstance(indices, list) or not indices
                or any(not isinstance(x, int) or isinstance(x, bool) for x in indices)
                or len(set(indices)) != len(indices)):
            raise TraceError("invalid mode layers")
        for layer in indices:
            if integer(layer, "layer") >= layers:
                raise TraceError("layer outside model")
    mtp = modes.get("mtp", [])
    if "mtp_experts" in header and (not mtp or any(
            layer in mtp for mode, indices in modes.items() if mode != "mtp" for layer in indices)):
        raise TraceError("MTP stages must be separate from target layers")
    if records[-1].get("event") != "closed":
        raise TraceError("incomplete trace: no clean close")
    windows, current, seen = [], None, set()
    for event in records[1:-1]:
        kind = event.get("event")
        if kind == "begin":
            if current is not None or event.get("mode") not in modes:
                raise TraceError("nested window or unknown execution mode")
            wid = integer(event.get("window"), "window")
            if wid in seen:
                raise TraceError("duplicate window")
            seen.add(wid)
            current = {"id": wid, "mode": event["mode"], "routes": []}
            for key in ("rows", "streams"):
                if key in event:
                    current[key] = integer(event[key], key, 1)
        elif kind == "route":
            if current is None or type(event.get("window")) is not int or event["window"] != current["id"]:
                raise TraceError("route outside its window")
            layer = integer(event.get("layer"), "layer")
            ids = event.get("ids")
            if layer not in modes[current["mode"]] or not isinstance(ids, list) or not ids:
                raise TraceError("missing actual routes or invalid layer")
            if any(x[0] == layer for x in current["routes"]):
                raise TraceError("duplicate layer observation")
            union = []
            for eid in ids:
                if integer(eid, "expert") >= (mtp_experts if current["mode"] == "mtp" else experts):
                    raise TraceError("expert outside model")
                if eid not in union:
                    union.append(eid)
            current["routes"].append((layer, union))
        elif kind == "end":
            if current is None or type(event.get("window")) is not int or event["window"] != current["id"]:
                raise TraceError("unmatched window end")
            actual = [x[0] for x in current["routes"]]
            if actual != modes[current["mode"]]:
                raise TraceError("incomplete or reordered window layers")
            windows.append(current)
            current = None
        else:
            raise TraceError("unknown event; forecasts must not masquerade as actual routes")
    if (current is not None or not windows or type(records[-1].get("windows")) is not int
            or records[-1]["windows"] != len(windows)):
        raise TraceError("incomplete window count")
    active, growth = set(), []
    max_union = 0
    for window in windows:
        for layer, ids in window["routes"]:
            active.update((layer, eid) for eid in ids)
            max_union = max(max_union, len(ids))
        growth.append({"window": window["id"], "mode": window["mode"],
                       "experts": len(active), "bytes": len(active) * stride,
                       **{key: window[key] for key in ("rows", "streams") if key in window}})
    frontier = []
    for budget in budgets:
        budget = integer(budget, "budget bytes", 1)
        capacity = min(budget // stride, (layers - len(mtp)) * experts + len(mtp) * mtp_experts)
        row = {"budget_bytes": budget, "slots": capacity, "usable_bytes": capacity * stride,
               "observed_union_fits": len(active) <= capacity,
               "supported_window_fits": max_union <= capacity,
               "unused_tail_bytes": budget - capacity * stride}
        if capacity < max_union:
            row["verdict"] = "active window exceeds pool; no exact full-window simulation"
            frontier.append(row)
            continue
        slots, mapping, hand, misses, demands, calls, groups = [], {}, 0, 0, 0, 0, 0
        cold = []
        for window in windows:
            window_misses = 0
            for layer, ids in window["routes"]:
                demand = [(layer, eid) for eid in ids]
                demands += len(demand)
                protected = set(demand)
                jobs = []
                for key in sorted(demand):
                    if key in mapping:
                        slots[mapping[key]][1] = min(slots[mapping[key]][1] + 1, 3)
                for key in sorted(demand):
                    if key in mapping:
                        continue
                    if len(slots) < capacity:
                        at = len(slots)
                        slots.append([None, 0])
                    else:
                        while True:
                            at = hand
                            hand = (hand + 1) % capacity
                            old, uses = slots[at]
                            if old in protected:
                                continue
                            if uses:
                                slots[at][1] = uses - 1
                                continue
                            del mapping[old]
                            break
                    slots[at] = [key, 0]
                    mapping[key] = at
                    jobs.append((key, at))
                    window_misses += 1
                if parts is not None:
                    route_calls = read_requests(jobs, parts)
                    calls += route_calls
                    groups += _ceil_div(route_calls, 9)
            misses += window_misses
            cold.append({"window": window["id"], "misses": window_misses,
                         "cold_bytes": window_misses * stride})
        row.update(verdict="observed union fits" if row["observed_union_fits"] else "capacity pressure",
                   policy="CLOCK over use counts, demand unions protected, no forecast", misses=misses,
                   cold_bytes=misses * stride, per_window=cold, demands=demands,
                   hit_rate=1 - misses / demands, component_reads_without_coalescing=uncoalesced * misses)
        if parts is not None:
            row.update(coalesced_read_requests=calls, bounded_read_groups=groups,
                       mean_read_bytes=_finite_ratio(misses * stride, calls) if calls else 0,
                       coalescing_assumption="stored tensor components and slot strides match the declared uniform recipe")
        if tokens is not None:
            row.update(tokens=tokens, cold_bytes_per_token=_finite_ratio(misses * stride, tokens))
        if ssd_rate is not None:
            storage_s = _finite_ratio(misses * stride, ssd_rate)
            row["storage_seconds_lower_bound"] = storage_s
            if tokens is not None:
                row["storage_tokens_per_second_ceiling"] = _finite_ratio(tokens, storage_s) if misses and storage_s else None
                if resident_tps is not None and parts is not None:
                    compute = _finite_ratio(tokens, resident_tps)
                    baseline_lat = _finite_ratio(uncoalesced * misses * read_latency_ns, 1e9)
                    batched_lat = _finite_ratio(groups * read_latency_ns, 1e9)
                    row.update(serialized_baseline_tps=_serialized_tps(tokens, compute, storage_s, baseline_lat),
                               serialized_batched_tps=_serialized_tps(tokens, compute, storage_s, batched_lat),
                               prediction="synthetic planning estimate; added request latency is conservative and uncalibrated")
        frontier.append(row)
    return {"format": "tensorfold-fsr-profile-v1", "workload": header["workload"],
            "checkpoint": header["checkpoint"], "windows": len(windows),
            "slot_bytes": stride, "observed_experts": len(active),
            "observed_union_bytes": len(active) * stride, "growth": growth,
            "frontier": frontier,
            "qualification": "trace analysis only; no future-locality or native-speed claim"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--budget-bytes", type=int, action="append", required=True)
    parser.add_argument("--ssd-bytes-per-second", type=int)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--resident-tps", type=float)
    parser.add_argument("--read-latency-ns", type=int, default=0)
    args = parser.parse_args()
    try:
        result = analyze(args.trace.read_text(encoding="utf-8").splitlines(), args.budget_bytes,
                         args.ssd_bytes_per_second, tokens=args.tokens, resident_tps=args.resident_tps,
                         read_latency_ns=args.read_latency_ns)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        parser.exit(2, f"FSR profile refused: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
