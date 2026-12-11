"""Summarise EK evidence; qualification requires a complete valid campaign and all exact comparisons."""
import argparse
import json
import math
import re
import sys
from ek_stream import row_errors, speculative_counts
from ek_campaign import coverage, peer_evidence
from ek_diagnostics import WIRE_MODEL, PublicArgumentParser, diagnostic
from pathlib import Path

PROFILE = re.compile(r"\[round-profile\] n=(\d+) rows=(\d+) offers=(\d+) kept=(\d+) held=([\d.]+) fwd=([\d.]+) "
                     r"keep=([\d.]+) absorb=([\d.]+) hold=([\d.]+)")
GRAPH = re.compile(r"decode graph \S+ captured|graphs: \d+ calls, \d+ captured")
MTP_OFF = "MTP drafting is off"
RESUMED_PLAIN = "decoding this resumed reply without drafts"


def pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile; None for no values."""
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))]


def stream_stats(r: dict) -> dict:
    """TTFT, decode rate and token-batch gaps (ms) of one row, from its batch arrival times."""
    b = r.get("batches") or []
    n = len(r.get("token_ids") or [])
    out = {"tokens": n, "ttft_s": None, "decode_tps": None, "gaps_ms": [], "prefill_tps": None}
    if not b or r.get("sent") is None:
        return out
    out["ttft_s"] = b[0][0] - r["sent"]
    out["gaps_ms"] = [(y[0] - x[0]) * 1e3 for x, y in zip(b, b[1:])]
    if n > 1 and b[-1][0] > b[0][0]:
        out["decode_tps"] = (n - b[0][2]) / (b[-1][0] - b[0][0])
    prompt = (r.get("usage") or {}).get("prompt_tokens")
    prefill = (r.get("runtime") or {}).get("prefill_seconds")
    if isinstance(prompt, int) and isinstance(prefill, (int, float)) and prefill > 0:
        out["prefill_tps"] = prompt / prefill
    return out


def cell_key(r: dict) -> tuple:
    return (r.get("label", ""), r["cell"], r.get("batch"), r.get("context"), r.get("sampler"), r.get("draft"))


def summarise_cell(rows: list[dict]) -> dict:
    stats = [stream_stats(r) for r in rows]
    ok = [i for i, (s, r) in enumerate(zip(stats, rows)) if not row_errors(r) and s["decode_tps"]]
    gaps = [g for s in stats for g in s["gaps_ms"]]
    spec = [speculative_counts(r) or {} for r in rows]
    rounds = sum(x.get("rounds") or 0 for x in spec)
    accepted = sum(x.get("accepted") or 0 for x in spec)
    out = {"streams": len(rows), "failed": sum(1 for r in rows if r.get("error") or not r.get("done")),
           "per_stream_tps": [round(s["decode_tps"], 2) if s["decode_tps"] else None for s in stats],
           "aggregate_tps": None, "prefill_tps_p50": pct([s["prefill_tps"] for s in stats if s["prefill_tps"]], 50),
           "ttft_p50_s": pct([s["ttft_s"] for s in stats if s["ttft_s"] is not None], 50),
           "ttft_max_s": max((s["ttft_s"] for s in stats if s["ttft_s"] is not None), default=None),
           "gap_p50_ms": pct(gaps, 50), "gap_p99_ms": pct(gaps, 99), "gap_max_ms": max(gaps, default=None),
           "draft_rounds": rounds, "drafted": sum(x.get("drafted") or 0 for x in spec), "accepted": accepted,
           "accepted_per_round": accepted / rounds if rounds else None}
    if len(ok) == len(rows) and ok and all(r.get("finished") is not None for r in rows):
        span = max(r["finished"] for r in rows) - min(r["sent"] for r in rows)
        out["aggregate_tps"] = sum(s["tokens"] for s in stats) / span if span > 0 else None
    errors, overlap = peer_evidence(rows)
    if not rows:
        errors.append("empty cell")
    errors += [e for r in rows for e in row_errors(r)]
    out.update(status="incomplete" if errors else "complete", evidence_errors=errors, decode_overlap_s=overlap,
               accepted_proposals=accepted)
    return out


def admit_summary(rows: list[dict]) -> dict:
    """Worst pause of the three live streams after the cold prompt is sent, with that prompt's TTFT."""
    late = next((r for r in rows if r["stream"] == 3), None)
    if late is None or not late.get("batches"):
        return {"worst_pause_ms": None, "admitted_ttft_s": None}
    t0, t1 = late["sent"], late["batches"][0][0]
    worst = None
    for r in rows:
        if r["stream"] == 3:
            continue
        times = [b[0] for b in r.get("batches") or []]
        for x, y in zip(times, times[1:]):
            if y >= t0 and x <= t1:
                worst = max(worst or 0.0, (y - x) * 1e3)
    return {"worst_pause_ms": worst, "admitted_ttft_s": t1 - t0}


def first_difference(a: list[int], b: list[int]) -> dict | None:
    """None when equal; otherwise the first differing position and both tokens (None past an end)."""
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else None
        y = b[i] if i < len(b) else None
        if x != y:
            return {"position": i, "left": x, "right": y, "left_len": len(a), "right_len": len(b)}
    return None


def margins(top: list) -> dict:
    """Per position top-1 minus runner-up logprob; the smallest one is the tool call's margin."""
    gaps = []
    for entry in top:
        values = sorted((v for v in (entry or {}).values() if isinstance(v, (int, float))), reverse=True)
        gaps.append(values[0] - values[1] if len(values) > 1 else None)
    known = [(g, i) for i, g in enumerate(gaps) if g is not None]
    low = min(known) if known else (None, None)
    return {"min_margin": low[0], "min_at": low[1], "first8": gaps[:8]}


# label pairs: (left, right, what the pair proves). Rows match on prompt and sampler.
PAIRS = (("solo-plain", "solo-draft", "drafted == plain"), ("solo-plain", "batched-plain", "solo == batched"),
         ("roomy-plain", "capped-plain", "less free memory == more"), ("solo-plain", "roomy-plain", "auto lanes == one lane"),
         ("batched-plain", "budget-plain", "prefill pacing changed == default"),
         ("solo-draft", "batched-draft", "drafted solo == drafted batched"))


def gate(rows: list[dict], reference: list[dict] | None = None) -> list[dict]:
    """Every gate pair, the resumed turn, greedy batch rows against solo, and solo against a pinned reference."""
    by = {}
    for r in rows:
        if r["cell"] == "gate" and r.get("stream", 0) == 0:
            by[(r["label"], r.get("context"), r["prompt"], r.get("sampler"))] = r
    out = []

    def check(what, left, right, ids_left, ids_right):
        if left is None or right is None:
            present = left or right
            out.append(dict(check=what, left=(left or {}).get("label"), right=(right or {}).get("label"),
                            prompt=present["prompt"], sampler=present.get("sampler"), status="missing", first_difference=None))
            return
        bad = [x for x in (left, right) if row_errors(x) or x.get("model") != WIRE_MODEL]
        diff = first_difference(ids_left, ids_right)
        out.append({"check": what, "left": left["label"], "right": right["label"], "prompt": left["prompt"],
                    "sampler": left.get("sampler"), "status": "error" if bad or (what != "resumed == fresh" and left.get("prompt_sha256") != right.get("prompt_sha256")) else "equal" if diff is None else "differs",
                    "first_difference": diff})

    for a, b, what in PAIRS:
        for (label, context, prompt, sampler), left in sorted(by.items()):
            if label == a and (b == "solo-draft" or context == 4096):
                right = by.get((b, context, prompt, sampler))
                check(what, left, right, left["token_ids"], (right or {}).get("token_ids", []))
    for (label, context, prompt, _), r in sorted(by.items()):
        if prompt.startswith("resumed-"):
            src = by.get((label, context, r["resumed_from"], "greedy"))
            if src is not None:
                half = src.get("expected_tokens", len(src["token_ids"])) // 2
                check("resumed == fresh", src, r, src["token_ids"][half:], r["token_ids"])
    solo = {(r["prompt"], r.get("sampler")): r for r in rows if r["cell"] == "gate" and r["label"] == "solo-plain" and r.get("stream", 0) == 0}
    for r in rows:
        if r["cell"] == "batch" and r.get("sampler") == "greedy" and r.get("draft") == "off":
            ref = solo.get((r["prompt"], "greedy"))
            if ref is not None:
                check(f"solo == batch B={r['batch']}", ref, r, ref["token_ids"], r["token_ids"])
    for ref in reference or []:
        mine = by.get((ref["label"], ref.get("context"), ref["prompt"], ref.get("sampler")))
        if ref["cell"] == "gate" and ref.get("stream", 0) == 0:
            check("pinned reference", ref, mine, ref["token_ids"], (mine or {}).get("token_ids", []))
    return out


# Qwen4-35B-A3B Ultra text config (zig/src/server/fixtures/qwen4-tfq-ultra-config.json)
SHAPE = {"layers": 40, "full": 10, "kv_heads": 2, "head_dim": 256, "index_dim": 128, "index_ratio": 4, "value_heads": 32,
         "value_dim": 128, "key_heads": 16, "key_dim": 128, "conv": 4, "ple_layers": 1, "ngram": 3, "hidden": 2048,
         "hc": 4, "vocab": 248320, "window": 16}


def slot_bytes(context: int, s: dict = SHAPE) -> dict:
    """Computed per-slot device bytes, mirroring state_layout.zig deviceBytes plus the slot's logits row."""
    per_token = s["full"] * (2 * s["kv_heads"] * s["head_dim"] * 2 + s["index_dim"] * 2)
    pooled = s["full"] * max(1, context // s["index_ratio"]) * s["index_dim"] * 2
    kv = context * per_token + pooled
    conv = (s["conv"] - 1) * (2 * s["key_heads"] * s["key_dim"] + s["value_heads"] * s["value_dim"]) * 2
    recurrent = s["value_heads"] * s["value_dim"] * s["key_dim"] * 4
    state = (s["layers"] - s["full"]) * (conv + recurrent) + s["ple_layers"] * (s["conv"] - 1) * s["ngram"] * s["hidden"] * s["hc"] * 2
    frames = (s["window"] + 2) * state
    return {"kv": kv, "frames": frames, "logits": s["vocab"] * 2, "total": kv + frames + s["vocab"] * 2}


def log_facts(text: str) -> dict:
    """Draft timing (round-profile, ms as logged), graph capture lines and draft fallbacks from one log slice."""
    rounds = [tuple(float(x) for x in m.groups()) for m in PROFILE.finditer(text)]
    col = lambda i: sum(r[i] for r in rounds)  # noqa: E731
    return {"profiled_rounds": len(rounds), "verify_ms": col(5) if rounds else None,
            "draft_ms": col(4) + col(7) + col(8) if rounds else None, "keep_ms": col(6) if rounds else None,
            "offered": int(col(2)) if rounds else None, "kept": int(col(3)) if rounds else None,
            "graph_captures": len(GRAPH.findall(text)), "mtp_off": MTP_OFF in text, "resumed_plain": text.count(RESUMED_PLAIN)}


def startup_facts(text):
    facts = log_facts(text)
    shown = re.search(r"drafts: ([^;\n\r]+)", text)
    facts["drafter_in_use"] = shown.group(1).strip() if shown else "copies only" if facts["mtp_off"] else "unknown"
    return facts


def samples(path: Path, start: float, end: float) -> dict:
    """Peak device/RSS MiB and integrated PCIe MB in [start, end]; unavailable counters stay null."""
    out = {"peak_mib": None, "rss_peak_mib": None, "rx_mb": None, "tx_mb": None, "samples": 0}
    if not path.is_file():
        return out
    last = None
    for line in path.read_text().splitlines():
        parts = (line.split(",") + [""] * 5)[:5]
        try:
            t = float(parts[0])
        except ValueError:
            continue
        vals = []
        for p in parts[1:]:
            try:
                vals.append(float(p))
            except ValueError:
                vals.append(None)
        dt = min(2.0, t - last) if last is not None and t > last else 0.0
        last = t
        if not start <= t <= end:
            continue
        out["samples"] += 1
        for key, v in (("peak_mib", vals[0]), ("rss_peak_mib", vals[3])):
            if v is not None:
                out[key] = max(out[key] or 0.0, v)
        for key, v in (("rx_mb", vals[1]), ("tx_mb", vals[2])):
            if v is not None:
                out[key] = (out[key] or 0.0) + v * dt
    return out


def read_index(path: Path) -> list[dict]:
    keys = ("label", "server", "log_start", "log_end", "clock_start", "clock_end", "batch", "context", "cell_id")
    out = []
    for line in path.read_text().splitlines() if path.is_file() else []:
        parts = line.split("\t")
        if len(parts) == len(keys) - 1:
            parts.append("")
        if len(parts) == len(keys):
            out.append(dict(zip(keys, parts)))
    return out


def _summarise(run: Path, reference: list[dict] | None, expert_bytes: int | None) -> dict:
    rows = [json.loads(x) for x in (run / "rows.jsonl").read_text().splitlines() if x.strip()]
    manifest_path = run / "campaign.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    coverage_errors = coverage(manifest, rows)
    if reference is not None:
        refs = [r for r in reference if r.get("cell") == "gate" and r.get("stream", 0) == 0]
        current = {(r.get("label"), r.get("context"), r.get("prompt"), r.get("sampler")) for r in rows
                   if r.get("cell") == "gate" and r.get("stream", 0) == 0}
        supplied = {(r.get("label"), r.get("context"), r.get("prompt"), r.get("sampler")) for r in refs}
        if len(supplied) != len(refs) or not current or current != supplied:
            coverage_errors.append("required reference coverage is empty, duplicated or differs")
        reference_cells = {}
        for r in reference:
            coverage_errors.extend("reference: " + e for e in row_errors(r))
            if r.get("model") != WIRE_MODEL:
                coverage_errors.append("reference: missing or changed model")
            reference_cells.setdefault(r.get("cell_id") or cell_key(r), []).append(r)
        for rs in reference_cells.values():
            coverage_errors.extend("reference: " + e for e in peer_evidence(rs)[0])
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.get("cell_id") or cell_key(r), []).append(r)
    cells = []
    for key, rs in groups.items():
        cid = rs[0].get("cell_id")
        label, cell, batch, context, sampler, draft = cell_key(rs[0])
        c = {"cell_id": cid, "label": label, "cell": cell, "batch": batch, "context": context, "sampler": sampler, "draft": draft}
        c.update(summarise_cell(rs))
        if cell == "admit":
            c.update(admit_summary(rs))
        cells.append(c)
    server_facts = {}
    for server in (manifest or {}).get("servers", []):
        log = run / f"{server['name']}.log"
        text = log.read_bytes()[:server.get("startup_bytes", 0)].decode(errors="replace") if log.is_file() else ""
        server_facts[server["name"]] = dict(server, startup=startup_facts(text))
    for planned in (manifest or {}).get("cells", []):
        found = next((c for c in cells if c["cell_id"] == planned["id"]), None)
        if found is None:
            found = dict(cell_id=planned["id"], cell=planned["mode"], **{k: planned[k] for k in
                         ("label", "batch", "context", "sampler", "draft")}, **summarise_cell([]))
            cells.append(found)
        found.update(server=planned["server"], exit_code=planned.get("exit_code"), planned_status=planned.get("status"),
                     startup=server_facts.get(planned["server"], {}).get("startup", {}), events=log_facts(""))
        if planned.get("status") != "complete" or planned.get("exit_code") != 0:
            found["status"] = "incomplete"
    servers = []
    for ix in read_index(run / "index.tsv"):
        log = run / f"{ix['server']}.log"
        data = log.read_bytes()[int(ix["log_start"]):int(ix["log_end"])].decode(errors="replace") if log.is_file() else ""
        mem = samples(run / f"{ix['server']}.gpu.csv", float(ix["clock_start"]), float(ix["clock_end"]))
        comp = slot_bytes(int(ix["context"]))
        slots = int(ix["batch"]) * comp["total"]
        split = {"source": "computed per-slot arithmetic; weights from shard bytes; overhead = measured peak - the rest",
                 "experts": expert_bytes, "kv_and_state": slots,
                 "overhead_and_dense": (mem["peak_mib"] * 2**20 - slots - expert_bytes)
                 if mem["peak_mib"] is not None and expert_bytes is not None else None}
        startup = server_facts.get(ix["server"], {}).get("startup", {})
        for c in cells:
            if c["cell_id"] == ix.get("cell_id"):
                c.update(server=ix["server"], startup=startup, events=log_facts(data))
        servers.append({**ix, "startup": startup, "events": log_facts(data), **mem, "memory_split": split,
                        "expert_residency": "1.0 by construction on main (every shard uploaded, cuda_tfq6_pack.zig:131)"})
    checks = gate(rows, reference)
    margin = [dict(label=r["label"], **margins(r.get("top_logprobs") or [])) for r in rows if r.get("prompt") == "tool"]
    recall = [{"label": r["label"], "context": r["context"], "found": "4-1-9-3-8" in (r.get("text_tail") or "")}
              for r in rows if str(r.get("prompt", "")).startswith("recall-")]
    missing = sorted(({what for _, _, what in PAIRS} | {"resumed == fresh"}) - {c["check"] for c in checks})
    if reference is not None and not any(c["check"] == "pinned reference" for c in checks):
        coverage_errors.append("required reference contributed no comparisons")
    complete = not coverage_errors and not missing and bool(checks) and all(c["status"] == "equal" for c in checks)
    status = "passed" if complete else "incomplete" if coverage_errors or missing else "failed"
    return {"schema": 2, "status": status, "coverage_errors": coverage_errors, "campaign": manifest, "cells": cells, "servers": list(server_facts.values()), "measurements": servers, "gate": checks, "missing_checks": missing,
            "tool_margin": margin, "recall": recall,
            "gate_passed": complete}


def summarise(run, reference, expert_bytes):
    try:
        return _summarise(run, reference, expert_bytes)
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        return dict(schema=2, status="incomplete", gate_passed=False, cells=[], servers=[], gate=[], missing_checks=[],
                    coverage_errors=["malformed or missing campaign evidence: " + type(exc).__name__])


def main(argv=None) -> int:
    p = PublicArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--reference", type=Path, help="rows.jsonl of the pinned reference run")
    p.add_argument("--expert-bytes", type=int)
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    try:
        ref = [json.loads(x) for x in a.reference.read_text().splitlines() if x.strip()] if a.reference else None
        doc = summarise(a.run, ref, a.expert_bytes)
        (a.output or a.run / "summary.json").write_text(json.dumps(doc, indent=1) + "\n")
    except Exception as exc:  # noqa: BLE001 - the CLI must not expose operator inputs
        print(diagnostic(exc, "summary input/output"), file=sys.stderr)
        return 1
    for c in doc["gate"]:
        if c["status"] != "equal":
            print(f"GATE {c['status']}: {c['check']} {c['left']} vs {c['right']} {c['prompt']} {c['sampler']} {c['first_difference']}")
    print(f"gate {doc['status']}: {len(doc['gate'])} comparisons, {len(doc['cells'])} cells")
    for error in doc["coverage_errors"]:
        print("INCOMPLETE: " + error)
    if doc["missing_checks"]:
        print("not compared (a server did not start or a cell failed): " + "; ".join(doc["missing_checks"]))
    return 0 if doc["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
