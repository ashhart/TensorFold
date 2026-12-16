"""Summarise EK evidence; qualification requires a complete valid campaign and all exact comparisons."""
import argparse
import collections
import hashlib
import json
import math
import re
import sys
import ek_prompts
from ek_stream import row_errors, speculative_counts
from ek_campaign import TOOL_TOKENS, coverage, make_manifest, peer_evidence, plan_comparisons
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
    """Per position top-1 minus runner-up finite logprob; the smallest one is the tool call's margin."""
    gaps = []
    for entry in top:
        values = sorted((v for v in (entry if isinstance(entry, dict) else {}).values()
                         if isinstance(v, (int, float)) and math.isfinite(v)), reverse=True)
        gaps.append(values[0] - values[1] if len(values) > 1 else None)
    known = [(g, i) for i, g in enumerate(gaps) if g is not None]
    low = min(known) if known else (None, None)
    return {"min_margin": low[0], "min_at": low[1], "first8": gaps[:8], "gaps": gaps}


IDENTITY = ("label", "cell", "batch", "context", "sampler", "draft", "probe", "stream", "prompt", "seed")
CAP = "TENSORFOLD_CUDA_MEMORY_LIMIT_GB"
RUNTIME = ("status", "exit_code", "startup_bytes")


def cells_from_rows(rows: list[dict]) -> list[dict]:
    """Observed rows as plan cells: a diagnostic comparison list when the manifest is absent."""
    cells = {}
    for r in rows:
        cells.setdefault(r.get("cell_id"), dict(id=r.get("cell_id"), label=r.get("label"), mode=r.get("cell"),
                         context=r.get("context"), batch=r.get("batch"), expected=[]))["expected"].append(r)
    return list(cells.values())


def gate(rows: list[dict], specs: list[dict] | None = None, prompts: dict | None = None,
         reference: list[dict] | None = None) -> list[dict]:
    """Planned comparisons and every row against its reference row; an absent endpoint is MISSING, never skipped."""
    at, out, sources = collections.defaultdict(list), [], (prompts or {}).get("prompts") or {}
    specs = plan_comparisons(cells_from_rows(rows)) if specs is None else specs
    for r in rows:
        at[(r.get("cell_id"), r.get("probe"), r.get("stream"))].append(r)

    def one(key):
        found = at.get(tuple(key), []) if key else []
        return found[0] if len(found) == 1 else None
    name = lambda key: "/".join(map(str, key)) if key else None  # noqa: E731
    jobs = [(x.get("id"), x["check"], name(x.get("left")), name(x["right"]), one(x.get("left")), one(x["right"]),
             x.get("offset", 0)) for x in specs]
    pinned = {tuple(r.get(k) for k in IDENTITY): r for r in reference or []}
    for i, r in enumerate(rows if reference is not None else []):
        key = name((r.get("cell_id"), r.get("probe"), r.get("stream")))
        jobs.append((f"r{i:05d}", "pinned reference", "reference/" + key, key, pinned.get(tuple(r.get(k) for k in IDENTITY)), r, 0))
    for cid, what, left_name, right_name, left, right, offset in jobs:
        out.append(dict(id=cid, check=what, left=left_name, right=right_name, prompt=(right or {}).get("prompt"),
                        context=(right or {}).get("context"), status="missing", first_difference=None))
        if left is None or right is None:
            continue
        bad = any(row_errors(x) or x.get("model") != WIRE_MODEL for x in (left, right))
        if not bad and what == "resumed == fresh":  # the resumed input is the pinned source prompt plus its prefix
            ids = (sources.get(left.get("prompt")) or {}).get("ids")
            bad = ids is None or ek_prompts.digest(ids + left["token_ids"][:offset]) != right.get("prompt_sha256")
        elif not bad:
            bad = left.get("prompt_sha256") != right.get("prompt_sha256")
        left_ids, right_ids = left.get("token_ids"), right.get("token_ids")
        diff = first_difference(left_ids[offset:], right_ids) if isinstance(left_ids, list) and isinstance(right_ids, list) else None
        out[-1].update(status="error" if bad else "equal" if diff is None else "differs", first_difference=diff)
    return out


def receipts(run: Path) -> tuple:
    """(verified prompt doc, its file digest, missing receipts) of one run: engine head, binary, device, prompts."""
    try:
        meta = json.loads((run / "meta.json").read_text())
    except (OSError, ValueError):
        meta = {}
    meta = meta if isinstance(meta, dict) else {}
    missing = [what for what, key, form in (("engine head", "head", "[0-9a-f]{40}"), ("binary sha256", "binary_sha256",
               "[0-9a-f]{64}"), ("selected device", "device", "[0-9]+")) if not re.fullmatch(form, str(meta.get(key)))]
    try:
        digest = hashlib.sha256((run / "prompts.json").read_bytes()).hexdigest()
        if (run / "prompts.sha256").read_text().strip() != digest:
            raise ValueError("prompt receipt differs")
        return ek_prompts.load(run / "prompts.json"), digest, missing
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, None, missing + ["verified prompt file"]


def campaign(run: Path | None) -> dict | None:
    path = run / "campaign.json" if run else None
    return json.loads(path.read_text()) if path and path.is_file() else None


def bind(run: Path, manifest: dict, prompts: dict | None) -> tuple:
    """(intended comparisons, errors): plan.txt rebuilt with the verified prompts must equal the stored servers, cells,
    requests (prompt hashes, seeds, lengths, resume links), prompt lengths and every comparison edge."""
    try:
        want = make_manifest((run / "plan.txt").read_text().removesuffix("\n"), prompts, manifest.get("long"))
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, StopIteration):
        return None, ["intended plan (plan.txt rebuilt with the verified prompt file)"]
    errors = [f"plan binding: changed {k}" for k in ("model", "intended_plan", "prompt_tokens") if manifest.get(k) != want[k]]
    for part, key in (("servers", "name"), ("cells", "id")):
        got = manifest.get(part) or []
        errors += [f"plan binding: {len(got)} {part}, intended {len(want[part])}"] if len(got) != len(want[part]) else []
        for w, g in zip(want[part], got):
            changed = [k for k, v in w.items() if k not in RUNTIME and g.get(k) != v]
            errors += [f"plan binding: {w[key]} changed {', '.join(changed)}"] if changed else []
    stored, by = manifest.get("comparisons"), collections.defaultdict(list)
    for x in stored if isinstance(stored, list) else []:
        by[x.get("id") if isinstance(x, dict) else None].append(x)
    for w in want["comparisons"]:
        got = by.pop(w["id"], [])
        if got != [w]:
            what = "missing" if not got else "duplicated" if len(got) > 1 else "changed " + ", ".join(
                k for k in sorted({*w, *got[0]}) if got[0].get(k) != w.get(k))
            errors.append(f"comparison {w['id']} ({w['check']}): {what}")
    errors += [f"comparison {k}: not in the intended plan" for k in by]
    return want["comparisons"], errors + ([] if isinstance(stored, list) else ["expected comparison list"])


def margin_setting(value) -> bool:
    """A finite threshold >= 0 and, when given, a position inside the tool probe's planned tokens."""
    limit, at = value if isinstance(value, tuple) and len(value) == 2 else (None, None)
    real = lambda x, kind: isinstance(x, kind) and not isinstance(x, bool)  # noqa: E731
    return real(limit, (int, float)) and math.isfinite(limit) and limit >= 0 and (
        at is None or real(at, int) and 0 <= at < TOOL_TOKENS)


def parse_margin(text: str) -> tuple:
    """--tool-margin MAX[@POSITION]; anything else is a typed argument error (exit 2)."""
    limit, _, at = text.partition("@")
    try:
        value = (float(limit), int(at) if at else None)
    except ValueError:
        value = None
    if not margin_setting(value):
        raise argparse.ArgumentTypeError(f"MAX must be finite and >= 0, POSITION in 0..{TOOL_TOKENS - 1}")
    return value


def conditions(manifest: dict | None, prompts: dict | None, rows: list[dict], measured: list[dict],
               tool_margin: tuple | None) -> dict:
    """Requested conditions, each established only by its own receipt; equal tokens alone establish none."""
    m, state = manifest or {}, lambda ok: "established" if ok else "not_established"  # noqa: E731
    out = {"fixed_vs_automatic_chunks": ("missing", "no engine interface selects or attests fixed/automatic prefill "
                                         "chunks; budget-plain is a prefill pacing arm only")}
    server = {c.get("label"): c.get("server") for c in m.get("cells") or []}
    applied = {s.get("name"): s.get("effective") for s in m.get("servers") or []}
    roomy, capped = (applied.get(server.get(k)) for k in ("roomy-plain", "capped-plain"))
    peak = [{x.get("label"): x.get("peak_mib") for x in measured}.get(k) for k in ("roomy-plain", "capped-plain")]
    if not roomy or not capped or None in peak:
        out["less_vs_more_free_memory"] = ("missing", "no applied settings or memory samples for roomy and capped")
    else:
        device = roomy.get("CUDA_VISIBLE_DEVICES")
        ok = (roomy.get(CAP) is None and capped.get(CAP) and device is not None
              and device == capped.get("CUDA_VISIBLE_DEVICES") and peak[1] < peak[0])
        out["less_vs_more_free_memory"] = (state(ok), f"cap {roomy.get(CAP)} vs {capped.get(CAP)} on device {device}, "
                                           f"peak {peak[0]} vs {peak[1]} MiB")
    tools = [margins(r.get("top_logprobs") or [])["gaps"] for r in rows if r.get("prompt") == "tool" and r.get("role") == "probe"]
    if tool_margin is None:
        out["tight_margin_tool_call"] = ("missing", "no lead-selected threshold (ek_parse --tool-margin MAX[@POSITION])")
    elif not margin_setting(tool_margin):
        out["tight_margin_tool_call"] = ("invalid", f"threshold must be finite and >= 0, position in 0..{TOOL_TOKENS - 1}")
    else:  # the requested position must be recorded in every tool probe; nothing stands in for an absent margin
        limit, at = tool_margin
        picked = [(min(g) if at is None else g[at]) if g and None not in g and (at is None or at < len(g)) else None
                  for g in tools]
        ok = bool(picked) and None not in picked and all(math.isfinite(v) and v <= limit for v in picked)
        out["tight_margin_tool_call"] = (state(ok), f"{len(tools)} tool probes, finite top-two margin <= {limit} at {at}, "
                                         f"recorded in {len(picked) - picked.count(None)}")
    long = m.get("long")
    pinned = ((prompts or {}).get("prompts") or {}).get(f"recall-{long}")
    count = (m.get("prompt_tokens") or {}).get(f"recall-{long}")
    if not isinstance(long, int) or not pinned or count is None:
        out["long_recall"] = ("missing", "no requested long extent or pinned long recall prompt")
    else:
        budget = ek_prompts.target_tokens(long, prompts["generate"])
        seen = {(r.get("usage") or {}).get("prompt_tokens") for r in rows if r.get("prompt") == f"recall-{long}"}
        ok = count == len(pinned["ids"]) and ek_prompts.PIN_LOW * budget <= count <= budget and seen == {count}
        out["long_recall"] = (state(ok), f"recall-{long}: pinned {count} of a {budget}-token budget, served {sorted(seen, key=str)}")
    return {k: dict(status=v[0], reason=v[1]) for k, v in out.items()}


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


def _summarise(run: Path, reference: list[dict] | None, expert_bytes: int | None, reference_run: Path | None = None,
               tool_margin: tuple | None = None) -> dict:
    rows = [json.loads(x) for x in (run / "rows.jsonl").read_text().splitlines() if x.strip()]
    manifest = campaign(run)
    coverage_errors = coverage(manifest, rows)
    prompts, digest, missing = receipts(run)
    if reference is not None:  # the reference run is bound to its own plan and verified prompts like the current one
        ref_prompts, ref_digest, ref_missing = receipts(reference_run) if reference_run else (None, None, ["run receipts"])
        ref_manifest = campaign(reference_run)
        missing += ["reference " + x for x in ref_missing + (bind(reference_run, ref_manifest, ref_prompts)[1] if ref_manifest else [])]
        if ref_digest != digest:
            coverage_errors.append("reference pinned a different prompt file")
        current = collections.Counter(tuple(r.get(k) for k in IDENTITY) for r in rows)
        supplied = collections.Counter(tuple(r.get(k) for k in IDENTITY) for r in reference)
        if not current or current != supplied or max(supplied.values()) > 1:
            coverage_errors.append("required reference coverage is empty, duplicated or differs")
        coverage_errors.extend("reference: " + e for e in coverage(ref_manifest, reference))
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
    plan_cells = (manifest or {}).get("cells") or cells_from_rows(rows)
    specs, errors = bind(run, manifest, prompts) if manifest else (plan_comparisons(plan_cells), [])
    missing += errors  # the intended edges are evaluated even when the stored list lost or changed one
    if specs is None:
        specs = manifest["comparisons"] if isinstance(manifest.get("comparisons"), list) else []
    checks = gate(rows, specs, prompts, reference)
    claimed = {tuple(x[k]) for x in specs for k in ("left", "right") if x.get(k)}
    missing += ["unpaired " + "/".join(map(str, key)) for key in ((c["id"], e["probe"], e["stream"]) for c in plan_cells
                for e in c.get("expected") or []) if key not in claimed]
    missing += [f"{c['id']} {c['check']}: {c['left']} vs {c['right']}" for c in checks if c["status"] == "missing"]
    indexed = collections.Counter(ix.get("cell_id") for ix in read_index(run / "index.tsv"))
    missing += [f"index receipt {c['id']}" for c in (manifest or {}).get("cells") or [] if indexed[c["id"]] != 1]
    margin = [dict(label=r["label"], **margins(r.get("top_logprobs") or [])) for r in rows if r.get("prompt") == "tool"]
    recall = [{"label": r["label"], "context": r["context"], "found": "4-1-9-3-8" in (r.get("text_tail") or "")}
              for r in rows if str(r.get("prompt", "")).startswith("recall-")]
    exact = not coverage_errors and not missing and bool(checks) and all(c["status"] == "equal" for c in checks)
    conds = conditions(manifest, prompts, rows, servers, tool_margin)
    complete = exact and all(c["status"] == "established" for c in conds.values())
    differs = any(c["status"] == "differs" for c in checks) or not (coverage_errors or missing)
    status = "passed" if complete else "exact_only" if exact else "failed" if differs else "incomplete"
    return {"schema": 2, "status": status, "coverage_errors": coverage_errors, "campaign": manifest, "cells": cells, "servers": list(server_facts.values()), "measurements": servers, "gate": checks, "missing_checks": missing,
            "tool_margin": margin, "recall": recall, "conditions": conds, "exact_passed": exact,
            "gate_passed": complete}


def summarise(run, reference, expert_bytes, reference_run=None, tool_margin=None):
    try:
        return _summarise(run, reference, expert_bytes, reference_run, tool_margin)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as exc:
        reason = "malformed or missing campaign evidence: " + type(exc).__name__
        return dict(schema=2, status="incomplete", gate_passed=False, exact_passed=False, cells=[], servers=[], gate=[],
                    conditions={}, missing_checks=[reason], coverage_errors=[reason])


def main(argv=None) -> int:
    p = PublicArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--reference", type=Path, help="rows.jsonl of the pinned reference run")
    p.add_argument("--expert-bytes", type=int)
    p.add_argument("--output", type=Path)
    p.add_argument("--tool-margin", type=parse_margin,
                   help="lead-selected tight-margin threshold for the tool probe: MAX[@POSITION]")
    p.add_argument("--scope", choices=("full", "exact"), default="full",
                   help="exit 0 on full qualification (default), or on token equality alone")
    a = p.parse_args(argv)
    try:
        ref = [json.loads(x) for x in a.reference.read_text().splitlines() if x.strip()] if a.reference else None
        doc = summarise(a.run, ref, a.expert_bytes, a.reference.parent if a.reference else None, a.tool_margin)
        (a.output or a.run / "summary.json").write_text(json.dumps(doc, indent=1) + "\n")
    except Exception as exc:  # noqa: BLE001 - the CLI must not expose operator inputs
        print(diagnostic(exc, "summary input/output"), file=sys.stderr)
        return 1
    for c in doc["gate"]:
        if c["status"] not in ("equal", "missing"):
            print(f"GATE {c['status']}: {c['id']} {c['check']} {c['left']} vs {c['right']} {c['first_difference']}")
    print(f"gate {doc['status']}: {len(doc['gate'])} comparisons, {len(doc['cells'])} cells")
    for error in doc["coverage_errors"]:
        print("INCOMPLETE: " + error)
    for item in doc["missing_checks"]:
        print("MISSING: " + item)
    for name, c in doc["conditions"].items():
        if c["status"] != "established":
            print(f"CONDITION {c['status']}: {name}: {c['reason']}")
    return 0 if doc["gate_passed"] or (a.scope == "exact" and doc["exact_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
