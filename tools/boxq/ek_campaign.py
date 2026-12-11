"""Persist the intended EK matrix and verify every planned probe and peer."""
import collections
import shlex
import ek_prompts
from ek_stream import drafted_probe, row_errors, speculative_counts
from ek_diagnostics import WIRE_MODEL


AXES = {"solo-draft": "drafted == plain", "batched-plain": "solo == batched", "batched-draft": "drafted batched == plain",
        "budget-plain": "prefill pacing changed == default", "roomy-plain": "auto lanes == one lane",
        "capped-plain": "less free memory == more"}
TOOL_TOKENS = 48  # the designated tool-call probe's planned length


def oracle_requests(of, ctx, seeds, doc):
    """Plain solo requests repeating every admission request, and every shifted-seed batch stream past stream 0."""
    gen, seed = doc["generate"], ek_prompts.SEED
    if of == "admit":
        late = next(n for n in doc["prompts"] if n.startswith("admit-"))
        return [(f"{k}-4096", "greedy", None, gen * 4) for k in ek_prompts.KINDS] + [(late, "greedy", None, gen)]
    return [(f"{ek_prompts.KINDS[i % 3]}-{ctx}", "seeded", seed + i, gen) for i in range(1, seeds)]


def probes(cell, doc):
    mode, ctx, batch = cell["mode"], cell["context"], cell["batch"]
    gen, seed = doc["generate"], ek_prompts.SEED
    out = []
    def add(probe, stream, prompt, sampler, role, tokens, seed=None, **extra):
        r = dict(probe=probe, stream=stream, prompt=prompt, sampler=sampler, role=role, expected_tokens=tokens,
                 model=WIRE_MODEL, seed=seed, **extra)
        if role != "resumed":
            r["prompt_sha256"] = ek_prompts.digest(doc["prompts"][prompt]["ids"])
        else:
            r["source_prompt_sha256"] = ek_prompts.digest(doc["prompts"][f"json-{ctx}"]["ids"])
        out.append(r)
    if mode == "gate":
        names = [(f"{k}-{ctx}", s) for k in (*ek_prompts.KINDS, "recall") for s in ("greedy", "seeded")]
        for name, sampler in [*names, ("tool", "greedy")]:
            for i in range(batch):
                prompt = name if i == 0 else f"{ek_prompts.KINDS[i % 3]}-{ctx}"
                add(f"{name}:{sampler}", i, prompt, sampler if i == 0 else "greedy",
                    "probe" if i == 0 else "companion", TOOL_TOKENS if name == "tool" and i == 0 else gen,
                    seed if i == 0 and sampler == "seeded" else None)
        add("resumed", 0, f"resumed-{ctx}", "greedy", "resumed", gen - gen // 2,
            resumed_from=f"json-{ctx}", resume_offset=gen // 2, original_expected_tokens=gen)
    elif mode == "batch":
        for i in range(batch):
            add("batch", i, f"{ek_prompts.KINDS[i % 3]}-{ctx}", cell["sampler"], "stream", gen,
                seed + i if cell["sampler"] == "seeded" else None)
    elif mode == "admit":
        for i in range(4):
            prompt = f"{ek_prompts.KINDS[i]}-4096" if i < 3 else next(n for n in doc["prompts"] if n.startswith("admit-"))
            add("admit", i, prompt, "greedy", "stream", gen * 4 if i < 3 else gen)
    elif mode == "oracle":
        for i, (prompt, sampler, s, tokens) in enumerate(oracle_requests(cell["of"], ctx, cell["seeds"], doc)):
            add(f"oracle:{i}", 0, prompt, sampler, "oracle", tokens, s)
    else:
        raise ValueError("unknown cell mode")
    return out


def is_oracle(cell, e):
    return e.get("role") == "oracle" or (cell["label"] == "solo-plain" and e.get("role") == "probe")


def plan_comparisons(cells):
    """Every claimed row against the plain solo row of its request (prompt, sampler, seed, length), or its source."""
    key = lambda e: (e["prompt"], e["sampler"], e.get("seed"), e["expected_tokens"])  # noqa: E731
    oracles = collections.defaultdict(list)
    for c in cells:
        for e in c["expected"]:
            if is_oracle(c, e):
                oracles[key(e)].append((c["context"], [c["id"], e["probe"], e["stream"]]))
    out = []
    for c in cells:
        for e in c["expected"]:
            right = [c["id"], e["probe"], e["stream"]]
            if e.get("role") == "resumed":
                spec = dict(check="resumed == fresh", left=[c["id"], f"{e['resumed_from']}:greedy", 0], right=right,
                            offset=e["resume_offset"])
            elif not is_oracle(c, e):
                found = sorted(oracles[key(e)], key=lambda o: (o[0] != c["context"], o[0]))
                check = (f"solo == batch B={c['batch']}" if c["mode"] == "batch" else "admission == serial"
                         if c["mode"] == "admit" else AXES.get(c["label"], f"{c['label']} == solo-plain"))
                spec = dict(check=check, left=found[0][1] if found else None, right=right)
            else:
                continue
            out.append(dict(id=f"x{len(out):05d}", **spec))
    return out


def make_manifest(plan, doc, long=None):
    servers, cells = [], []
    for line in plan.splitlines():
        words = shlex.split(line)
        kind, name, rest = words[0], words[1], words[2:]
        if kind == "SERVER":
            servers.append(dict(name=name, parallel=rest[0], context=int(rest[1]), requested_drafter=rest[2],
                                env=rest[3:], status="pending", exit_code=None, startup_bytes=0))
        else:
            mode, args = rest[0], rest[1:]
            opts = dict(zip(args[::2], args[1::2]))
            c = dict(id=f"c{len(cells):04d}", server=name, mode=mode, args=args, label=opts["--label"],
                     context=int(opts["--context"]), batch=int(opts.get("--batch", 4)),
                     draft=opts["--draft"], sampler=opts.get("--sampler", "greedy"), status="pending", exit_code=None,
                     model=WIRE_MODEL)
            if mode == "oracle":
                c.update(of=opts.get("--of", "batch"), seeds=int(opts.get("--seeds", 1)))
            c["expected"] = probes(c, doc)
            cells.append(c)
    if len({s["name"] for s in servers}) != len(servers):
        raise ValueError("duplicate server name")
    return dict(schema=2, status="running", model=WIRE_MODEL, servers=servers, cells=cells, long=long, intended_plan=plan,
                prompt_tokens={n: len(p["ids"]) for n, p in doc["prompts"].items()}, comparisons=plan_comparisons(cells))


def peer_evidence(rows):
    errors = []
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r.get("probe", "cell")].append(r)
    overlaps = {}
    for probe, peers in groups.items():
        wanted = peers[0].get("peer_count", peers[0].get("batch", 1))
        if len(peers) != wanted or {r.get("stream") for r in peers} != set(range(wanted)):
            errors.append(f"{probe}: missing or duplicate peers")
        spans = [(r["batches"][0][0], r["batches"][-1][0]) for r in peers if r.get("batches")]
        overlap = max(0, min(e for _, e in spans) - max(s for s, _ in spans)) if len(spans) == len(peers) else 0
        overlaps[probe] = overlap
        if wanted > 1 and overlap <= 0:
            errors.append(f"{probe}: no common decode overlap")
        if peers[0].get("draft") == "on" and not any((speculative_counts(r) or {}).get("accepted", 0) > 0 for r in peers):
            errors.append(f"{probe}: no accepted proposal")
        for r in peers:
            if drafted_probe(r):
                if not (speculative_counts(r) or {}).get("accepted", 0):
                    errors.append(f"{probe}: designated probe has no accepted proposal")
            cached = ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            if r.get("role") == "resumed" or str(r.get("prompt", "")).startswith("resumed-"):
                if type(cached) is not int or cached <= 0:
                    errors.append(f"{probe}: no cached tokens")
            elif r.get("cell") == "gate" and r.get("role") == "probe" and cached != 0:
                errors.append(f"{probe}: missing cold control")
    return errors, overlaps


def coverage(manifest, rows):
    errors = []
    if not manifest or manifest.get("schema") != 2:
        return ["missing campaign manifest"]
    if manifest.get("status") != "finished":
        errors.append("campaign did not finish")
    if manifest.get("model") != WIRE_MODEL:
        errors.append("missing or changed campaign model")
    servers = manifest.get("servers") or []
    if not servers or any(s.get("status") != "ready" for s in servers):
        errors.append("not every planned server was ready")
    cells = manifest.get("cells") or []
    if not cells:
        errors.append("empty cell matrix")
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get("cell_id")].append(r)
    for c in cells:
        cid, observed = c["id"], by.pop(c["id"], [])
        if c.get("model") != WIRE_MODEL:
            errors.append(f"{cid}: missing or changed planned model")
        if c.get("status") != "complete" or type(c.get("exit_code")) is not int or c["exit_code"] != 0:
            errors.append(f"{cid}: cell incomplete (exit {c.get('exit_code')})")
        expected = c.get("expected") or []
        if not expected or len(observed) != len(expected):
            errors.append(f"{cid}: expected {len(expected)} rows, observed {len(observed)}")
        identities = collections.defaultdict(list)
        for r in observed:
            identities[(r.get("probe"), r.get("stream"))].append(r)
            for key in ("label", "batch", "context", "draft", "model"):
                if r.get(key) != c.get(key):
                    errors.append(f"{cid}: changed {key}")
        for planned in expected:
            if planned.get("model") != WIRE_MODEL:
                errors.append(f"{cid}: missing or changed expected model")
            found = identities.pop((planned["probe"], planned["stream"]), [])
            if len(found) != 1 or any(found[0].get(k) != v for k, v in planned.items()):
                errors.append(f"{cid}: missing or changed probe {planned['probe']} peer {planned['stream']}")
        if identities:
            errors.append(f"{cid}: unexpected peers")
        errors.extend(f"{cid}: {e}" for e in peer_evidence(observed)[0])
    if by:
        errors.append("rows outside planned cells")
    for i, r in enumerate(rows):
        errors.extend(f"row {i}: {e}" for e in row_errors(r))
    return errors
