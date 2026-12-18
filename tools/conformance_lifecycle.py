"""The conformance kit's lifecycle gates: a cancelled reply and an evicted prompt leave the server as a fresh one.

- cancel: a streamed reply is closed mid-way. The server must count the disconnect, stay healthy, settle back to the
  census it showed before the cut (``GET /v1/load``: running, waiting, active chat requests, free lanes, and each
  pool's promised and unheld tokens), and answer the same request again exactly as its solo reply. A reply that
  ended before the cut, or a cut the server did not count, fails the gate as vacuous.
- evict: the chat's last turn (the cache-off server's history) is asked twice, so the second resumes from the kept
  prompt; the profile's fill prompts then push it out of the prompt cache. Asked once more it must equal the cache-off
  server's reply, resume fewer tokens than before, and leave the census as it was. Nothing cached before the fill
  fails as vacuous; the same cached count after it fails as not evicted.

Each gate first waits for the server to go idle (no request running, queued or open), up to the block's ``settle_s``
or else the profile's (default 60 s): a server that prefills a chat's next turn in the background after each reply
needs longer. A server that does not go idle in time fails the gate; it is never compared against a busy census. The
census holds only the fields the server reports (a server without ``capacity.lanes_free`` is compared without it).

Each gate reads its block from the profile (``cancel``, ``evict``); a family without the capability names the gate
under the profile's ``skip`` with a reason. ``--plant cancel`` asks the repeat after each cut with another seed;
``--plant evict`` sends no fill prompts, so nothing is evicted.
"""
import http.client
import json
import re
import socket
import time
import urllib.parse

from conformance import equal_line, last_turn, tally

DISCONNECTS = re.compile(r"^tensorfold:client_disconnections_total (\d+)$", re.M)


def _whole(value) -> bool:
    return type(value) is int and value >= 0


def _loads(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    try:
        return json.loads(raw, parse_constant=reject)
    except RecursionError as exc:
        raise ValueError("deeply nested JSON") from exc


def census(client):
    """The counts an idle server must return to, from ``GET /v1/load``; None when it serves none."""
    status, raw = client.get("/v1/load")
    try:
        doc = _loads(raw) if status == 200 else None
    except ValueError:
        doc = None
    if not isinstance(doc, dict) or "running" not in doc:
        return None
    running, waiting = doc.get("running"), doc.get("waiting")
    active_block = doc.get("http_active")
    if active_block is not None and not isinstance(active_block, dict):
        return None
    active = active_block.get("chat_completions") if isinstance(active_block, dict) else None
    if not _whole(running) or not _whole(waiting) or (active is not None and not _whole(active)):
        return None
    out = {"running": running, "waiting": waiting, "active": active}
    capacity = doc.get("capacity")
    if capacity is not None and not isinstance(capacity, dict):
        return None
    capacity = capacity or {}
    if "lanes_free" in capacity:
        if not _whole(capacity["lanes_free"]):
            return None
        out["lanes_free"] = capacity["lanes_free"]
    raw_pools = capacity.get("pools")
    if raw_pools is not None and not isinstance(raw_pools, list):
        return None
    pools = [p for p in raw_pools or [] if isinstance(p, dict)]
    if pools:
        parsed_pools = []
        for p in pools:
            promised, free = p.get("promised_tokens"), unheld(p)
            if (promised is not None and not _whole(promised)) or free is None:
                return None
            parsed_pools.append({"promised": promised, "unheld": free})
        out["pools"] = parsed_pools
    return out


def unheld(pool: dict):
    """A pool's tokens no request holds: available plus reclaimable."""
    if not isinstance(pool, dict):
        return None
    avail = pool.get("available_tokens")
    reclaim = pool.get("reclaimable_tokens")
    avail = 0 if avail is None else avail
    reclaim = 0 if reclaim is None else reclaim
    if not _whole(avail) or not _whole(reclaim):
        return None
    return avail + reclaim


def quiet(seen) -> bool:
    """No request running, queued or open."""
    if not isinstance(seen, dict):
        return False
    running, waiting, active = seen.get("running"), seen.get("waiting"), seen.get("active")
    return (_whole(running) and running == 0 and _whole(waiting) and waiting == 0
            and (active is None or (_whole(active) and active == 0)))


def idle(client, seconds: float):
    """The census once the server is idle, or None when it is not idle within ``seconds``."""
    seen, held = settle(client, quiet, seconds)
    return seen if held else None


def wait_s(plan, spec: dict) -> float:
    """Seconds a gate waits for the server to settle: its block's, else the profile's, else 60."""
    return spec.get("settle_s", plan.profile.get("settle_s", 60))


def settle(client, until, seconds: float):
    """Polls the census until ``until(census)`` holds or the deadline passes; returns (census, held)."""
    deadline = time.monotonic() + seconds
    while True:
        seen = census(client)
        if seen is not None and until(seen):
            return seen, True
        if time.monotonic() >= deadline:
            return seen, False
        time.sleep(0.25)


def disconnects(client):
    """The server's count of replies a client left, from ``GET /metrics``; None when it reports none."""
    status, raw = client.get("/metrics")
    found = DISCONNECTS.search(raw.decode(errors="replace")) if status == 200 else None
    return int(found.group(1)) if found else None


def healthy(client) -> bool:
    status, raw = client.get("/health")
    try:
        doc = _loads(raw) if status == 200 else None
        return isinstance(doc, dict) and doc.get("status") == "ok"
    except ValueError:
        return False


def stream_cut(client, body: dict, after: int) -> dict:
    """Streams the request, reads ``after`` chunks, then closes the connection; reports what it saw before the cut."""
    out = {"chunks": 0, "ended": False}
    if type(after) is not int or after < 1:
        out["error"] = "ValueError: after must be a positive integer"
        return out
    url = urllib.parse.urlsplit(client.base)
    if url.scheme not in ("http", "https") or not url.hostname:
        out["error"] = "ValueError: invalid server URL"
        return out
    conn_cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(url.hostname, url.port, timeout=client.timeout)
    try:
        payload = json.dumps({"model": client.model, **body, "stream": True}, allow_nan=False)
        conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        sock, reply = conn.sock, conn.getresponse()
        if reply.status != 200:
            out["error"] = f"HTTP {reply.status}"
            return out
        while out["chunks"] < after:
            line = reply.readline()
            if not line:
                out["ended"] = True
                break
            data = line.decode(errors="replace").strip()
            if not data.startswith("data:"):
                continue
            data = data[5:].strip()
            if data == "[DONE]":
                out["ended"] = True
                break
            chunk = _loads(data)
            if not isinstance(chunk, dict):
                raise ValueError("SSE chunk is not an object")
            choices = chunk.get("choices", [])
            if not isinstance(choices, list) or any(not isinstance(c, dict) for c in choices):
                raise ValueError("SSE chunk choices are malformed")
            if any(c.get("finish_reason") for c in choices):
                out["ended"] = True
                break
            out["chunks"] += 1
        if sock is not None:
            sock.shutdown(socket.SHUT_RDWR)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()
    return out


def cancel_gate(pairs, cuts, settled, health, counted, base) -> dict:
    """cancel == solo: every repeat after a cut equals its solo reply, and every cut was clean and counted."""
    counts = tally(pairs)
    clean = sum(isinstance(c, dict) and type(c.get("chunks")) is int and c["chunks"] > 0
                and c.get("ended") is False and not c.get("error") for c in cuts)
    problems = []
    if not cuts:
        problems.append("no cancel cuts recorded (vacuous)")
    if base is None:
        problems.append("no idle census from GET /v1/load (busy past settle_s)")
    if clean < len(cuts):
        problems.append(f"{len(cuts) - clean} cuts came after the reply ended or failed (vacuous)")
    if type(counted) is not int or counted != len(cuts):
        problems.append(f"the server counted {counted} disconnects for {len(cuts)} cuts")
    if sum(settled) < len(cuts):
        problems.append(f"{len(cuts) - sum(settled)} censuses did not return to {base} (a lane or page held)")
    if sum(health) < len(cuts):
        problems.append(f"{len(cuts) - sum(health)} health checks not ok")
    passed = bool(pairs) and bool(cuts) and counts["unequal"] == 0 and counts["unverified"] == 0 and not problems
    line = (equal_line(counts) + f" after a cut; {clean}/{len(cuts)} cut mid-reply, {counted} disconnects counted, "
            f"{sum(settled)}/{len(cuts)} censuses back to {base}, {sum(health)}/{len(cuts)} healthy")
    if problems:
        line += "; " + "; ".join(problems)
    return {"gate": "cancel", "passed": passed, "counts": {**counts, "cuts": len(cuts), "clean": clean,
            "counted": counted, "settled": sum(settled)}, "line": line}


def cancel(runner, _fresh=None) -> dict:
    """Cuts the profile's prompt mid-reply, ``rounds`` times in each sampling mode, drafted."""
    spec, plan, client = runner.plan.profile.get("cancel") or {}, runner.plan, runner.client
    if "prompt" not in spec:
        return missing("cancel")
    wait = wait_s(plan, spec)
    bodies = {m: {**plan.ask(spec["prompt"], m, True), "max_tokens": spec.get("tokens", 256)} for m in plan.modes}
    solos = {m: runner.record("cancel-solo", (m,), client.post(b)) for m, b in bodies.items()}
    base = idle(client, wait)
    before = disconnects(client)
    pairs, cuts, settled, health = [], [], [], []
    for mode, body in bodies.items():
        for r in range(spec.get("rounds", 2)):
            cuts.append(stream_cut(client, body, spec.get("after_chunks", 4)))
            runner.rows.append({"kind": "cancel-cut", "key": [mode, r], **cuts[-1]})
            seen, held = settle(client, lambda s: base is not None and s == base, wait)
            settled.append(held)
            health.append(healthy(client))
            again = {**body, "seed": body["seed"] + 1} if plan.plant == "cancel" else body
            pairs.append((solos[mode], runner.record("cancel-again", (mode, r), client.post(again))))
    after = disconnects(client)
    counted = after - before if after is not None and before is not None else None
    return cancel_gate(pairs, cuts, settled, health, counted, base)


def filler(k: int, items: int) -> str:
    """A long prompt sharing no text with the chat, so keeping it pushes the chat out of the prompt cache."""
    parts = " ".join(f"part{(i + k) % 83}/{(i * 4093 + k) % 991}" for i in range(items))
    return f"Document {k}, a parts list: {parts}"


def evict_gate(fresh, warm, again, fills, held, base) -> dict:
    """evict == fresh: kept and evicted replies equal the cache-off reply, the eviction shows, the census holds."""
    pairs = [(fresh, w) for w in warm] + [(fresh, again)]
    counts = tally(pairs)
    kept = warm[-1].get("cached") if warm and isinstance(warm[-1], dict) else None
    now = again.get("cached") if isinstance(again, dict) else None
    failed = [i for i, f in enumerate(fills) if f.get("error")]
    problems = []
    if not warm:
        problems.append("no warm turns recorded (vacuous: nothing cached to evict)")
    elif type(kept) is not int or kept <= 0:
        problems.append(f"the kept turn resumed {kept} tokens (vacuous: nothing cached to evict)")
    elif type(now) is not int or now < 0 or now >= kept:
        problems.append(f"still resumed {now} of {kept} after {len(fills)} fill prompts (nothing evicted)")
    if failed:
        problems.append(f"fill prompts {failed} failed")
    if base is None:
        problems.append("no idle census from GET /v1/load (busy past settle_s)")
    elif not held:
        problems.append(f"census did not return to {base} (a lane or page held)")
    passed = bool(warm) and counts["unequal"] == 0 and counts["unverified"] == 0 and not problems
    line = (equal_line(counts) + f" against cache-off (kept, resumed, evicted); cached {kept} -> {now} after "
            f"{len(fills)} fill prompts; census {'back to ' + str(base) if held else 'changed'}")
    if problems:
        line += "; " + "; ".join(problems)
    return {"gate": "evict", "passed": passed, "counts": {**counts, "kept": kept, "evicted_to": now,
            "fills": len(fills)}, "line": line}


def evict(runner, fresh) -> dict:
    """Keeps the chat's last turn, fills the prompt cache past its budget, then asks the turn again."""
    spec, plan, client = runner.plan.profile.get("evict") or {}, runner.plan, runner.client
    if "fill_prompts" not in spec:
        return missing("evict")
    if fresh is None:
        return {"gate": "evict", "passed": False, "counts": {}, "line": "no cache-off server (pass --fresh-url or "
                                                                           "--binary)"}
    wait = wait_s(plan, spec)
    base = idle(client, wait)
    body = plan.body(last_turn(plan, fresh["greedy"]), "greedy", True, ignore_eos=False)
    warm = [runner.record("evict-kept", (i,), client.post(body)) for i in range(2)]
    fills = []
    for k in range(0 if plan.plant == "evict" else spec["fill_prompts"]):
        fill = plan.body([{"role": "user", "content": filler(k, spec.get("fill_items", 900))}], "greedy", True)
        fills.append(runner.record("evict-fill", (k,), client.post({**fill, "max_tokens": spec.get("fill_tokens", 1)})))
    again = runner.record("evict-again", (), client.post(body))
    _, held = settle(client, lambda s: base is not None and s == base, wait)
    return evict_gate(fresh["greedy"][-1], warm, again, fills, held, base)


def missing(name: str) -> dict:
    return {"gate": name, "passed": False, "counts": {},
            "line": f"the profile has no {name} block (add one, or name the gate under skip with a reason)"}
