#!/usr/bin/env python3
"""Gate 6 for Clef-Flash: two 16K readouts and a short one at once, judged from the server's TF_LANE_TRACE lines."""
# usage: clef_serving.py <url> <records> <trace file> [--long rec_39,rec_38] [--short rec_00] [--lanes 3] [--report FILE]
# The server runs with TF_LANE_TRACE=<trace file> and --parallel = --lanes. The records are clef_e2e.py's. Each phase's
# requests are the trace's new submit lines (exactly as many as sent), told apart by id; equal prompt lengths are
# matched in the order they were sent. Rules: every prompt call of a readout is ok and one piece of at most --piece
# rows, contiguous, the last holding its ok completion; no engine step overlaps another; a submit comes before its first
# call; at most 8 + lanes other steps run between a readout's turns (a step running at its submit counts). Then a
# client leaving inside a 16K readout must be cancelled mid-prompt (a failed call, or the cancel line of one taken
# between calls) and free its lane: of --lanes requests sent after, each makes its first call before any 16K one ends.
# The short request gives its alone bytes beside and after them.
import argparse
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

PREFERENCE_ROUNDS = 8  # lane_host_fill.zig: a long prompt's turn after eight skipped choices
STAGGER = 0.05  # seconds between a phase's sends, so equal-length requests submit in send order
_MAX_JSON_DEPTH = 128
_MAX_REPLY_BYTES = 16 << 20
_RECORD_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def _valid_http_base(url, *, http_only=False):
    if type(url) is not str or not url or any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError("URL must be an http:// or https:// URL without control characters")
    parsed = urllib.parse.urlsplit(url)
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise ValueError("URL has an invalid port") from exc
    schemes = ("http",) if http_only else ("http", "https")
    if parsed.scheme not in schemes or not parsed.hostname or parsed.query or parsed.fragment:
        expected = "http://" if http_only else "http:// or https://"
        raise ValueError(f"URL must use {expected} with a host and no query or fragment")
    port = explicit_port if explicit_port is not None else (443 if parsed.scheme == "https" else 80)
    return url.rstrip("/"), parsed, port


def _valid_nonneg_finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a non-negative finite number") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return out


def _valid_record_name(name):
    if type(name) is not str or name in ("", ".", "..") or not _RECORD_NAME.fullmatch(name):
        raise ValueError(f"invalid record name: {name!r}")
    return name


def _check_json_depth(text, limit=_MAX_JSON_DEPTH):
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "]}":
            if depth > 0:
                depth -= 1


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant: {token}")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def _loads_json(raw):
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    if not isinstance(text, str):
        raise ValueError("expected JSON text or bytes")
    _check_json_depth(text)
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float)


def _write_json_atomic(path, document):
    payload = json.dumps(document, indent=1, allow_nan=False) + "\n"
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.resolve().parent, prefix=".clef-serving-", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(payload)
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _valid_span(row):
    t0, t1 = row.get("t0_ns"), row.get("t1_ns")
    return type(t0) is int and type(t1) is int and t0 <= t1


def post(url, body):
    """The reply's bytes, the latency and the HTTP status (an error status returns too, with its body)."""
    base, _, _ = _valid_http_base(url)
    payload = json.dumps(body, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(base + "/v1/systemone", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = resp.read(_MAX_REPLY_BYTES + 1)
            if len(data) > _MAX_REPLY_BYTES:
                raise ValueError("HTTP reply exceeds 16 MiB")
            status = resp.status
    except urllib.error.HTTPError as exc:
        try:
            data = exc.read(_MAX_REPLY_BYTES + 1)
            if len(data) > _MAX_REPLY_BYTES:
                raise ValueError("HTTP error reply exceeds 16 MiB")
            status = exc.code
        finally:
            exc.close()
    return data, time.monotonic() - t0, status


def leave(url, body, after):
    """Sends `body` and closes the connection after `after` seconds without reading the reply: true if the client
    closed first (the server had sent nothing and not closed its side)."""
    _, parsed, port = _valid_http_base(url, http_only=True)
    after = _valid_nonneg_finite(after, "after")
    data = json.dumps(body, allow_nan=False).encode("utf-8")
    host_header = parsed.hostname if parsed.port is None else f"{parsed.hostname}:{port}"
    s = socket.create_connection((parsed.hostname, port), timeout=30)
    try:
        req = (
            f"POST /v1/systemone HTTP/1.1\r\nHost: {host_header}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
        ).encode("ascii") + data
        s.sendall(req)
        time.sleep(after)
        s.setblocking(False)
        try:
            s.recv(1, socket.MSG_PEEK)  # b"": the server closed; a byte: it replied before the client left
            first = False
        except BlockingIOError:
            first = True
        except OSError:  # a reset: the server's side went first
            first = False
    finally:
        s.close()
    return first


def lines(path):
    rows = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        item = _loads_json(raw)
        if not isinstance(item, dict):
            raise ValueError("trace line must be a JSON object")
        rows.append(item)
    return rows


def concurrent(url, bodies):
    """Every body sent from its own thread, STAGGER apart; the replies' bytes and latencies in send order."""
    out = [None] * len(bodies)
    errors = [None] * len(bodies)
    threads = []

    def worker(index, body):
        try:
            out[index] = post(url, body)
        except Exception as exc:  # noqa: BLE001 - surface worker error to caller after join
            errors[index] = exc

    for k, b in enumerate(bodies):
        th = threading.Thread(target=worker, args=(k, b))
        threads.append(th)
        th.start()
        time.sleep(STAGGER)
    for th in threads:
        th.join()
    for exc in errors:
        if exc is not None:
            raise exc
    return out


def phase_ids(trace, start, lengths):
    """The ids of the submits after line `start`, in submit order, matched to the sent lengths: exactly one each."""
    subs = sorted((row for row in trace[start:] if row.get("kind") == "submit"), key=lambda row: row["t0_ns"])
    if len(subs) != len(lengths):
        sys.exit(f"the trace holds {len(subs)} new submits for {len(lengths)} requests")
    ids, free = [None] * len(lengths), list(subs)
    for k, n in enumerate(lengths):
        hit = next((row for row in free if row.get("rows_to") == n), None)
        if hit is None:
            sys.exit(f"no submit of {n} rows in the trace for request {k}")
        free.remove(hit)
        ids[k] = hit["id"]
    return ids


def settle(path, ids, ended, timeout=120, missing="the trace never showed every request's last line"):
    """The trace once every id has its ending line (`ended(lines of id)`), or exits with `missing` after `timeout` s."""
    deadline = time.monotonic() + timeout
    while True:
        trace = lines(path)
        if all(ended([row for row in trace if row.get("id") == i]) for i in ids):
            return trace
        if time.monotonic() > deadline:
            sys.exit(missing)
        time.sleep(0.1)


def completed(mine):
    """The completion and the prompt call holding it are both written (the call's line comes last)."""
    done = [row for row in mine if row.get("kind") == "complete"]
    return bool(done) and any(
        row.get("kind") == "fill" and row["t0_ns"] <= done[0]["t0_ns"] and row["t1_ns"] >= done[0]["t1_ns"]
        for row in mine
    )


def _durations_ms(rows):
    return [(row["t1_ns"] - row["t0_ns"]) / 1e6 for row in rows]


def judge(trace, ids, lengths, lanes, piece):
    """The rules over one phase: `ids[k]` is request k, of `lengths[k]` rows."""
    if type(lanes) is not int or lanes < 1 or type(piece) is not int or piece < 1:
        raise ValueError("lanes and piece must be positive integers")
    if len(ids) != len(lengths):
        raise ValueError("ids and lengths must have equal length")
    if not trace or not ids:
        return [], False
    if not all(isinstance(row, dict) for row in trace):
        raise ValueError("trace entries must be JSON objects")
    steps = [row for row in trace if row.get("kind") in ("fill", "round")]
    if any(not _valid_span(row) for row in steps):
        return [], False
    steps.sort(key=lambda row: row["t0_ns"])
    serial = all(a["t1_ns"] <= b["t0_ns"] for a, b in zip(steps, steps[1:]))
    out, ok = [], serial
    for i, n in zip(ids, lengths):
        subs = [row for row in trace if row.get("kind") == "submit" and row.get("id") == i]
        mine = [row for row in steps if row.get("kind") == "fill" and row.get("id") == i]
        done = [row for row in trace if row.get("kind") == "complete" and row.get("id") == i]
        if (
            len(subs) != 1 or not mine or len(done) != 1
            or not _valid_span(subs[0]) or not _valid_span(done[0])
            or any(type(row.get("rows_from")) is not int or type(row.get("rows_to")) is not int for row in mine)
        ):
            out.append({"id": i, "rows": n, "rules": {"lines": False}})
            ok = False
            continue
        sub, last = subs[0], mine[-1]
        pieces = [row["rows_to"] - row["rows_from"] for row in mine]
        one_piece = all(0 < p <= piece for p in pieces) and all(row.get("ok") is True for row in mine)
        contiguous = (
            mine[0]["rows_from"] == 0
            and mine[-1]["rows_to"] == n
            and all(a["rows_to"] == b["rows_from"] for a, b in zip(mine, mine[1:]))
        )
        nested = last["t0_ns"] <= done[0]["t0_ns"] and done[0]["t1_ns"] <= last["t1_ns"] and done[0].get("ok") is True
        ordered = sub["t1_ns"] <= mine[0]["t0_ns"]
        # other steps between this readout's turns, from its submit on; one running at the submit counts in the first
        ends, starts = [sub["t1_ns"]] + [row["t1_ns"] for row in mine], [row["t0_ns"] for row in mine]
        between = [
            sum(1 for row in steps if row.get("id") != i and row["t1_ns"] > e and row["t0_ns"] < s)
            for e, s in zip(ends, starts)
        ]
        bound = PREFERENCE_ROUNDS + lanes
        rule = {
            "lines": True, "pieces": len(mine), "ok_one_piece_each": one_piece, "contiguous": contiguous,
            "completion_in_last_step": nested, "submit_before_first_call": ordered,
            "most_steps_between_turns": max(between), "bound": bound, "within_bound": max(between) <= bound,
        }
        ok &= one_piece and contiguous and nested and ordered and rule["within_bound"]
        out.append({
            "id": i, "rows": n, "rules": rule,
            "t_piece_ms": {
                "mean": sum(_durations_ms(mine[:-1])) / max(len(mine) - 1, 1),
                "max": max(_durations_ms(mine[:-1]), default=0.0),
            },
            "t_last_piece_and_finish_ms": _durations_ms([last])[0], "completion_ms": _durations_ms(done)[0],
            "longest_wait_ms": max((s - e) / 1e6 for e, s in zip(ends, starts)),
            "submit_to_done_ms": (done[0]["t1_ns"] - sub["t0_ns"]) / 1e6,
        })
    return out, ok and serial


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    p.add_argument("records")
    p.add_argument("trace")
    p.add_argument("--long", default="rec_39,rec_38")
    p.add_argument("--short", default="rec_00")
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--piece", type=int, default=1024)
    p.add_argument("--report")
    a = p.parse_args(argv)
    try:
        base_url, _, _ = _valid_http_base(a.url, http_only=True)
    except ValueError as exc:
        p.error(str(exc))
    if a.lanes < 2:
        p.error("--lanes must be at least 2")
    if a.piece < 1:
        p.error("--piece must be at least 1")
    long_names = [part for part in a.long.split(",") if part]
    if not long_names:
        p.error("--long must name at least one record")
    try:
        names = [_valid_record_name(name) for name in [*long_names, a.short]]
    except ValueError as exc:
        p.error(str(exc))
    index_doc = _loads_json((Path(a.records) / "index.json").read_text(encoding="utf-8"))
    if not isinstance(index_doc, dict) or not isinstance(index_doc.get("records"), list):
        sys.exit("index.json must be a JSON object with a records list")
    index = {r["name"]: r for r in index_doc["records"] if isinstance(r, dict) and isinstance(r.get("name"), str)}
    bodies = [_loads_json((Path(a.records) / f"{n}.json").read_text(encoding="utf-8")) for n in names]
    lengths = [index[n]["tokens"] for n in names]
    run0 = len(lines(a.trace))
    alone, _, alone_status = post(base_url, bodies[-1])  # the short request alone: the bytes it must give beside the readouts and after
    # phase 1: the readouts and the short request at once
    start = len(lines(a.trace))
    replies = concurrent(base_url, bodies)
    ids = phase_ids(lines(a.trace), start, lengths)
    trace = settle(a.trace, ids, completed)[start:]
    out, ok = judge(trace, ids, lengths, a.lanes, a.piece)
    beside = replies[-1][0] == alone
    ok &= beside and alone_status == 200 and all(r[2] == 200 for r in replies)
    # phase 2: a client leaving inside a 16K readout is cancelled while its prompt still runs
    start = len(lines(a.trace))
    client_closed = leave(base_url, bodies[0], 0.5)
    (gone,) = phase_ids(lines(a.trace), start, [lengths[0]])

    def is_stop(row):
        return (row.get("kind") == "fill" and row.get("ok") is not True) or row.get("kind") == "cancel"

    def is_ended(mine):
        return any(is_stop(row) for row in mine) or completed(mine)

    no_end = "FAIL gate 6: the left readout shows no failed call, no cancel line and no completion"
    left = [row for row in settle(a.trace, [gone], is_ended, missing=no_end)[start:] if row.get("id") == gone]
    own_fail = any(is_stop(row) and row["rows_to"] < lengths[0] for row in left)
    cancelled = client_closed and not completed(left) and own_fail
    # phase 3: its lane is back: --lanes requests are all in flight at once, the short one with its alone bytes
    start = len(lines(a.trace))
    longs = [k % (len(bodies) - 1) for k in range(a.lanes - 1)]  # the long requests fill all lanes but one, the short one last
    after_bodies = [bodies[k] for k in longs] + [bodies[-1]]
    after_lengths = [lengths[k] for k in longs] + [lengths[-1]]
    after = concurrent(base_url, after_bodies)
    after_ids = phase_ids(lines(a.trace), start, after_lengths)
    third = settle(a.trace, after_ids, completed)[start:]
    first_call = [min(row["t0_ns"] for row in third if row.get("kind") == "fill" and row.get("id") == i) for i in after_ids]
    last_done = [max(row["t1_ns"] for row in third if row.get("kind") == "complete" and row.get("id") == i) for i in after_ids]
    # every request holds a lane before any 16K readout ends: a lane the left client kept would hold one back until then
    together = max(first_call) < min(last_done[:-1])
    served = all(r[2] == 200 for r in after) and all(
        row.get("ok") is True for row in third if row.get("kind") == "complete" and row.get("id") in after_ids
    )
    # the left request's own failed call is the only ok=false line of the whole run
    stray = [row for row in lines(a.trace)[run0:] if row.get("ok") is not True and row.get("id") != gone]
    freed = cancelled and together and served and not stray and after[-1][0] == alone
    ok &= freed
    print("| request | id | rows | pieces | T_piece mean / max ms | T_last_piece + T_finish ms | completion ms | longest wait ms | "
          "most steps between turns (bound) | rules |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n, o in zip(names, out):
        r = o["rules"]
        if not r["lines"]:
            print(f"| {n} | {o['id']} | {o['rows']} | lines missing | | | | | | FAIL |")
            continue
        passed = r["ok_one_piece_each"] and r["contiguous"] and r["completion_in_last_step"] and r["submit_before_first_call"] and r["within_bound"]
        print(f"| {n} | {o['id']} | {o['rows']} | {r['pieces']} | {o['t_piece_ms']['mean']:.1f} / {o['t_piece_ms']['max']:.1f} | "
              f"{o['t_last_piece_and_finish_ms']:.1f} | {o['completion_ms']:.1f} | {o['longest_wait_ms']:.1f} | "
              f"{r['most_steps_between_turns']} ({r['bound']}) | {'pass' if passed else 'FAIL'} |")
    steps = sorted((row for row in trace if row.get("kind") in ("fill", "round")), key=lambda row: row["t0_ns"])
    print(f"engine steps never overlap: {all(x['t1_ns'] <= y['t0_ns'] for x, y in zip(steps, steps[1:]))}; client latency: "
          + ", ".join(f"{n} {r[1]:.2f} s" for n, r in zip(names, replies)))
    print(f"the short request beside the readouts gives its alone bytes: {beside}")
    print(f"a leaving client is cancelled mid-prompt (a failed call or a cancel line before row {lengths[0]}, no completion): {cancelled}; "
          f"then {a.lanes} requests are in flight at once: {together}; the short one's bytes after equal alone: {after[-1][0] == alone}")
    print(f"the left client closed first: {client_closed}; after it every request gives 200 and an ok completion: {served}; "
          f"ok=false lines of other requests in the run: {len(stray)}")
    if a.report:
        _write_json_atomic(
            a.report,
            {
                "requests": [dict(o, name=n) for n, o in zip(names, out)],
                "beside_equals_alone": beside,
                "leave_cancelled_mid_prompt": cancelled,
                "client_closed": client_closed,
                "after_served": served,
                "stray_failed_lines": stray,
                "lanes_in_flight_after": together,
                "pass": ok,
            },
        )
    print("PASS gate 6" if ok else "FAIL gate 6")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
