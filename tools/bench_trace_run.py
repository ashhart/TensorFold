"""Open-loop dispatch and streamed observations for bench_trace; saturation is recorded, never secretly queued."""
import concurrent.futures
import math
import threading
import time

import bench_stream
import bulk_http
from bulk_json import MAX_DEPTH, PATHS, dumps, loads, redact_payload

_MAX_JSON_DEPTH = min(MAX_DEPTH, 128)


def _scan_json_depth(raw_text: str, max_level: int = _MAX_JSON_DEPTH) -> None:
    level = 0
    quoted = False
    esc = False
    for ch in raw_text:
        if quoted:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                quoted = False
            continue
        if ch == '"':
            quoted = True
        elif ch in "{[":
            level += 1
            if level > max_level:
                raise ValueError("JSON nesting limit")
        elif ch in "}]":
            level -= 1


def _decode_json_guarded(raw):
    if isinstance(raw, bytes):
        raw_text = raw.decode("utf-8", errors="strict")
    elif isinstance(raw, str):
        raw_text = raw
    else:
        raise ValueError("JSON payload must be str or bytes")
    _scan_json_depth(raw_text)
    return loads(raw_text)


def _post_stream(client, path, body, consume):
    if (
        not isinstance(client, bulk_http.Client)
        or "post" in getattr(client, "__dict__", {})
        or type(client).post is not bulk_http.Client.post
    ):
        return client.post(path, body, consume)
    if path not in PATHS:
        raise ValueError("unsupported request path")
    if client.stopped.is_set():
        raise bulk_http.Cancelled()
    connection = bulk_http.Connection(
        client.host, client.port, client.addresses, time.monotonic() + client.timeout, client.context, client.stopped,
    )
    with client.lock:
        if client.stopped.is_set():
            raise bulk_http.Cancelled()
        client.active.add(connection)
    timer = threading.Timer(client.timeout, bulk_http.abort, args=(connection,))
    timer.daemon = True
    timer.start()
    try:
        headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
        if client.key is not None:
            headers["Authorization"] = "Bearer " + client.key
        connection.request("POST", path, dumps(body), headers)
        response = connection.getresponse()
        raw_ce = response.getheader("Content-Encoding", "identity")
        if not isinstance(raw_ce, str) or raw_ce.lower() != "identity":
            raise ValueError("encoded response is not supported")
        length = response.getheader("Content-Length")
        if length is not None and (not length.isdigit() or int(length) > client.max_bytes):
            raise ValueError("response size limit")
        if response.status == 200:
            return consume(response, client.lines(response, connection))
        raw = client.read(response, connection)
        payload = _decode_json_guarded(raw) if raw else None
        return {
            "status_code": response.status,
            "body": payload,
            "request_id": client.request_id(response.getheader("x-request-id")),
        }
    finally:
        timer.cancel()
        with client.lock:
            client.active.discard(connection)
        bulk_http.abort(connection)


def _finite_nonneg(value) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _finite_ms(seconds):
    if not _finite_nonneg(seconds):
        return None
    try:
        ms = float(seconds) * 1000.0
    except OverflowError:
        return None
    return ms if math.isfinite(ms) and ms >= 0.0 else None


def _check_item(item):
    if not isinstance(item, dict):
        raise ValueError("trace item must be an object")
    body = item.get("body")
    if not isinstance(body, dict):
        raise ValueError("trace item body must be an object")
    if item.get("url") not in ("/v1/chat/completions", "/v1/completions"):
        raise ValueError("trace inputs require chat or completions")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1 or isinstance(body.get("prompt"), list):
        raise ValueError("trace inputs require one choice and one prompt")
    options = body.get("stream_options")
    if options is not None and not isinstance(options, dict):
        raise ValueError("stream_options must be an object")
    return body


def validate(plan):
    count = getattr(plan, "count", None)
    if type(count) is not int or not 1 <= count <= 100_000:
        raise ValueError("trace plan count must be 1..100000")
    for index in range(count):
        _, item = plan.row(index)
        _check_item(item)


def failed(index, arrival, error):
    return {"index": index, "arrival_s": arrival, "complete": False, "error": error, "tokens": None,
            "ttft_ms": None, "tpot_ms": None, "e2e_ms": None, "dispatch_lag_ms": None}


def _tpot_ms(first, last, tokens):
    if type(tokens) is not int or tokens <= 0 or not _finite_nonneg(first) or not _finite_nonneg(last):
        return None
    if tokens == 1:
        return 0.0
    try:
        span = float(last) - float(first)
    except OverflowError:
        return None
    if not math.isfinite(span) or span <= 0.0:
        return None
    try:
        value = (span * 1000.0) / (tokens - 1)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def request(client, index, item, arrival, started):
    if type(index) is not int or index < 0:
        raise ValueError("request index must be a nonnegative integer")
    if not _finite_nonneg(arrival) or not _finite_nonneg(started):
        raise ValueError("arrival and started must be finite and nonnegative")
    item_body = _check_item(item)
    sent = time.perf_counter()
    row = failed(index, arrival, None)
    sent_s = max(0.0, sent - started) if math.isfinite(sent - started) else None
    lag_s = max(0.0, sent - started - arrival) if math.isfinite(sent - started - arrival) else None
    row.update(sent_s=sent_s, dispatch_lag_ms=_finite_ms(lag_s))
    body = {**item_body, "stream": True,
            "stream_options": {**(item_body.get("stream_options") or {}), "include_usage": True}}

    def decode(raw):
        value = _decode_json_guarded(raw)
        if not isinstance(value, dict):
            raise ValueError("stream event must be an object")
        choices = value.get("choices")
        if choices is None:
            choices = []
        if not isinstance(choices, list) or len(choices) > 1:
            raise ValueError("one-choice requests allow at most one choice per event")
        for choice in choices:
            if not isinstance(choice, dict) or type(choice.get("index", 0)) is not int \
                    or choice.get("index", 0) != 0:
                raise ValueError("unexpected choice index")
            reason = choice.get("finish_reason")
            if reason is not None and reason not in ("stop", "length", "tool_calls", "function_call"):
                raise ValueError("reply ended without a successful finish reason")
        return value

    collector = bench_stream.Collector(sent, json_decoder=decode)

    def consume(response, lines):
        raw_ct = response.getheader("Content-Type", "")
        content_type = raw_ct.split(";", 1)[0].strip().lower() if isinstance(raw_ct, str) else ""
        if content_type != "text/event-stream":
            raise ValueError("stream requires text/event-stream")
        collector.read(lines, client.stopped)
        return None

    try:
        nonstream = _post_stream(client, item["url"], body, consume)
        completed = time.perf_counter()
        if nonstream is not None:
            status = nonstream.get("status_code") if isinstance(nonstream, dict) else None
            row["error"] = f"http_{status}" if status is not None else "http_invalid_response"
        elif collector.end != "done":
            row["error"] = "stream_" + (collector.end or "incomplete")
        receipt = collector.receipt()
        if row["error"] is None and receipt["choices"] != 1:
            row["error"] = "unverified_choice_count"
        complete = row["error"] is None and collector.end == "done"
        observed = collector.evidence.finish(collector.usage, collector.runtime, complete, include_tools=True)
        done_s = max(0.0, completed - started) if math.isfinite(completed - started) else None
        e2e_s = max(0.0, completed - started - arrival) if math.isfinite(completed - started - arrival) else None
        row.update(observed, completion=receipt["completion"],
                   finish_reasons=redact_payload(receipt["finish_reasons"], client.key),
                   completed_s=done_s, e2e_ms=_finite_ms(e2e_s))
        first, last = receipt["first_output_s"], receipt["last_output_s"]
        if first is not None and _finite_nonneg(first):
            row["ttft_ms"] = _finite_ms((lag_s if lag_s is not None else 0.0) + first)
            row["request_ttft_ms"] = _finite_ms(first)
        row["tpot_ms"] = _tpot_ms(first, last, observed["tokens"])
        row["timing_basis"] = "semantic_event_arrivals_and_reported_token_count"
    except Exception as exc:
        done_s = time.perf_counter() - started
        row.update(error=type(exc).__name__, complete=False, completed_s=done_s if math.isfinite(done_s) else None)
    return row


def run(client, plan, offsets, concurrency, stop=None):
    """Offer every arrival on its scheduled clock; include dispatch lag and drain time in the receipt."""
    if type(concurrency) is not int or not 1 <= concurrency <= 64:
        raise ValueError("concurrency must be 1..64")
    if not isinstance(offsets, (list, tuple)) or not offsets:
        raise ValueError("offsets must be a nonempty sequence")
    plan_count = getattr(plan, "count", None)
    if type(plan_count) is not int or len(offsets) != plan_count:
        raise ValueError("offsets length must match plan count")
    if any(not _finite_nonneg(at) or at > 86400 for at in offsets) \
            or any(b < a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("offsets must be finite, ordered, nonnegative and within 24 hours")
    stop = stop or threading.Event()
    slots = threading.BoundedSemaphore(concurrency)
    results = [failed(i, at, "not_dispatched") for i, at in enumerate(offsets)]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=concurrency)
    futures, started, interrupted = [], time.perf_counter(), False

    def worker(index, item):
        try:
            results[index] = request(client, index, item, offsets[index], started)
        finally:
            slots.release()

    try:
        for index, arrival in enumerate(offsets):
            if stop.wait(max(0, started + arrival - time.perf_counter())):
                interrupted = True
                break
            if not slots.acquire(blocking=False):
                results[index] = failed(index, arrival, "client_overload")
                continue
            try:
                _, item = plan.row(index)
                futures.append(pool.submit(worker, index, item))
            except BaseException:
                slots.release()
                raise
        while any(not future.done() for future in futures):
            if stop.wait(0.01):
                interrupted = True
                break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if interrupted:
            client.cancel()
            for future in futures:
                future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
    for future in futures:
        if not future.cancelled():
            future.result()
    elapsed = max(time.perf_counter() - started, math.ulp(1.0))
    return results, elapsed, interrupted
