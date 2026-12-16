"""Open-loop dispatch and streamed observations for bench_trace; saturation is recorded, never secretly queued."""
import concurrent.futures
import math
import threading
import time

import bench_stream
from bulk_json import loads, redact_payload


def validate(plan):
    for index in range(plan.count):
        _, item = plan.row(index)
        body = item["body"]
        if item["url"] not in ("/v1/chat/completions", "/v1/completions"):
            raise ValueError("trace inputs require chat or completions")
        if type(body.get("n", 1)) is not int or body.get("n", 1) != 1 or isinstance(body.get("prompt"), list):
            raise ValueError("trace inputs require one choice and one prompt")
        options = body.get("stream_options")
        if options is not None and not isinstance(options, dict):
            raise ValueError("stream_options must be an object")


def failed(index, arrival, error):
    return {"index": index, "arrival_s": arrival, "complete": False, "error": error, "tokens": None,
            "ttft_ms": None, "tpot_ms": None, "e2e_ms": None, "dispatch_lag_ms": None}


def _tpot_ms(first, last, tokens):
    if type(tokens) is not int or tokens <= 0 or first is None or last is None:
        return None
    if tokens == 1:
        return 0.0
    span = last - first
    if not math.isfinite(span) or span <= 0.0:
        return None
    try:
        value = (span * 1000.0) / (tokens - 1)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def request(client, index, item, arrival, started):
    sent = time.perf_counter()
    row = failed(index, arrival, None)
    row.update(sent_s=sent - started, dispatch_lag_ms=max(0, (sent - started - arrival) * 1000))
    body = {**item["body"], "stream": True,
            "stream_options": {**(item["body"].get("stream_options") or {}), "include_usage": True}}
    def decode(raw):
        value = loads(raw)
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
        content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "text/event-stream":
            raise ValueError("stream requires text/event-stream")
        collector.read(lines, client.stopped)
        return None

    try:
        nonstream = client.post(item["url"], body, consume)
        completed = time.perf_counter()
        if nonstream is not None:
            row["error"] = f"http_{nonstream['status_code']}"
        elif collector.end != "done":
            row["error"] = "stream_" + (collector.end or "incomplete")
        receipt = collector.receipt()
        if row["error"] is None and receipt["choices"] != 1:
            row["error"] = "unverified_choice_count"
        complete = row["error"] is None and collector.end == "done"
        observed = collector.evidence.finish(collector.usage, collector.runtime, complete)
        row.update(observed, completion=receipt["completion"],
                   finish_reasons=redact_payload(receipt["finish_reasons"], client.key),
                   completed_s=completed - started, e2e_ms=(completed - started - arrival) * 1000)
        first, last = receipt["first_output_s"], receipt["last_output_s"]
        if first is not None:
            row["ttft_ms"] = (sent - started - arrival + first) * 1000
            row["request_ttft_ms"] = first * 1000
        row["tpot_ms"] = _tpot_ms(first, last, observed["tokens"])
        row["timing_basis"] = "semantic_event_arrivals_and_reported_token_count"
    except Exception as exc:
        row.update(error=type(exc).__name__, complete=False, completed_s=time.perf_counter() - started)
    return row


def run(client, plan, offsets, concurrency, stop=None):
    """Offer every arrival on its scheduled clock; include dispatch lag and drain time in the receipt."""
    if type(concurrency) is not int or not 1 <= concurrency <= 64:
        raise ValueError("concurrency must be 1..64")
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
