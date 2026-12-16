"""Validate EK token stream v1 evidence against the native server contract."""
import json
import math
import time
import ek_prompts
from ek_diagnostics import diagnostic


def uint(value):
    return type(value) is int and 0 <= value <= 0xffffffff


def finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def read_stream(lines, clock=time.perf_counter):
    got = dict(batches=[], anchors=[], usage={}, tensorfold={}, speculative={}, top_logprobs=[], text="",
               error=None, done=False, request_id=None, model=None, stream_version=None)
    ids = []
    try:
        for raw in lines:
            line = (raw.decode() if isinstance(raw, bytes) else raw).strip()
            if not line.startswith("data:"):
                continue
            now, data = clock(), line[5:].strip()
            if data == "[DONE]":
                got["done"] = True
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise ValueError("server error")
            rid, model = chunk.get("id"), chunk.get("model")
            if not isinstance(rid, str) or not rid or not isinstance(model, str) or not model:
                raise ValueError("missing stream identity")
            if got["request_id"] is None:
                got.update(request_id=rid, model=model)
            if rid != got["request_id"] or model != got["model"]:
                raise ValueError("changed stream identity")
            if chunk.get("object") == "tensorfold.token.chunk":
                batch, off, version = chunk.get("token_ids"), chunk.get("offset"), chunk.get("version")
                if type(version) is not int or version != 1:
                    raise ValueError("unsupported token stream version")
                if not uint(off) or off != len(ids):
                    raise ValueError("noncontiguous token offset")
                if not isinstance(batch, list) or not batch or not all(uint(t) for t in batch):
                    raise ValueError("invalid token batch")
                if got["tensorfold"]:
                    raise ValueError("tokens after final evidence")
                got["stream_version"] = version
                got["batches"].append([now, off, batch])
                ids.extend(batch)
                continue
            if "choices" in chunk:
                anchor = chunk.get("tensorfold_stream") or {}
                v, n, last = (anchor.get(k) for k in ("version", "token_count", "token_id"))
                if type(v) is not int or v != 1 or not uint(n) or n != len(ids):
                    raise ValueError("invalid semantic anchor")
                if last != (ids[-1] if ids else None) or (ids and not uint(last)):
                    raise ValueError("invalid semantic anchor token")
                got["anchors"].append([v, n, last])
            if chunk.get("usage"):
                if got["usage"] and got["usage"] != chunk["usage"]:
                    raise ValueError("conflicting usage")
                got["usage"] = chunk["usage"]
            if chunk.get("tensorfold"):
                if got["tensorfold"]:
                    raise ValueError("duplicate final evidence")
                got["tensorfold"] = chunk["tensorfold"]
            got["speculative"] = chunk.get("speculative") or got["speculative"]
            for choice in chunk.get("choices") or []:
                if choice.get("finish_reason") in ("cancelled", "canceled", "deadline", "timeout", "error", "refused"):
                    raise ValueError("incomplete finish: " + choice["finish_reason"])
                got["text"] += choice.get("text") or ""
                got["top_logprobs"].extend((choice.get("logprobs") or {}).get("top_logprobs") or [])
        if not got["done"]:
            raise ValueError("missing DONE")
        if not ids or not got["anchors"] or got["anchors"][-1][1] != len(ids):
            raise ValueError("empty or unanchored completion")
        final = got["tensorfold"].get("token_ids")
        if final != ids or not all(uint(t) for t in final):
            raise ValueError("final token ids disagree")
        count = got["usage"].get("completion_tokens")
        if not uint(count) or count != len(ids):
            raise ValueError("completion usage disagrees")
        if got["tensorfold"].get("token_sha256") != ek_prompts.digest(ids):
            raise ValueError("output hash disagrees")
    except Exception as exc:
        got["error"] = diagnostic(exc, "token stream")
    return got


def speculative_counts(r):
    spec = r.get("speculative")
    if spec is None or spec == {}:
        return {}
    if not isinstance(spec, dict):
        return None
    keys = ("rounds", "drafted", "accepted")
    if any(type(spec.get(k)) is not int or not 0 <= spec[k] <= 0xffffffffffffffff for k in keys):
        return None
    if spec["accepted"] > spec["drafted"] or (spec["accepted"] and not spec["rounds"]):
        return None
    return {k: spec[k] for k in keys}


def drafted_probe(r):
    drafted = r.get("draft") == "on" or r.get("label") in ("solo-draft", "batched-draft")
    designated = r.get("role") in ("probe", "resumed") or (r.get("cell") == "gate" and r.get("stream") == 0)
    return drafted and designated


def _row_errors(r):
    if not isinstance(r, dict):
        return ["malformed stream evidence"]
    errors = []
    if r.get("error") or not r.get("done"):
        errors.append("request did not complete")
    ids, batches = r.get("token_ids"), r.get("batches") or []
    if not isinstance(ids, list) or not ids or not all(uint(t) for t in ids):
        return errors + ["invalid output ids"]
    expected = r.get("expected_tokens")
    if not uint(expected) or expected != len(ids):
        errors.append("requested completion length disagrees")
    if (r.get("stream_version") != 1 or type(r.get("stream_version")) is not int
            or not isinstance(r.get("request_id"), str) or not r.get("request_id")
            or not isinstance(r.get("model"), str) or not r.get("model", "").strip()):
        errors.append("missing stream identity/version")
    spec = speculative_counts(r)
    if spec is None:
        errors.append("invalid speculative counters")
    if drafted_probe(r) and not (spec or {}).get("accepted", 0):
        errors.append("designated drafted probe has no accepted proposal")
    if (r.get("final_ids_match") is not True or r.get("final_token_ids") != ids
            or not all(uint(t) for t in r.get("final_token_ids", []))):
        errors.append("final ids disagree")
    usage_obj = r.get("usage")
    usage = usage_obj.get("completion_tokens") if isinstance(usage_obj, dict) else None
    if not uint(usage) or usage != len(ids):
        errors.append("completion usage disagrees")
    runtime_obj = r.get("runtime")
    if (runtime_obj.get("token_sha256") if isinstance(runtime_obj, dict) else None) != ek_prompts.digest(ids):
        errors.append("output hash disagrees")
    off, last_time, boundaries = 0, r.get("sent"), {0}
    if not finite(last_time):
        errors.append("missing sent time")
        last_time = -math.inf
    for b in batches:
        if (len(b) != 3 or not finite(b[0]) or b[0] < last_time
                or not uint(b[1]) or b[1] != off or not uint(b[2]) or b[2] == 0):
            errors.append("invalid batch offsets/times")
            break
        off += b[2]
        boundaries.add(off)
        last_time = b[0]
    if off != len(ids):
        errors.append("missing batches")
    anchors = r.get("anchors") or []
    previous = 0
    for v, count, token in anchors:
        if (type(v) is not int or v != 1 or not uint(count) or not previous <= count <= len(ids)
                or count not in boundaries or token != (ids[count - 1] if count else None) or (count and not uint(token))):
            errors.append("invalid semantic anchor")
            break
        previous = count
    if not anchors or previous != len(ids):
        errors.append("missing final anchor")
    finished = r.get("finished")
    if not finite(finished) or finished < last_time:
        errors.append("missing finish time")
    return errors


def row_errors(r):
    try:
        return _row_errors(r)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError):
        return ["malformed stream evidence"]
