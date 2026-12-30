"""Collection and comparison helpers for tools/exact_restarts.py's public exact receipt."""
import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PUBLIC = re.compile(r"[A-Za-z0-9_.:+@-]{1,128}\Z")
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def _loads_strict(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    return json.loads(raw.decode("utf-8"), parse_constant=reject)


def public_id(value, field):
    """A caller-supplied public identifier, never a path, address, account or free-form text."""
    if not isinstance(value, str) or not PUBLIC.fullmatch(value) or "@" in value or value.startswith("~"):
        raise ValueError(f"--{field}-id must be a public identifier without paths, accounts or whitespace")
    return value


def token_sha256(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


# Each reply field compared on its own digest; transport IDs (`id`, `created`, tool call `id`) never enter one.
FIELDS = ("prompt", "content", "reasoning", "tool_calls", "finish_reason")
ABSENT, NULL = "absent", "null"


def _sha256(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def text_digest(holder, key):
    """A string member's exact bytes as `sha256:...`; an absent member, a null and "" stay three values."""
    if not isinstance(holder, dict) or key not in holder:
        return ABSENT
    value = holder[key]
    if value is None:
        return NULL
    if not isinstance(value, str):
        raise ValueError(f"reply carried a non-string {key}")
    return _sha256(value.encode("utf-8", "surrogatepass"))


def calls_digest(holder):
    """The tool calls in order, each its name's and arguments' bytes; their IDs and types are not compared."""
    if not isinstance(holder, dict) or "tool_calls" not in holder:
        return ABSENT
    calls = holder["tool_calls"]
    if calls is None:
        return NULL
    if not isinstance(calls, list):
        raise ValueError("reply carried invalid tool_calls")
    ordered = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            raise ValueError("reply carried invalid tool_calls")
        ordered.append([text_digest(function, "name"), text_digest(function, "arguments")])
    return _sha256(json.dumps(ordered, separators=(",", ":")).encode())


def reply_fields(body, choice):
    """Per-field digests of one reply: what was asked, then what it showed, reasoned, called and why it ended."""
    asked = {k: body[k] for k in ("messages", "prompt") if k in body}
    prompt = _sha256(json.dumps(asked, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                     .encode("utf-8", "surrogatepass"))
    if "messages" not in body:
        shown = {"content": text_digest(choice, "text"), "reasoning": ABSENT, "tool_calls": ABSENT}
    elif "message" in choice and choice["message"] is None:
        shown = {"content": NULL, "reasoning": NULL, "tool_calls": NULL}
    else:
        message = choice.get("message")
        if message is not None and not isinstance(message, dict):
            raise ValueError("reply carried no valid message")
        shown = {"content": text_digest(message, "content"),
                 "reasoning": text_digest(message, "reasoning_content"), "tool_calls": calls_digest(message)}
    return {"prompt": prompt, **shown, "finish_reason": text_digest(choice, "finish_reason")}


def comparison(kind, prompt, left_id, left, right_id, right):
    """Token IDs and every reply field; a side without field digests differs in every field."""
    pos = first_diff(left["token_ids"], right["token_ids"])
    ours, theirs = left.get("fields"), right.get("fields")
    diffs = [f for f in FIELDS if not ours or not theirs or ours.get(f) != theirs.get(f)]
    return {"kind": kind, "prompt": prompt, "reference_request": left_id, "candidate_request": right_id,
            "reference_token_ids_json_sha256": left["token_ids_json_sha256"],
            "candidate_token_ids_json_sha256": right["token_ids_json_sha256"],
            "reference_fields": ours, "candidate_fields": theirs, "field_diffs": diffs,
            "first_diff": pos, "equal": pos is None and not diffs}


def compare_results(reference, candidate, kind):
    """Compare candidate-request keys; a restart candidate may be a focused subset of the first run."""
    left = reference.get("results", reference)
    right = candidate.get("results", candidate)
    return [comparison(kind, v["prompt"], k, left[k], k, v) for k, v in right.items() if k in left]


def result(request, item, sampling, stop, streams, draft, phase, peer, ids, cached, finish, wall, round_wall,
           drafted, accepted, fields=None):
    return {"request": request, "prompt": item["name"], "sampling": sampling, "stop": stop, "streams": streams,
            "draft": draft, "phase": phase, "peer": peer, "token_ids": ids,
            "token_ids_json_sha256": token_sha256(ids), "token_count": len(ids), "cached_tokens": cached,
            "finish_reason": finish, "wall_seconds": wall, "round_wall_seconds": round_wall,
            "drafted_tokens": drafted, "accepted_tokens": accepted, "fields": fields}


def request_body(item, tokens, sampling, stop, seed, draft, followup=False, reply=""):
    sampled = sampling == "seeded"
    body = {"model": "served", "max_tokens": tokens, "temperature": 0.8 if sampled else 0,
            "top_p": 0.95 if sampled else 1, "top_k": 20 if sampled else 0, "min_p": 0,
            "ignore_eos": stop == "budget", "return_token_ids": True, "draft": draft, "stream": False}
    if sampled:
        body["seed"] = seed
    if item["kind"] == "chat":
        messages = [{"role": "user", "content": item["prompt"]}]
        if followup:
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": item.get("followup", "Continue.")}]
        body["messages"] = messages
    elif isinstance(item["prompt"], list):
        suffix = (reply + item["followup_token_ids"]) if followup else []
        body["prompt"] = item["prompt"] + suffix
    else:
        body["prompt"] = item["prompt"] + (("\n" + reply + "\n" + item.get("followup", "Continue."))
                                           if followup else "")
    return body


def request_name(item, sampling, stop, streams, draft, phase, peer):
    return "/".join((item["name"], sampling, stop, f"s{streams}", "draft" if draft else "plain", phase,
                     f"peer{peer}"))


def _stream_piece(rebuilt, key, piece):
    if piece is None:
        rebuilt.setdefault(key, None)
    elif isinstance(piece, str):
        rebuilt[key] = (rebuilt.get(key) or "") + piece
    else:
        raise ValueError(f"reply carried a non-string streamed {key}")


def rebuild_stream(raw, chat):
    """One whole reply rebuilt from SSE chunks: text and call pieces joined in order, the last chunk's tail."""
    rebuilt, calls, finish, tail, done = {}, {}, None, {}, False
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        chunk = _loads_strict(payload.encode())
        if not isinstance(chunk, dict) or not isinstance(chunk.get("choices", []), list):
            raise ValueError("reply carried an invalid stream chunk")
        tail.update({k: chunk[k] for k in ("tensorfold", "speculative", "usage") if k in chunk})
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") if chat and isinstance(choice, dict) else choice
            if not isinstance(delta, dict):
                raise ValueError("reply carried an invalid stream chunk")
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
            for key in ("content", "reasoning_content") if chat else ("text",):
                if key in delta:
                    _stream_piece(rebuilt, key, delta[key])
            for call in delta.get("tool_calls") or []:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict) or type(call.get("index")) is not int:
                    raise ValueError("reply carried an invalid streamed tool call")
                slot = calls.setdefault(call["index"], {})
                for key in ("name", "arguments"):
                    if key in function:
                        _stream_piece(slot, key, function[key])
    if not done:
        raise ValueError("reply stream ended without [DONE]")
    if calls:
        rebuilt["tool_calls"] = [{"function": calls[i]} for i in sorted(calls)]
    if chat and rebuilt.get("content", "") == "":
        # a stream sends no empty text; the whole reply has null beside calls, else ""
        rebuilt["content"] = None if calls else ""
    if chat and rebuilt.get("reasoning_content") == "":
        del rebuilt["reasoning_content"]  # the whole reply writes reasoning_content only when it is not empty
    choice = {"finish_reason": finish, "message": rebuilt} if chat else {"finish_reason": finish, **rebuilt}
    return {**tail, "choices": [choice]}


def fetch(base, spec, api_key, timeout):
    body, request = spec["body"], spec["request"]
    path = "/v1/chat/completions" if "messages" in body else "/v1/completions"
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        wall = time.perf_counter() - started
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("reply exceeded size limit")
        reply = rebuild_stream(raw, "messages" in body) if body.get("stream") else _loads_strict(raw)
        if not isinstance(reply, dict):
            raise ValueError("reply must be a JSON object")
        runtime = reply.get("tensorfold")
        if not isinstance(runtime, dict):
            raise ValueError("reply carried no valid tensorfold metadata")
        if runtime.get("drafts") is not body["draft"]:
            raise ValueError("reply did not acknowledge the requested draft mode")
        ids = runtime.get("token_ids")
        usage = reply.get("usage")
        if not isinstance(usage, dict):
            raise ValueError("reply carried no valid usage object")
        details = usage.get("prompt_tokens_details")
        if not isinstance(details, dict):
            raise ValueError("reply carried no valid cached/prompt token counts")
        cached = details.get("cached_tokens")
        prompt = usage.get("prompt_tokens")
        if not isinstance(ids, list) or any(type(x) is not int or x < 0 or x >= 2**32 for x in ids):
            raise ValueError("reply carried no valid tensorfold.token_ids")
        if type(cached) is not int or type(prompt) is not int or not 0 <= cached <= prompt:
            raise ValueError("reply carried no valid cached/prompt token counts")
        completion = usage.get("completion_tokens")
        if type(completion) is not int or completion != len(ids):
            raise ValueError("reply completion token count did not match tensorfold.token_ids")
        choices = reply.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("reply carried no valid choice")
        choice = choices[0]
        finish = choice.get("finish_reason")
        if finish not in ("stop", "length"):
            raise ValueError("reply carried no valid finish reason")
        speculative = reply.get("speculative")
        if speculative is None:
            speculative = {}
        elif not isinstance(speculative, dict):
            raise ValueError("reply carried no valid speculative counters")
        drafted = 0 if speculative.get("drafted") is None else speculative.get("drafted")
        accepted = 0 if speculative.get("accepted") is None else speculative.get("accepted")
        if type(drafted) is not int or drafted < 0 or type(accepted) is not int or not 0 <= accepted <= drafted:
            raise ValueError("reply carried no valid speculative counters")
        if "messages" in body:
            message = choice.get("message")
            if message is None:
                raw_content = None
            elif isinstance(message, dict):
                raw_content = message.get("content")
            else:
                raise ValueError("reply carried no valid message")
        else:
            raw_content = choice.get("text")
        if raw_content is not None and not isinstance(raw_content, str):
            raise ValueError("reply carried non-string content")
        content = raw_content or ""
        return {"ok": True, "ids": ids, "cached": cached, "prompt": prompt, "finish": finish, "wall": wall,
                "drafted": drafted, "accepted": accepted, "content": content, "fields": reply_fields(body, choice)}
    except urllib.error.HTTPError as e:
        return {"ok": False, "request": request, "reason": f"HTTP {e.code}"}
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
        return {"ok": False, "request": request, "reason": "request transport failure"}
    except (ValueError, TypeError, KeyError, IndexError, RecursionError, json.JSONDecodeError) as e:
        reason = str(e) if isinstance(e, ValueError) and str(e).startswith("reply ") else "invalid response"
        return {"ok": False, "request": request, "reason": reason}


def spec_for(item, args, sampling, stop, streams, draft, phase, peer, followup=False, reply=""):
    tokens = len(item["expected_token_ids"]) if stop == "budget" else args.eos_tokens
    return {"request": request_name(item, sampling, stop, streams, draft, phase, peer), "item": item,
            "sampling": sampling, "stop": stop, "streams": streams, "draft": draft, "phase": phase, "peer": peer,
            "budget": tokens, "body": request_body(item, tokens, sampling, stop, args.seed, draft, followup, reply)}


def check_result(out, value):
    request, ids, item = value["request"], value["token_ids"], value["_item"]
    if not ids:
        out["failures"].append({"request": request, "reason": "empty reply makes equality vacuous"})
    expected = "length" if value["stop"] == "budget" else "stop"
    if value["finish_reason"] != expected:
        out["failures"].append({"request": request,
                                "reason": f"finish {value['finish_reason']}; expected {expected} for {value['stop']}"})
    if value["stop"] == "eos" and value["token_count"] > value["_budget"]:
        out["failures"].append({"request": request, "reason": "EOS reply exceeded the requested token budget"})
    if value["stop"] == "budget" and value["token_count"] != value["_budget"]:
        out["failures"].append({"request": request, "reason": "token-budget stop returned the wrong token count"})
    if value["phase"] in ("cold", "fresh") and value["cached_tokens"] != 0:
        out["failures"].append({"request": request, "reason": "cold/fresh request reused cached tokens"})
    if value["phase"] in ("warm", "resumed") and value["cached_tokens"] == 0:
        out["failures"].append({"request": request, "reason": "cache miss on warm/resumed request"})
    if value["draft"] and value["drafted_tokens"] <= 0:
        out["failures"].append({"request": request, "reason": "drafting was not observed in this request"})
    elif value["draft"] and value["accepted_tokens"] <= 0:
        out["failures"].append({"request": request, "reason": "no drafted token was accepted: rejection-only "
                                                              "coverage cannot certify speculative parity"})
    if not value["draft"] and value["drafted_tokens"] != 0:
        out["failures"].append({"request": request, "reason": "plain request performed draft work"})
    source = value["sampling"] == "greedy" and value["stop"] == "budget" and value["streams"] == 1 \
        and not value["draft"] and value["phase"] == "cold"
    if source and ids != item["expected_token_ids"]:
        out["failures"].append({"request": request, "reason": "recorded greedy window not reproduced"})


def perform_round(out, base, specs, args):
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        replies = list(pool.map(lambda s: fetch(base, s, args.api_key, args.timeout), specs))
    round_wall = time.perf_counter() - started
    out["rounds"].append({"request_ids": [s["request"] for s in specs], "streams": len(specs),
                          "round_wall_seconds": round_wall})
    made = {}
    for spec, reply in zip(specs, replies):
        if not reply["ok"]:
            out["failures"].append({"request": spec["request"], "reason": reply["reason"]})
            continue
        value = result(spec["request"], spec["item"], spec["sampling"], spec["stop"], spec["streams"],
                       spec["draft"], spec["phase"], spec["peer"], reply["ids"], reply["cached"],
                       reply["finish"], reply["wall"], round_wall, reply["drafted"], reply["accepted"],
                       reply["fields"])
        value["_budget"], value["_item"], value["content"] = spec["budget"], spec["item"], reply["content"]
        value["prompt_tokens"] = reply["prompt"]
        check_result(out, value)
        out["results"][spec["request"]] = value
        made[spec["peer"]] = value
    return made


def pair_phase(out, kind, left, right, peers):
    for peer in peers:
        if peer in left and peer in right:
            out["comparisons"].append(comparison(kind, left[peer]["prompt"], left[peer]["request"], left[peer],
                                                 right[peer]["request"], right[peer]))
            if kind == "fresh_vs_resumed" and left[peer]["prompt_tokens"] != right[peer]["prompt_tokens"]:
                out["failures"].append({"request": right[peer]["request"],
                                        "reason": "fresh and resumed prompt token counts differ"})


def run_matrix(base, prompts, args, fresh_base=None):
    """All exact cells on a cache-enabled base and a separate cache-disabled fresh reference."""
    out = {"results": {}, "comparisons": [], "failures": [], "rounds": []}
    streams = sorted(set(args.streams))
    drafts = [False] if "draft" in args.skip else [False, True]
    for sampling in args.sampling:
        for stop in args.stops:
            for draft in drafts:
                for count in streams:
                    for item in prompts:
                        qualified = sampling == "greedy" and stop == "budget" and not draft and count == 1
                        initial, repeated = ("cold", "warm") if qualified else ("first", "repeat")
                        initial_specs = [spec_for(item, args, sampling, stop, count, draft, initial, peer)
                                         for peer in range(count)]
                        first = perform_round(out, base, initial_specs, args)
                        repeat_specs = [spec_for(item, args, sampling, stop, count, draft, repeated, peer)
                                        for peer in range(count)]
                        repeat = perform_round(out, base, repeat_specs, args)
                        pair_phase(out, "cold_vs_warm" if qualified else "repeatability", first, repeat, range(count))
                        if count != 1 or 0 not in first:
                            continue
                        stream_spec = spec_for(item, args, sampling, stop, 1, draft, "stream", 0)
                        stream_spec["body"]["stream"] = True
                        streamed = perform_round(out, base, [stream_spec], args)
                        pair_phase(out, "stream_vs_whole", first, streamed, [0])
                        reply = first[0]["token_ids"] if isinstance(item["prompt"], list) else first[0]["content"]
                        fresh_spec = spec_for(item, args, sampling, stop, 1, draft, "fresh", 0, True, reply)
                        resumed_spec = spec_for(item, args, sampling, stop, 1, draft, "resumed", 0, True, reply)
                        if fresh_base is None:
                            out["failures"].append({"request": fresh_spec["request"],
                                                    "reason": "cache-disabled fresh endpoint was not supplied"})
                            continue
                        fresh = perform_round(out, fresh_base, [fresh_spec], args)
                        resumed = perform_round(out, base, [resumed_spec], args)
                        pair_phase(out, "fresh_vs_resumed", fresh, resumed, [0])
                        if sampling == "seeded" and not draft and 0 in first:
                            other = spec_for(item, args, sampling, stop, 1, False, "seed-control", 0)
                            other["body"]["seed"] = args.seed + 1
                            changed = perform_round(out, base, [other], args)
                            if 0 in changed and first[0]["token_ids"] == changed[0]["token_ids"]:
                                out["failures"].append({"request": other["request"],
                                                        "reason": "changed seed gave identical tokens; seed unproven"})
    add_cross_cell_comparisons(out)
    cases = [{"prompt": p["name"], "recording_sha256": p["recording_sha256"],
              "near_tie_offset": p["near_tie_offset"], "source_position": p.get("source_position")} for p in prompts]
    out["coverage"] = {"streams": streams, "sampling": args.sampling, "stops": args.stops, "draft": drafts,
                       "phases": ["cold", "warm", "first", "repeat", "stream", "fresh", "resumed", "seed-control"],
                       "near_tie_cases": cases, "fresh_reference": "cache-disabled" if fresh_base else "missing"}
    return out


def add_cross_cell_comparisons(out):
    results = out["results"]
    # the greedy budget plain single-stream cell names its phases cold/warm; every partner cell uses first/repeat
    alias = {k.replace("/cold/", "/first/").replace("/warm/", "/repeat/"): k for k in results}
    for key, value in list(results.items()):
        if value["draft"]:
            plain = alias.get(key.replace("/draft/", "/plain/"))
            if plain is not None:
                out["comparisons"].append(comparison("drafted_vs_plain", value["prompt"], plain, results[plain],
                                                     key, value))
        if value["streams"] > 1:
            solo = key.replace(f"/s{value['streams']}/", "/s1/").replace(f"/peer{value['peer']}", "/peer0")
            solo = alias.get(solo)
            if solo is not None:
                out["comparisons"].append(comparison("solo_vs_concurrent", value["prompt"], solo, results[solo],
                                                     key, value))


def public_matrix(matrix):
    """Drop raw token ids and reply text; retain only the public hashes and counted/timed metadata."""
    requests = {k: {key: v for key, v in value.items() if not key.startswith("_") and key != "content"
                    and key != "token_ids"} for k, value in matrix["results"].items()}
    return {**{k: v for k, v in matrix.items() if k != "results"}, "requests": requests}


def binary_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()
