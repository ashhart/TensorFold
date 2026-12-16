#!/usr/bin/env python3
"""Model-agnostic natural-prose benchmark client with verified cold-cache, equality, logprob and long-context checks."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_prose_loss
import bench_stream
from bench_evidence import count as valid_count, token_equal
from bench_prose_loss import CLEAN_FINISH, LOSS_CASES as LOSS_CASES, compare_prose_loss, sha256_token_ids, valid_token_ids

_MAX_JSON_DEPTH = 128
_MAX_JSON_BYTES = 16 * 1024 * 1024
_UINT32_LIMIT = 1 << 32

DISTINCT_PROSE_8 = [
    ("war_and_peace", 12000, 9500, "Analyze how Tolstoy contrasts salon artifice with genuine human emotion in this opening scene, then continue the narrative tone for two paragraphs."),
    ("monte_cristo", 15000, 9500, "Examine Edmond Dantes' character and relationship with shipboard authority in this passage, and write a detailed critical commentary."),
    ("les_miserables", 18000, 9500, "Discuss Victor Hugo's portrait of Bishop Myriel's moral philosophy in this excerpt and trace its narrative consequences."),
    ("don_quixote", 14000, 9500, "Analyze Cervantes' use of irony and chivalric obsession in this passage and explain how the prose rhythm builds comedic tension."),
    ("moby_dick", 22000, 9500, "Examine Ishmael's reflections on the sea and solitude in this excerpt, focusing on Melville's imagery and philosophical undertones."),
    ("anna_karenina", 16000, 9500, "Analyze how Tolstoy establishes domestic conflict and psychological realism in the Oblonsky household in this scene."),
    ("crime_and_punishment", 14000, 9500, "Examine how Dostoevsky conveys Raskolnikov's feverish alienation through sensory detail in St. Petersburg."),
    ("ulysses", 14000, 9500, "Analyze Joyce's shifts between external action and interior monologue on the Martello tower in this opening passage."),
]

STREAM_SOURCES_500K = [
    ("Stream0_WarAndPeace", ["war_and_peace"], ("FOLIO-WP-1812", "FOLIO-WP-4409", "FOLIO-WP-8831"), "Summarize the closing philosophical reflections in the manuscript"),
    ("Stream1_LesMiserables", ["les_miserables"], ("FOLIO-LM-1832", "FOLIO-LM-5510", "FOLIO-LM-9047"), "Describe how the narrative resolves Jean Valjean's journey"),
    ("Stream2_MonteCristo", ["monte_cristo"], ("FOLIO-MC-1815", "FOLIO-MC-6128", "FOLIO-MC-9723"), "Explain how Edmond Dantes' final philosophy is presented"),
    ("Stream3_DonQuixote", ["don_quixote", "vanity_fair"], ("FOLIO-DQ-1605", "FOLIO-DQ-3384", "FOLIO-DQ-7762"), "Describe the contrast in prose style near the end of this volume"),
    ("Stream4_Karenina_Crime", ["anna_karenina", "crime_and_punishment"], ("FOLIO-AK-1877", "FOLIO-AK-4920", "FOLIO-AK-8156"), "Identify the central moral dilemma in the final chapters above"),
    ("Stream5_Copperfield_Moby", ["david_copperfield", "moby_dick"], ("FOLIO-DC-1850", "FOLIO-DC-5291", "FOLIO-DC-9408"), "Characterize the narrator's voice in the concluding section"),
    ("Stream6_Dorrit_Ulysses", ["little_dorrit", "ulysses"], ("FOLIO-LD-1857", "FOLIO-LD-6634", "FOLIO-LD-8519"), "Analyze the stylistic shift in the final portion of this manuscript"),
    ("Stream7_Dickens_Trilogy", ["our_mutual_friend", "nicholas_nickleby", "martin_chuzzlewit"], ("FOLIO-MF-1865", "FOLIO-MF-4073", "FOLIO-MF-7295"), "Summarize the social critique running through the closing chapters"),
]


def _check_json_depth(text: str, limit: int = _MAX_JSON_DEPTH) -> None:
    depth, in_string, escaped = 0, False, False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "]}" and depth > 0:
            depth -= 1


def _loads_json(text: str):
    _check_json_depth(text)
    def _finite_flt(tok: str) -> float:
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError(f"non-finite JSON number: {tok}")
        return val
    def _unique_pairs(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k}")
            out[k] = v
        return out
    return json.loads(text, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant: {t}")),
                      parse_float=_finite_flt, object_pairs_hook=_unique_pairs)


def _valid_http_url(url: str) -> str:
    if type(url) is not str or not url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("URL must be an http(s) URL without whitespace or control characters")
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError("URL is malformed") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("URL must use http(s) with a hostname and no credentials, query, or fragment")
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("URL port is out of range")
    return url


def _valid_pos_float(val, name: str) -> float:
    if type(val) not in (int, float):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float") from exc
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return out


def _safe_ratio(num, den) -> float | None:
    if type(num) not in (int, float) or type(den) not in (int, float):
        return None
    try:
        n, d = float(num), float(den)
        out = n / d if (math.isfinite(n) and math.isfinite(d) and d > 0.0 and n >= 0.0) else math.nan
    except (OverflowError, ZeroDivisionError):
        return None
    return out if math.isfinite(out) else None


def _safe_median(values) -> float | None:
    finite = []
    for v in values:
        if type(v) in (int, float):
            try:
                f = float(v)
            except OverflowError:
                continue
            if math.isfinite(f):
                finite.append(f)
    if not finite:
        return None
    finite.sort()
    mid = len(finite) // 2
    out = finite[mid] if len(finite) % 2 == 1 else finite[mid - 1] + (finite[mid] - finite[mid - 1]) / 2.0
    return out if math.isfinite(out) else None


def _same_file(a: str, b: str) -> bool:
    p1, p2 = Path(a), Path(b)
    try:
        return (p1.exists() and p2.exists() and os.path.samefile(p1, p2)) or p1.resolve() == p2.resolve()
    except OSError:
        return p1.resolve() == p2.resolve()


def _write_json_atomic(path: str, payload: dict) -> None:
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    target = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=".bench_prose.", suffix=".tmp", dir=str(target.parent if str(target.parent) else Path(".")))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def strip_gutenberg(raw: str) -> str:
    """Strip Project Gutenberg header and footer so books share no boilerplate prefix."""
    m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", raw, flags=re.I | re.S)
    raw = raw[m_start.end():] if m_start else (raw[4000:] if "PROJECT GUTENBERG" in raw[:4000].upper() else raw)
    m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", raw, flags=re.I)
    return (raw[:m_end.start()] if m_end else raw).strip()


def load_book(prose_dir: str, name: str) -> str:
    """Read one plain-text book from prose_dir and strip any Gutenberg wrapper."""
    if type(name) is not str or not name or "/" in name or "\\" in name or ".." in name or "\0" in name:
        raise ValueError("book name must be a plain file stem")
    with open(os.path.join(prose_dir, f"{name}.txt"), "r", encoding="utf-8", errors="ignore") as f:
        return strip_gutenberg(f.read())


def post_json(url: str, payload: dict, timeout: int = 3600) -> dict:
    """POST JSON payload and return the decoded JSON object."""
    req = urllib.request.Request(_valid_http_url(url), data=json.dumps(payload, allow_nan=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=_valid_pos_float(timeout, "timeout")) as resp:
        raw = resp.read(_MAX_JSON_BYTES + 1)
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError("JSON response exceeds size limit")
    doc = _loads_json(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("JSON response must be an object")
    return doc


def sha256_text(text: str) -> str:
    """Return lowercase 64-hex SHA-256 of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_usage(usage, complete: bool) -> dict:
    """Validate usage counters; only explicit cached_tokens == 0 <= prompt_tokens qualifies as cold."""
    u = usage if isinstance(usage, dict) else {}
    details = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    prompt, cached, tokens = valid_count(u.get("prompt_tokens")), valid_count(details.get("cached_tokens")), valid_count(u.get("completion_tokens"))
    valid_cache = prompt is not None and cached is not None and cached <= prompt
    state = "unverified" if (not complete or not valid_cache) else ("cold" if cached == 0 else "reused")
    return {"prompt_tokens": prompt, "cached_tokens": cached, "tokens": tokens, "cache_state": state}


def pair_token_equal(left: dict, right: dict) -> bool | None:
    """Compare complete token IDs when both sides have them, else full 64-hex token_sha256."""
    if not left.get("accepted") or not right.get("accepted"):
        return None
    l_ids, r_ids = left.get("token_ids"), right.get("token_ids")
    return (l_ids == r_ids) if (isinstance(l_ids, list) and isinstance(r_ids, list)) else token_equal(left, right)


def pair_output_equal(left: dict, right: dict) -> bool | None:
    """Compare full 64-hex output_sha256 across two accepted replies."""
    if not left.get("accepted") or not right.get("accepted"):
        return None
    a, b = left.get("output_sha256"), right.get("output_sha256")
    return None if not a or not b else (a == b)


def stream_chat(url: str, body: dict, timeout: int = 600) -> dict:
    """Stream one SSE chat completion using monotonic timing and strict completion/output validation."""
    checked_url, checked_timeout = _valid_http_url(url), _valid_pos_float(timeout, "timeout")
    payload = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(checked_url, data=json.dumps(payload, allow_nan=False).encode("utf-8"), headers={"Content-Type": "application/json"})
    sent = time.perf_counter()
    reply = bench_stream.Collector(sent, json_decoder=_loads_json)
    chunk_token_ids: list[int] = []
    error = None

    def tap_lines(resp):
        for raw in resp:
            if b"token_ids" in raw:
                line = raw.decode("utf-8").strip()
                if line.startswith("data:") and (data := line[5:].strip()) and data != "[DONE]":
                    chunk = _loads_json(data)
                    choices = chunk.get("choices") if isinstance(chunk, dict) else None
                    for ch in choices if isinstance(choices, list) else ():
                        if isinstance(ch, dict):
                            delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
                            ids = ch.get("token_ids") or delta.get("token_ids")
                            if isinstance(ids, list) and all(type(x) is int and 0 <= x < _UINT32_LIMIT for x in ids):
                                chunk_token_ids.extend(ids)
            yield raw

    try:
        with urllib.request.urlopen(req, timeout=checked_timeout) as resp:
            reply.read(tap_lines(resp))
    except Exception as exc:  # noqa: BLE001 - stream failures are reported in the receipt, not hidden
        error = type(exc).__name__
    if error is None and reply.end == "error":
        error = "server_stream_error"
    complete = error is None and reply.end == "done"
    if error is None and not complete:
        error = "incomplete_stream"
    finish_reasons = [reply.finish[i] for i in sorted(reply.finish)]
    clean_finish = bool(finish_reasons) and all(r in CLEAN_FINISH for r in finish_reasons)
    observed = reply.evidence.finish(reply.usage, reply.runtime, complete and clean_finish)
    has_output = reply.evidence.observed_output and bool(reply.pieces)
    tokens, prompt_tokens = observed["tokens"], observed["prompt_tokens"]
    accepted = complete and clean_finish and has_output and prompt_tokens is not None and tokens is not None and tokens > 0
    if error is None and not accepted:
        error = "unclean_finish_reason" if not clean_finish else ("no_output" if not has_output else "invalid_usage")
    raw_ids = reply.runtime.get("token_ids") if isinstance(reply.runtime, dict) else None
    token_ids = valid_token_ids(chunk_token_ids if (raw_ids is None and chunk_token_ids) else raw_ids, tokens) if accepted else None
    token_sha256 = observed["token_sha256"] or (sha256_token_ids(token_ids) if token_ids is not None else None)
    first = reply.pieces[0][0] if (accepted and reply.pieces) else None
    last = reply.pieces[-1][0] if (accepted and reply.pieces) else None
    ttft_s = (first - sent) if (first is not None and math.isfinite(first - sent)) else None
    decode_tps = _safe_ratio(tokens - 1, last - first) if (accepted and tokens > 1 and last is not None and first is not None and last > first) else None
    return {"accepted": accepted, "complete": complete and clean_finish, "completion": reply.completion(),
            "finish_reasons": finish_reasons, "error": error, "prompt_tokens": prompt_tokens,
            "cached_tokens": observed["cached_tokens"], "cache_state": observed["cache_state"], "tokens": tokens,
            "sent": sent, "first": first, "last": last, "ttft_s": ttft_s, "decode_tps": decode_tps, "token_ids": token_ids,
            "token_sha256": token_sha256 if accepted else None, "output_sha256": observed["output_sha256"] if accepted else None}


def _validate_decode_args(levels, gen_tokens: int, pool_len: int) -> list[int]:
    """Validate prose-decode counts before issuing any HTTP requests."""
    if type(gen_tokens) is not int or gen_tokens < 1:
        raise ValueError("gen_tokens must be a positive integer")
    vals = list(levels)
    if not vals or any(type(n) is not int or n < 1 or n > pool_len for n in vals):
        raise ValueError(f"levels must be integers between 1 and {pool_len}")
    return vals


def _decode_overlap(rows: list[dict]) -> tuple[bool | None, int]:
    """Return (overlapped, max_concurrent) across accepted streams' [first, last] decode intervals."""
    spans = sorted((r["first"], r["last"]) for r in rows if r.get("first") is not None and r.get("last") is not None)
    if len(spans) < 2:
        return None, len(spans)
    overlapped = any(b[0] < a[1] for a, b in zip(spans, spans[1:]))
    events = [(lo, 1) for lo, _ in spans] + [(hi, -1) for _, hi in spans]
    # Process end (-1) before start (+1) at equal timestamps so abutting intervals do not count as concurrent.
    events.sort(key=lambda e: (e[0], e[1]))
    cur = peak = 0
    for _, delta in events:
        cur += delta
        peak = max(peak, cur)
    return overlapped, peak


def run_prose_decode(base_url: str, prose_dir: str, model: str = "model", levels=(1, 4, 8), gen_tokens: int = 256,
                     seed: int = 1234, excerpt_specs=(("350tok_prose", 1400), ("2.5Ktok_chapter", 9500)), sources=None) -> dict:
    """Run paired drafted/plain distinct-prose decode with identical prompts, seeds, and cold-cache verification."""
    checked_base = _valid_http_url(base_url).rstrip("/")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    pool = sources if sources is not None else DISTINCT_PROSE_8
    checked_levels = _validate_decode_args(levels, gen_tokens, len(pool))
    print("\n=== REALISTIC DISTINCT-PROSE MULTI-STREAM DECODE BENCHMARK (SSE TTFT + PURE DECODE) ===", flush=True)
    report = {"mode": "prose-decode", "seed": seed, "gen_tokens": gen_tokens, "pairs": [], "qualified": True}
    for tag, excerpt_chars in excerpt_specs:
        if type(excerpt_chars) is not int or excerpt_chars < 1:
            raise ValueError("excerpt_chars must be a positive integer")
        prompts = []
        for i, (book, off, _, question) in enumerate(pool):
            raw_book = load_book(prose_dir, book)
            if not raw_book.strip():
                raise ValueError(f"empty source book for {book}")
            txt = raw_book[off : off + excerpt_chars] if len(raw_book) > off else raw_book[:excerpt_chars]
            prompt_text = f"[Excerpt {i + 1} — {book}]\n\n{txt}\n\nTask: {question}"
            prompts.append((book, prompt_text, seed + i, sha256_text(prompt_text)))
        print(f"  --- Workload: {tag} ({len(prompts)} distinct novels) ---", flush=True)
        for n in checked_levels:
            arms = {}
            for draft_on in (True, False):
                def one(idx, _draft=draft_on):
                    book, prompt_text, req_seed, prompt_sha = prompts[idx]
                    body = {"model": model, "messages": [{"role": "user", "content": prompt_text}],
                            "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "seed": req_seed, "max_tokens": gen_tokens}
                    if not _draft:
                        body["draft"] = False
                    row = stream_chat(f"{checked_base}/v1/chat/completions", body)
                    row.update(book=book, seed=req_seed, prompt_sha256=prompt_sha)
                    return row
                with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
                    rows = [f.result() for f in [ex.submit(one, i) for i in range(n)]]
                all_accepted, all_cold = all(r["accepted"] for r in rows), all(r["cache_state"] == "cold" for r in rows)
                all_timed = all_accepted and all(r["decode_tps"] is not None for r in rows)
                overlapped, max_concurrent = _decode_overlap(rows) if all_accepted else (None, 0)
                serialized, timing_row = (n > 1) and (overlapped is False), None
                if all_accepted and all_cold:
                    tot_prompt, tot_gen = sum(r["prompt_tokens"] for r in rows), sum(r["tokens"] for r in rows)
                    start_t, first_tok_t, last_tok_t = min(r["sent"] for r in rows), min(r["first"] for r in rows), max(r["last"] for r in rows)
                    shared_span = last_tok_t - first_tok_t
                    timing_row = {
                        "prompt_tokens": tot_prompt, "cached_tokens": 0, "completion_tokens": tot_gen,
                        "decode_tps": _safe_ratio(sum(r["tokens"] - 1 for r in rows), shared_span) if (all_timed and shared_span > 0) else None,
                        "per_stream_median_tps": _safe_median(r["decode_tps"] for r in rows) if all_timed else None,
                        "shared_decode_s": shared_span if shared_span > 0 else None, "overlapped": overlapped,
                        "max_concurrent_decoding": max_concurrent, "serialized": serialized,
                        "e2e_tps": _safe_ratio(tot_gen, last_tok_t - start_t) if last_tok_t > start_t else None,
                        "median_ttft_s": _safe_median(r["ttft_s"] for r in rows),
                    }
                mode_key, mode_s = ("draft", "DFly2") if draft_on else ("plain", "Plain")
                arms[mode_key] = {"rows": rows, "all_accepted": all_accepted, "cold_verified": all_accepted and all_cold,
                                  "concurrent_verified": (n == 1) or (overlapped is True),
                                  "overlapped": overlapped, "serialized": serialized, "timing": timing_row}
                if timing_row is not None:
                    dec_s = f"{timing_row['decode_tps']:6.2f}" if timing_row["decode_tps"] is not None else "  n/a "
                    e2e_s = f"{timing_row['e2e_tps']:6.2f}" if timing_row["e2e_tps"] is not None else "  n/a "
                    ttft_s = f"{timing_row['median_ttft_s']:.2f}s" if timing_row["median_ttft_s"] is not None else "n/a"
                    print(f"    [{n}s {mode_s:5s}] prompt={timing_row['prompt_tokens']:,} (cached=0, cold) | decode={dec_s} tok/s | e2e={e2e_s} tok/s | median_TTFT={ttft_s}{' [SERIALIZED/QUEUED]' if serialized else ''}", flush=True)
                else:
                    reasons = sorted({r["error"] or f"cache_{r['cache_state']}" for r in rows if not r["accepted"] or r["cache_state"] != "cold"})
                    print(f"    [{n}s {mode_s:5s}] REJECTED (no timing row): {', '.join(reasons)}", flush=True)
            d_rows, p_rows = arms["draft"]["rows"], arms["plain"]["rows"]
            prompts_identical = all(d["prompt_sha256"] == p["prompt_sha256"] for d, p in zip(d_rows, p_rows))
            seeds_identical = all(d["seed"] == p["seed"] for d, p in zip(d_rows, p_rows))
            tok_eq, out_eq = [pair_token_equal(d, p) for d, p in zip(d_rows, p_rows)], [pair_output_equal(d, p) for d, p in zip(d_rows, p_rows)]
            pair_qualified = (arms["draft"]["cold_verified"] and arms["plain"]["cold_verified"]
                              and arms["draft"]["concurrent_verified"] and arms["plain"]["concurrent_verified"]
                              and prompts_identical and seeds_identical
                              and all(v is True for v in tok_eq) and all(v is True for v in out_eq))
            report["qualified"] = report["qualified"] and pair_qualified
            report["pairs"].append({"workload": tag, "streams": n, "prompts_identical": prompts_identical,
                                    "seeds_identical": seeds_identical, "token_equal": tok_eq, "output_equal": out_eq,
                                    "draft": arms["draft"], "plain": arms["plain"], "qualified": pair_qualified})
    return report


def dump_prose_loss(base_url: str, prose_dir: str, out_json: str, model: str = "model",
                    cases=None, tf_tokens: int = 48, tf_file: str = "") -> dict:
    """Delegate prose KV loss dumping to bench_prose_loss."""
    return bench_prose_loss.dump_prose_loss(post_json, load_book, parse_usage, _valid_http_url(base_url).rstrip("/"),
                                            prose_dir, out_json, model=model, cases=cases, tf_tokens=tf_tokens, tf_file=tf_file)


def build_stream_manuscript(prose_dir: str, idx: int, target_tokens: int, chars_per_tok: float, sources=None) -> tuple[str, tuple[str, str, str], str, bool]:
    """Assemble one distinct archival manuscript and flag whether source text fell short of target_chars."""
    pool = sources if sources is not None else STREAM_SOURCES_500K
    if type(idx) is not int or not (0 <= idx < len(pool)) or type(target_tokens) is not int or target_tokens < 1:
        raise ValueError("idx and target_tokens must be valid integers")
    cpt = _valid_pos_float(chars_per_tok, "chars_per_tok")
    name, books, codes, lit_q = pool[idx]
    joined = "\n\n".join(load_book(prose_dir, b) for b in books)
    target_chars = int(target_tokens * cpt)
    body = joined[:target_chars]
    p10, p50, p90 = int(len(body) * 0.10), int(len(body) * 0.50), int(len(body) * 0.90)
    manuscript = (
        f"Archival Volume #{idx + 1} ({name}):\n\n{body[:p10]}\n\n[Archival Margin Note Alpha for {name}: Early catalog marker is {codes[0]}.]\n\n"
        f"{body[p10:p50]}\n\n[Archival Margin Note Beta for {name}: Mid-volume catalog marker is {codes[1]}.]\n\n{body[p50:p90]}\n\n"
        f"[Archival Margin Note Gamma for {name}: Late catalog marker is {codes[2]}.]\n\n{body[p90:]}\n\n"
        f"Final Instructions for {name}: First list the three exact catalog markers (Alpha, Beta, Gamma) recorded in this volume, then in two sentences: {lit_q}."
    )
    return name, codes, manuscript, len(joined) < target_chars


def calibrate_stream_cpts(base_url: str, prose_dir: str, n_streams: int, model: str = "model", sources=None) -> list[float]:
    """Estimate characters per token for each stream's source corpus; reject empty sources cleanly."""
    checked_base = _valid_http_url(base_url).rstrip("/")
    pool = sources if sources is not None else STREAM_SOURCES_500K
    if type(n_streams) is not int or not (1 <= n_streams <= len(pool)):
        raise ValueError(f"n_streams must be between 1 and {len(pool)}")
    cpts = []
    for idx in range(n_streams):
        name, books, _, _ = pool[idx]
        joined = "\n\n".join(load_book(prose_dir, b) for b in books)
        if not joined.strip():
            raise ValueError(f"calibration failed for {name}: empty source text")
        n = min(len(joined), 2_300_000)
        sample = (joined[n // 6 : n // 6 + 20000] + "\n" + joined[n // 2 : n // 2 + 20000] + "\n" + joined[(5 * n) // 6 : (5 * n) // 6 + 20000]) if n > 60000 else joined[: min(n, 4000)]
        res = post_json(f"{checked_base}/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": sample}],
                                                                "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 1})
        ptok = valid_count((res.get("usage") if isinstance(res.get("usage"), dict) else {}).get("prompt_tokens"))
        cpt = _safe_ratio(len(sample), ptok) if ptok else None
        if not ptok or cpt is None or cpt <= 0.0:
            raise ValueError(f"calibration failed for {name}: invalid prompt_tokens")
        cpts.append(cpt)
        print(f"  Calibrated {name:24s}: {cpt:.4f} chars/tok (available={int(len(joined) / cpt):,} tok)", flush=True)
    return cpts


def _observed_kv_residency(health: dict) -> int | None:
    """Return observed engine KV token residency from /health only when explicitly reported."""
    if not isinstance(health, dict):
        return None
    kv = health.get("kv_cache") if isinstance(health.get("kv_cache"), dict) else {}
    for candidate in (health.get("kv_resident_tokens"), kv.get("used_tokens"), kv.get("resident_tokens")):
        if (val := valid_count(candidate)) is not None:
            return val
    return None


def run_distinct_long(base_url: str, prose_dir: str, target_tokens: int, n_streams: int, model: str = "model",
                      min_prompt_ratio: float = 0.95, sources=None) -> dict:
    """Run N distinct long-context prose streams with separate submitted/completed totals and undersized-cell checks."""
    checked_base = _valid_http_url(base_url).rstrip("/")
    pool = sources if sources is not None else STREAM_SOURCES_500K
    if type(target_tokens) is not int or target_tokens < 1 or type(n_streams) is not int or not (1 <= n_streams <= len(pool)):
        raise ValueError("target_tokens and n_streams must be valid positive integers")
    if type(min_prompt_ratio) not in (int, float) or not math.isfinite(min_prompt_ratio) or not (0.0 < min_prompt_ratio <= 1.0):
        raise ValueError("min_prompt_ratio must be finite and in (0, 1]")
    print(f"\n=== {n_streams}x TARGET {target_tokens:,}-TOKEN DISTINCT REAL-PROSE CONCURRENT BENCHMARK ===", flush=True)
    cpts = calibrate_stream_cpts(checked_base, prose_dir, n_streams, model=model, sources=pool)
    min_prompt_tokens = math.ceil(target_tokens * min_prompt_ratio)
    payloads = [build_stream_manuscript(prose_dir, i, target_tokens, cpts[i], sources=pool) for i in range(n_streams)]
    est_tokens = [int(len(ms) / cpts[i]) for i, (_, _, ms, _) in enumerate(payloads)]
    for i, (name, codes, ms, src_short) in enumerate(payloads):
        print(f"  Prepared {name:24s}: {len(ms):,} chars (~{est_tokens[i]:,} est tok), markers={codes}{' [UNDERSIZED SOURCE]' if src_short else ''}", flush=True)

    def run_one(i):
        name, codes, ms, src_short = payloads[i]
        t0 = time.perf_counter()
        def fail(err: str, elapsed: float) -> dict:
            return {"name": name, "accepted": False, "error": err, "est_prompt_tokens": est_tokens[i],
                    "prompt_tokens": None, "cached_tokens": None, "cache_state": "unverified", "tokens": None,
                    "elapsed_s": elapsed, "hits": 0, "undersized": src_short, "source_undersized": src_short}
        try:
            res = post_json(f"{checked_base}/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": ms}],
                            "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "seed": 1234 + i, "max_tokens": 96}, timeout=7200)
        except Exception as exc:  # noqa: BLE001 - capture per-stream failures without losing submitted totals
            return fail(type(exc).__name__, time.perf_counter() - t0)
        el = time.perf_counter() - t0
        if res.get("error"):
            return fail("server_error", el)
        choices = res.get("choices") if isinstance(res.get("choices"), list) else []
        ch = choices[0] if choices and isinstance(choices[0], dict) else {}
        msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
        txt = msg.get("content") if isinstance(msg.get("content"), str) else ""
        reasoning = msg.get("reasoning_content") if isinstance(msg.get("reasoning_content"), str) else ""
        complete = ch.get("finish_reason") in CLEAN_FINISH and bool(txt or reasoning)
        usage = parse_usage(res.get("usage"), complete=complete)
        accepted = complete and usage["prompt_tokens"] is not None and usage["tokens"] is not None and usage["tokens"] > 0
        ptok = usage["prompt_tokens"]
        undersized = src_short or (ptok is not None and ptok < min_prompt_tokens)
        hits = sum(1 for c in codes if c in txt or c in reasoning) if accepted else 0
        status = "OK" if accepted else f"FAILED({ch.get('finish_reason') or 'no_output'})"
        print(f"  [{status:12s} {name:24s}] prompt={ptok} (cached={usage['cached_tokens']}, {usage['cache_state']}), gen={usage['tokens']}, {el:.1f}s, markers={hits}/3", flush=True)
        return {"name": name, "accepted": accepted, "error": None if accepted else (ch.get("finish_reason") or "incomplete_or_empty"),
                "est_prompt_tokens": est_tokens[i], "prompt_tokens": ptok, "cached_tokens": usage["cached_tokens"],
                "cache_state": usage["cache_state"], "tokens": usage["tokens"], "elapsed_s": el,
                "hits": hits, "undersized": undersized, "source_undersized": src_short}

    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_streams) as ex:
        results = [f.result() for f in [ex.submit(run_one, i) for i in range(n_streams)]]
    wall = time.perf_counter() - t_all
    completed = [r for r in results if r["accepted"]]
    cold_completed = [r for r in completed if r["cache_state"] == "cold"]
    failed_names, undersized_names = [r["name"] for r in results if not r["accepted"]], [r["name"] for r in results if r["undersized"]]
    submitted_est, reported_prompt = sum(r["est_prompt_tokens"] for r in results), sum(r["prompt_tokens"] for r in results if r["prompt_tokens"] is not None)
    completed_prompt, completed_gen = sum(r["prompt_tokens"] for r in completed), sum(r["tokens"] for r in completed)
    cold_prompt, tot_hits = sum(r["prompt_tokens"] for r in cold_completed), sum(r["hits"] for r in completed)
    observed_kv = None
    try:
        with urllib.request.urlopen(f"{checked_base}/health", timeout=10) as resp:
            raw_health = resp.read(_MAX_JSON_BYTES + 1)
        if len(raw_health) <= _MAX_JSON_BYTES:
            observed_kv = _observed_kv_residency(_loads_json(raw_health.decode("utf-8")))
    except Exception:
        pass
    cell_status = ("incomplete_and_undersized" if (failed_names and undersized_names)
                   else "incomplete" if failed_names else "undersized" if undersized_names
                   else "cache_not_cold" if len(cold_completed) != n_streams else "ok")
    print(f"\n=== {n_streams}x DISTINCT REAL-PROSE SUMMARY (status={cell_status}) ===\n"
          f"  Submitted streams            : {n_streams} (est_prompt={submitted_est:,}, reported_prompt={reported_prompt:,})\n"
          f"  Completed streams            : {len(completed)}/{n_streams} (prompt={completed_prompt:,}, completion={completed_gen:,})\n"
          f"  Verified cold streams        : {len(cold_completed)}/{n_streams} (cold_completed_prompt={cold_prompt:,})")
    if failed_names:
        print(f"  Failed streams               : {', '.join(failed_names)}")
    if undersized_names:
        print(f"  Undersized cells (<{min_prompt_tokens:,} tok): {', '.join(undersized_names)}")
    if observed_kv is not None:
        print(f"  Observed engine KV residency : {observed_kv:,} tokens")
    print(f"  Wall clock                   : {wall:.1f}s\n  Unique marker recall         : {tot_hits}/{3 * n_streams}")
    return {"mode": "distinct-long", "target_tokens": target_tokens, "min_prompt_tokens": min_prompt_tokens,
            "cell_status": cell_status, "qualified": cell_status == "ok", "submitted_streams": n_streams,
            "completed_streams": len(completed), "cold_verified_streams": len(cold_completed), "failed_streams": failed_names,
            "submitted_est_prompt_tokens": submitted_est, "reported_prompt_tokens": reported_prompt,
            "completed_prompt_tokens": completed_prompt, "completed_completion_tokens": completed_gen,
            "cold_completed_prompt_tokens": cold_prompt, "undersized_streams": undersized_names,
            "observed_kv_resident_tokens": observed_kv, "wall_s": wall, "marker_hits": tot_hits, "streams": results}


def main(argv=None) -> int:
    """CLI entry point returning 0 on qualified/valid runs and 1 when verification fails."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["prose-decode", "prose-loss-dump", "prose-loss-compare", "distinct-long"], required=True)
    for flag, kw in (("--url", {"default": "http://127.0.0.1:8888"}), ("--model", {"default": "model"}), ("--prose-dir", {"default": "/tmp/prose_8"}),
                     ("--out", {"default": ""}), ("--output", {"default": ""}), ("--bf16", {"default": ""}), ("--fp8", {"default": ""}),
                     ("--tokens", {"type": int, "default": 502000}), ("--streams", {"type": int, "default": 8}), ("--levels", {"default": "1,4,8"}),
                     ("--gen-tokens", {"type": int, "default": 256}), ("--seed", {"type": int, "default": 1234}), ("--tf-tokens", {"type": int, "default": 48}),
                     ("--tf-file", {"default": ""}), ("--min-prompt-ratio", {"type": float, "default": 0.95})):
        ap.add_argument(flag, **kw)
    a = ap.parse_args(argv)
    if not a.model.strip() or any(ord(c) < 32 or ord(c) == 127 for c in a.model):
        ap.error("--model must be a non-empty string without control characters")
    if a.mode != "prose-loss-compare":
        try:
            _valid_http_url(a.url)
        except ValueError as exc:
            ap.error(str(exc))
    if a.output:
        out_path = Path(a.output)
        parent = out_path.parent if str(out_path.parent) else Path(".")
        if out_path.is_dir() or not parent.is_dir() or any(inp and _same_file(a.output, inp) for inp in (a.bf16, a.fp8, a.tf_file, a.out)):
            ap.error("--output must target a writable file distinct from input paths")
    if a.mode == "prose-decode":
        try:
            levels = tuple(int(x) for x in a.levels.split(","))
            _validate_decode_args(levels, a.gen_tokens, len(DISTINCT_PROSE_8))
        except ValueError as exc:
            ap.error(str(exc))
        report = run_prose_decode(a.url, a.prose_dir, model=a.model, levels=levels, gen_tokens=a.gen_tokens, seed=a.seed)
    elif a.mode == "prose-loss-dump":
        if a.tf_tokens < 1 or not a.out:
            ap.error("--tf-tokens must be positive and --out is required for prose-loss-dump")
        report = dump_prose_loss(a.url, a.prose_dir, a.out, model=a.model, tf_tokens=a.tf_tokens, tf_file=a.tf_file)
    elif a.mode == "prose-loss-compare":
        if not a.bf16 or not a.fp8:
            ap.error("--bf16 and --fp8 are required for prose-loss-compare")
        report = compare_prose_loss(a.bf16, a.fp8)
    else:
        if a.tokens < 1 or not (1 <= a.streams <= len(STREAM_SOURCES_500K)):
            ap.error(f"--tokens must be positive and --streams must be between 1 and {len(STREAM_SOURCES_500K)}")
        if not math.isfinite(a.min_prompt_ratio) or not (0.0 < a.min_prompt_ratio <= 1.0):
            ap.error("--min-prompt-ratio must be finite and in (0, 1]")
        report = run_distinct_long(a.url, a.prose_dir, a.tokens, a.streams, model=a.model, min_prompt_ratio=a.min_prompt_ratio)
    if a.output:
        _write_json_atomic(a.output, report)
    return 0 if report.get("qualified", True) else 1


if __name__ == "__main__":
    sys.exit(main())
