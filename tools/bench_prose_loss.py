"""Prose KV loss probe: chapter logprob dumps, immutable ground-truth continuation scoring, and comparison."""
import hashlib
import json
import math
import re
import statistics
import time

CLEAN_FINISH = {"stop", "length"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

LOSS_CASES = [
    ("war_peace_2k", "war_and_peace", 25000, 10500, "Provide a concise literary analysis of the character dynamics in this scene."),
    ("monte_cristo_4k", "monte_cristo", 30000, 21000, "Trace the chain of events and motives revealed in this chapter."),
    ("les_mis_8k", "les_miserables", 40000, 44000, "Examine how Hugo develops the tension between law and mercy across these chapters."),
    ("don_quixote_16k", "don_quixote", 35000, 88000, "Synthesize the major episodes in this section and how Sancho Panza's perspective evolves."),
    ("anna_karenina_24k", "anna_karenina", 30000, 132000, "Analyze the parallel narrative threads in these chapters and their emotional turning points."),
    ("david_copperfield_32k", "david_copperfield", 25000, 174000, "Summarize the key characters introduced across these chapters and Dickens' narrative voice."),
]


def finite_num(value) -> float | None:
    """Return finite float for int/float (excluding bool), else None."""
    if type(value) not in (int, float):
        return None
    try:
        num = float(value)
    except OverflowError:
        return None
    return num if math.isfinite(num) else None


def _valid_logprob(value) -> float | None:
    """Return finite non-positive log-probability, else None."""
    num = finite_num(value)
    return num if num is not None and num <= 0.0 else None


def _safe_exp(value: float) -> float | None:
    """Return finite exp(value), or None when it overflows float range."""
    try:
        out = math.exp(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    """Return finite num / den when both are finite and den > 0, else None."""
    if num is None or den is None or den <= 0.0:
        return None
    try:
        out = num / den
    except (OverflowError, ZeroDivisionError):
        return None
    return out if math.isfinite(out) else None


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _load_json_dict(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected top-level JSON object")
    return data


def sha256_token_ids(ids: list[int]) -> str:
    """Return lowercase 64-hex SHA-256 of comma-joined decimal token IDs."""
    return hashlib.sha256(",".join(str(i) for i in ids).encode("ascii")).hexdigest()


def valid_token_ids(value, expected_len: int | None = None) -> list[int] | None:
    """Validate a complete list of non-negative integer token IDs."""
    if not isinstance(value, list) or not value:
        return None
    if not all(type(x) is int and x >= 0 for x in value):
        return None
    if expected_len is not None and len(value) != expected_len:
        return None
    return list(value)


def _fmt(val, fmt_s: str = ".6f") -> str:
    """Format a numeric value or report unavailable when None."""
    return "unavailable" if val is None else format(val, fmt_s)


def _tokenize_text(post_json, base_url: str, text: str, add_special_tokens: bool) -> list[int]:
    """Tokenize text via /v1/tokenize and validate the integer token ID list."""
    res = post_json(f"{base_url}/v1/tokenize", {"prompt": text, "add_special_tokens": add_special_tokens})
    ids = valid_token_ids(res.get("tokens"))
    if ids is None:
        raise ValueError("invalid /v1/tokenize response: missing non-empty integer token list")
    return ids


def score_teacher_forced_continuation(post_json, base_url: str, model: str, prefix_ids: list[int], cont_ids: list[int]) -> dict:
    """Score one immutable tokenized ground-truth continuation via /v1/completions prompt_logprobs."""
    full_ids = prefix_ids + cont_ids
    t0 = time.perf_counter()
    res = post_json(f"{base_url}/v1/completions", {
        "model": model,
        "prompt": full_ids,
        "max_tokens": 1,
        "temperature": 0,
        "prompt_logprobs": 20,
    })
    dt = time.perf_counter() - t0
    if res.get("error"):
        raise ValueError(f"teacher-forced request error: {res['error']}")
    choices = res.get("choices") or []
    prompt_lps = (choices[0].get("prompt_logprobs") if choices else None) or res.get("prompt_logprobs")
    if not isinstance(prompt_lps, list) or len(prompt_lps) != len(full_ids):
        raise ValueError("prompt_logprobs missing or length mismatch")

    steps = []
    for offset, gt_id in enumerate(cont_ids):
        row = prompt_lps[len(prefix_ids) + offset]
        if not isinstance(row, dict) or str(gt_id) not in row:
            raise ValueError(f"missing ground-truth token {gt_id} in prompt_logprobs[{len(prefix_ids) + offset}]")
        gt_entry = row[str(gt_id)]
        gt_lp = _valid_logprob(gt_entry.get("logprob") if isinstance(gt_entry, dict) else None)
        if gt_lp is None:
            raise ValueError(f"invalid ground-truth logprob for token {gt_id}")
        top = {}
        ranked_id = None
        best_id = None
        best_lp = -math.inf
        for tid_s, entry in row.items():
            lp = _valid_logprob(entry.get("logprob") if isinstance(entry, dict) else None)
            if lp is None:
                continue
            key = str(tid_s)
            top[key] = lp
            if type(entry.get("rank")) is int and entry["rank"] == 1:
                ranked_id = key
            if best_id is None or lp > best_lp:
                best_id, best_lp = key, lp
        top1_id = ranked_id if ranked_id is not None else best_id
        steps.append({
            "gt_token_id": gt_id,
            "gt_token": gt_entry.get("decoded_token", ""),
            "gt_logprob": gt_lp,
            "gt_prob": math.exp(gt_lp),
            "gt_rank": gt_entry.get("rank"),
            "top1_token_id": top1_id,
            "top": top,
        })

    mean_nll = statistics.mean(-s["gt_logprob"] for s in steps)
    return {
        "prefix_token_count": len(prefix_ids),
        "prefix_sha256": sha256_token_ids(prefix_ids),
        "continuation_token_count": len(cont_ids),
        "continuation_token_ids": cont_ids,
        "continuation_sha256": sha256_token_ids(cont_ids),
        "mean_gt_nll": mean_nll,
        "gt_perplexity": _safe_exp(mean_nll),
        "elapsed_s": dt,
        "steps": steps,
    }


def dump_prose_loss(
    post_json,
    load_book,
    parse_usage,
    base_url: str,
    prose_dir: str,
    out_json: str,
    model: str = "model",
    cases=None,
    tf_tokens: int = 48,
    tf_file: str = "",
) -> dict:
    """Dump chapter top-logprobs and immutable tokenized ground-truth continuation scores to JSON."""
    if type(tf_tokens) is not int or tf_tokens < 1:
        raise ValueError("tf_tokens must be a positive integer")
    if not out_json:
        raise ValueError("out_json path is required")
    case_list = cases if cases is not None else LOSS_CASES
    print("\n=== REAL-PROSE KV LOSS PROBE (CHAPTER LOGPROBS + IMMUTABLE GROUND-TRUTH CONTINUATION) ===")
    records: dict = {}
    for label, book, off, chars, q in case_list:
        raw_book = load_book(prose_dir, book)
        excerpt = raw_book[off : off + chars] if len(raw_book) > off else raw_book[:chars]
        t0 = time.perf_counter()
        res = post_json(f"{base_url}/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": f"{excerpt}\n\nQuestion: {q}"}],
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0,
            "seed": 1234,
            "max_tokens": 64,
            "logprobs": True,
            "top_logprobs": 20,
        })
        dt = time.perf_counter() - t0
        if res.get("error"):
            raise ValueError(f"{label}: server error {res['error']}")
        ch = res["choices"][0]
        msg = ch.get("message") or {}
        text = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        if ch.get("finish_reason") not in CLEAN_FINISH or not (text or reasoning):
            raise ValueError(f"{label}: incomplete or empty response")
        usage = parse_usage(res.get("usage"), complete=True)
        lp_items = (ch.get("logprobs") or {}).get("content") or []
        steps = [
            {
                "token": it["token"],
                "token_id": it.get("token_id"),
                "logprob": finite_num(it.get("logprob")),
                "top": {e["token"]: lp for e in it.get("top_logprobs") or [] if (lp := finite_num(e.get("logprob"))) is not None},
            }
            for it in lp_items
        ]
        tf_meta = res.get("tensorfold") if isinstance(res.get("tensorfold"), dict) else {}
        tids = valid_token_ids(tf_meta.get("token_ids") or ch.get("token_ids"), usage["tokens"])
        records[label] = {
            "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": usage["cached_tokens"],
            "cache_state": usage["cache_state"],
            "completion_tokens": usage["tokens"],
            "finish_reason": ch.get("finish_reason"),
            "token_ids": tids,
            "token_sha256": tf_meta.get("token_sha256") or (sha256_token_ids(tids) if tids else None),
            "steps": steps,
            "text": text,
            "reasoning": reasoning,
        }
        print(f"  [{label:22s}] prompt={usage['prompt_tokens']} tok ({dt:.2f}s) -> {text[:85]!r}")

    if tf_file:
        with open(tf_file, "r", encoding="utf-8") as f:
            tf_spec = json.load(f)
        prefix_ids = valid_token_ids(tf_spec.get("prefix_ids"))
        cont_ids = valid_token_ids(tf_spec.get("continuation_ids"))
        if prefix_ids is None or cont_ids is None:
            raise ValueError("--tf-file must contain non-empty integer prefix_ids and continuation_ids")
    else:
        md_full = load_book(prose_dir, "moby_dick")
        if len(md_full) > 136000:
            prefix_body, cont_text = md_full[50000:136000], md_full[136000:137500]
        else:
            split = max(1, len(md_full) // 2)
            prefix_body, cont_text = md_full[:split], md_full[split:]
        prefix_text = "Continue the following Melville passage verbatim:\n\n" + prefix_body
        prefix_ids = _tokenize_text(post_json, base_url, prefix_text, add_special_tokens=True)
        cont_ids = _tokenize_text(post_json, base_url, cont_text, add_special_tokens=False)[:tf_tokens]

    tf_record = score_teacher_forced_continuation(post_json, base_url, model, prefix_ids, cont_ids)
    records["_tf_moby_dick_16k"] = tf_record
    print(
        f"  [moby_dick_16k_tf      ] {tf_record['continuation_token_count']} gt tokens, "
        f"NLL={tf_record['mean_gt_nll']:.5f}, PPL={_fmt(tf_record['gt_perplexity'], '.4f')} ({tf_record['elapsed_s']:.2f}s)"
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, allow_nan=False)
    print(f"Saved real-prose KV probe to {out_json}")
    return records


def _cond_intersection_step(t16: dict, t8: dict) -> dict:
    """Compute conditional intersection-only KL/TVD and unobserved probability mass outside the shared top-k."""
    if not isinstance(t16, dict) or not isinstance(t8, dict):
        return {"kl": None, "tvd": None, "common_mass_ref": 0.0, "common_mass_cand": 0.0,
                "missing_support_ref": 1.0, "missing_support_cand": 1.0}
    common = []
    for k in set(t16) & set(t8):
        lp16, lp8 = _valid_logprob(t16[k]), _valid_logprob(t8[k])
        if lp16 is not None and lp8 is not None:
            common.append((k, lp16, lp8))
    z16 = math.fsum(math.exp(lp16) for _, lp16, _ in common)
    z8 = math.fsum(math.exp(lp8) for _, _, lp8 in common)
    missing_ref, missing_cand = max(0.0, 1.0 - z16), max(0.0, 1.0 - z8)
    if not common or z16 <= 0.5 or z8 <= 0.5:
        return {"kl": None, "tvd": None, "common_mass_ref": z16, "common_mass_cand": z8,
                "missing_support_ref": missing_ref, "missing_support_cand": missing_cand}
    log_z16, log_z8 = math.log(z16), math.log(z8)
    kl_terms = []
    for _, lp16, lp8 in common:
        p16 = math.exp(lp16) / z16
        if p16 > 0.0:
            term = p16 * ((lp16 - log_z16) - (lp8 - log_z8))
            if not math.isfinite(term):
                return {"kl": None, "tvd": None, "common_mass_ref": z16, "common_mass_cand": z8,
                        "missing_support_ref": missing_ref, "missing_support_cand": missing_cand}
            kl_terms.append(term)
    kl = max(0.0, math.fsum(kl_terms))
    tvd = 0.5 * math.fsum(abs(math.exp(lp16) / z16 - math.exp(lp8) / z8) for _, lp16, lp8 in common)
    if not math.isfinite(kl) or not math.isfinite(tvd):
        return {"kl": None, "tvd": None, "common_mass_ref": z16, "common_mass_cand": z8,
                "missing_support_ref": missing_ref, "missing_support_cand": missing_cand}
    return {"kl": kl, "tvd": tvd, "common_mass_ref": z16, "common_mass_cand": z8,
            "missing_support_ref": missing_ref, "missing_support_cand": missing_cand}


def _valid_sha256(value) -> str | None:
    """Return lowercase 64-hex SHA-256 string if valid, else None."""
    return value if isinstance(value, str) and SHA256_RE.match(value) else None


def _compare_sequences(r16: dict, r8: dict) -> dict:
    """Compare complete token sequences, EOS-aware lengths, token IDs, and full hashes before declaring IDENTICAL."""
    s16, s8 = r16.get("steps"), r8.get("steps")
    if not isinstance(s16, list) or not isinstance(s8, list) or not s16 or not s8:
        return {"identical": False, "first_diff_step": None, "status": "unavailable (empty sequence)",
                "len_ref": len(s16) if isinstance(s16, list) else 0, "len_cand": len(s8) if isinstance(s8, list) else 0}
    if any(not isinstance(step, dict) for step in s16) or any(not isinstance(step, dict) for step in s8):
        return {"identical": False, "first_diff_step": None, "status": "unavailable (invalid steps)",
                "len_ref": len(s16), "len_cand": len(s8)}
    raw_ids16, raw_ids8 = r16.get("token_ids"), r8.get("token_ids")
    ids16, ids8 = valid_token_ids(raw_ids16), valid_token_ids(raw_ids8)
    for rec, steps in ((r16, s16), (r8, s8)):
        ctok = rec.get("completion_tokens")
        if type(ctok) is int:
            eos_slack = 1 if rec.get("finish_reason") == "stop" else 0
            if len(steps) > ctok or len(steps) + eos_slack < ctok:
                return {"identical": False, "first_diff_step": None, "status": "incomplete_steps",
                        "len_ref": len(s16), "len_cand": len(s8)}
    shared = min(len(s16), len(s8))
    for i in range(shared):
        tok_diff = s16[i].get("token") != s8[i].get("token")
        id_diff = ids16 is not None and ids8 is not None and i < len(ids16) and i < len(ids8) and ids16[i] != ids8[i]
        if tok_diff or id_diff:
            return {"identical": False, "first_diff_step": i, "status": f"step {i}",
                    "len_ref": len(s16), "len_cand": len(s8)}
    if len(s16) != len(s8):
        return {"identical": False, "first_diff_step": shared,
                "status": f"length_mismatch ({len(s16)} vs {len(s8)})", "len_ref": len(s16), "len_cand": len(s8)}
    c16, c8 = r16.get("completion_tokens"), r8.get("completion_tokens")
    if type(c16) is int and type(c8) is int and c16 != c8:
        return {"identical": False, "first_diff_step": shared,
                "status": f"completion_tokens_mismatch ({c16} vs {c8})", "len_ref": len(s16), "len_cand": len(s8)}
    if r16.get("finish_reason") != r8.get("finish_reason") and (r16.get("finish_reason") is not None or r8.get("finish_reason") is not None):
        return {"identical": False, "first_diff_step": None, "status": "finish_reason_mismatch",
                "len_ref": len(s16), "len_cand": len(s8)}
    sha16, sha8 = r16.get("token_sha256"), r8.get("token_sha256")
    has_ids = ids16 is not None and ids8 is not None
    v16, v8 = _valid_sha256(sha16), _valid_sha256(sha8)
    has_sha = v16 is not None and v8 is not None
    if (raw_ids16 is not None or raw_ids8 is not None) and (not has_ids or ids16 != ids8):
        return {"identical": False, "first_diff_step": None, "status": "token_ids_mismatch",
                "len_ref": len(s16), "len_cand": len(s8)}
    if (sha16 is not None or sha8 is not None) and (not has_sha or v16 != v8):
        return {"identical": False, "first_diff_step": None, "status": "token_sha256_mismatch",
                "len_ref": len(s16), "len_cand": len(s8)}
    if has_ids and has_sha and (sha256_token_ids(ids16) != v16 or sha256_token_ids(ids8) != v8):
        return {"identical": False, "first_diff_step": None, "status": "token_hash_id_inconsistent",
                "len_ref": len(s16), "len_cand": len(s8)}
    if not has_ids and not has_sha:
        return {"identical": False, "first_diff_step": None, "status": "unverified (missing token_ids and token_sha256)",
                "len_ref": len(s16), "len_cand": len(s8)}
    if r16.get("text") != r8.get("text") or r16.get("reasoning", "") != r8.get("reasoning", ""):
        return {"identical": False, "first_diff_step": None, "status": "text_mismatch",
                "len_ref": len(s16), "len_cand": len(s8)}
    return {"identical": True, "first_diff_step": None, "status": "IDENTICAL",
            "len_ref": len(s16), "len_cand": len(s8)}


def _valid_tf_pair(tf16, tf8) -> tuple[bool, str | None]:
    """Verify both teacher-forced dumps share identical prefix, continuation IDs, and per-step GT identity."""
    if not isinstance(tf16, dict) or not isinstance(tf8, dict):
        return False, "missing_teacher_forced"
    p_cnt16, p_cnt8 = tf16.get("prefix_token_count"), tf8.get("prefix_token_count")
    p_sha16, p_sha8 = _valid_sha256(tf16.get("prefix_sha256")), _valid_sha256(tf8.get("prefix_sha256"))
    if (type(p_cnt16) is not int or type(p_cnt8) is not int or p_cnt16 < 1
            or p_cnt16 != p_cnt8 or p_sha16 is None or p_sha16 != p_sha8):
        return False, "prefix_mismatch"
    cont16 = valid_token_ids(tf16.get("continuation_token_ids"))
    cont8 = valid_token_ids(tf8.get("continuation_token_ids"))
    if cont16 is None or cont8 is None or cont16 != cont8:
        return False, "continuation_mismatch"
    expected_sha = sha256_token_ids(cont16)
    for tf in (tf16, tf8):
        if tf.get("continuation_sha256") is not None and tf.get("continuation_sha256") != expected_sha:
            return False, "continuation_sha_mismatch"
    s16, s8 = tf16.get("steps"), tf8.get("steps")
    if not isinstance(s16, list) or not isinstance(s8, list) or len(s16) != len(cont16) or len(s8) != len(cont16):
        return False, "step_count_mismatch"
    for tid, x16, x8 in zip(cont16, s16, s8):
        if not isinstance(x16, dict) or not isinstance(x8, dict):
            return False, "invalid_step"
        if (type(x16.get("gt_token_id")) is not int or type(x8.get("gt_token_id")) is not int
                or x16["gt_token_id"] != tid or x8["gt_token_id"] != tid):
            return False, "gt_token_id_mismatch"
        if x16.get("gt_token") != x8.get("gt_token"):
            return False, "gt_token_text_mismatch"
    return True, None


def compare_prose_loss(bf16_json: str, fp8_json: str) -> dict:
    """Compare two prose-loss dumps using conditional intersection-only diagnostics and exact ground-truth NLL."""
    b16 = _load_json_dict(bf16_json)
    f8 = _load_json_dict(fp8_json)

    print("\n=== REAL-PROSE KV DIAGNOSTIC REPORT (CONDITIONAL INTERSECTION-ONLY + GROUND-TRUTH NLL) ===")
    kls, tvds, dlps, miss_ref, miss_cand = [], [], [], [], []
    matched, agree = 0, 0
    cases_out = {}

    for name, r16 in b16.items():
        if name.startswith("_"):
            continue
        r8 = f8.get(name)
        if not isinstance(r16, dict) or not isinstance(r8, dict):
            cases_out[name] = {"status": "unavailable (missing candidate)", "identical": False, "step0_cond_kl": None}
            print(f"  {name:22s}: unavailable (missing in candidate)")
            continue
        seq = _compare_sequences(r16, r8)
        s16 = r16.get("steps") if isinstance(r16.get("steps"), list) else []
        s8 = r8.get("steps") if isinstance(r8.get("steps"), list) else []
        step0_kl = None
        for i in range(min(len(s16), len(s8))):
            if not isinstance(s16[i], dict) or not isinstance(s8[i], dict):
                break
            if i > 0:
                prev16, prev8 = s16[i - 1].get("token"), s8[i - 1].get("token")
                if not isinstance(prev16, str) or prev16 != prev8:
                    break
            matched += 1
            tok16, tok8 = s16[i].get("token"), s8[i].get("token")
            if isinstance(tok16, str) and tok16 == tok8:
                agree += 1
            diag = _cond_intersection_step(s16[i].get("top"), s8[i].get("top"))
            miss_ref.append(diag["missing_support_ref"])
            miss_cand.append(diag["missing_support_cand"])
            if diag["kl"] is not None:
                kls.append(diag["kl"])
                tvds.append(diag["tvd"])
                if i == 0:
                    step0_kl = diag["kl"]
            t8 = s8[i].get("top") if isinstance(s8[i].get("top"), dict) else {}
            lp16 = _valid_logprob(s16[i].get("logprob"))
            lp8 = _valid_logprob(t8.get(tok16)) if isinstance(tok16, str) else None
            if lp16 is not None and lp8 is not None:
                diff = finite_num(abs(lp16 - lp8))
                if diff is not None:
                    dlps.append(diff)
        cases_out[name] = {**seq, "prompt_tokens": r16.get("prompt_tokens"), "step0_cond_kl": step0_kl}
        print(f"  {name:22s} ({r16.get('prompt_tokens')} tok): step0_cond_KL={_fmt(step0_kl)}, seq={seq['status']}")

    chapter_summary = {
        "matched_steps": matched,
        "top1_agree": agree,
        "top1_agree_pct": (100.0 * agree / matched) if matched else None,
        "conditional_intersection_kl_mean": statistics.mean(kls) if kls else None,
        "conditional_intersection_kl_median": statistics.median(kls) if kls else None,
        "conditional_intersection_tvd_mean": statistics.mean(tvds) if tvds else None,
        "conditional_intersection_tvd_median": statistics.median(tvds) if tvds else None,
        "missing_support_ref_mean": statistics.mean(miss_ref) if miss_ref else None,
        "missing_support_cand_mean": statistics.mean(miss_cand) if miss_cand else None,
        "top1_abs_dlogprob_mean": statistics.mean(dlps) if dlps else None,
        "top1_abs_dlogprob_max": max(dlps) if dlps else None,
        "metric_scope": "conditional_intersection_only_not_full_distribution_kl_or_ppl",
    }
    print(f"  MATCHED-PREFIX CHAPTERS ({matched} steps; conditional intersection-only diagnostics, not full KL/PPL):")
    print(f"    Top-1 Greedy Agreement           : {agree}/{matched} ({_fmt(chapter_summary['top1_agree_pct'], '.2f')}%)")
    print(f"    Conditional Intersection KL      : mean={_fmt(chapter_summary['conditional_intersection_kl_mean'])}, median={_fmt(chapter_summary['conditional_intersection_kl_median'])}")
    print(f"    Conditional Intersection TVD     : mean={_fmt(chapter_summary['conditional_intersection_tvd_mean'])}, median={_fmt(chapter_summary['conditional_intersection_tvd_median'])}")
    print(f"    Missing Support Outside Intersect: ref={_fmt(chapter_summary['missing_support_ref_mean'])}, cand={_fmt(chapter_summary['missing_support_cand_mean'])}")
    print(f"    Top-1 |Δlogprob|                 : mean={_fmt(chapter_summary['top1_abs_dlogprob_mean'], '.5f')}, max={_fmt(chapter_summary['top1_abs_dlogprob_max'], '.5f')}")

    tf_summary: dict = {"available": False}
    tf16, tf8 = b16.get("_tf_moby_dick_16k"), f8.get("_tf_moby_dick_16k")
    tf_ok, tf_reason = _valid_tf_pair(tf16, tf8)
    if tf_ok:
        s16, s8 = tf16["steps"], tf8["steps"]
        gt_lps16 = [_valid_logprob(x.get("gt_logprob")) for x in s16]
        gt_lps8 = [_valid_logprob(x.get("gt_logprob")) for x in s8]
        if all(v is not None for v in gt_lps16) and all(v is not None for v in gt_lps8):
            tkls, ttvds, tmiss_r, tmiss_c = [], [], [], []
            tagree = 0
            for x16, x8 in zip(s16, s8):
                top16, top8 = x16.get("top1_token_id"), x8.get("top1_token_id")
                if isinstance(top16, str) and top16 and top16 == top8:
                    tagree += 1
                diag = _cond_intersection_step(x16.get("top"), x8.get("top"))
                tmiss_r.append(diag["missing_support_ref"])
                tmiss_c.append(diag["missing_support_cand"])
                if diag["kl"] is not None:
                    tkls.append(diag["kl"])
                    ttvds.append(diag["tvd"])
            n_tok = len(s16)
            nll16 = statistics.mean(-v for v in gt_lps16)
            nll8 = statistics.mean(-v for v in gt_lps8)
            ppl16, ppl8 = _safe_exp(nll16), _safe_exp(nll8)
            ppl_ratio = _safe_ratio(ppl8, ppl16)
            gt_diffs = [d for a, b in zip(gt_lps16, gt_lps8) if (d := finite_num(abs(a - b))) is not None]
            tf_summary = {
                "available": True,
                "prefix_token_count": tf16["prefix_token_count"],
                "prefix_sha256": tf16["prefix_sha256"],
                "continuation_token_count": n_tok,
                "continuation_sha256": tf16.get("continuation_sha256"),
                "gt_nll_ref": nll16,
                "gt_nll_cand": nll8,
                "gt_nll_delta": finite_num(nll8 - nll16),
                "gt_ppl_ref": ppl16,
                "gt_ppl_cand": ppl8,
                "gt_ppl_ratio": ppl_ratio,
                "gt_abs_dlogprob_mean": statistics.mean(gt_diffs) if gt_diffs else None,
                "gt_abs_dlogprob_max": max(gt_diffs) if gt_diffs else None,
                "top1_agree": tagree,
                "top1_agree_pct": 100.0 * tagree / n_tok,
                "conditional_intersection_kl_mean": statistics.mean(tkls) if tkls else None,
                "conditional_intersection_tvd_mean": statistics.mean(ttvds) if ttvds else None,
                "missing_support_ref_mean": statistics.mean(tmiss_r) if tmiss_r else None,
                "missing_support_cand_mean": statistics.mean(tmiss_c) if tmiss_c else None,
            }
            print(f"\n  IMMUTABLE GROUND-TRUTH CONTINUATION ({n_tok} tokens, sha256={tf_summary['continuation_sha256']}):")
            print(f"    Ground-Truth NLL / PPL           : ref={nll16:.5f} ({_fmt(ppl16, '.4f')}), cand={nll8:.5f} ({_fmt(ppl8, '.4f')}), ratio={_fmt(ppl_ratio, '.5f')}x")
            print(f"    Ground-Truth |Δlogprob|          : mean={_fmt(tf_summary['gt_abs_dlogprob_mean'], '.5f')}, max={_fmt(tf_summary['gt_abs_dlogprob_max'], '.5f')}")
            print(f"    Top-1 Greedy Token Agreement     : {tagree}/{n_tok} ({tf_summary['top1_agree_pct']:.2f}%)")
            print(f"    Conditional Intersection KL/TVD  : kl={_fmt(tf_summary['conditional_intersection_kl_mean'])}, tvd={_fmt(tf_summary['conditional_intersection_tvd_mean'])}")
        else:
            tf_summary = {"available": False, "reason": "invalid_gt_logprob"}
            print("\n  IMMUTABLE GROUND-TRUTH CONTINUATION: unavailable (invalid_gt_logprob)")
    else:
        tf_summary = {"available": False, "reason": tf_reason}
        print(f"\n  IMMUTABLE GROUND-TRUTH CONTINUATION: unavailable ({tf_reason})")

    return {"mode": "prose-loss-compare", "cases": cases_out, "chapters": chapter_summary, "teacher_forced": tf_summary}
