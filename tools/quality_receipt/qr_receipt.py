"""Judge a reference arm file against an opt-in arm file of one pinned pack into a quality receipt (see docs)."""
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import qr_math

SCHEMA = "tensorfold.quality-receipt/1"
ARM_SCHEMA = "tensorfold.quality-receipt.arm/1"
ARMS = ("reference", "optin")
PATHS = ("prompt", "decode")
# a public name: no leading or embedded absolute path (after = , : @), no home directory, no ".."
PUBLIC = re.compile(r"(?![/~.])(?!.*\.\.)(?!.*[=,:@]/)[A-Za-z0-9_.:@+=,/-]{1,160}\Z")
SWITCH = re.compile(r"[A-Za-z0-9_.:@+=,-]{1,160}\Z")  # flags and variables only: never a path
PROVENANCE = {"head": (re.compile(r"[0-9a-f]{40}\Z"), "the engine's full 40-hex commit"),
              "binary_sha256": (re.compile(r"[0-9a-f]{64}\Z"), "the server binary's 64-hex sha256"),
              "device": (PUBLIC, "a public device name"), "checkpoint": (PUBLIC, "the checkpoint's name and revision"),
              "switch": (SWITCH, "a label of the flags or variables that make this arm, without paths")}
# threshold name: the statistic it bounds (min_ from below, max_ from above)
LIMITS = {"max_kl_mean": "kl_mean", "max_kl_p99": "kl_p99", "min_top1": "top1_agreement",
          "max_tool_flips": "flips", "max_recall_losses": "losses"}
PARAMS = ("min_coverage", "tool_max_margin")  # what each check must cover, and which tool probes count as tight
APPROXIMATIONS = (
    "KL(reference || opt-in) in nats per position, over the union of the tokens either arm lists (each its own "
    "bucket, with each arm's own value) and one bucket for the rest: a lower bound on the full-vocabulary KL "
    "(log-sum inequality). Each arm scores the tokens only the other lists with a prompt pass over the same context "
    "(a fill). A rest within 1e-6 of zero is zero (float32 rounding); reference rest against none on the opt-in arm "
    "is infinite. A position whose union is not scored on both arms is unresolved: counted for top-1, not for KL.",
    "prompt path: both arms score the reference arm's greedy continuation in one prompt pass (prompt_logprobs), keyed "
    "by token id. A fill is its own prompt pass ending at that position, so an engine whose rows depend on prompt "
    "length may round it differently in the last bits. nll_delta_mean: the mean logprob the opt-in arm lost on the "
    "forced tokens.",
    "decode path: the opt-in arm generates greedily and, where it parts from the reference continuation, restarts "
    "one forced token on. A restart's first row is its prompt pass, never counted as decoded (skipped as a restart, "
    "against coverage). Decode replies list only their own top-k, keyed by decoded text (tokens that decode alike "
    "keep only the first), and no request returns a decode value for another token: where the arms list different "
    "tokens the position is unresolved for KL. Top-1 agreement compares token ids.",
    "Replies run greedy with ignore_eos to a fixed length, so late positions may follow an end-of-text token.",
)


class QualityError(Exception):
    """An input the receipt cannot trust: missing fields or provenance, or arms that do not match. Never a pass."""


def digest(ids):
    """sha256 of comma-joined token ids, the EK prompt files' convention."""
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def listing(doc):
    """sha256 of the tokens an arm lists in every row: what the other arm's fills answer."""
    try:
        rows = {name: {p: [sorted(str(e[0]) for e in row["top"]) for row in item.get(p + "_rows", [])] for p in PATHS}
                for name, item in doc["items"].items()}
    except (TypeError, KeyError, IndexError, AttributeError):
        raise QualityError("an arm file's rows are malformed") from None
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def check_provenance(p, arm):
    if not isinstance(p, dict):
        raise QualityError(f"{arm} arm: provenance missing")
    for field, (pattern, meaning) in PROVENANCE.items():
        if not isinstance(p.get(field), str) or not pattern.fullmatch(p[field]):
            raise QualityError(f"{arm} arm: provenance {field} must be {meaning}")
    return p


def check_arm(doc, arm, pack_sha):
    if not isinstance(doc, dict) or doc.get("schema") != ARM_SCHEMA or doc.get("arm") != arm:
        raise QualityError(f"not a {arm} arm file")
    check_provenance(doc.get("provenance"), arm)
    if doc.get("pack_sha256") != pack_sha:
        raise QualityError(f"{arm} arm ran another prompt pack")
    return doc


def _finite_num(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _int_list(value, n, name, label):
    if not isinstance(value, list) or len(value) != n or any(type(x) is not int for x in value):
        raise QualityError(f"{name}: {label} must be {n} integer token ids")
    return value


def _str_list(value, n, name, label):
    if not isinstance(value, list) or len(value) != n or any(not isinstance(x, str) for x in value):
        raise QualityError(f"{name}: {label} must be {n} strings")
    return value


def check_row(row, path, where, forced=None):
    """A row's listed and listed-plus-filled maps, once its keys, logprobs, mass and own/forced/best tokens check."""
    top = row.get("top") if isinstance(row, dict) else None
    fill = row.get("fill") if isinstance(row, dict) else None
    kind = int if path == "prompt" else str
    if not isinstance(top, list) or (fill is not None and not isinstance(fill, list)):
        raise QualityError(f"{where}: no listed alternatives keyed by {kind.__name__}")
    entries = top + (fill or [])
    if not top or not all(isinstance(e, (list, tuple)) and len(e) >= 2 and type(e[0]) is kind for e in entries):
        raise QualityError(f"{where}: no listed alternatives keyed by {kind.__name__}")
    if len({e[0] for e in entries}) != len(entries):
        raise QualityError(f"{where}: an alternative is listed twice")
    if not all(_finite_num(e[1]) and e[1] <= 0 for e in entries):
        raise QualityError(f"{where}: logprobs must be finite and at most 0")
    if math.fsum(math.exp(e[1]) for e in entries) > 1 + qr_math.TOL:
        raise QualityError(f"{where}: probabilities sum past 1")
    listed = {e[0]: e[1] for e in top}
    if type(row.get("id")) is not int or type(row.get("best")) is not int or not _finite_num(row.get("lp")):
        raise QualityError(f"{where}: its own, forced or best token does not match its alternatives")
    if path == "decode" and not isinstance(row.get("text"), str):
        raise QualityError(f"{where}: its own, forced or best token does not match its alternatives")
    own = listed.get(row["id"] if path == "prompt" else row["text"])
    best = listed.get(row["best"]) if path == "prompt" else own if row["best"] == row["id"] else None
    if own is None or own != row["lp"] or best != max(listed.values()) or forced not in (None, row["id"]):
        raise QualityError(f"{where}: its own, forced or best token does not match its alternatives")
    return listed, {e[0]: e[1] for e in entries}


def field(item, key, name):
    if not isinstance(item, dict) or key not in item:
        raise QualityError(f"{name}: no {key}")
    return item[key]


def rows_of(path, r, o, name, n):
    pair = [field(arm, path + "_rows", name) for arm in (r, o)]
    if any(not isinstance(rows, list) or len(rows) != n for rows in pair):
        raise QualityError(f"{name}: {path} rows do not cover the {n} forced tokens")
    return zip(*pair)


def measure(path, r, o, name, forced):
    """Per-position KL, top-1 and forced-token loss on ``path``, and how many positions were eligible or skipped."""
    count = {"eligible": 0, "restart": 0, "unresolved": 0}
    kls, agree, nll = [], [], []
    for j, (a, b) in enumerate(rows_of(path, r, o, name, len(forced))):
        la, fa = check_row(a, path, f"{name} reference {path} row {j}", forced[j])
        lb, fb = check_row(b, path, f"{name} opt-in {path} row {j}", forced[j] if path == "prompt" else None)
        if path == "decode":
            if a.get("src") != ("decode" if j else "prefill") or b.get("src") not in ("decode", "prefill"):
                raise QualityError(f"{name}: decode row {j} has the wrong source")
            if j == 0:
                continue  # every reply's first row is its prompt pass, measured on the prompt path
        count["eligible"] += 1
        if b.get("src") == "prefill":  # a restart's prompt pass: never counted as decoded
            count["restart"] += 1
            continue
        agree.append(a["best"] == b["best"])
        if path == "prompt":
            nll.append(a["lp"] - b["lp"])
        keys = la.keys() | lb.keys()
        if keys <= fa.keys() and keys <= fb.keys():
            kls.append(qr_math.kl(fa, fb, keys))
        else:
            count["unresolved"] += 1
    return count, kls, agree, nll


def tool_row(item, path, r, o, forced, bound):
    """The decision token's margin over the best other listed token on each arm, and whether their choices differ."""
    name = item["name"]
    out = {"name": name, "path": path, "expect": item["expect"]}
    at = qr_math.decision(field(r, "free_texts", name), item["expect"], item["rivals"])
    if at is None:
        return dict(out, status="reference_missed", reason="the reference reply never writes the expected text")
    a, b = list(rows_of(path, r, o, name, len(forced)))[at]
    la, fa = check_row(a, path, f"{name} reference {path} row {at}", forced[at])
    lb, fb = check_row(b, path, f"{name} opt-in {path} row {at}", forced[at] if path == "prompt" else None)
    key = forced[at] if path == "prompt" else a["text"]
    out.update(position=at, token=r["free_texts"][at], flipped=a["best"] != b["best"],
               reference_margin=qr_math.margin(la, fa, key), optin_margin=qr_math.margin(lb, fb, key))
    if a["best"] != forced[at]:
        return dict(out, status="reference_missed", reason=f"the reference's {path} choice is another token")
    if path == "decode" and (a.get("src"), b.get("src")) != ("decode", "decode"):
        return dict(out, status="unqualified", reason="a prompt-pass row, not decoded")
    if out["reference_margin"] is None or out["optin_margin"] is None:
        return dict(out, status="unqualified", reason="the forced token or a rival is not listed")
    if bound is None:  # margins and flips without an agreed bound are a diagnostic, never tight-margin evidence
        return dict(out, status="unbounded")
    return dict(out, status="wide" if out["reference_margin"] > bound else "scored")


def squash(text):
    return re.sub(r"[^0-9a-z]", "", text.lower())


def judge(domains, tools, recall, limits, cover, bound=None):
    """A check per limit (per path and domain for KL, top-1) that passes on data, its value and ``cover`` coverage."""
    out = []

    def check(name, value, measured, eligible, **where):
        covered = measured / eligible if eligible else 0.0
        ok = value is not None and (value >= limits[name] if name.startswith("min_") else value <= limits[name])
        out.append(dict(where, check=name, limit=limits[name], value=value, measured=measured, eligible=eligible,
                        coverage=covered, passed=bool(measured) and ok and covered >= cover))
    for name in limits:
        if name == "max_tool_flips":
            scored = [t for t in tools if t["status"] == "scored"]
            check(name, sum(t["flipped"] for t in scored), len(scored),
                  sum(t["status"] not in ("wide", "unbounded") for t in tools),
                  **({} if bound is not None else {"reason": "no agreed tool_max_margin: nothing is tight-margin"}))
        elif name == "max_recall_losses":
            scored = [r for r in recall if r["reference"]]
            check(name, sum(not r["optin"] for r in scored), len(scored), len(recall))
        else:
            before = len(out)
            for p, by in domains.items():
                for d, s in by.items():
                    n = s["top1_positions" if name == "min_top1" else "kl_positions"]
                    check(name, s[LIMITS[name]], n, s["eligible"], path=p, domain=d)
            if len(out) == before:
                check(name, None, 0, 0)
    return out


def compare(ref, opt, pack, pack_sha, limits):
    """The receipt for two arm files of one pinned pack; ``limits`` maps names in LIMITS and PARAMS to values."""
    check_arm(ref, "reference", pack_sha)
    check_arm(opt, "optin", pack_sha)
    if (type(ref.get("top_k")) is not int or type(opt.get("top_k")) is not int
            or ref["top_k"] < 1 or ref["top_k"] != opt["top_k"]):
        raise QualityError("the arms listed different top-k counts")
    paths = ref.get("paths")
    if (not isinstance(paths, list) or not paths or len(paths) != len(set(paths))
            or paths != opt.get("paths") or not set(paths) <= set(PATHS)):
        raise QualityError("the arms must declare the same paths")
    if ref.get("filled_against") != listing(opt) or opt.get("filled_against") != listing(ref):
        raise QualityError("each arm must be filled against the other arm's listed tokens (collect, then fill)")
    if not isinstance(limits, dict):
        raise QualityError("thresholds must be an object")
    limits = {k: v for k, v in limits.items() if v is not None}
    if set(limits) - set(LIMITS) - set(PARAMS):
        raise QualityError(f"unknown thresholds: {sorted(set(limits) - set(LIMITS) - set(PARAMS))}")
    checks = {k: v for k, v in limits.items() if k in LIMITS}
    for name, value in checks.items():
        if not _finite_num(value) or value < 0 or (name == "min_top1" and value > 1):
            raise QualityError(f"invalid threshold for {name}")
    cover, bound = limits.get("min_coverage", 1.0), limits.get("tool_max_margin")
    if (not _finite_num(cover) or not 0 <= cover <= 1
            or (bound is not None and not _finite_num(bound))):
        raise QualityError("min_coverage is a share from 0 to 1; tool_max_margin a finite margin in nats")
    collected = {p: {} for p in paths}
    items, tools, recall = [], [], []
    for item in pack["items"]:
        name, n = item["name"], item["tokens"]
        r, o = (field(arm.get("items"), name, name) for arm in (ref, opt))
        forced = field(r, "free_ids", name)
        o_free = field(o, "free_ids", name)
        r_texts = field(r, "free_texts", name)
        if not (isinstance(forced, list) and isinstance(o_free, list) and isinstance(r_texts, list)
                and len(forced) == n and len(o_free) == n and len(r_texts) == n):
            raise QualityError(f"{name}: a reply is not the pack's {n} tokens")
        _int_list(forced, n, name, "reference free_ids")
        _int_list(o_free, n, name, "optin free_ids")
        _str_list(r_texts, n, name, "reference free_texts")
        if r.get("forced_sha256") != digest(forced) or o.get("forced_sha256") != digest(forced):
            raise QualityError(f"{name}: the opt-in arm followed another reference continuation")
        row = {"name": name, "kind": item["kind"], "first_divergence": qr_math.first_diff(forced, o_free),
               "restarts": o.get("restarts")}
        items.append(row)
        if item["kind"] == "needle":
            want = squash(item["answer"])
            r_text, o_text = field(r, "free_text", name), field(o, "free_text", name)
            if not isinstance(r_text, str) or not isinstance(o_text, str):
                raise QualityError(f"{name}: free_text must be a string")
            recall.append({"name": name, "length": item["length"], "answer": item["answer"],
                           "reference": want in squash(r_text),
                           "optin": want in squash(o_text)})
            continue
        for path in paths:
            if item["kind"] == "tool":
                tools.append(tool_row(item, path, r, o, forced, bound))
                continue
            count, kls, agree, nll = measure(path, r, o, name, forced)
            row[path] = dict(count, kl_positions=len(kls), top1_positions=len(agree))
            acc = collected[path].setdefault(item["domain"], ([], [], [], {}))
            for got, new in zip(acc, (kls, agree, nll)):
                got.extend(new)
            for k, v in count.items():
                acc[3][k] = acc[3].get(k, 0) + v
    domains = {p: {d: dict(qr_math.summary(*acc[:3]), **acc[3]) for d, acc in by.items()}
               for p, by in collected.items()}
    rows = judge(domains, tools, recall, checks, cover, bound)
    verdict = "ungated" if not rows else "pass" if all(c["passed"] for c in rows) else "fail"
    return {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pack": {"sha256": pack_sha, "texts_sha256": pack.get("texts_sha256"), "items": len(pack["items"])},
            "arms": {arm: {k: doc.get(k) for k in ("provenance", "served_model_sha256", "top_k", "request")}
                     for arm, doc in zip(ARMS, (ref, opt))}, "paths": paths,
            "approximations": list(APPROXIMATIONS), "domains": domains, "items": items, "tool_margins": tools,
            "recall": recall, "thresholds": dict(limits, min_coverage=cover),
            "ungated": sorted(set(LIMITS) - set(checks)), "checks": rows, "verdict": verdict}
