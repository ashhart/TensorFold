"""Quality receipt arithmetic on rows mapping a token key (id or decoded text) to its logprob; standard library."""
import math

TOL = 1e-6  # float32 logprobs summed in float64: listed mass may pass 1, or a rest may stay above 0, by this much


def _finite_number(value, label):
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite real number")
    try:
        ok = math.isfinite(value)
    except OverflowError:
        ok = False
    if not ok:
        raise ValueError(f"{label} must be a finite real number")
    return float(value)


def _logprob(value):
    lp = _finite_number(value, "logprob")
    if lp > 0.0:
        raise ValueError("logprob must be at most 0")
    return lp


def _safe_mean(xs, *, allow_bool=False):
    items = list(xs)
    if not items:
        return None
    allowed = (int, float, bool) if allow_bool else (int, float)
    vals = []
    for x in items:
        if type(x) not in allowed:
            raise ValueError("summary values must be numeric")
        try:
            v = float(x)
        except OverflowError:
            raise ValueError("summary value overflows float") from None
        if math.isnan(v):
            raise ValueError("summary values must not contain NaN")
        vals.append(v)
    try:
        out = math.fsum(vals) / len(vals)
    except OverflowError:
        out = math.fsum(v / len(vals) for v in vals)
    if math.isnan(out):
        raise ValueError("summary mean is nonfinite")
    return out


def rest(logprobs):
    """The mass outside the given logprobs; within TOL of zero it is zero."""
    mass = 1.0 - math.fsum(math.exp(_logprob(lp)) for lp in logprobs)
    return mass if mass > TOL else 0.0


def kl(p, q, keys):
    """KL(p || q) in nats over ``keys``, each its own bucket, plus one rest bucket: infinite when only p has rest."""
    key_list = list(keys)
    p_vals = {k: _logprob(p[k]) for k in key_list}
    q_vals = {k: _logprob(q[k]) for k in key_list}
    terms = []
    for k in key_list:
        term = math.exp(p_vals[k]) * (p_vals[k] - q_vals[k])
        if not math.isfinite(term):
            raise ValueError("nonfinite KL term")
        terms.append(term)
    try:
        total = math.fsum(terms)
    except OverflowError:
        raise ValueError("KL sum overflow") from None
    pr, qr = rest(p_vals.values()), rest(q_vals.values())
    if pr > 0:
        total = total + pr * (math.log(pr) - math.log(qr)) if qr > 0 else math.inf
    if math.isnan(total):
        raise ValueError("nonfinite KL result")
    return max(0.0, total)


def margin(listed, values, key):
    """``key``'s logprob less the best other listed token's; None without both."""
    others = [_logprob(lp) for k, lp in listed.items() if k != key]
    return _logprob(values[key]) - max(others) if key in values and others else None


def percentile(values, q):
    """Nearest-rank percentile ``q`` (0-100] of a non-empty list."""
    q_val = _finite_number(q, "percentile rank")
    if not 0.0 < q_val <= 100.0:
        raise ValueError("percentile rank must be in (0, 100]")
    items = list(values)
    if not items:
        raise ValueError("percentile requires a non-empty sequence")
    for item in items:
        if type(item) not in (int, float):
            raise ValueError("percentile values must be real numbers")
        try:
            is_nan = math.isnan(item)
        except OverflowError:
            raise ValueError("percentile value overflows float") from None
        if is_nan:
            raise ValueError("percentile values must not contain NaN")
    ordered = sorted(items)
    idx = min(len(ordered) - 1, max(0, math.ceil(q_val / 100.0 * len(ordered)) - 1))
    return ordered[idx]


def summary(kls, agree, nll):
    """KL mean/p99/max, top-1 agreement and forced-token logprob loss, each over its own positions (None if none)."""
    kl_list, agree_list, nll_list = list(kls), list(agree), list(nll)
    return {"kl_positions": len(kl_list), "kl_mean": _safe_mean(kl_list),
            "kl_p99": percentile(kl_list, 99) if kl_list else None,
            "kl_max": max(kl_list, default=None), "top1_positions": len(agree_list),
            "top1_agreement": _safe_mean(agree_list, allow_bool=True), "nll_delta_mean": _safe_mean(nll_list)}


def first_diff(a, b):
    """The first position where two token lists part, or None when equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def decision(texts, expect, rivals):
    """Index of the token holding ``expect``'s first character no rival shares; None if the texts never spell it."""
    if not expect:
        return None
    at = "".join(texts).find(expect)
    if at < 0:
        return None
    common = max([next((i for i, (x, y) in enumerate(zip(expect, r)) if x != y), min(len(expect), len(r)))
                  for r in rivals] or [0])
    char, end = at + min(common, len(expect) - 1), 0
    for i, text in enumerate(texts):
        end += len(text)
        if end > char:
            return i
    return None
