"""Quality receipt arithmetic on rows mapping a token key (id or decoded text) to its logprob; standard library."""
import math

TOL = 1e-6  # float32 logprobs summed in float64: listed mass may pass 1, or a rest may stay above 0, by this much


def rest(logprobs):
    """The mass outside the given logprobs; within TOL of zero it is zero."""
    mass = 1.0 - math.fsum(math.exp(lp) for lp in logprobs)
    return mass if mass > TOL else 0.0


def kl(p, q, keys):
    """KL(p || q) in nats over ``keys``, each its own bucket, plus one rest bucket: infinite when only p has rest."""
    total = math.fsum(math.exp(p[k]) * (p[k] - q[k]) for k in keys)
    pr, qr = rest(p[k] for k in keys), rest(q[k] for k in keys)
    if pr > 0:
        total = total + pr * (math.log(pr) - math.log(qr)) if qr > 0 else math.inf
    return max(0.0, total)


def margin(listed, values, key):
    """``key``'s logprob less the best other listed token's; None without both."""
    others = [lp for k, lp in listed.items() if k != key]
    return values[key] - max(others) if key in values and others else None


def percentile(values, q):
    """Nearest-rank percentile ``q`` (0-100] of a non-empty list."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def summary(kls, agree, nll):
    """KL mean/p99/max, top-1 agreement and forced-token logprob loss, each over its own positions (None if none)."""
    def mean(xs):
        return math.fsum(xs) / len(xs) if xs else None
    return {"kl_positions": len(kls), "kl_mean": mean(kls), "kl_p99": percentile(kls, 99) if kls else None,
            "kl_max": max(kls, default=None), "top1_positions": len(agree), "top1_agreement": mean(agree),
            "nll_delta_mean": mean(nll)}


def first_diff(a, b):
    """The first position where two token lists part, or None when equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def decision(texts, expect, rivals):
    """Index of the token holding ``expect``'s first character no rival shares; None if the texts never spell it."""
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
