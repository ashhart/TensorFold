"""The guards the qualification rules share: what one receipt value may be before any rule reads it.

tools/bench_profile_verify.py holds the bundle verdict, tools/bench_profile_exactness.py the conformance receipt
rules and tools/bench_profile_speed.py the concurrent, solo and resumed ones; this module holds the type checks,
the privacy check and the reply comparisons all of them apply, so a malformed-but-valid receipt is a named
failure instead of a traceback. Standard library only.

  from bench_profile_guards import Verdict, reply_problem
"""
import math
import re
import sys

from bench_evidence import token_equal

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (this is {sys.version.split()[0]}); "
             "run python3.12 tools/bench_profile_qualify.py instead")

BACKENDS = ("cuda", "metal", "hip", "xpu", "cpu")
REQUIRED_LEVELS = (1, 2, 4, 8)  # #1660 names solo, concurrent 1/2/4/8 and resumed, so all four are required
CHECKS = ("metadata", "conformance", "concurrent", "solo", "resumed", "producer")
SHA256 = re.compile(r"[0-9a-f]{64}")
HOME_PATH = re.compile(r"(?:/(?:Users|home)/[^/\s]+|/root(?:/|$)|[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s]+)")
IPV4 = re.compile(r"(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])")
PUBLISHED = 160  # most characters of a receipt's own profile text a verdict echoes


def number(value) -> bool:
    """Whether a receipt value is a finite number a comparison may use (booleans never are)."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def rate(value) -> bool:
    """Whether a receipt value is a finite positive rate or duration; zero or negative measures nothing."""
    return number(value) and value > 0


def digest(value) -> bool:
    """A full 64-hex SHA-256; a 12-character token_sha prefix or an uppercase digest is not evidence."""
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def words(value) -> bool:
    """A string with a non-space character."""
    return isinstance(value, str) and bool(value.strip())


def count(value):
    """A server-reported nonnegative integer, else None (booleans and floats never count)."""
    return value if type(value) is int and value >= 0 else None


def block_of(value) -> dict:
    """A receipt's nested object, or an empty one: the caller records the shape problem, this only refuses to crash."""
    return value if isinstance(value, dict) else {}


def sha_of(value):
    """A reply's digest for a message about it, whatever the value turned out to be."""
    return value.get("token_sha256") if isinstance(value, dict) else None


def _leaks_ipv4(raw: str) -> bool:
    """True for a non-loopback dotted quad; one with a zero-padded octet counts only in a private range."""
    o = [int(part) for part in raw.split(".")]
    private = o[0] == 10 or (o[0] == 172 and 16 <= o[1] <= 31) or o[:2] in ([192, 168], [169, 254])
    return max(o) <= 255 and o != [127, 0, 0, 1] and (private or ".".join(map(str, o)) == raw)


def private_problem(values) -> str | None:
    """Why supplied text cannot be published: a home-directory path or a non-loopback IPv4 address."""
    for name, value in values:
        if HOME_PATH.search(value):
            return f"{name} contains a home-directory path"
        for match in IPV4.finditer(value):
            if _leaks_ipv4(match.group(0)):
                return f"{name} contains a non-loopback IPv4 address"
    return None


def redacted(value: str, limit: int = 120) -> str:
    """One receipt string for a failure message: cut to ``limit`` and replaced when it cannot be published."""
    text = value[:limit]
    return "<not publishable>" if private_problem([("text", value)]) else text


def described(value, limit: int = 120) -> str:
    """One receipt value for a failure message: quoted and cut, and replaced when it cannot be published."""
    if type(value) not in (str, int, float, bool, type(None)):
        return f"<{type(value).__name__}>"
    if not isinstance(value, str):
        try:
            return repr(value)[:limit]
        except (ValueError, OverflowError):
            return f"<{type(value).__name__}>"
    return "<not publishable>" if private_problem([("text", value)]) else repr(value[:limit])


class Verdict:
    """Named checks, each collecting the reasons it failed; one failure anywhere fails the whole verdict."""

    def __init__(self):
        self.checks: dict[str, dict] = {}
        self.failures: list[str] = []

    def fail(self, check: str, message: str) -> None:
        """Record one reason, under its check and in the flat list the CLI prints."""
        check, message = redacted(check, 64), redacted(message, 512)
        group = self.checks.setdefault(check, {"passed": True, "failures": []})
        group["passed"] = False
        group["failures"].append(message)
        self.failures.append(f"{check}: {message}")


def failure_pairs(verdict: Verdict) -> list:
    """Every (check, reason) the caller already found, so verify_bundle records them in its flat list too."""
    return [(check, message) for check, group in verdict.checks.items() for message in group["failures"]]


def publishable(name: str, value, verdict: Verdict, limit: int = PUBLISHED) -> str | None:
    """A receipt's own text, cut to ``limit``, or None when it is absent or cannot be published.

    The full string is checked before cutting, the reason is recorded on the conformance check, and the text is
    dropped so a home path or a remote address in a receipt's profile never reaches the verdict JSON.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    full = value.strip()
    problem = private_problem([(name, full)])
    if problem:
        verdict.fail("conformance", f"the receipt cannot be published: {problem}")
        return None
    return full[:limit]


def reply_problem(row, field: str = "sha") -> str | None:
    """Why one reply's evidence is not a complete, counted reply with a full token digest.

    ``field`` names the digest the row carries: "sha" on a conformance row, which must report its own HTTP status,
    or "token_sha256" on a streamed reply, which must report that it completed. Neither is defaulted.
    """
    if not isinstance(row, dict):
        return "not an object"
    if row.get("error"):
        return f"status {described(row.get('status'))} error {described(row.get('error'))}"
    if field == "sha":
        if type(row.get("status")) is not int or row["status"] != 200:
            return f"status {described(row.get('status'))} is not 200"
    elif row.get("status") is not None and (type(row["status"]) is not int or row["status"] != 200):
        return f"status {described(row['status'])} is not 200"
    if field == "token_sha256" and row.get("complete") is not True:
        return f"complete {described(row.get('complete'))} is not true"
    if not digest(row.get(field)):
        return f"{field} {described(row.get(field))} is not a full 64-hex digest"
    if not (type(row.get("tokens")) is int and row["tokens"] > 0):
        return f"tokens {described(row.get('tokens'))} is not a positive integer"
    return None


def compare_keys(check: str, label: str, stable: dict, candidate: dict, verdict: Verdict) -> list:
    """The keys both arms cover, after recording every key only one arm covers: that fails closed."""
    for side, mine, other in (("stable", stable, candidate), ("candidate", candidate, stable)):
        only = sorted(set(mine) - set(other), key=repr)
        for key in only[:3]:
            verdict.fail(check, f"{label}: only {side} has {list(key)}")
        if len(only) > 3:
            verdict.fail(check, f"{label}: only {side} has {len(only)} keys")
    return [key for key in sorted(stable, key=repr) if key in candidate]


def compare_rows(check: str, label: str, stable: list, candidate: list, verdict: Verdict,
                 field: str = "sha") -> None:
    """Both arms' replies for one key: valid, the same number of them, and the same full token digests."""
    bad = False
    for arm, rows in (("stable", stable), ("candidate", candidate)):
        for row in rows:
            reason = reply_problem(row, field)
            if reason:
                verdict.fail(check, f"{label}: {arm} {reason}")
                bad = True
    if bad:
        return
    if len(stable) != len(candidate):
        verdict.fail(check, f"{label}: {len(stable)} stable replies against {len(candidate)} candidate replies")
        return
    if not stable:
        verdict.fail(check, f"{label}: no replies to compare")
        return
    left = sorted(row.get(field) for row in stable)
    right = sorted(row.get(field) for row in candidate)
    for index, (one, other) in enumerate(zip(left, right)):
        if one != other:
            verdict.fail(check, f"{label}: {field} {described(one)} != {described(other)}, the first of {len(left)} sorted digests "
                                "that differs")
            return


def compare_in_order(check: str, label: str, stable: list, candidate: list, verdict: Verdict) -> None:
    """Both arms' replies for one row, in order: same count, every row an object, same full token digests.

    Order matters because a producer seeds each repetition differently (``1234 + i``), so swapping two
    repetitions between the arms is not the same workload even when both arms hold the same multiset of digests.
    """
    left = [row for row in stable if isinstance(row, dict)]
    right = [row for row in candidate if isinstance(row, dict)]
    if len(left) != len(stable) or len(right) != len(candidate):
        verdict.fail(check, f"{label}: a repetition is not an object, so its digests cannot be compared")
        return
    if len(left) != len(right):
        verdict.fail(check, f"{label}: {len(left)} stable replies against {len(right)} candidate replies")
        return
    for index, (one, other) in enumerate(zip(left, right)):
        if one.get("complete") is True and other.get("complete") is True and token_equal(one, other) is True:
            continue
        first, second = sha_of(one), sha_of(other)
        if first == second:
            verdict.fail(check, f"{label} rep {index}: the reply is unverified (complete {described(one.get('complete'))} "
                                f"against {described(other.get('complete'))})")
        else:
            verdict.fail(check, f"{label} rep {index}: token_sha256 {described(first)} != {described(second)}")
