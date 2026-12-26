"""Collect one quality receipt arm from a TensorFold server along the reference continuation (see docs)."""
import hashlib
import http.client
import json
import math
import os
import signal
import socket
import subprocess
import tempfile
import time
import urllib.parse
from qr_receipt import ARM_SCHEMA, QualityError, check_provenance, digest, listing


def _invalid_constant(_):
    raise ValueError("nonfinite JSON number")


_MAX_JSON_DEPTH = 128


def _check_json_depth(text, limit=_MAX_JSON_DEPTH):
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting depth exceeded")
        elif ch in "}]":
            depth -= 1


def _positive_finite(value, label):
    if not finite_number(value) or value <= 0:
        raise QualityError(f"{label} must be a positive finite number")
    return value


def _canonical_token_id(key):
    if not isinstance(key, str) or not key:
        return None
    if key == "0":
        return 0
    if not key.isascii() or not key.isdigit() or key.startswith("0"):
        return None
    return int(key)


def _validate_base(base):
    if not isinstance(base, str) or not base or any(ord(c) <= 32 or ord(c) >= 127 for c in base):
        raise QualityError("base URL must be an http(s) origin")
    url = urllib.parse.urlsplit(base)
    try:
        port = url.port
    except ValueError as exc:
        raise QualityError("base URL has an invalid port") from exc
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment or port == 0):
        raise QualityError("base URL must be an http(s) origin without credentials, query, or fragment")
    return url


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def need(obj, *keys):
    """``obj[k1][k2]...``, or a QualityError naming the missing field."""
    for i, key in enumerate(keys):
        if isinstance(obj, dict):
            ok = key in obj
        elif isinstance(obj, list):
            ok = type(key) is int and 0 <= key < len(obj)
        else:
            ok = False
        if not ok:
            raise QualityError("reply has no " + ".".join(map(str, keys[:i + 1])))
        obj = obj[key]
    return obj


def unix_socket():
    """A new Unix stream socket, or an OSError where this Python has no AF_UNIX (Windows Python 3.11)."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        raise OSError("Unix domain sockets are not supported on this platform")
    return socket.socket(af_unix, socket.SOCK_STREAM)


class Unix(http.client.HTTPConnection):
    """HTTP over a Unix socket."""

    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.unix = path

    def connect(self):
        sock = unix_socket()
        try:
            sock.settimeout(self.timeout)
            sock.connect(self.unix)
        except BaseException:
            sock.close()
            self.sock = None
            raise
        self.sock = sock


class Server:
    """One arm's server: a URL (``QR_API_KEY``, when set, as a bearer key) or the Unix socket of one we launched."""

    def __init__(self, base, extra=None, timeout=3600, unix=None):
        _positive_finite(timeout, "timeout")
        if not isinstance(base, str):
            raise QualityError("base URL must be a string")
        cleaned = base.rstrip("/")
        if unix is None:
            _validate_base(cleaned)
        self.base, self.extra, self.timeout, self.unix = cleaned, dict(extra or {}), timeout, unix
        self.key = "" if unix else os.environ.get("QR_API_KEY", "")

    def call(self, path, body=None):
        url = urllib.parse.urlsplit(self.base) if self.unix else _validate_base(self.base)
        kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = Unix(self.unix, self.timeout) if self.unix else kind(url.hostname, url.port, timeout=self.timeout)
        headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + self.key} if self.key else {})}
        try:
            payload = None if body is None else json.dumps(body, allow_nan=False)
        except (TypeError, ValueError) as e:
            raise QualityError(f"{path}: invalid request JSON: {e}") from None
        try:
            conn.request("GET" if body is None else "POST", url.path + path, payload, headers)
            reply = conn.getresponse()
            data = reply.read()
        except (OSError, http.client.HTTPException) as e:
            raise QualityError(f"{path}: {e}") from None
        finally:
            conn.close()
        if reply.status != 200:
            raise QualityError(f"{path}: HTTP {reply.status}: {data[:300].decode(errors='replace')}")
        try:
            text = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
            _check_json_depth(text)
            return json.loads(text, parse_constant=_invalid_constant)
        except (ValueError, UnicodeError, RecursionError) as e:
            raise QualityError(f"{path}: invalid JSON: {e}") from None

    def model(self, paths):
        """The served id's sha256 (an id may hold a path or key); refuses a server without the logprobs paths need."""
        entry = need(self.call("/v1/models"), "data", 0)
        if not isinstance(entry, dict):
            raise QualityError("reply data.0 is not an object")
        caps = entry.get("capabilities")
        if caps is None:
            caps = {}
        elif not isinstance(caps, dict):
            raise QualityError("server capabilities must be an object")
        for cap in ("logprobs", "prompt_logprobs") if "prompt" in paths else ("logprobs",):
            if caps.get(cap) is not True:
                raise QualityError(f"server does not advertise capabilities.{cap}")
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id:
            raise QualityError("server did not report a model id")
        return hashlib.sha256(model_id.encode()).hexdigest()

    def tokenize(self, messages, tools, kwargs):
        body = {"messages": messages, "add_generation_prompt": True, **({"tools": tools} if tools else {}),
                **({"chat_template_kwargs": kwargs} if kwargs else {})}
        ids = need(self.call("/tokenize", body), "tokens")
        if not isinstance(ids, list) or not ids or not all(type(t) is int and t >= 0 for t in ids):
            raise QualityError("/tokenize returned no token ids")
        return ids

    def generate(self, ids, n, k):
        """``n`` greedy tokens after ``ids``: their ids, text and decode rows (alternatives keyed by text)."""
        if type(n) is not int or n <= 0 or type(k) is not int or k <= 0:
            raise QualityError("generate requires positive integer token count and top_k")
        reply = self.call("/v1/completions", {**self.extra, "prompt": ids, "max_tokens": n, "temperature": 0,
                                              "ignore_eos": True, "return_token_ids": True, "logprobs": k,
                                              "stream": False})
        got, choice = need(reply, "tensorfold", "token_ids"), need(reply, "choices", 0)
        texts, lps, tops = (need(choice, "logprobs", f) for f in ("tokens", "token_logprobs", "top_logprobs"))
        if not all(isinstance(v, list) for v in (got, texts, lps, tops)):
            raise QualityError("reply logprobs and token_ids must be lists")
        if not len(got) == len(texts) == len(lps) == len(tops) == n:
            raise QualityError(f"asked {n} tokens; got {len(got)} ids and {len(lps)} logprob entries")
        if not all(type(t) is int and t >= 0 for t in got):
            raise QualityError("reply token_ids must be nonnegative integers")
        if not all(isinstance(s, str) for s in texts):
            raise QualityError("reply logprobs.tokens must be strings")
        text = need(choice, "text")
        if not isinstance(text, str):
            raise QualityError("reply choices.0.text must be a string")
        for i, (lp, top) in enumerate(zip(lps, tops)):
            if not finite_number(lp) or not isinstance(top, dict) or not top:
                raise QualityError(f"reply has no logprobs.top_logprobs[{i}] row")
            if any(not isinstance(tk, str) or not finite_number(tv) for tk, tv in top.items()):
                raise QualityError(f"reply logprobs.top_logprobs[{i}] has invalid entry")
        rows = [{"id": t, "text": s, "lp": lp, "best": t, "top": sorted(top.items())}
                for t, s, lp, top in zip(got, texts, lps, tops)]
        return {"ids": got, "text": text, "texts": texts, "rows": rows}

    def score(self, ids, start, k):
        """Prompt-pass rows for ``ids[start:]``, keyed by token id; ``best`` is the top logprob, ties by rank."""
        if not isinstance(ids, list) or not all(type(t) is int and t >= 0 for t in ids):
            raise QualityError("score requires nonnegative integer token ids")
        if type(start) is not int or not 0 <= start <= len(ids) or type(k) is not int or k <= 0:
            raise QualityError("score requires valid start offset and positive top_k")
        reply = self.call("/v1/completions", {**self.extra, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                              "prompt_logprobs": k, "stream": False})
        entries = need(reply, "choices", 0, "prompt_logprobs")
        if not isinstance(entries, list) or len(entries) != len(ids):
            count = len(entries) if isinstance(entries, list) else type(entries).__name__
            raise QualityError(f"prompt_logprobs has {count} entries for {len(ids)} prompt tokens")
        rows = []
        for j in range(start, len(ids)):
            row = entries[j]
            if not isinstance(row, dict) or str(ids[j]) not in row:
                raise QualityError(f"reply has no prompt_logprobs[{j}] row for its prompt token")
            top = []
            for t, v in row.items():
                tid = _canonical_token_id(t)
                if tid is None:
                    raise QualityError(f"prompt_logprobs[{j}] has non-integer token key {t!r}")
                lp, rank = need(v, "logprob"), need(v, "rank")
                if not finite_number(lp) or type(rank) is not int or rank < 0:
                    raise QualityError(f"prompt_logprobs[{j}] has invalid logprob or rank")
                top.append((tid, lp, rank))
            best = min(top, key=lambda x: (-x[1], x[2]))[0]
            rows.append({"id": ids[j], "lp": row[str(ids[j])]["logprob"], "best": best, "top": [x[:2] for x in top]})
        return rows


def follow(server, prompt, forced, first, k):
    """Decode rows along ``forced`` from ``first`` (a reply to ``prompt``), restarting past each parting token."""
    rows, restarts, got = [], 0, first
    while True:
        at = len(rows)
        batch = got.get("rows") if isinstance(got, dict) else None
        if not isinstance(batch, list) or not batch or len(batch) > len(forced) - at:
            raise QualityError("decode follow received empty or mismatched row batch")
        for j, row in enumerate(batch):
            rows.append(dict(row, src="prefill" if j == 0 else "decode"))
            if row["id"] != forced[at + j]:
                break
        if len(rows) == len(forced):
            return rows, restarts
        restarts += 1
        got = server.generate(prompt + forced[:len(rows)], len(forced) - len(rows), k)


def collect(server, pack, pack_sha, arm, provenance, paths, k, reference=None, log=lambda *a: None):
    """One arm file; the opt-in arm follows ``reference``'s continuations."""
    check_provenance(provenance, arm)
    if (arm == "optin") != (reference is not None):
        raise QualityError("the opt-in arm, and only it, needs the reference arm's file")
    if reference is not None and reference.get("pack_sha256") != pack_sha:
        raise QualityError("the reference arm ran another prompt pack")
    model = server.model(paths)
    items = {}
    for item in pack["items"]:
        name, prompt = item["name"], item["ids"]
        log(f"{arm}: {name} ({len(prompt)} prompt tokens)")
        free = server.generate(prompt, item["tokens"], k)
        forced = free["ids"] if reference is None else need(reference, "items", name, "free_ids")
        rec = {"free_ids": free["ids"], "free_text": free["text"], "free_texts": free["texts"],
               "forced_sha256": digest(forced)}
        if item["kind"] != "needle":
            if "prompt" in paths:
                rec["prompt_rows"] = server.score(prompt + forced, len(prompt), k)
            if "decode" in paths:
                rec["decode_rows"], rec["restarts"] = follow(server, prompt, forced, free, k)
        items[name] = rec
    return {"schema": ARM_SCHEMA, "arm": arm, "provenance": provenance, "served_model_sha256": model,
            "pack_sha256": pack_sha, "paths": list(paths), "top_k": k, "request": server.extra, "items": items}


def wanted(pack, doc, other):
    """``(item, position, context, token)`` per token ``other`` lists on a domain prompt row that ``doc`` does not."""
    out = []
    for item in (i for i in pack["items"] if i["kind"] == "domain"):
        mine = need(doc, "items", item["name"]).get("prompt_rows") or []
        theirs = need(other, "items", item["name"]).get("prompt_rows") or []
        if len(mine) != len(theirs):
            raise QualityError(f"{item['name']}: the arms scored different numbers of prompt rows")
        for j, (a, b) in enumerate(zip(mine, theirs)):
            if type(a.get("id")) is not int or a.get("id") != b.get("id"):
                raise QualityError(f"{item['name']}: arms scored different forced tokens at position {j}")
            context = item["ids"] + [r["id"] for r in mine[:j]]
            out += [(item["name"], j, context, t) for t in sorted({e[0] for e in b["top"]} - {e[0] for e in a["top"]})]
    return out


def fill(server, pack, doc, other, log=lambda *a: None):
    """Score on ``doc``'s server, a prompt pass each, the tokens only ``other`` lists; mark it filled against them."""
    todo, fills = wanted(pack, doc, other), {}
    log(f"{doc['arm']}: {len(todo)} fills")
    for name, j, context, token in todo:
        got = server.score(context + [token], len(context), 1)[0]
        if got["best"] != doc["items"][name]["prompt_rows"][j]["best"]:  # the same server would agree
            raise QualityError(f"{name}: a fill's best token differs from its row's: another server answered")
        fills.setdefault((name, j), []).append([token, got["lp"]])
    for name, item in doc["items"].items():
        for j, row in enumerate(item.get("prompt_rows") or []):
            row.pop("fill", None)
            if (name, j) in fills:
                row["fill"] = fills[name, j]
    doc["filled_against"] = listing(other)
    return doc


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def health(path, p, until):
    """True when the server on ``path`` answers ``/health`` with 200 before ``until`` and while ``p`` runs."""
    try:
        with unix_socket() as s:
            s.settimeout(0.2)
            s.connect(path)  # waits in the listen queue until the child accepts
            s.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            got = b""
            while time.monotonic() < until and p.poll() is None and b"\r\n" not in got:
                try:
                    chunk = s.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                got += chunk
    except OSError:
        return False
    return got.split(b" ", 2)[1:2] == [b"200"]


def launch(binary, model, env, args, log_path, wait=1800):
    """``binary serve model`` with exactly ``env`` in its own process group, ready once it answers ``/health``."""
    wait = _positive_finite(wait, "launch wait")
    # it serves a Unix socket we bind in a private folder and pass (--listen-fd): only this child can answer on it
    path = os.path.join(tempfile.mkdtemp(prefix="qr-"), "s")
    p = None
    try:  # from the spawn until it is ready the child is ours to stop, whatever ends it (an interrupt or SIGTERM included)
        with unix_socket() as lis, open(log_path, "ab") as log:
            lis.bind(path)
            lis.listen(64)
            p = subprocess.Popen([binary, "serve", model, "--listen-fd", str(lis.fileno()), "--no-update-check",
                                  *args], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                 pass_fds=(lis.fileno(),))
            p.socket = path  # once our copy closes, the child holds the only one
        until = time.monotonic() + wait
        while time.monotonic() < until:
            if p.poll() is not None:
                raise QualityError(f"server exited with {p.returncode} before it was ready; see {log_path}")
            if health(path, p, until):
                return p
            time.sleep(0.2)
        raise QualityError(f"server not ready after {wait} s; see {log_path}")
    except BaseException:
        if p is None:
            tidy(path)
        else:
            p.socket = path
            stop(p)
        raise


def stop(p):
    """Stop the server's own process group by its pid (TERM, then KILL after 30 s) and remove its socket."""
    for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        try:
            p.wait(timeout=grace)
            break
        except subprocess.TimeoutExpired:
            pass
    p.poll()
    tidy(p.socket)


def tidy(path):
    """Remove a launch's socket and its private folder."""
    for remove, target in ((os.unlink, path), (os.rmdir, os.path.dirname(path))):
        try:
            remove(target)
        except OSError:
            pass
