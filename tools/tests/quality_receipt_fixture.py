"""A toy model served in TensorFold's reply shapes for the quality-receipt tests; standard library, loopback only."""
import http.server
import json
import math
import os
import shlex
import socket
import sys
import threading

VOCAB = 32
PROVENANCE = {"head": "0123456789abcdef0123456789abcdef01234567", "binary_sha256": "b" * 64, "device": "stub-0",
              "checkpoint": "toy@0001", "switch": "default"}


def write_launcher(folder, *, python=sys.executable, script=__file__):
    fake = folder / "tensorfold"
    command = shlex.join([str(python), str(script)])
    fake.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
    fake.chmod(0o755)
    return fake


def word(t):
    return f"w{t:02d} "


class Model:
    """Deterministic logits over a small vocabulary; ``bump(ctx, logits)`` changes them in place, as an opt-in would."""

    def __init__(self, bump=None):
        self.bump = bump

    def ranked(self, ctx):
        """``(token, logprob)`` for the token after ``ctx``, best first, ties to the smaller id."""
        h = 17
        for t in ctx[-3:]:
            h = (h * 131 + t + 7) % 1000003
        xs = [((h * (t + 1) * 2654435761) >> 5) % 1009 / 100.9 for t in range(VOCAB)]
        if self.bump:
            self.bump(list(ctx), xs)
        top = max(xs)
        lse = top + math.log(math.fsum(math.exp(x - top) for x in xs))
        return sorted(((t, x - lse) for t, x in enumerate(xs)), key=lambda r: (-r[1], r[0]))

    def greedy(self, ids, n):
        out = []
        for _ in range(n):
            out.append(self.ranked(ids + out)[0][0])
        return out


def bumped(ctx, xs):
    """A broad perturbation: after an even token, one token's logit rises by 2.5."""
    if ctx and ctx[-1] % 2 == 0:
        xs[(ctx[-1] * 7) % VOCAB] += 2.5


def completion(model, prompt_model, body):
    ids, k = body["prompt"], body.get("prompt_logprobs")
    if k is not None:
        rows = [None]
        for j in range(1, len(ids)):
            ranked = prompt_model.ranked(ids[:j])
            place = [t for t, _ in ranked].index(ids[j]) + 1
            row = {str(ids[j]): {"logprob": ranked[place - 1][1], "rank": place, "decoded_token": word(ids[j])}}
            row.update({str(t): {"logprob": lp, "rank": r, "decoded_token": word(t)}
                        for r, (t, lp) in enumerate(ranked[:k], 1) if t != ids[j]})
            rows.append(row)
        return {"choices": [{"text": word(model.greedy(ids, 1)[0]), "prompt_logprobs": rows}]}
    out = model.greedy(ids, body["max_tokens"])
    ranked = [model.ranked(ids + out[:i]) for i in range(len(out))]
    logprobs = {"tokens": [word(t) for t in out], "token_logprobs": [dict(r)[t] for r, t in zip(ranked, out)],
                "top_logprobs": [{word(t): lp for t, lp in r[:body["logprobs"]]} for r in ranked],
                "text_offset": [4 * i for i in range(len(out))]}
    return {"choices": [{"text": "".join(map(word, out)), "logprobs": logprobs, "finish_reason": "length"}],
            "tensorfold": {"token_ids": out}}


def serve(model, prompt_model=None, drop=None, caps=None, port=0, fd=None, name="toy"):
    """A running stub (on loopback, or the listening Unix socket ``fd``): ``(server, base URL, requests seen)``."""
    # prompt_model scores prompt rows (a decode-only opt-in); drop removes one dotted reply field; caps replaces them
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self, out):
            if drop:  # remove one field, where this reply has its parent
                *parents, last = drop.split(".")
                node = out
                try:
                    for key in parents:
                        node = node[int(key) if key.isdigit() else key]
                    node.pop(last, None)
                except (KeyError, IndexError):
                    pass
            body = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply({"status": "ok"} if self.path == "/health" else {"data": [{"id": name, "capabilities": (
                caps if caps is not None else {"logprobs": True, "prompt_logprobs": True})}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if self.path == "/tokenize":
                text = json.dumps([body["messages"], body.get("tools"), body.get("chat_template_kwargs")])
                self.reply({"tokens": [ord(c) % VOCAB for c in text], "count": len(text)})
            else:
                self.reply(completion(model, prompt_model or model, body))

        def log_message(self, format, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler, bind_and_activate=fd is None)
    if fd is not None:
        httpd.socket.close()
        httpd.socket = socket.socket(fileno=fd)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}", seen


if __name__ == "__main__" and sys.argv[1:2] == ["serve"]:  # the server binary's stand-in; QR_TOY_BUMP=1 perturbs it
    if "--port" in sys.argv or "--host" in sys.argv:  # as the server refuses them beside --listen-fd
        sys.exit("--listen-fd is the only way in")
    serve(Model(bumped if os.environ.get("QR_TOY_BUMP") == "1" else None), name=sys.argv[2],
          fd=int(sys.argv[sys.argv.index("--listen-fd") + 1]))
    threading.Event().wait()
