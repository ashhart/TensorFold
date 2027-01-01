"""Quality receipts for output-changing opt-ins: KL, top-1, tool-call margins and needle recall (see docs)."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qr_collect  # noqa: E402
import qr_pack  # noqa: E402
import qr_receipt  # noqa: E402
from qr_receipt import QualityError  # noqa: E402

USAGE = """  python3 tools/quality_receipt pin --url URL --out pack.json
  python3 tools/quality_receipt run --out DIR (--bin BIN --model DIR --opt-env K=V
      | --ref-url URL --ref-switch LABEL --opt-url URL --opt-switch LABEL --ARM-binary-sha256 SHA)
      --head SHA --device NAME --checkpoint NAME@REV [--pack pack.json] [thresholds]
  python3 tools/quality_receipt collect --arm ref|opt --pack pack.json --out ARM.json [--reference REF.json] ...
  python3 tools/quality_receipt fill --arm ref --pack pack.json --in REF.json --against OPT.json --out REF.json ...
  python3 tools/quality_receipt compare --pack pack.json REF.json OPT.json --out DIR [thresholds]

Exit 0 when the receipt passes (or no threshold was given: verdict "ungated"), 1 when a check fails, 2 when an input
cannot be trusted. See docs/quality-receipts.md.
"""
ARMS = {"ref": "reference", "opt": "optin"}
LIMITS = {"max_kl_mean": float, "max_kl_p99": float, "min_top1": float, "max_tool_flips": int,
          "max_recall_losses": int, "min_coverage": float, "tool_max_margin": float}
HELP = {"min_coverage": "share of eligible positions or probes each check must measure (default 1)",
        "tool_max_margin": "agreed bound: wider reference margins are wide, not scored; without it none is scored"}
PLAIN = re.compile(r"[A-Z][A-Z0-9_]*=[A-Za-z0-9_.:+-]{0,64}\Z")  # K=V a launched arm's label may copy
SECRET = ("KEY", "TOKEN", "SECRET", "PASSWORD", "FILE")


def options(p, arms, require_pack=False):
    p.add_argument("--pack", type=Path, required=require_pack,
                   help="pinned pack; run pins one on the reference server when absent")
    p.add_argument("--paths", default="prompt,decode", help="prompt, decode or both (default)")
    p.add_argument("--top-k", type=int, default=20, help="alternatives a row lists, 2-20 (default 20)")
    p.add_argument("--bin", help="server binary to launch, one arm at a time")
    p.add_argument("--model", help="checkpoint folder both launched arms serve unless --ARM-model is given")
    p.add_argument("--wait", type=int, default=1800, help="seconds a launched server may take to be ready")
    for name in ("head", "device", "checkpoint"):
        p.add_argument("--" + name, help=f"provenance {name} for both arms")
    p.add_argument("--engine-src", help="engine checkout the binary was built from; its HEAD is the head")
    for arm in arms:
        p.add_argument(f"--{arm}-url", help="a running server, used as it was started, instead of launching --bin")
        p.add_argument(f"--{arm}-model", help="launch only")
        p.add_argument(f"--{arm}-env", action="append", default=[], metavar="K=V", help="launch only")
        p.add_argument(f"--{arm}-args", default="", help="launch only: extra serve arguments, one shell-quoted string")
        p.add_argument(f"--{arm}-body", default="{}", help="extra request fields as JSON, e.g. '{\"draft\": false}'")
        p.add_argument(f"--{arm}-switch", help="public label of the arm's settings, without paths (needed with "
                       "--ARM-url or --ARM-args)")
        p.add_argument(f"--{arm}-binary-sha256", help="--ARM-url only: the running binary's sha256")
        for name in ("head", "device", "checkpoint"):
            p.add_argument(f"--{arm}-{name}")


def limit_options(p):
    for name, kind in LIMITS.items():
        p.add_argument("--" + name.replace("_", "-"), type=kind, help=HELP.get(name))


def head(a, arm):
    value = getattr(a, f"{arm}_head") or a.head
    if not value and a.engine_src:
        value = subprocess.run(["git", "-C", a.engine_src, "rev-parse", "HEAD"], capture_output=True, text=True,
                               check=True).stdout.strip()
    return value


def switch(a, arm, env, args, url):
    """``--ARM-switch``, or a launched arm's plainly public K=V settings; never serve arguments, paths or keys."""
    given = getattr(a, f"{arm}_switch")
    if given:
        return given
    if url or args or not all(PLAIN.fullmatch(e) and not e.split("=")[0].endswith(SECRET) for e in env):
        raise QualityError(f"--{arm}-switch is required: name the settings that make this arm publicly, without "
                           "paths; serve arguments and a running server's settings are never copied into a receipt")
    return ",".join(env) or "default"


def _exact_guard():
    tools_dir = str(Path(__file__).resolve().parents[1])
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import perf_receipt_server
    return perf_receipt_server


def check_options(a, arm):
    """Refuse settings that cannot reach ``arm``'s server: launch-only ones with a URL, a binary hash without one."""
    url = getattr(a, f"{arm}_url")
    unused = [f"--{arm}-{n}" for n in ("env", "args", "model") if getattr(a, f"{arm}_{n}")]
    if url and unused:
        raise QualityError(f"--{arm}-url serves as it was started: {', '.join(unused)} cannot reach it; start "
                           f"that server with them and label them with --{arm}-switch")
    if not url and getattr(a, f"{arm}_binary_sha256"):
        raise QualityError(f"--{arm}-binary-sha256 is for --{arm}-url; a launched arm hashes --bin")
    guard = _exact_guard()
    try:
        guard.reject_non_exact_args(shlex.split(getattr(a, f"{arm}_args")))
        guard.reject_non_exact_env(getattr(a, f"{arm}_env"))
    except ValueError as err:
        raise QualityError(f"--{arm}: {err}") from None


@contextlib.contextmanager
def arm_server(a, arm, out):
    """A ready server for ``arm`` and its provenance; a launched server stops when the block ends."""
    check_options(a, arm)
    env, args, url = getattr(a, f"{arm}_env"), shlex.split(getattr(a, f"{arm}_args")), getattr(a, f"{arm}_url")
    prov = {"head": head(a, arm), "device": getattr(a, f"{arm}_device") or a.device,
            "switch": switch(a, arm, env, args, url), "checkpoint": getattr(a, f"{arm}_checkpoint") or a.checkpoint,
            "binary_sha256": getattr(a, f"{arm}_binary_sha256")}
    extra = json.loads(getattr(a, f"{arm}_body"))
    if url:
        qr_receipt.check_provenance(prov, ARMS[arm])
        yield qr_collect.Server(url, extra), prov
        return
    if not a.bin:
        raise QualityError(f"--{arm}-url or --bin is required")
    prov["binary_sha256"] = qr_collect.sha256_file(a.bin)
    qr_receipt.check_provenance(prov, ARMS[arm])
    # the reference never inherits a variable the opt-in arm sets from this shell
    others = {e.split("=", 1)[0] for other in ARMS for e in getattr(a, f"{other}_env")}
    full = {k: v for k, v in os.environ.items() if k not in others} | dict(e.split("=", 1) for e in env)
    model = getattr(a, f"{arm}_model") or a.model
    if not model:
        raise QualityError("--model is required to launch --bin")
    p = qr_collect.launch(a.bin, model, full, args, out / f"{arm}-server.log", a.wait)
    try:
        yield qr_collect.Server("http://localhost", extra, unix=p.socket), prov
    finally:
        qr_collect.stop(p)


def fill(a, arm, doc, other, pack, out, log):
    """Fill ``doc`` against ``other`` on ``arm``'s server, started only when there is something to score."""
    check_options(a, arm)
    if not qr_collect.wanted(pack, doc, other):
        return qr_collect.fill(None, pack, doc, other, log)
    with arm_server(a, arm, out) as (server, prov):
        if prov != doc.get("provenance"):
            raise QualityError(f"--arm {arm}: this server's provenance is not the one its file was collected with")
        return qr_collect.fill(server, pack, doc, other, log)


def paths_of(a):
    paths = [p for p in a.paths.split(",") if p]
    if not paths or len(paths) != len(set(paths)) or set(paths) - set(qr_receipt.PATHS) or not 2 <= a.top_k <= 20:
        raise QualityError("--paths takes prompt and/or decode, each once; --top-k 2 to 20")
    return paths


def write(path, doc, indent=None):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def pin_pack(a, server):
    kwargs = json.loads(a.chat_kwargs)
    return qr_pack.pin(lambda messages, tools: server.tokenize(messages, tools, kwargs), a.tokens, a.needle_tokens,
                       [int(x) for x in a.needle_lengths.split(",") if x], a.depth)


def num(x, form=".4g"):
    return "n/a" if x is None else format(x, form)


def markdown(rc):
    """A short human summary of a receipt."""
    out = [f"# Quality receipt: {rc['verdict']}", ""]
    for arm, a in rc["arms"].items():
        p = a["provenance"]
        out.append(f"- {arm}: `{p['switch']}` on {p['checkpoint']}, {p['device']}, engine {p['head'][:12]}, "
                   f"binary {p['binary_sha256'][:12]}")
    out += [f"- pack sha256 {rc['pack']['sha256'][:16]}, {rc['pack']['items']} items; paths: "
            f"{', '.join(rc['paths'])}; required coverage {rc['thresholds']['min_coverage']:.0%}", ""]
    for path, by in rc["domains"].items():
        out += [f"## {path} path", "", "| domain | eligible | KL at | top-1 at | restarts | unresolved | KL mean | "
                "KL p99 | KL max | top-1 | nll delta |", "| --- |" + " ---: |" * 10]
        out += [f"| {d} | {s['eligible']} | {s['kl_positions']} | {s['top1_positions']} | {s['restart']} | "
                f"{s['unresolved']} | {num(s['kl_mean'])} | {num(s['kl_p99'])} | {num(s['kl_max'])} | "
                f"{num(s['top1_agreement'], '.2%')} | {num(s['nll_delta_mean'])} |" for d, s in by.items()]
        out.append("")
    out += ["## Tool-call margins", "", "| probe | path | token | reference margin | opt-in margin | status | "
            "flipped |", "| --- | --- | --- | ---: | ---: | --- | --- |"]
    out += [f"| {t['name']} | {t['path']} | `{t.get('token', '')!s}` | {num(t.get('reference_margin'))} | "
            f"{num(t.get('optin_margin'))} | {t['status']} | {t.get('flipped', '')} |" for t in rc["tool_margins"]]
    out += ["", "## Needle recall", "", "| needle | tokens | reference | opt-in |", "| --- | ---: | --- | --- |"]
    out += [f"| {r['name']} | {r['length']} | {r['reference']} | {r['optin']} |" for r in rc["recall"]]
    failed = [c for c in rc["checks"] if not c["passed"]]
    out += ["", "## Checks", ""] + [f"- FAIL {c['check']} {c.get('path', '')} {c.get('domain', '')}: "
                                    f"{num(c['value'])} against {c['limit']}, measured {c['measured']} of "
                                    f"{c['eligible']} {c.get('reason', '')}" for c in failed]
    out.append(f"- {len(rc['checks']) - len(failed)} of {len(rc['checks'])} checks pass; ungated: "
               f"{', '.join(rc['ungated']) or 'none'}")
    return "\n".join(out) + "\n"


def finish(a, ref, opt, pack, sha, out):
    limits = {k: getattr(a, k) for k in LIMITS}
    rc = qr_receipt.compare(ref, opt, pack, sha, limits)
    write(out / "quality-receipt.json", rc, indent=1)
    (out / "quality-receipt.md").write_text(markdown(rc), encoding="utf-8")
    print(f"{rc['verdict']}: {out / 'quality-receipt.json'}")
    return 1 if rc["verdict"] == "fail" else 0


def main(argv=None):
    top = argparse.ArgumentParser(prog="quality_receipt", description=__doc__, epilog=USAGE,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="command", required=True)
    pin = sub.add_parser("pin", help="pin the prompt pack through a server's /tokenize")
    run = sub.add_parser("run", help="pin if needed, collect both arms one after the other, compare")
    for p in (pin, run):
        p.add_argument("--tokens", type=int, default=64, help="forced reply tokens a domain or tool prompt gets")
        p.add_argument("--needle-tokens", type=int, default=24)
        p.add_argument("--needle-lengths", default="4096,16384,32768", help="needle context lengths in tokens")
        p.add_argument("--depth", type=float, default=0.4, help="needle depth in the filler, 0-1")
        p.add_argument("--chat-kwargs", default='{"enable_thinking": false}', help="chat_template_kwargs as JSON")
    pin.add_argument("--url", required=True)
    pin.add_argument("--out", type=Path, required=True)
    options(run, ARMS)
    limit_options(run)
    run.add_argument("--out", type=Path, required=True, help="folder for the pack, both arms and the receipt")
    collect = sub.add_parser("collect", help="collect one arm into a file (the opt-in arm is filled against the "
                             "reference as it goes)")
    fill_ = sub.add_parser("fill", help="score on an arm's server the tokens only the other arm lists")
    for p in (collect, fill_):
        options(p, ARMS, require_pack=True)
        p.add_argument("--arm", choices=ARMS, required=True)
        p.add_argument("--out", type=Path, required=True)
    collect.add_argument("--reference", type=Path, help="the reference arm's file (the opt-in arm needs it)")
    fill_.add_argument("--in", dest="doc", type=Path, required=True, help="this arm's file")
    fill_.add_argument("--against", type=Path, required=True, help="the other arm's file")
    compare = sub.add_parser("compare", help="judge two arm files")
    compare.add_argument("--pack", type=Path, required=True)
    compare.add_argument("reference", type=Path)
    compare.add_argument("optin", type=Path)
    compare.add_argument("--out", type=Path, required=True)
    limit_options(compare)
    a = top.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # a launched server still stops on the way out
    log = lambda text: print(text, file=sys.stderr)  # noqa: E731
    try:
        if a.command == "pin":
            write(a.out, pin_pack(a, qr_collect.Server(a.url)))
            print(f"{a.out} sha256 {qr_pack.load(a.out)[1]}")
            return 0
        if a.command == "compare":
            pack, sha = qr_pack.load(a.pack)
            a.out.mkdir(parents=True, exist_ok=True)
            arms = [json.loads(p.read_bytes()) for p in (a.reference, a.optin)]
            return finish(a, *arms, pack, sha, a.out)
        paths = paths_of(a)
        used = list(ARMS) if a.command == "run" else [a.arm]
        if (a.bin or a.model) and all(getattr(a, f"{arm}_url") for arm in used):
            raise QualityError("--bin and --model launch a server, and every arm here is a --ARM-url")
        for arm in used:
            check_options(a, arm)
        if a.command == "fill":
            pack, sha = qr_pack.load(a.pack)
            other = json.loads(a.against.read_bytes())
            write(a.out, fill(a, a.arm, json.loads(a.doc.read_bytes()), other, pack, a.out.parent, log))
            return 0
        if a.command == "collect":
            pack, sha = qr_pack.load(a.pack)
            reference = json.loads(a.reference.read_bytes()) if a.reference else None
            with arm_server(a, a.arm, a.out.parent) as (server, prov):
                doc = qr_collect.collect(server, pack, sha, ARMS[a.arm], prov, paths, a.top_k, reference, log)
                if reference is not None:
                    qr_collect.fill(server, pack, doc, reference, log)
            write(a.out, doc)
            return 0
        a.out.mkdir(parents=True, exist_ok=True)
        arms = {}
        for arm in ARMS:
            with arm_server(a, arm, a.out) as (server, prov):
                if a.pack is None:
                    write(a.out / "pack.json", pin_pack(a, server))
                    a.pack = a.out / "pack.json"
                pack, sha = qr_pack.load(a.pack)
                arms[arm] = qr_collect.collect(server, pack, sha, ARMS[arm], prov, paths, a.top_k, arms.get("ref"),
                                               log)
                if arm == "opt":
                    qr_collect.fill(server, pack, arms["opt"], arms["ref"], log)
            write(a.out / f"{ARMS[arm]}.json", arms[arm])
        write(a.out / "reference.json", fill(a, "ref", arms["ref"], arms["opt"], pack, a.out, log))
        return finish(a, arms["ref"], arms["opt"], pack, sha, a.out)
    except (QualityError, ValueError, OSError, subprocess.CalledProcessError) as e:
        print(f"quality_receipt: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
