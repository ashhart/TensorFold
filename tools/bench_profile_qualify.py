#!/usr/bin/env python3
"""Fail-closed stable-versus-candidate qualification of one opt-in switch for --profile fast-exact.

``verify`` reads the receipts TensorFold's existing producers already write for both arms and refuses to pass
unless they prove the same family, backend and checkpoint; exact verified replies for solo, concurrent 1/2/4/8,
a mixed batch and fresh versus resumed turns; real overlap and cache reuse; and no measured cell decoding slower
than stable. ``run`` drives those producers against four served endpoints and verifies what they wrote.

Required by verify, one per arm: --stable-conformance/--candidate-conformance (tools/conformance.py) and
--stable-concurrent/--candidate-concurrent (tools/bench_concurrent.py --levels 1,2,4,8 --alone --serial).
Optional, both sides or neither: --stable-solo/--candidate-solo (tools/bench_openai.py) and
--stable-resumed/--candidate-resumed (tools/bench_warm_turns.py --phase ready|yield). The rules live in
tools/bench_profile_verify.py; this file is the CLI and the live runner.

Limits, so no receipt is over-read:
- A pass means the supplied receipts agree. It qualifies no device, checkpoint or switch: the maintainers still
  run the arm on the target hardware, and --profile fast-exact stays refused.
- Resumed timing needs --stable-resumed/--candidate-resumed; ``run`` cannot produce them (bench_warm_turns needs
  /v1/tokenize and a warm pass), so it proves resumed tokens and cache reuse and reports resumed timing unmeasured.
- conformance.py records no wall-clock time, so solo speed needs --stable-solo/--candidate-solo; otherwise the
  concurrent cells carry the only speed evidence.
- The floor is strict and per cell: every metric of every served cell must be at least stable's value. No aggregate
  and no tolerance can average a slow cell away, so repeat a noisy measurement instead of relaxing it.
- --fixture marks fake-API evidence: it proves this checker, never the hardware.

  python3 tools/bench_profile_qualify.py verify --family qwen3_5 --backend cuda --checkpoint 'Org/Model@rev' \\
    --switch TF_QWEN_KV_PAGES=256 --stable-conformance s/conf.json --candidate-conformance c/conf.json \\
    --stable-concurrent s/conc.json --candidate-concurrent c/conc.json --output verdict.json

  python3 tools/bench_profile_qualify.py run --profile-json tools/conformance_profiles/qwen35-cuda.json \\
    --family qwen3_5 --backend cuda --checkpoint 'Org/Model@rev' --switch TF_QWEN_KV_PAGES=256 \\
    --stable-url http://127.0.0.1:8080 --stable-fresh-url http://127.0.0.1:8081 \\
    --candidate-url http://127.0.0.1:8082 --candidate-fresh-url http://127.0.0.1:8083 --out-dir runs/q
"""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import re
import sys

if sys.version_info < (3, 11):
    sys.exit(f"Python 3.11+ is required (this is {sys.version.split()[0]}); "
             "TensorFold's tools use PEP 604 unions. Try: python3.12 tools/bench_profile_qualify.py ...")

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import bench_concurrent  # noqa: E402
import conformance  # noqa: E402
from bench_profile_guards import BACKENDS, REQUIRED_LEVELS, Verdict, failure_pairs  # noqa: E402
from bench_profile_verify import verify_bundle  # noqa: E402

URL = re.compile(r"^https?://[^\s/]+")
PAIRS = ("stable_conformance", "candidate_conformance", "stable_concurrent", "candidate_concurrent",
         "stable_solo", "candidate_solo", "stable_resumed", "candidate_resumed")


def file_digest(path: Path) -> dict:
    """A receipt's size and SHA-256, so a verdict names the bytes it read without publishing a local path."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return {"error": exc.strerror or type(exc).__name__}
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def load_receipt(path, check: str, name: str, verdict: Verdict):
    """One receipt file's JSON, or None after recording why it cannot be read."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        verdict.fail(check, f"{name}: cannot read the receipt ({exc.strerror or type(exc).__name__})")
    except ValueError as exc:
        verdict.fail(check, f"{name}: the receipt is not valid JSON ({str(exc)[:80]})")
    else:
        if data is None:
            verdict.fail(check, f"{name}: the receipt is JSON null")
        return data
    return None


def report(verdict: dict, output) -> int:
    """Print one summary line, every failure on stderr, and the verdict JSON when asked."""
    for failure in verdict["failures"]:
        print(f"FAIL: {failure}", file=sys.stderr)
    print(f"qualification {'PASS' if verdict['passed'] else 'FAIL'}: {len(verdict['failures'])} failure(s), "
          f"{len(verdict['speed_cells'])} speed cell(s), {len(verdict['unmeasured'])} unmeasured area(s); "
          f"device_qualified={verdict['device_qualified']} fast_exact_enabled={verdict['fast_exact_enabled']}")
    for note in verdict["unmeasured"]:
        print(f"unmeasured: {note}")
    if output:
        text = json.dumps(verdict, indent=1, sort_keys=True, allow_nan=False)
        Path(output).write_text(text + "\n", encoding="utf-8")
    return 0 if verdict["passed"] else 1


def meta_of(args) -> dict:
    """The supplied identity of the arm under qualification."""
    return {"family": args.family, "backend": args.backend, "checkpoint": args.checkpoint,
            "switch": args.switch, "fixture": args.fixture}


def same_file(one, other) -> bool:
    """Whether two receipt arguments resolve to the same file, so one arm would be compared with itself."""
    try:
        return Path(one).resolve() == Path(other).resolve()
    except (OSError, RuntimeError, ValueError):
        return False


def verify(args) -> int:
    """Verify the supplied receipts and write the verdict."""
    paths = {name: (name.split("_")[1], getattr(args, name)) for name in PAIRS}
    verdict = Verdict()
    for check in ("solo", "resumed"):
        if (paths[f"stable_{check}"][1] is None) != (paths[f"candidate_{check}"][1] is None):
            verdict.fail(check, f"pass both --stable-{check} and --candidate-{check}, or neither")
    for check in ("conformance", "concurrent", "solo", "resumed"):
        stable, candidate = paths[f"stable_{check}"][1], paths[f"candidate_{check}"][1]
        if stable and candidate and same_file(stable, candidate):
            verdict.fail(check, f"--stable-{check} and --candidate-{check} name the same file, so one receipt would "
                                "be verified against itself")
    receipts = {name: (load_receipt(path, kind, name.replace("_", "-"), verdict) if path else None)
                for name, (kind, path) in paths.items()}
    bundle = verify_bundle(meta_of(args), receipts, failure_pairs(verdict))
    bundle["receipts"] = {name: file_digest(Path(path)) for name, (_, path) in paths.items() if path}
    return report(bundle, args.output)


def produce(label: str, log_path: Path, call) -> str | None:
    """Run one producer in-process, keeping its stdout in ``log_path`` and any failure as a verdict message."""
    try:
        with open(log_path, "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            call()
    except SystemExit as exc:
        return f"{label}: the producer exited with {exc.code}"
    except Exception as exc:  # noqa: BLE001 - a crashed producer is evidence, not a crash
        return f"{label}: the producer raised {type(exc).__name__}"
    return None


def driven(argv: list, function) -> None:
    """Call a producer that parses sys.argv itself, with this call's arguments."""
    saved, sys.argv = sys.argv, argv
    try:
        function()
    finally:
        sys.argv = saved


def endpoint_problems(args) -> tuple[list, set]:
    """Why the four endpoints cannot be measured as two independent arms, and which arm each problem breaks.

    The values are not echoed back: a mistyped ``--*-url`` may hold a home path or a remote address, and a verdict
    must stay publishable.
    """
    problems, seen, broken = [], {}, set()
    for name, url in (("stable", args.stable_url), ("stable-fresh", args.stable_fresh_url),
                      ("candidate", args.candidate_url), ("candidate-fresh", args.candidate_fresh_url)):
        arm = name.split("-")[0]
        if not isinstance(url, str) or not url.strip():
            problems.append(f"--{name}-url is empty")
            broken.add(arm)
            continue
        if URL.match(url) is None:
            problems.append(f"--{name}-url is not an http(s) URL")
            broken.add(arm)
        key = url.rstrip("/")
        if key in seen:
            problems.append(f"--{name}-url is the same endpoint as --{seen[key]}-url, so the arms would "
                            "measure one server")
            broken.update((arm, seen[key].split("-")[0]))
        seen.setdefault(key, name)
    return problems, broken


def run(args) -> int:
    """Drive conformance.py and bench_concurrent.py on both arms, then verify what they wrote."""
    try:
        profile = json.loads(Path(args.profile_json).read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read --profile-json ({exc.strerror or type(exc).__name__})") from None
    except ValueError as exc:
        raise SystemExit(f"--profile-json is not valid JSON ({str(exc)[:80]})") from None
    if not isinstance(profile, dict) or not isinstance(profile.get("name"), str) or not profile["name"].strip():
        raise SystemExit("--profile-json must hold a conformance profile object with a name")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    problems, broken = endpoint_problems(args)
    model = args.model or profile["name"]
    for arm, base, fresh in (("stable", args.stable_url, args.stable_fresh_url),
                             ("candidate", args.candidate_url, args.candidate_fresh_url)):
        if arm in broken:
            continue  # a broken endpoint would only write a misleading receipt
        conformance_path = out / f"{arm}-conformance.json"
        problems.append(produce(f"{arm} conformance.py", out / f"{arm}-conformance.log",
                                lambda b=base, f=fresh, p=conformance_path: conformance.main(
                                    [str(args.profile_json), "--url", b, "--fresh-url", f, "--output", str(p),
                                     "--gates", "drafted,repeat,concurrent,resumed",
                                     *(["--stream"] if args.stream else [])])))
        argv = [f"{arm} bench_concurrent.py", base, model, "--levels", ",".join(map(str, REQUIRED_LEVELS)),
                "--tokens", str(args.tokens), "--reps", str(args.reps), "--temperatures", "0", "--alone",
                "--serial", "--output", str(out / f"{arm}-concurrent.json")]
        problems.append(produce(f"{arm} bench_concurrent.py", out / f"{arm}-concurrent.log",
                                lambda a=argv: driven(a, bench_concurrent.main)))
    verdict = Verdict()
    for message in (message for message in problems if message):
        verdict.fail("producer", message)
    receipts = {f"{arm}_{kind}": load_receipt(out / f"{arm}-{kind}.json", kind, f"{arm}-{kind}", verdict)
                for arm in ("stable", "candidate") for kind in ("conformance", "concurrent")}
    bundle = verify_bundle(meta_of(args), receipts, failure_pairs(verdict))
    bundle["receipts"] = {name: file_digest(out / f"{name.replace('_', '-')}.json") for name in receipts}
    bundle["profile_sha256"] = hashlib.sha256(Path(args.profile_json).read_bytes()).hexdigest()
    return report(bundle, out / "qualification.json")


def parse(argv=None):
    """The verify and run subcommands."""
    description, help_text = __doc__.split("\n", 1)
    p = argparse.ArgumentParser(description=description, epilog=help_text.strip(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)

    v = commands.add_parser("verify", help="check supplied stable and candidate receipts, offline")
    v.add_argument("--family", required=True, help="public family identifier, for example qwen3_5")
    v.add_argument("--backend", required=True, choices=BACKENDS)
    v.add_argument("--checkpoint", required=True, help="public checkpoint id the receipts must name")
    v.add_argument("--switch", required=True, help="the opt-in switch under qualification, for example TF_X=1")
    for name in ("stable-conformance", "candidate-conformance", "stable-concurrent", "candidate-concurrent"):
        v.add_argument(f"--{name}", required=True)
    for name in ("stable-solo", "candidate-solo", "stable-resumed", "candidate-resumed"):
        v.add_argument(f"--{name}")
    v.add_argument("--fixture", action="store_true", help="mark fake-API evidence: proves the checker only")
    v.add_argument("--output", help="write the verdict JSON here")

    r = commands.add_parser("run", help="measure both arms with the existing producers, then verify")
    r.add_argument("--profile-json", required=True, help="a tools/conformance_profiles/*.json profile")
    r.add_argument("--family", required=True)
    r.add_argument("--backend", required=True, choices=BACKENDS)
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--switch", required=True)
    for name, help_text in (("stable-url", "the stable server with its prompt cache on"),
                            ("stable-fresh-url", "the stable server started with --prompt-cache-gib 0"),
                            ("candidate-url", "the candidate server with its prompt cache on"),
                            ("candidate-fresh-url", "the candidate server started with --prompt-cache-gib 0")):
        r.add_argument(f"--{name}", required=True, help=help_text)
    r.add_argument("--out-dir", required=True, help="receipts, producer logs and qualification.json")
    r.add_argument("--model", help="the served model name (default: the profile's name)")
    r.add_argument("--tokens", type=int, default=64, help="decode tokens per concurrent stream (more is steadier)")
    r.add_argument("--reps", type=int, default=1, help="repetitions per concurrent cell (one rep is noisy)")
    r.add_argument("--stream", action="store_true", help="read the conformance replies as streams")
    r.add_argument("--fixture", action="store_true", help="mark fake-API evidence: proves the checker only")
    args = p.parse_args(argv)
    if getattr(args, "tokens", 1) < 1:
        p.error("--tokens must be greater than 0")
    if getattr(args, "reps", 1) < 1:
        p.error("--reps must be greater than 0")
    return args


def main(argv=None) -> int:
    """Dispatch one subcommand and return its exit code."""
    args = parse(argv)
    return verify(args) if args.command == "verify" else run(args)


if __name__ == "__main__":
    sys.exit(main())
