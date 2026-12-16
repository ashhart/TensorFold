"""Force paths and compare native IDs plus checked operation output receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import forced_path_tail as tail

KNOBS = ("TF_", "TENSORFOLD_")


def first_difference(base: list[int], other: list[int]) -> int | None:
    """The first differing token index, including a different-length suffix."""
    if base == other:
        return None
    return next((i for i, (a, b) in enumerate(zip(base, other)) if a != b), min(len(base), len(other)))




def case_value(case: dict) -> str:
    if "value" in case:
        return "unset" if case["value"] is None else str(case["value"])
    forced = {key: case[key] for key in ("env", "args", "request") if key in case}
    return json.dumps(forced, sort_keys=True, separators=(",", ":"))


def forced_environment(case: dict, switch: dict) -> dict[str, str]:
    scrub = set(switch.get("scrub_env", ()))
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(KNOBS) and key not in scrub}
    env.update({key: str(value) for key, value in case.get("env", {}).items()})
    if switch.get("kind", "environment") in ("environment", "lenient") and "value" in case:
        if case["value"] is None:
            env.pop(switch["name"], None)
        else:
            env[switch["name"]] = str(case["value"])
    return env

def effective_case(switch: dict, case: dict) -> dict:
    """Apply identical prerequisites to a baseline and its forced alternative."""
    requires = switch.get("requires", {})
    merged = {**requires, **case}
    for key in ("env", "request"):
        if key in requires or key in case:
            merged[key] = {**requires.get(key, {}), **case.get(key, {})}
    if "args" in requires or "args" in case:
        merged["args"] = [*requires.get("args", []), *case.get("args", [])]
    return merged


def key_value(text: str) -> tuple[str, str]:
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError("expected KEY=VALUE")
    return key, value



def receipt_difference(base: dict, other: dict, required: bool):
    """Compare corresponding raw replies before considering their concatenation equal."""
    if not required and "tail_lengths" not in base and "tail_lengths" not in other:
        index = first_difference(base["ids"], other["ids"])
        return None if index is None else (index, "", index, base["ids"], other["ids"])
    a_lengths = tail.validate_lengths(base.get("tail_lengths"), len(base["ids"]))
    b_lengths = tail.validate_lengths(other.get("tail_lengths"), len(other["ids"]))
    a_start = b_start = 0
    for leg, a_len, b_len in zip(tail.LEGS, a_lengths, b_lengths):
        a = base["ids"][a_start:a_start + a_len]
        b = other["ids"][b_start:b_start + b_len]
        index = first_difference(a, b)
        if index is not None:
            return a_start + index, leg, index, a, b
        a_start += a_len
        b_start += b_len
    return None


def result_line(switch: dict, case: dict, base: dict | None, other: dict | None, error: str | None = None) -> tuple[str, bool]:
    """One line per alternative; the boolean says whether its declared outcome held."""
    label = f"{switch['family']}:{switch['backend']} {switch['name']}={case_value(case)}"
    if error is not None:
        return f"{label} DIFFERENT first=unavailable error={error}", False
    assert base is not None and other is not None
    required = switch.get("requires", {}).get("scenario") == "raw-tail" or case.get("scenario") == "raw-tail"
    try:
        difference = receipt_difference(base, other, required)
    except ValueError as failure:
        return f"{label} DIFFERENT leg=unavailable local=unavailable invalid boundaries: {failure}", False
    if base.get("witness") != other.get("witness"):
        expected = case.get("expect", "equal") == "different"
        witnessed = base.get("witness") is not None and other.get("witness") is not None
        if not expected or witnessed:
            suffix = " expected=" + case.get("reason", "") if expected else " UNEXPECTED"
            return f"{label} DIFFERENT kernel output default={base.get('witness')} alternative={other.get('witness')}{suffix}", expected and witnessed
    expected = case.get("expect", "equal")
    reason = case.get("reason", "")
    if difference is None:
        if expected == "different":
            return f"{label} equal UNEXPECTED: documented difference absent: {reason}", False
        return f"{label} equal token_sha256={other['sha256']} tokens={len(other['ids'])}", True
    index, leg, local, a_ids, b_ids = difference
    a = str(a_ids[local]) if local < len(a_ids) else "end"
    b = str(b_ids[local]) if local < len(b_ids) else "end"
    location = f" leg={leg} local={local}" if leg else ""
    suffix = f" expected={reason}" if expected == "different" else " UNEXPECTED"
    return f"{label} DIFFERENT first={index}{location} default={a} alternative={b}{suffix}", expected == "different"


def run_switches(switches: list[dict], visit) -> int:
    """Run one prerequisite-matched baseline per selector, then every alternative."""
    bad = 0
    for switch in switches:
        requires = switch.get("requires", {})
        base = None
        base_error = None
        if any("baseline" not in case for case in switch["alternatives"]):
            try:
                base = visit(switch, requires)
            except Exception as error:
                base_error = "default: " + str(error).replace("\n", " ")[:300]
        for case in switch["alternatives"]:
            reference, failure = base, base_error
            if "baseline" in case:
                try:
                    reference = visit(switch, effective_case(switch, case["baseline"]))
                    failure = None
                except Exception as error:
                    failure = "reference: " + str(error).replace("\n", " ")[:300]
            if failure is not None:
                line, ok = result_line(switch, case, None, None, failure)
            else:
                try:
                    other = visit(switch, effective_case(switch, case))
                    line, ok = result_line(switch, case, reference, other)
                except Exception as error:
                    line, ok = result_line(switch, case, reference, None, str(error).replace("\n", " ")[:300])
            print(line, flush=True)
            bad += not ok
    print(f"forced-path sweep: {sum(len(s['alternatives']) for s in switches)} alternatives, {bad} failures", flush=True)
    return int(bool(bad))

def selected_switches(table: Path, family: str, backend: str, direct: bool = False) -> list[dict]:
    document = json.loads(table.read_text())
    if document.get("version") != 1:
        raise ValueError("forced-path table version must be 1")
    found = []
    for switch in document["switches"]:
        if switch["family"] != family or backend not in switch["backends"]:
            continue
        switch = {**switch, "alternatives": [{**case, **case.get("backend_overrides", {}).get(backend, {})} for case in switch["alternatives"]]}
        if not switch["alternatives"]:
            raise ValueError(f"{switch['name']} has no alternative for {backend}")
        family_selector = switch.get("kind") == "family"
        serve_modes = []
        for case in switch["alternatives"]:
            if case.get("expect") == "different" and not case.get("reason"):
                raise ValueError(f"{switch['name']} has a token difference without a reason")
            if case.get("expect", "equal") not in ("equal", "different"):
                raise ValueError(f"{switch['name']} has unknown expectation {case.get('expect')}")
            if family_selector:
                effective = effective_case(switch, case)
                serve_modes.append(bool(effective.get("args") or effective.get("request")))
        direct_mode = bool(switch.get("direct")) or family_selector and not any(serve_modes)
        if family_selector and any(serve_modes) and not all(serve_modes):
            raise ValueError(f"{switch['name']} mixes server and direct family forcing")
        if direct_mode and not direct:
            raise ValueError(f"{switch['name']} family alternative has no real server forcing; supply --device-root")
        found.append({**switch, "backend": backend, "direct": direct_mode,
                      "scrub_env": document.get("scrub_env", [])})
    if not found:
        raise ValueError(f"no {family} switches for {backend}")
    return found


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def parse_reply(reply: dict) -> dict:
    """Require the native IDs and full hash that prove exact token equality."""
    try:
        runtime = reply["tensorfold"]
        ids = runtime["token_ids"]
        sha = runtime["token_sha256"]
        if not isinstance(ids, list) or not ids or not all(type(token) is int and token >= 0 for token in ids):
            raise ValueError("invalid token_ids")
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("invalid token_sha256")
        expected_sha = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
        if sha != expected_sha:
            raise ValueError("token_sha256 does not match token_ids")
        if reply["usage"]["completion_tokens"] != len(ids):
            raise ValueError("completion_tokens and token_ids differ")
        witness = runtime.get("kernel_sha256")
        if witness is not None and (not isinstance(witness, str) or len(witness) != 64 or any(c not in "0123456789abcdef" for c in witness)):
            raise ValueError("invalid kernel_sha256")
        result = {"ids": ids, "sha256": sha, "witness": witness}
        if "tail_scenario" in runtime:
            scenario = runtime["tail_scenario"]
            if not isinstance(scenario, dict):
                raise ValueError("invalid tail_scenario")
            result["tail_lengths"] = tail.validate_lengths(scenario.get("reply_lengths"), len(ids))
        return result
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"invalid native token reply: {error}") from error

class DirectRunner:
    """Invoke one real-kernel selector arm and validate its native token receipt."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.fixed_env = dict(args.env)

    def call(self, switch: dict, case: dict) -> dict:
        args = self.args
        command = [str(args.device_root), "--backend", switch["backend"], "--switch", switch["name"],
                   "--checkpoint", args.checkpoint, "--prompt", args.prompt, "--max-tokens", str(args.max_tokens)]
        if case.get("reference"):
            command.append("--reference")
        if case.get("value") is not None:
            command.extend(("--value", str(case["value"])))
        elif "value" in case:
            command.append("--unset")
        env = forced_environment(case, switch)
        env.update(self.fixed_env)
        result = subprocess.run(command, capture_output=True, text=True, env=env,
                                timeout=args.request_timeout, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"direct runner exited {result.returncode}: {result.stderr.strip()[-300:]}")
        lines = result.stdout.splitlines()
        if not lines:
            raise RuntimeError("direct runner returned no JSON receipt")
        try:
            reply = json.loads(lines[-1])
            runtime = reply["tensorfold"]
            expected = case["value"] if "value" in case else switch["default"]
            if runtime.get("forced_switch") != switch["name"] or runtime.get("forced_value") != expected:
                raise ValueError("direct receipt does not match the forced selector/value")
            if runtime.get("reference", False) != case.get("reference", False):
                raise ValueError("direct receipt has the wrong reference mode")
            if not runtime.get("dispatch"):
                raise ValueError("direct receipt has no dispatch evidence")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError(f"invalid direct token receipt: {error}") from error
        return parse_reply(reply)


class Server:
    """One real native server per forced case, with only that case's TF environment."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.temp = tempfile.TemporaryDirectory(prefix="forced-path-sweep-")

    def close(self) -> None:
        self.temp.cleanup()

    def serve_argv(self, switch: dict, case: dict) -> list[str]:
        a = self.args
        command = [a.binary, "serve", a.checkpoint, "--name", "forced-path-sweep", "--host", "127.0.0.1",
                   "--port", str(a.port), *a.serve_arg, *case.get("args", [])]
        if case.get("scenario") == "cache-victims":
            command.extend(("--prompt-cache-gib", str(a.cache_gib)))
        return command

    def call(self, switch: dict, case: dict) -> dict:
        a = self.args
        env = forced_environment(case, switch)
        env.update({key: str(value) for key, value in a.env})
        log_path = Path(self.temp.name) / "server.log"
        with log_path.open("wb") as log:
            process = subprocess.Popen(self.serve_argv(switch, case), env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + a.ready_timeout
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f"server exited {process.returncode}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2):
                            break
                    except (OSError, urllib.error.URLError):
                        time.sleep(0.25)
                else:
                    raise RuntimeError(f"server not ready after {a.ready_timeout}s")
                body = {"model": "forced-path-sweep", "messages": [{"role": "user", "content": a.prompt}],
                        "temperature": 0, "max_tokens": a.max_tokens, "return_token_ids": True, "stream": False,
                        **case.get("request", {})}
                route = "completions" if case.get("scenario") == "raw-tail" else "chat/completions"
                def send(request_body):
                    request = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/{route}",
                                                     data=json.dumps(request_body).encode(), headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(request, timeout=a.request_timeout) as response:
                        return json.loads(response.read())
                if case.get("scenario") == "cache-victims":
                    import forced_path_cache
                    reply = forced_path_cache.run(send, body, a.cache_pressure_conversations,
                                                  a.cache_pressure_words, parse_reply)
                elif case.get("scenario") == "raw-tail":
                    import forced_path_tail
                    raw = {key: value for key, value in body.items() if key != "messages"}
                    reply = forced_path_tail.run(send, raw, a.tail_sentences, a.tail_grid, parse_reply, case.get("witness"))
                else:
                    reply = send(body)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=20)
        return parse_reply(reply)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path("zig/tests/fixtures/forced-path-sweep.json"))
    parser.add_argument("--family", choices=("qwen35", "inkling2"), required=True)
    parser.add_argument("--backend", choices=("cuda", "metal", "hip", "vulkan"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--binary", default="zig-out/bin/tensorfold")
    parser.add_argument("--device-root", type=Path, help="real-kernel executable for non-environment family selectors")
    parser.add_argument("--prompt", default="Name one chemical element.")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--port", type=int, default=free_port())
    parser.add_argument("--ready-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--cache-gib", type=float, default=0.5)
    parser.add_argument("--cache-pressure-conversations", type=int, default=32)
    parser.add_argument("--cache-pressure-words", type=int, default=128)
    parser.add_argument("--tail-sentences", type=int, default=480, help="raw-tail prompt size; it must cross one natural cut")
    parser.add_argument("--tail-grid", type=int, default=4096, help="natural prefill cut the raw-tail prompt crosses")
    parser.add_argument("--env", action="append", default=[], type=key_value,
                        help="fixed KEY=VALUE needed by this checkpoint, after the clean TF environment")
    parser.add_argument("--serve-arg", action="append", default=[], help="one extra native serve argument; repeat as needed")
    args = parser.parse_args(argv)
    if args.max_tokens < 1 or args.ready_timeout <= 0 or args.request_timeout <= 0 or args.cache_gib <= 0:
        parser.error("token and timeout values must be positive")
    if args.cache_pressure_conversations < 2 or args.cache_pressure_words < 1:
        parser.error("cache pressure requires two conversations and a positive history size")
    if args.tail_sentences < 1 or args.tail_grid < 1:
        parser.error("the raw tail scenario requires positive sentences and grid")
    return args


def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    switches = selected_switches(args.table, args.family, args.backend, direct=args.device_root is not None)
    collisions = set(dict(args.env)) & {switch["name"] for switch in switches}
    if collisions:
        print(f"--env cannot override forced switches: {sorted(collisions)}", file=sys.stderr)
        return 2
    server = Server(args)
    direct = DirectRunner(args) if args.device_root is not None else None

    def visit(switch: dict, case: dict) -> dict:
        if switch["direct"]:
            assert direct is not None
            return direct.call(switch, case)
        return server.call(switch, case)

    try:
        return run_switches(switches, visit)
    finally:
        server.close()

if __name__ == "__main__":
    raise SystemExit(main())
