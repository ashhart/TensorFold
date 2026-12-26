#!/usr/bin/env python3
"""Replay one frozen trace against two already-running loopback HTTP servers.

Usage: python3 tools/bench_paired.py manifest.json new-output-directory

Manifest schema "tensorfold.paired-manifest.v1":
  workload: {path, sha256} for the bulk-format request JSONL
  identity: {checkpoint: [{path, sha256}, ...], tokenizer: {path, sha256},
             template: {path, sha256}, precision, hardware, ranks}
  baseline, candidate: {url, binary: {path, sha256}, flags: [...]}
  replay: {pairs, arrivals_s, max_inflight, timeout_s, max_response_bytes,
           slo: {ttft_ms, tpot_ms, e2e_ms}}

Relative file paths are resolved against the manifest directory. A checkpoint list covers all weight
files, in a fixed order. Embedded tokenizers or templates may refer to their
containing artifact. Supply an even number of pairs (2..32). Arrival offsets
are seconds, one per request. Use null for disabled SLO thresholds. Optional
--api-key-env selects the same bearer credential for both endpoints. Keep
credentials out of the manifest.

Receipts distinguish verified local artifact bytes from declared server
configuration. Launch and isolate both services before benchmarking. The runner
does not restart servers, clear caches, or attest how either process was started.
"""

import argparse
from contextlib import ExitStack
import hashlib
import ipaddress
import os
from pathlib import Path
import re
import signal
import stat
import sys
import threading
from urllib.parse import urlsplit

from bench_agent_compare import write_json_atomic
from bench_auth import read_api_key
from bench_trace import client_hash, read_small
from bench_trace_run import run, validate
from bench_trace_slo import identity, schedule, summarize, thresholds, workload_key
from bulk_http import Client
from bulk_json import digest, origin
from bulk_store import Plan, regular_fd

MANIFEST_SCHEMA = "tensorfold.paired-manifest.v1"
RECEIPT_SCHEMA = "tensorfold.paired-run.v1"
REJECTED_TRACE_SCHEMA = "tensorfold.paired-rejected-trace.v1"
ARMS = ("baseline", "candidate")


def fields(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"{label} must contain {', '.join(names)}")


def artifact_ref(value, root):
    fields(value, ("path", "sha256"), "file reference")
    filename, expected = value["path"], value["sha256"]
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError("file path must be a nonempty string")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("file sha256 must be 64 lowercase hexadecimal characters")
    return root / filename, expected


def signature(info):
    if os.name == "nt":
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class Artifacts:
    def __init__(self, root):
        self.root = root
        self.verified = {}
        self.references = {}

    def verify(self, reference):
        declared_path, expected = artifact_ref(reference, self.root)
        path = declared_path.resolve(strict=True)
        if path not in self.verified:
            hasher = hashlib.sha256()
            flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
            with os.fdopen(regular_fd(path, flags), "rb") as handle:
                before = signature(os.fstat(handle.fileno()))
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(block)
                after = signature(os.fstat(handle.fileno()))
            if before != after or after != signature(path.stat()):
                raise ValueError("artifact changed during verification")
            self.verified[path] = (hasher.hexdigest(), after)
        if self.verified[path][0] != expected:
            raise ValueError("artifact sha256 mismatch")
        self.references[declared_path] = self.verified[path][1]
        return expected

    def recheck(self):
        for path, expected in self.references.items():
            if signature(path.stat()) != expected:
                raise ValueError("artifact changed after verification")


def verified_identity(value, artifacts):
    fields(value, ("checkpoint", "tokenizer", "template", "precision", "hardware", "ranks"), "identity")
    weights = value["checkpoint"]
    if not isinstance(weights, list) or not weights:
        raise ValueError("checkpoint must contain at least one file reference")
    weights = [artifacts.verify(ref) for ref in weights]
    return identity({
        "checkpoint": digest(weights),
        "checkpoint_files": weights,
        "tokenizer": artifacts.verify(value["tokenizer"]),
        "template": artifacts.verify(value["template"]),
        "precision": value["precision"],
        "hardware": value["hardware"],
        "ranks": value["ranks"],
    })


def verified_arm(value, artifacts):
    fields(value, ("url", "binary", "flags"), "arm")
    url = origin(value["url"])
    if not ipaddress.ip_address(urlsplit(url).hostname).is_loopback:
        raise ValueError("both endpoints must use loopback IP literals")
    flags = value["flags"]
    if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
        raise ValueError("flags must be a list of argument strings")
    return {"origin": url, "binary_sha256": artifacts.verify(value["binary"]), "flags_sha256": digest(flags)}


def verified_replay(value, count):
    fields(value, ("pairs", "arrivals_s", "max_inflight", "timeout_s", "max_response_bytes", "slo"), "replay")
    pairs = value["pairs"]
    if type(pairs) is not int or not 2 <= pairs <= 32 or pairs % 2:
        raise ValueError("pairs must be an even integer from 2 to 32")
    concurrency, timeout, max_bytes = value["max_inflight"], value["timeout_s"], value["max_response_bytes"]
    if type(concurrency) is not int or not 1 <= concurrency <= 64:
        raise ValueError("max_inflight must be an integer from 1 to 64")
    if type(timeout) not in (float, int) or not 0 < timeout <= 86400:
        raise ValueError("timeout_s must be a positive number no greater than 86400")
    if type(max_bytes) is not int or not 1024 <= max_bytes <= 64 * 1024 * 1024:
        raise ValueError("max_response_bytes must be an integer from 1024 to 67108864")
    limits = value["slo"]
    fields(limits, ("ttft_ms", "tpot_ms", "e2e_ms"), "slo")
    offsets = schedule(count, "explicit", explicit=value["arrivals_s"])
    config = {"max_inflight": concurrency, "timeout_s": timeout, "max_response_bytes": max_bytes,
              "slo": thresholds(limits["ttft_ms"], limits["tpot_ms"], limits["e2e_ms"]),
              "client_sha256": client_hash()}
    return pairs, offsets, config


def execute(output, manifest, plan, artifacts, shared, arms, pairs, offsets, config, key, stop):
    workload = workload_key(plan.sha256, offsets, config)
    runs = []
    for pair in range(1, pairs + 1):
        order = ARMS if pair % 2 else reversed(ARMS)
        for arm in order:
            runs.append({"pair": pair, "arm": arm, "state": "pending", "receipt": f"{pair:02}-{arm}.json"})
    index = {"schema": RECEIPT_SCHEMA, "manifest_sha256": digest(manifest), "input_sha256": plan.sha256,
             "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "workload_sha256": workload, "identity": shared, "arms": arms, "config": config,
             "identity_evidence": "verified_local_file_bytes_and_unattested_server_configuration",
             "runs": runs}
    output.mkdir(mode=0o700)
    index_path = output / "paired.json"
    write_json_atomic(index_path, index)
    for job in runs:
        if stop.is_set():
            return 130
        job["state"] = "running"
        write_json_atomic(index_path, index)
        arm = arms[job["arm"]]
        client = None
        try:
            artifacts.recheck()
            client = Client(arm["origin"], key, timeout=config["timeout_s"], max_bytes=config["max_response_bytes"])
            rows, elapsed, interrupted = run(client, plan, offsets, config["max_inflight"], stop)
            report = {"schema": REJECTED_TRACE_SCHEMA, "origin": arm["origin"], "identity": shared | arm,
                      "identity_evidence": index["identity_evidence"], "input_sha256": plan.sha256,
                      "workload_sha256": workload, "arrivals_s": offsets, "config": config, "rows": rows}
            try:
                report["summary"] = summarize(rows, elapsed, config["slo"], interrupted)
                artifacts.recheck()
                report["schema"] = "tensorfold.trace.v1"
            finally:
                write_json_atomic(output / job["receipt"], report)
                job["receipt_sha256"] = digest(report)
            job["state"] = "interrupted" if interrupted else (
                "failed" if report["summary"]["failed_or_unverified"] else "complete"
            )
        except (OSError, ValueError, RuntimeError) as error:
            job.update(state="failed", error_type=type(error).__name__)
        finally:
            if client is not None:
                client.cancel()
            write_json_atomic(index_path, index)
        if stop.is_set():
            return 130
    return int(any(job["state"] != "complete" for job in runs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="new directory for paired.json and native trace receipts")
    parser.add_argument("--api-key-env")
    args = parser.parse_args(argv)
    key = read_api_key(parser, args.api_key_env)
    try:
        manifest = read_small(args.manifest)
        fields(manifest, ("schema", "workload", "identity", "baseline", "candidate", "replay"), "manifest")
        if manifest["schema"] != MANIFEST_SCHEMA:
            raise ValueError("unsupported paired manifest schema")
        root = args.manifest.absolute().parent
        artifacts = Artifacts(root)
        shared = verified_identity(manifest["identity"], artifacts)
        arms = {arm: verified_arm(manifest[arm], artifacts) for arm in ARMS}
        if arms["baseline"]["origin"] == arms["candidate"]["origin"]:
            raise ValueError("baseline and candidate must have distinct origins")
        source, expected = artifact_ref(manifest["workload"], root)
        source = source.resolve(strict=True)
        if not stat.S_ISREG(source.stat().st_mode):
            raise ValueError("workload must be a regular file")
        with ExitStack() as stack:
            plan = Plan(source, args.output.parent)
            stack.callback(plan.close)
            if plan.sha256 != expected:
                raise ValueError("workload sha256 mismatch")
            validate(plan)
            pairs, offsets, config = verified_replay(manifest["replay"], plan.count)
            artifacts.recheck()
            stop = threading.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous = signal.signal(sig, lambda *_: stop.set())
                stack.callback(signal.signal, sig, previous)
            code = execute(args.output, manifest, plan, artifacts, shared, arms, pairs, offsets, config, key, stop)
        print(f"paired benchmark exit={code}; see paired.json for run states")
        return code
    except (OSError, ValueError, RuntimeError) as error:
        print(f"paired benchmark setup failed: {type(error).__name__}; check manifest, file pins and output directory",
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
