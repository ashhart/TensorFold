#!/usr/bin/env python3
"""Alternate GGUF index parsers on one CPU runner and require equal index fingerprints."""

import argparse
import json
import re
import statistics
import subprocess
import tempfile
import urllib.request
from pathlib import Path

PREFIX_LIMIT = 16 << 20
FIXTURES = (
    ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67",
     "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF", "52e7645ba7c309695bec7ac98f4f005b139cf465",
     "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"),
)


def fetch_index(directory, repo, revision, name):
    """Retain the GGUF prefix and sparse-pad to the published file length for range validation."""
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{PREFIX_LIMIT - 1}"})
    with urllib.request.urlopen(request, timeout=45) as response:
        content_range = response.headers.get("Content-Range", "")
        span = re.fullmatch(r"bytes 0-(\d+)/(\d+)", content_range)
        if response.status != 206 or not span:
            raise ValueError(f"expected a bounded range response for {name}")
        end, size = map(int, span.groups())
        if not 0 < end < PREFIX_LIMIT or not end < size <= 2 << 30:
            raise ValueError(f"invalid range for {name}: {content_range}")
        data = response.read(PREFIX_LIMIT + 1)
        if len(data) != end + 1 or not data.startswith(b"GGUF"):
            raise ValueError(f"incomplete GGUF prefix for {name}")
    path = directory / name
    with path.open("xb") as output:
        output.write(data)
        output.truncate(size)
    return path, len(data)


def benchmark(args, path, prefix_len):
    fingerprint = None
    times = {"base": [], "head": []}
    for label in ("base", "head", "head", "base") * args.blocks:
        sample = subprocess.run([getattr(args, label).resolve(), path, str(args.iterations)],
                                capture_output=True, text=True, timeout=120)
        if sample.returncode:
            raise SystemExit(f"{label} failed on {path.name}: {sample.stderr}")
        ns, digest, data_offset = sample.stderr.split()
        if int(data_offset) > prefix_len:
            raise SystemExit(f"the downloaded prefix did not cover the GGUF index for {path.name}")
        if fingerprint is None:
            fingerprint = digest
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != fingerprint:
            raise SystemExit(f"{label} did not produce the same index for {path.name}")
        times[label].append(int(ns) / args.iterations / 1e6)
    print(json.dumps({"file": path.name, "index_sha256": fingerprint, "ms_per_parse": times,
                      "median_ms": {key: statistics.median(samples) for key, samples in times.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline gguf_metadata_bench executable")
    parser.add_argument("head", type=Path, help="candidate gguf_metadata_bench executable")
    parser.add_argument("gguf", type=Path, nargs="*", help="local GGUF files instead of public header fixtures")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=250)
    args = parser.parse_args()
    if args.blocks < 1 or args.iterations < 1:
        parser.error("--blocks and --iterations must be positive")
    with tempfile.TemporaryDirectory() as temp:
        local = [(path, path.stat().st_size) for path in args.gguf]
        for path, prefix_len in local or (fetch_index(Path(temp), *fixture) for fixture in FIXTURES):
            benchmark(args, path, prefix_len)


if __name__ == "__main__":
    main()
