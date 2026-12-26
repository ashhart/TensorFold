#!/usr/bin/env python3
"""Time checkpoint planning on published weight maps, checking names and assignments on every sample."""

import argparse
import json
import re
import statistics
import subprocess
import tempfile
import urllib.request
from pathlib import Path

FIXTURES = (
    ("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"),
    ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb"),
)
MAX_BYTES = 64 << 20
INDEX_NAME = "model.safetensors.index.json"


def fetch(root, repo, revision):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{INDEX_NAME}"
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise SystemExit(f"index exceeded the loader limit: {repo}")
    path = root / repo.split("/")[-1]
    path.mkdir()
    (path / INDEX_NAME).write_bytes(data)
    return path


def measure(args, path):
    reference = None
    samples = {"base": [], "head": []}
    for label in ("base", "head", "head", "base") * args.blocks:
        proc = subprocess.run([getattr(args, label).resolve(), path, str(args.iterations)],
                              capture_output=True, text=True, timeout=90)
        if proc.returncode:
            raise SystemExit(f"{label} failed for {path.name}: {proc.stderr}")
        elapsed, digest, tensors, shards = proc.stderr.split()
        signature = digest, int(tensors), int(shards)
        if reference is None:
            reference = signature
        if signature != reference or not re.fullmatch(r"[0-9a-f]{64}", digest) or int(shards) == 0:
            raise SystemExit(f"checkpoint plan changed for {path.name}: {signature}")
        samples[label].append(int(elapsed) / args.iterations / 1e6)
    print(json.dumps({"index": path.name, "plan_sha256": reference[0], "tensors": reference[1],
                      "shards": reference[2], "ms_per_plan": samples,
                      "median_ms": {key: statistics.median(t) for key, t in samples.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline checkpoint_plan_bench executable")
    parser.add_argument("head", type=Path, help="candidate checkpoint_plan_bench executable")
    parser.add_argument("directory", type=Path, nargs="*", help="local index directories instead of published fixtures")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=16)
    args = parser.parse_args()
    if args.blocks < 1 or args.iterations < 1:
        parser.error("--blocks and --iterations must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        for path in args.directory or (fetch(Path(tmp), *fixture) for fixture in FIXTURES):
            measure(args, path)


if __name__ == "__main__":
    main()
