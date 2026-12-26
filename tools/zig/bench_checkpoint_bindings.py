#!/usr/bin/env python3
"""Compare checkpoint shard binding on published weight maps, with planted mismatches."""

import argparse
import json
import statistics
import subprocess
import tempfile
import urllib.request
from pathlib import Path

FIXTURES = (
    ("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"),
    ("deepseek-ai/DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb"),
)
MAX_INDEX_BYTES = 64 << 20


def fetch(directory, repo, revision):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/model.safetensors.index.json"
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read(MAX_INDEX_BYTES + 1)
    if len(data) > MAX_INDEX_BYTES:
        raise SystemExit(f"index exceeded the loader limit: {repo}")
    path = directory / f"{repo.split('/')[-1]}.index.json"
    path.write_bytes(data)
    return path


def benchmark(args, index):
    expected = None
    samples = {"base": [], "head": []}
    for label in ("base", "head", "head", "base") * args.blocks:
        result = subprocess.run([getattr(args, label).resolve(), index, str(args.iterations)],
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise SystemExit(f"{label} failed for {index.name}: {result.stderr}")
        elapsed, tensors, shards, *verdicts = result.stderr.splitlines()[-1].split()
        signature = tensors, shards, verdicts
        if expected is None:
            expected = signature
        if signature != expected or verdicts != ["ok", "IndexTensorShardMismatch", "IndexTensorShardMismatch"]:
            raise SystemExit(f"binding parity failed for {index.name}: {signature}")
        samples[label].append(int(elapsed) / args.iterations / 1e6)
    print(json.dumps({"index": index.name, "tensors": int(expected[0]), "shards": int(expected[1]),
                      "verdicts": expected[2], "ms_per_bind": samples,
                      "median_ms": {key: statistics.median(t) for key, t in samples.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline checkpoint_bindings_bench executable")
    parser.add_argument("head", type=Path, help="candidate checkpoint_bindings_bench executable")
    parser.add_argument("index", type=Path, nargs="*", help="local index JSON instead of public benchmark inputs")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=120)
    args = parser.parse_args()
    if args.blocks < 1 or args.iterations < 1:
        parser.error("--blocks and --iterations must be positive")
    with tempfile.TemporaryDirectory() as temp:
        for index in args.index or (fetch(Path(temp), *fixture) for fixture in FIXTURES):
            benchmark(args, index)


if __name__ == "__main__":
    main()
