#!/usr/bin/env python3
"""Rebuild the published Inkling 2 Small EXL3 packs' fixtures: config.json and a census of the safetensors headers.

Reads only config.json and each shard's header (an HTTP range request), never tensor data. Each census line is a
tensor name with layer and expert indices folded to {L} and {E}, its dtype and how many tensors share the pair.
"""
import collections
import json
import re
import struct
import sys
import urllib.request
from pathlib import Path

PACKS = {
    "mul1": ("ajensenwaud/inkspark-2dgx", "a68deb5512ea5df6773564b1bcc8e1ccfbb0a6b1"),
    "mcg": ("Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw", "d67aa2509538c010f19961d9caffa2a25d532ac5"),
}


def fetch(url, span=None):
    req = urllib.request.Request(url, headers={"User-Agent": "tensorfold-fixtures"})
    if span:
        req.add_header("Range", f"bytes={span[0]}-{span[1]}")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def build(repo, rev, out, name):
    files = json.loads(fetch(f"https://huggingface.co/api/models/{repo}/revision/{rev}"))["siblings"]
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    (out / f"pack_{name}_config.json").write_bytes(fetch(base + "config.json"))
    census = collections.Counter()
    for f in sorted(s["rfilename"] for s in files if s["rfilename"].endswith(".safetensors")):
        size = struct.unpack("<Q", fetch(base + f, (0, 7)))[0]
        for tensor, entry in json.loads(fetch(base + f, (8, 7 + size))).items():
            if tensor == "__metadata__":
                continue
            folded = re.sub(r"\.experts\.\d+\.", ".experts.{E}.", tensor)
            folded = re.sub(r"(^|\.)layers\.\d+\.", r"\1layers.{L}.", folded)
            census[(folded, entry["dtype"])] += 1
    lines = [f"{repo}@{rev} {sum(census.values())}"] + [f"{t} {d} {n}" for (t, d), n in sorted(census.items())]
    (out / f"pack_{name}_census.txt").write_text("\n".join(lines) + "\n")


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "zig/src/families/inkling2/fixtures")
    for name, (repo, rev) in PACKS.items():
        build(repo, rev, out, name)


if __name__ == "__main__":
    main()
