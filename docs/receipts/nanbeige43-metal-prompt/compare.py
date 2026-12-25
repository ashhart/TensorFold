"""Compare fresh Nanbeige prompt forwards. Each adjacent pair reverses the order of the preceding pair."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time


def summarize(rows):
    if not rows or len(rows) % 4:
        raise ValueError("expected complete ABBA blocks")
    if len({r["sha256"] for r in rows}) != 1 or len({r["tokens"] for r in rows}) != 1:
        raise ValueError("prompt length or final logits differ")
    pairs = []
    for i in range(0, len(rows), 4):
        block = rows[i:i + 4]
        if "".join(r["arm"] for r in block) != "ABBA":
            raise ValueError("expected ABBA")
        a, b, c, d = (r["ms"] for r in block)
        pairs.extend(((a, b), (d, c)))
    median = statistics.median
    return dict(base_ms=median(a for a, _ in pairs), head_ms=median(b for _, b in pairs),
                paired_change_pct=median(100 * (b / a - 1) for a, b in pairs),
                slower=sum(b > a for a, b in pairs), pairs=len(pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="main tf-llama-run")
    parser.add_argument("head", type=Path, help="candidate tf-llama-run")
    parser.add_argument("model", type=Path)
    parser.add_argument("ids", type=Path, help="JSON array of public prompt token IDs")
    parser.add_argument("--blocks", type=int, default=1)
    args = parser.parse_args()
    prompt = args.ids.read_bytes()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, arm in enumerate("ABBA" * args.blocks):
            time.sleep(3)
            out = Path(tmp) / f"{i}.bf16"
            binary = args.base if arm == "A" else args.head
            p = subprocess.run([binary.resolve(), args.model, args.ids, "prompt", out],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
            match = re.search(r"llama prompt: (\d+) tokens in (\d+) ms", p.stdout)
            if not match or int(match[1]) != len(json.loads(prompt)) or out.stat().st_size != 166144 * 2:
                raise ValueError(f"unexpected prompt result {p.stdout}")
            rows.append(dict(arm=arm, tokens=int(match[1]), ms=int(match[2]),
                             sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
    print(json.dumps(dict(ids_sha256=hashlib.sha256(prompt).hexdigest(),
                          runs=rows, summary=summarize(rows)), indent=2))


if __name__ == "__main__":
    main()
