"""Exercise the row-sharded selector at its activation threshold and chunk edges."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import bench_concurrent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--chunk", type=int, choices=[2048, 4096], required=True)
    parser.add_argument("--plain", action="store_true", help="also exercise tails shifted by the last plain prompt token")
    args = parser.parse_args()
    tails = [0, 255, 256, 257, args.chunk - 1, args.chunk, args.chunk + 1]
    if args.plain:
        tails.extend([258, args.chunk + 2])
    for trial in range(2):
        for tail in tails:
            length = 8192 + tail
            ids = [(i * 7919 + length + trial * 1417) % 200000 for i in range(length)]
            prompt = {"name": str(length), "kind": "completion", "prompt": ids}
            reply = bench_concurrent.stream(args.url, args.model, prompt, 8, 0, 1234)
            if not (reply["complete"] and reply["tokens"] == 8 and
                    reply["cached_tokens"] == 0 and reply["prompt_tokens"] == length):
                raise RuntimeError(f"invalid response for trial {trial}, {length} tokens")
            print(json.dumps(dict(trial=trial, length=length, sha=reply["token_sha256"])), flush=True)


if __name__ == "__main__":
    main()
