"""Time complete decisions on the receipt's records against a local TensorFold server using Python 3.10+."""
import argparse
import importlib.util
import json
import statistics
import time
from pathlib import Path

LENGTHS = (258, 1690, 2048, 2049, 2050, 2051, 8192)


def load(here):
    spec = importlib.util.spec_from_file_location("clef_replay", here / "clef_replay.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    return replay, replay.unpack(json.loads((here / "clef96.json").read_bytes()))


def timed(replay, record, tokens):
    start = time.perf_counter()
    reply = replay.request(record)
    seconds = time.perf_counter() - start
    replay.check(reply["usage"]["input_tokens"] == tokens, f"expected {tokens} input tokens")
    return seconds


def summary(values):
    return dict(median=round(statistics.median(values), 4), min=round(min(values), 4), max=round(max(values), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=3, help="passes after one warm-up, alternating order")
    parser.add_argument("--cold", type=int, metavar="TOKENS", help="time the first two requests of one record only")
    parser.add_argument("--sweep", action="store_true", help="time all 96 records back to back once")
    args = parser.parse_args()
    replay, suites = load(Path(__file__).parent)
    rows = [(record, n) for suite in suites.values() for record, (n, _) in suite]
    picked = {}
    for record, n in rows:
        picked.setdefault(n, record)
    if args.cold:
        result = dict(cold=[round(timed(replay, picked[args.cold], args.cold), 4) for _ in range(2)])
    elif args.sweep:
        start = time.perf_counter()
        for record, n in rows:
            timed(replay, record, n)
        total = time.perf_counter() - start
        result = dict(records=len(rows), tokens=sum(n for _, n in rows), seconds=round(total, 3),
                      per_second=round(len(rows) / total, 3))
    else:
        timed(replay, picked[min(LENGTHS)], min(LENGTHS))
        times = {n: [] for n in LENGTHS}
        for rep in range(args.reps):
            for n in LENGTHS if rep % 2 == 0 else LENGTHS[::-1]:
                times[n].append(timed(replay, picked[n], n))
        result = {n: summary(v) for n, v in times.items()}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
