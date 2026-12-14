"""rcpt_table.py BENCH MODE=LABEL,LABEL... ...: beta_bench.py's LABEL-beta.json files grouped by mode, as the receipt's
table rows: cold prefill (prefill_seconds, the median over every rep of the mode's arms) at each length with the ratio
to the first mode, decode at 1 stream (the median of the arms' medians) and 4 streams (the median of the arms' sums),
and the first token of the short prompts (the median over every rep). Prints a Markdown table."""
import json
import os
import statistics
import sys

bench, groups = sys.argv[1], sys.argv[2:]
modes = []
for g in groups:
    name, labels = g.split("=", 1)
    runs = [json.load(open(os.path.join(bench, label + "-beta.json"), encoding="utf-8")) for label in labels.split(",")]
    modes.append((name, runs))


def cold(runs, n):
    return statistics.median(r["prefill_s"] for d in runs for r in d["cold"] if r["len"] == n)


def short(runs, n):
    return statistics.median(r["ttft_s"] for d in runs for r in d["short"] if r["len"] == n) * 1000


lens = sorted({r["len"] for d in modes[0][1] for r in d["cold"]})
shorts = sorted({r["len"] for d in modes[0][1] for r in d["short"]})
print("| | " + " | ".join("%s (%d arms)" % (n, len(r)) for n, r in modes) + " |")
print("|---|" + "---|" * len(modes))
for n in lens:
    base = cold(modes[0][1], n)
    cells = ["%.3f" % base] + ["%.3f (×%.3f)" % (cold(r, n), cold(r, n) / base) for _, r in modes[1:]]
    print("| cold prefill %dK (s, median) | %s |" % (n // 1024, " | ".join(cells)))
d1 = [statistics.median(d["decode"]["1"]["median"] for d in r) for _, r in modes]
d4 = [statistics.median(d["decode"]["4"]["sum"] for d in r) for _, r in modes]
print("| decode, 1 stream (tok/s, median of the arms) | %s |" % " | ".join("%.2f" % v for v in d1))
print("| decode, 4 concurrent (sum, median of the arms) | %s |" % " | ".join("%.2f" % v for v in d4))
for n in shorts:
    print("| TTFT, %d-token prompt (ms, median) | %s |" % (n, " | ".join("%.1f" % short(r, n) for _, r in modes)))
