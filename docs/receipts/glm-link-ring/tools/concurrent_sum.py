"""concurrent_sum.py FILE [--strict]: bench/LABEL-concurrent.txt (tools/bench_concurrent.py's cell lines, then
"concurrent rc=N") summed: the alone and serial checks' equal and unequal-or-failed counts, and any cell's vacuous
reason. Prints one line; exit 0 when the tool's rc is 0, nothing is unequal or failed and something compared equal
(and, with --strict, no cell is vacuous)."""
import json
import sys

eq = un = 0
rc = None
notes = []
with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if line.startswith("concurrent rc="):
            rc = line.split("=", 1)[1]
            continue
        if not line.startswith("{"):
            continue
        try:
            cell = json.loads(line)
        except ValueError:
            continue
        for k in ("alone", "serial"):
            v = cell.get(k) or {}
            eq += v.get("equal", 0)
            un += v.get("unequal", 0) + v.get("failed", 0)
            if v.get("vacuous"):
                notes.append("%s vacuous at %s, %s streams: %s" % (k, cell.get("prompt", "?"), cell.get("streams", "?"), v["vacuous"]))
print("rc %s, %d equal, %d unequal or failed%s" % (rc, eq, un, ("; " + "; ".join(notes)) if notes else ""))
strict = "--strict" in sys.argv[2:]
sys.exit(0 if rc == "0" and un == 0 and eq > 0 and not (strict and notes) else 1)
