"""Compare the bytes of main's fused delta-net launch and this change's: old_new.py OLD.so NEW.so."""
import ctypes
import hashlib
import json
import sys

LENGTHS = (1, 2, 63, 64, 65, 127, 128, 129, 191, 658, 1000, 3357, 8191, 8192)
SHARES = [(0, 32), (0, 16), (16, 16), (0, 8), (8, 8), (16, 8), (24, 8)]


def run(lib, n, h0, count, parts=0, plant=0, dirt=0):
    out = ctypes.create_string_buffer(n * 4096 * 2)
    took = lib.old_new(n, h0, count, parts, plant, dirt, out)
    if took < 0:
        sys.exit("launch failed")
    return took, hashlib.sha256(out.raw).hexdigest()


def main():
    old, new = (ctypes.CDLL(path) for path in sys.argv[1:3])
    rows, bad, compared = [], 0, 0
    for plant in (0, 6):
        for n in LENGTHS:
            row = {"tokens": n, "non_finite": bool(plant)}
            for h0, count in SHARES:
                _, want = run(old, n, h0, count, plant=plant)
                got = [run(new, n, h0, count, plant=plant, dirt=dirt) for dirt in (0, 0xFF, 0x7F)]
                got += [run(new, n, h0, count, parts, plant, 0xFF) for parts in (1, 2, 4)]
                bad += sum(sha != want for _, sha in got)
                compared += len(got)
                if h0 == 0:
                    row[f"heads_{count}"] = {"ctas_a_head": got[0][0], "sha256": want}
            rows.append(row)
    _, other = run(old, 658, 0, 32, plant=6)
    control = other != rows[LENGTHS.index(658)]["heads_32"]["sha256"]
    times = []
    for n in (658, 1149, 3357, 7924):
        for count in (32, 16, 8):
            laps = {"old": [], "new": []}
            for name in ("old", "new", "new", "old"):
                lib = old if name == "old" else new
                lib.old_new_time.restype = ctypes.c_double
                laps[name].append(lib.old_new_time(n, count, 41))
            times.append({"tokens": n, "heads": count, **{f"{k}_us": [round(v, 1) for v in laps[k]] for k in laps}})
    print(json.dumps({"times": times, "compared": compared, "different": bad, "control_differs": control, "rows": rows}, indent=1))
    return 1 if bad or not control else 0


if __name__ == "__main__":
    sys.exit(main())
