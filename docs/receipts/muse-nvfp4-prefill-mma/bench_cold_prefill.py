"""Cold prompt time to first token of a TensorFold server at exact prompt lengths, with token-for-token checks."""
import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.request

USAGE = """\
The prompts are generated here from a fixed word list and a fixed integer generator, so every machine sends the same
public text. The server's own /v1/tokenize turns the text into token IDs, which are cut to the exact length and sent to
/v1/completions. Start each server with --prompt-cache-gib 0; a request that reports cached tokens fails the run.

  # one fresh server per arm, in the order base1, head1, head2, base2; an arm's name says base or head
  python3 bench_cold_prefill.py run http://127.0.0.1:8080 MODEL --arm base1 --out base1.json
  # two requests at once, compared with the same prompt alone
  python3 bench_cold_prefill.py run http://127.0.0.1:8080 MODEL --arm pair-base --lengths 8192 --pairs 3 \\
      --out pair-base.json
  python3 bench_cold_prefill.py report --abba base1.json head1.json head2.json base2.json --plain plain-base.json \\
      plain-head.json --pair pair-base.json pair-head.json --meta meta.json --out cold-prefill.json
"""
DEFINITIONS = (
    "ttft_s: client clock, request sent to first text event. prompt_ttft_tps: prompt tokens / ttft_s. "
    "prefill_tps: prompt tokens / the server's prefill_seconds. decode_tps: (reply tokens - 1) / (last text event - "
    "first text event), over a 32-token reply, so it is coarse. An arm's figure is the median of its requests at that "
    "length; a build's figure is the mean of its arms. Noise: |arm 1 - arm 2| / their mean. Python 3.11+, standard "
    "library only.")
LENGTHS = (2048, 8192, 32768, 65536, 131072)
REPLY = 32
SEED = 1234
WARM = 2048
PLACES = ("Alder Falls", "Birch Harbour", "Cedar Point", "Dover Mill",
          "Elm Crossing", "Fern Hollow", "Granite Bay", "Hazel Ridge")
KINDS = ("arch bridge", "cable ferry", "canal lock", "clock tower",
         "grain mill", "harbour light", "rail viaduct", "water tower")
STUFF = ("brick", "cast iron", "granite", "limestone", "oak", "reinforced concrete", "riveted steel", "slate")
NOTES = ("The survey team repeated each reading twice and kept the smaller value.",
         "A plaque beside the entrance gives the year of the last repair.",
         "Visitors can reach it on foot from the market square.",
         "The drawings show a second design that was never built.",
         "Records from the first decade are incomplete, so the opening date is an estimate.",
         "Its foundations rest on gravel rather than bedrock.",
         "The maintenance log lists paint, bolts and drainage as the recurring costs.",
         "In winter the access path is closed when the river is high.")
INTRO = "Catalogue of imaginary engineering works. Every place, name and measurement below is invented.\n\n"
TAIL = ("\n\nEnd of the catalogue.\n\n"
        "Question: In plain words, how is each entry organised, and which measurements does it give?\n"
        "Answer: Each entry")


def numbers(seed):
    """A 31-bit linear congruential generator: the same values on every platform and Python version."""
    x = seed
    while True:
        x = (1103515245 * x + 12345) % 2**31
        yield x >> 8


def section(first, count, seed):
    r = numbers(seed * 7919 + first)
    out = []
    for i in range(first, first + count):
        place, kind, stuff, note = (v[next(r) % len(v)] for v in (PLACES, KINDS, STUFF, NOTES))
        out.append(f"Entry {i}. The {kind} at {place} is made of {stuff}. "
                   f"It is {next(r) % 900 + 20} metres long and {next(r) % 90 + 5} metres high, "
                   f"and it opened in {next(r) % 170 + 1830}. {note} Inspection code {next(r) % 90000 + 10000}.\n")
    return "".join(out)


def post(base, path, body, timeout=1800):
    request = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


def tokens_of(base, model, text, special):
    with post(base, "/v1/tokenize", {"model": model, "prompt": text, "add_special_tokens": special}) as f:
        return json.load(f)["tokens"]


def body_ids(base, model, need, seed):
    ids, first = tokens_of(base, model, INTRO, True), 1
    while len(ids) < need:
        ids += tokens_of(base, model, section(first, 50, seed), False)
        first += 50
    return ids


def sha_ids(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def runs(widths):
    """Prompt pass widths as [width, count] runs."""
    out = []
    for w in widths or []:
        if out and out[-1][0] == w:
            out[-1][1] += 1
        else:
            out.append([w, 1])
    return out


def ask(base, model, ids, gate=None):
    body = {"model": model, "prompt": ids, "max_tokens": REPLY, "temperature": 0, "seed": SEED, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
    if gate:
        gate.wait(timeout=60)
    unix, sent = time.time(), time.perf_counter()
    first = last = None
    text, usage, info, spec, done = [], {}, {}, {}, False
    with post(base, "/v1/completions", body) as reply:
        for raw in reply:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            now = time.perf_counter()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError("the server reported a stream error")
            usage, info, spec = (event.get("usage") or usage, event.get("tensorfold") or info,
                                 event.get("speculative") or spec)
            piece = "".join(c.get("text") or "" for c in event.get("choices") or [])
            if piece:
                first, last = first or now, now
                text.append(piece)
    got = info.get("token_ids") or []
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    problem = (not done and "no [DONE]" or first is None and "no text"
               or usage.get("prompt_tokens") != len(ids) and "prompt length"
               or cached != 0 and "cached tokens" or usage.get("completion_tokens") != REPLY and "reply length"
               or len(got) != REPLY and "token ids" or sha_ids(got) != info.get("token_sha256") and "token hash")
    if problem:
        raise RuntimeError(f"request refused: {problem}")
    ttft, prefill = first - sent, info.get("prefill_seconds")
    row = {"prompt_tokens": usage["prompt_tokens"], "cached_tokens": cached, "reply_tokens": REPLY,
           "ttft_s": round(ttft, 4),
           "server_time_to_first_token_s": info.get("time_to_first_token"), "server_prefill_seconds": prefill,
           "prefill_widths": runs(info.get("prefill_widths")), "prompt_ttft_tps": round(len(ids) / ttft, 2),
           "prefill_tps": round(len(ids) / prefill, 2) if prefill else None,
           "decode_tps": round((REPLY - 1) / (last - first), 2) if last > first else None, "drafts": info.get("drafts"),
           "rounds": spec.get("rounds"), "drafted": spec.get("drafted"), "accepted": spec.get("accepted"),
           "token_sha256": info["token_sha256"], "token_ids": got,
           "output_sha256": hashlib.sha256("".join(text).encode()).hexdigest(),
           "sent_unix": round(unix, 3)}
    return row, (sent, first, last)


def run(a):
    base, lengths = a.url.rstrip("/"), [int(n) for n in a.lengths.split(",")]
    tail = tokens_of(base, a.model, TAIL, False)
    ids = body_ids(base, a.model, max(lengths), 1)
    prompts = {n: ids[:n - len(tail)] + tail for n in lengths}
    warm = body_ids(base, a.model, WARM, 2)[:WARM]
    out = {"arm": a.arm, "warm_up": ask(base, a.model, warm)[0], "rows": [], "pairs": [],
           "prompt_ids_sha256": {str(n): sha_ids(p) for n, p in prompts.items()}}
    for n, p in prompts.items():
        for rep in range(a.reps if n <= a.reps_up_to else 1):
            row = ask(base, a.model, p)[0]
            out["rows"].append({"length": n, "rep": rep, **row})
            print(a.arm, n, rep, row["ttft_s"], row["prompt_ttft_tps"], row["token_sha256"][:12], flush=True)
        for rep in range(a.pairs):
            gate, got = threading.Barrier(2), [None, None]

            def one(i, p=p, gate=gate, got=got):
                got[i] = ask(base, a.model, p, gate)

            threads = [threading.Thread(target=one, args=(i,)) for i in range(2)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            if None in got:
                raise RuntimeError("a paired request failed")
            sent, first = min(t[0] for _, t in got), [t[1] for _, t in got]
            pair = {"length": n, "rep": rep, "streams": [r for r, _ in got],
                    "start_gap_s": round(abs(got[0][1][0] - got[1][1][0]), 5),
                    "first_ttft_s": round(min(first) - sent, 4), "both_ttft_s": round(max(first) - sent, 4),
                    "combined_prompt_tps": round(2 * n / (max(first) - sent), 2)}
            out["pairs"].append(pair)
            print(a.arm, "pair", n, rep, pair["first_ttft_s"], pair["both_ttft_s"],
                  [r["token_sha256"][:12] for r, _ in got], flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


def compare(base, head):
    """Means of two builds' arm values, head against base. Times: gain is the rate gain, base time / head time - 1."""
    b, h = statistics.mean(base), statistics.mean(head)
    spread = lambda v, m: round(100 * abs(v[0] - v[1]) / m, 2) if len(v) == 2 else None
    return {"base_s": round(b, 4), "head_s": round(h, 4), "speedup_x": round(b / h, 4),
            "gain_pct": round(100 * (b / h - 1), 2), "ttft_reduction_pct": round(100 * (1 - h / b), 2),
            "base_noise_pct": spread(base, b), "head_noise_pct": spread(head, h)}


def side(arm):
    """The build an arm's name gives: base or head, or None when it says neither or both."""
    found = [s for s in ("base", "head") if s in str(arm.get("arm")).lower()]
    return found[0] if len(found) == 1 else None


def section_problems(label, arms, sides):
    """What is wrong with one section's arms: names, order, lengths or request counts."""
    bad = []
    if [side(x) for x in arms] != sides or len({x.get("arm") for x in arms}) != len(arms):
        bad.append(f"{label}: needs distinct arms named {', '.join(sides)}, in that order")
    if not all(x.get("rows") for x in arms):
        return bad + [f"{label}: an arm has no requests"]
    shapes = [sorted((r["length"], r["rep"]) for r in x["rows"]) for x in arms]
    if any(s != shapes[0] for s in shapes):
        bad.append(f"{label}: the arms' lengths or request counts differ")
    if any(set(x.get("prompt_ids_sha256") or {}) != {str(n) for n, _ in s} for x, s in zip(arms, shapes)):
        bad.append(f"{label}: prompt hashes do not match the lengths sent")
    starts = [min(r.get("sent_unix") or 0 for r in x["rows"]) for x in arms]
    if len(arms) == 4 and not 0 < starts[0] < starts[1] < starts[2] < starts[3]:
        bad.append(f"{label}: the arms did not run in the order given")
    return bad


def pair_problems(arms):
    """What is wrong with the simultaneous pairs, against their own arm's solo requests."""
    bad = []
    if not all(x.get("pairs") and x.get("rows") for x in arms):
        return ["two streams: an arm has no pairs or no solo requests"]
    first, second = (sorted((p["length"], p["rep"]) for p in x["pairs"]) for x in arms)
    if first != second:
        bad.append("two streams: the arms' pair lengths or counts differ")
    if len({r["length"] for x in arms for r in x["rows"] + x["pairs"]}) != 1:
        bad.append("two streams: every pair and solo request must have one length")
    for x in arms:
        for p in x["pairs"]:
            label = f"{x.get('arm')} pair {p['length']} {p['rep']}"
            if len(p["streams"]) != 2 or any(s.get("prompt_tokens") != p["length"] for s in p["streams"]):
                bad.append(f"{label}: needs two streams of its length")
            if any(s.get("token_ids") != x["rows"][0].get("token_ids") for s in p["streams"]):
                bad.append(f"{label}: tokens differ from the solo reply")
    return bad


def report(a):
    """Join the arms into one report; any problem leaves the figures out and exits 1."""
    load = lambda p: json.load(open(p, encoding="utf-8"))
    abba, plain, pair = ([load(p) for p in v or []] for v in (a.abba, a.plain, a.pair))
    bad, out = [], {"schema": 1, "definitions": DEFINITIONS, **load(a.meta)}
    want = {}                                       # one reply per length, over every arm of every section

    def check(rows, label, drafts):
        for r in rows:
            n, ids = r.get("length", r.get("prompt_tokens")), r.get("token_ids") or []
            if r.get("prompt_tokens") != n or r.get("cached_tokens") != 0 or r.get("drafts") is not drafts:
                bad.append(f"{label} {n}: length, cache or draft flag")
            if not len(ids) == r.get("reply_tokens") == REPLY or sha_ids(ids) != r.get("token_sha256"):
                bad.append(f"{label} {n}: reply length or token hash")
            if want.setdefault(n, ids) != ids:
                bad.append(f"{label} {n}: tokens differ")

    if not abba and not plain and not pair:
        bad.append("no measurements given: pass --abba, --plain or --pair")
    for label, arms, sides in (("abba", abba, ["base", "head", "head", "base"]), ("no drafts", plain, ["base", "head"]),
                               ("two streams", pair, ["base", "head"])):
        bad += section_problems(label, arms, sides) if arms else []
    bad += pair_problems(pair) if pair else []
    hashes = {}
    for arm in abba + plain + pair:
        for n, h in (arm.get("prompt_ids_sha256") or {}).items():
            if hashes.setdefault(n, h) != h:
                bad.append(f"{arm.get('arm')} {n}: a different prompt")
    for arms, drafts in ((abba, True), (plain, False), (pair, True)):
        for arm in arms:
            streams = [s for p in arm.get("pairs") or [] for s in p["streams"]]
            check((arm.get("rows") or []) + streams, arm.get("arm"), drafts)

    def table(arms, split):
        cells = {}
        for n in sorted({r["length"] for arm in arms for r in arm["rows"]}):
            v = {}
            for arm in arms:
                rows = [r for r in arm["rows"] if r["length"] == n]
                v[arm["arm"]] = {"requests": len(rows), **{
                    k: statistics.median(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
                    for k in ("ttft_s", "server_time_to_first_token_s", "server_prefill_seconds",
                              "prompt_ttft_tps", "prefill_tps", "decode_tps")}}
            b, h = ([v[x["arm"]] for x in side] for side in split(arms))
            c = {"arms": v, "ttft": compare([x["ttft_s"] for x in b], [x["ttft_s"] for x in h]),
                 "server_prefill": compare([x["server_prefill_seconds"] for x in b],
                                           [x["server_prefill_seconds"] for x in h])
                 if all(x["server_prefill_seconds"] for x in b + h) else None,
                 "prompt_tps_base": round(n / statistics.mean(x["ttft_s"] for x in b), 2),
                 "prompt_tps_head": round(n / statistics.mean(x["ttft_s"] for x in h), 2)}
            ids = [r["token_ids"] for arm in arms for r in arm["rows"] if r["length"] == n]
            cells[str(n)] = {**c, "equal_replies": f"{sum(i == want[n] for i in ids)}/{len(ids)}"}
        return cells

    out["prompt_ids_sha256"], out["reply_token_sha256"] = hashes, {str(n): sha_ids(t) for n, t in want.items()}
    if abba and not bad:
        out["abba"] = {"order": [x["arm"] for x in abba],
                       "lengths": table(abba, lambda v: ([v[0], v[3]], [v[1], v[2]]))}
    if plain and not bad:
        out["no_drafts"] = {"order": [x["arm"] for x in plain],
                            "lengths": table(plain, lambda v: ([v[0]], [v[1]]))}
    if pair and not bad:
        v = {}
        for arm in pair:
            streams = [s for p in arm["pairs"] for s in p["streams"]]
            v[arm["arm"]] = {"pairs": len(arm["pairs"]),
                             "solo_ttft_s": statistics.median(r["ttft_s"] for r in arm["rows"]),
                             **{k: statistics.median(p[k] for p in arm["pairs"])
                                for k in ("first_ttft_s", "both_ttft_s", "combined_prompt_tps")},
                             "mean_stream_ttft_s": round(statistics.mean(s["ttft_s"] for s in streams), 4),
                             "equal_to_solo": f"{sum(s['token_ids'] == arm['rows'][0]['token_ids'] for s in streams)}"
                                              f"/{len(streams)}"}
        b, h = (v[x["arm"]] for x in pair)
        out["two_streams"] = {"order": [x["arm"] for x in pair], "length": pair[0]["pairs"][0]["length"], "arms": v,
                              **{k: compare([b[k]], [h[k]])
                                 for k in ("first_ttft_s", "both_ttft_s", "mean_stream_ttft_s")}}
    out.update(ok=not bad, problems=bad,
               raw={k: v for k, v in (("abba", abba), ("no_drafts", plain), ("two_streams", pair)) if v})
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, indent=1) + "\n")
    for name in ("abba", "no_drafts"):
        for n, c in out.get(name, {}).get("lengths", {}).items():
            print(name, n, c["ttft"], c["equal_replies"])
    if pair and not bad:
        print("two_streams", out["two_streams"]["both_ttft_s"], {k: x["equal_to_solo"] for k, x in v.items()})
    print("PASS" if not bad else "FAIL", *bad)
    return bool(bad)


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=USAGE + "\nDefinitions. " + DEFINITIONS,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("url")
    r.add_argument("model")
    r.add_argument("--arm", required=True, help="the arm's name; it says base or head, for example base1 or pair-head")
    r.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    r.add_argument("--reps", type=int, default=3,
                   help="requests per length, up to --reps-up-to tokens; longer prompts are sent once")
    r.add_argument("--reps-up-to", type=int, default=32768)
    r.add_argument("--pairs", type=int, default=0, help="also send this many simultaneous pairs per length")
    r.add_argument("--out", required=True)
    s = sub.add_parser("report")
    s.add_argument("--abba", nargs=4, metavar="ARM")
    s.add_argument("--plain", nargs=2, metavar="ARM")
    s.add_argument("--pair", nargs=2, metavar="ARM")
    s.add_argument("--meta", required=True, help="JSON object copied into the report: builds, chip, server settings")
    s.add_argument("--out", required=True)
    a = p.parse_args()
    return run(a) if a.command == "run" else report(a)


if __name__ == "__main__":
    sys.exit(main())
