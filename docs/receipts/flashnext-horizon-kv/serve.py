"""Serve a checkpoint with main and with this change, compare the token ids, then break the --horizon-kv folder."""
import argparse
import errno
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

TOOLS = Path(__file__).resolve().parents[3] / "tools"
WINDOW = 12288
SERVE = ["--backend", "mlx", "--host", "127.0.0.1", "--name", "local-model", "--parallel", "2", "--no-update-check"]
KEEP_STATES = {"TENSORFOLD_MEMORY_PRESSURE": "0"}  # else a Mac short of memory saves no prompt, so none is restored
COUNT = "Count from 1 to 400, one number per line, digits only."
failed = []


def check(what, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {what}" + (f": {detail}" if detail != "" else ""), flush=True)
    failed.extend([] if ok else [what])


def shelves(count, question):
    """About 25 tokens a line: 520 lines pass the window, 478 stop some 70 tokens short of it."""
    line = "Shelf {}: box {} holds {} blue and {} red parts.\n"
    return "".join(line.format(i, i * 7919 % 9973, i * 31 % 97, i * 57 % 89) for i in range(count)) + "\n" + question


class Server:
    def __init__(self, args, binary, name, *flags, context="16384", cache="0.8"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url, self.log = f"http://127.0.0.1:{port}", args.output / f"{name}.log"
        self.prompt_tokens = self.waited = None  # of the last request
        self.draw = dict(temperature=0)
        with open(self.log, "w") as out:
            size = ["--context", context, "--prompt-cache-gib", cache]
            size += [] if args.table_in_memory else ["--ple-on-ssd"]
            self.process = subprocess.Popen([binary, "serve", args.model, *SERVE, *size, "--port", str(port), *flags],
                                            stdout=out, stderr=out, env=dict(os.environ, **KEEP_STATES))

    def __enter__(self):
        while self.process.poll() is None:
            try:
                self.health()
                return self
            except OSError:
                time.sleep(0.5)
        raise SystemExit(f"the server ended with {self.process.returncode}:\n{self.log.read_text()[-2000:]}")

    def __exit__(self, *_):
        self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def health(self):
        return json.load(urllib.request.urlopen(self.url + "/health", timeout=10))

    def said(self, words):
        return len(re.findall(words, self.log.read_text()))

    def ask(self, text, tokens, started=None):
        """The reply's token hash and its tokens from the cache, or its error; `started` is set after 20 pieces."""
        messages = text if isinstance(text, list) else [dict(role="user", content=text)]
        body = dict(model="local-model", messages=messages, max_tokens=tokens, **self.draw,
                    ignore_eos=True, stream=True, stream_options=dict(include_usage=True),
                    chat_template_kwargs=dict(enable_thinking=False))
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        pieces, sha, cached, began = 0, "no token hash", None, time.time()
        try:
            for line in urllib.request.urlopen(request, timeout=600):
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                if "error" in event:
                    return "error: " + str(event["error"].get("message")), None
                sha = (event.get("tensorfold") or {}).get("token_sha256", sha)
                usage = event.get("usage") or {}
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", cached)
                self.prompt_tokens = usage.get("prompt_tokens", self.prompt_tokens)
                wrote = any((c.get("delta") or {}).get("content") for c in event.get("choices") or [])
                if wrote and not pieces:
                    self.waited = round(time.time() - began, 1)
                pieces += wrote
                if started and pieces >= 20:
                    started.set()
            return sha, cached
        except OSError as e:
            return f"error: {e}", None
        finally:
            if started:
                started.set()

    def beside(self, first, second):
        """Both replies, the second asked for once the first is being written, and whether the first ended last."""
        started, out = threading.Event(), {}
        a = threading.Thread(target=lambda: out.update(first=self.ask(*first, started)))
        a.start()
        started.wait()
        out["second"] = self.ask(*second)
        outlasted = a.is_alive()
        a.join()
        return out["first"], out["second"], outlasted


def bench(server, name, tool, *args):
    out = server.log.with_name(f"{name}.json")
    command = [sys.executable, TOOLS / tool, server.url, "local-model", *args, "--output", out]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def tokens(args):
    """Every reply's token ids: long prompts read fresh, restored and in shared rounds, then short ones."""
    greedy, prompts, ids = ("--temperatures", "0"), args.output / "prompts.json", args.output / "ids.json"
    draw = random.Random(12117)
    ids.write_text(json.dumps([draw.randrange(1000, 100000) for _ in range(WINDOW + 1024)]))
    prompts.write_text(json.dumps([
        dict(name="past the window", kind="chat", prompt=shelves(520, "Repeat the last ten lines.")),
        dict(name="spills in mid-reply", kind="chat", prompt=shelves(478, "Write every line again, oldest first."))]))
    seen, runs = {}, (("main", args.main, []), ("off", args.head, []), ("on", args.head, horizon(args.folder)))
    for arm, binary, flags in runs:
        with Server(args, binary, arm, *flags) as server:
            cold = bench(server, f"{arm}-cold", "bench_cache.py", "--prompt-file", ids, "--require-cold",
                         "--repeats", "1", "--streams", "1")["rows"]  # ids without a chat are read again each time
            long = bench(server, f"{arm}-long", "bench_concurrent.py", "--prompts", prompts, "--levels", "1,2",
                         "--tokens", "160", "--reps", "2", "--alone", "--serial", *greedy)
            short = bench(server, f"{arm}-short", "bench_openai.py", "--tokens", "128", "--reps", "3", *greedy)
            peak = subprocess.run(["footprint", "-p", str(server.process.pid)], capture_output=True, text=True).stdout
            peak = re.search(r"phys_footprint_peak: (.+)", peak)
            memory = dict(server.health()["memory"], phys_footprint_peak=peak and peak[1])
            names = os.listdir(args.folder)
        rows = {(f"{row['phase']} request {n + 1}", "random ids"): row for n, row in enumerate(cold)}
        for cell in long["cells"]:
            for turn, rep in enumerate(cell["reps"]):
                for i, pair in enumerate(rep["comparisons"]):
                    rows["alone", i], rows["alone, no drafts", i] = pair["alone"], pair["serial"]
                    rows[f"{cell['streams']} at once, turn {turn + 1}", i] = pair["concurrent"]
        for row in short:
            for turn, one in enumerate(row["evidence"]):
                rows[f"short, turn {turn + 1}", row["prompt"]] = one
        speed = dict({f"{c['streams']} at once": c["per_stream_tps"] for c in long["cells"]},
                     **{r["prompt"]: round(r["decode_tps_median"], 1) for r in short})
        ttft = [round(r["ttft_s"], 1) for r in cold]
        print(json.dumps(dict(arm=arm, cold_ttft_s=ttft, decode_tps=speed, memory=memory)), flush=True)
        whole = [r["complete"] and bool(r["token_sha256"]) for r in rows.values()]
        check(f"{arm}: every reply is complete", all(whole), len(whole))
        restored = [r["cached_tokens"] for r in rows.values() if r["cached_tokens"]]
        check(f"{arm}: replies resume from the prompt cache", max(restored, default=0) > WINDOW, len(restored))
        pair = long["cells"][-1]["alone"]
        check(f"{arm}: two at once equal each alone", pair["equal"] == 4 and not pair["unequal"], pair)
        drafts = {c["streams"]: sum(e["speculative"]["accepted"] for rep in c["reps"] for e in rep["evidence"])
                  for c in long["cells"]}  # without the flag a lone reply runs in rounds that draft nothing
        plain = {i: row["token_sha256"] for (what, i), row in rows.items() if what == "alone, no drafts"}
        same = [row["token_sha256"] == plain[i] for (_, i), row in rows.items() if i in plain]
        check(f'{arm}: replies with drafts equal those with "draft": false', all(same) and len(same) > len(plain)
              and drafts[2] > 0 and (drafts[1] > 0 or not flags),
              f"{drafts[1]} drafted tokens accepted alone, {drafts[2]} with two at once")
        if flags:
            check("no file of the running server has a name", not names, names or "")
            prompt, reply = (rows["alone", 1][k] for k in ("prompt_tokens", "tokens"))
            check("a prompt ends inside the window and its reply passes it", prompt < WINDOW < prompt + reply, prompt)
        seen[arm] = rows
    for key, row in seen["main"].items():
        arms = [row, seen["off"][key], seen["on"][key]]
        check(f"{key[0]}, {key[1]}", len({r["token_sha256"] for r in arms}) == 1,
              f"{row['token_sha256'][:16]}, tokens from the prompt cache {[r['cached_tokens'] for r in arms]}")


def horizon(folder):
    return ["--horizon-kv", str(folder), "--horizon-window", str(WINDOW)]


def long(args):
    """The default window in a context of 262,144 tokens: a chat read fresh, restored and beside a short one."""
    chat, short, seen = (shelves(9800, "Write every line again, oldest first."), 256), (COUNT, 128), {}
    for arm, binary, flags in (("main", args.main, []), ("on", args.head, ["--horizon-kv", str(args.folder)])):
        with Server(args, binary, f"{arm}-262144", *flags, context="262144", cache="4") as server:
            fresh, waited = server.ask(*chat), [server.waited]
            again, size = server.ask(*chat), server.prompt_tokens
            waited.append(server.waited)
            both = server.beside(chat, short)
            memory = server.health()["memory"]
        print(json.dumps(dict(arm=arm, prompt_tokens=size, ttft_s=waited, memory=memory)), flush=True)
        check(f"{arm}: restored equals fresh", again[0] == fresh[0] and fresh[1] == 0 < again[1], (fresh, again))
        check(f"{arm}: beside a short chat equals alone", both[0][0] == fresh[0], both[0])
        seen[arm] = fresh[0], both[1][0]
    check("the same token ids with the flag as on main", seen["main"] == seen["on"], seen["on"])


def sampled(args):
    """Replies drawn with a fixed seed: fresh, asked again, a next turn, a fork of another chat and two at once."""
    story, pair = "Write a story about the people who packed these boxes.", ("past the window", "spills in mid-reply")
    chats = {name: [dict(role="user", content=shelves(n, story))] for name, n in zip(pair, (520, 478))}
    chats["next turn"] = chats[pair[0]] + [dict(role="assistant", content="There were seven of them."),
                                           dict(role="user", content="Write about the oldest one.")]
    chats["fork"] = shelves(520, "Write a poem about the red parts.")
    chats["short"] = "Write a story about a lighthouse."
    seen, runs = {}, (("main", args.main, []), ("off", args.head, []), ("on", args.head, horizon(args.folder)))
    for arm, binary, flags in runs:
        with Server(args, binary, f"{arm}-sampled", *flags, cache="4") as server:
            server.draw = dict(temperature=0.8, top_p=0.95, seed=12117)
            first, again = ({name: server.ask(chat, 200) for name, chat in chats.items()} for _ in range(2))
            both = server.beside(*((chats[name], 200) for name in pair))[:2]
            server.draw["seed"] += 1
            other = server.ask(chats["short"], 200)
        shas = [sha for sha, _ in (*first.values(), *again.values(), *both, other)]
        check(f"{arm}: every reply has a token hash", all(re.fullmatch("[0-9a-f]{64}", sha) for sha in shas), len(shas))
        check(f"{arm}: asked again, the same replies", shas[:len(chats)] == shas[len(chats):2 * len(chats)])
        check(f"{arm}: two at once equal each alone", [sha for sha, _ in both] == [first[name][0] for name in pair])
        check(f"{arm}: another seed draws another reply", other[0] != first["short"][0])
        seen[arm] = first, again
    for name in chats:
        rows = [turn[name] for turns in seen.values() for turn in turns]
        check(f"drawn, {name}", len({sha for sha, _ in rows}) == 1,
              f"{rows[0][0][:16]}, tokens from the prompt cache {[cached for _, cached in rows]}")


def refused(args, name, folder, words):
    server = Server(args, args.head, name.replace(" ", "-"), *horizon(folder))
    try:
        code = server.process.wait(60)
    except subprocess.TimeoutExpired:
        code = None
        server.process.kill()
        server.process.wait()
    check(f"{name}: the start is refused", code not in (0, None) and server.said(words) > 0, f"exit {code}")


def names(args):
    """Names that can't be deleted, a killed server, what the next start deletes and the folders a start refuses."""
    folder, text = args.folder, (shelves(520, "Repeat the first ten lines."), 96)
    with Server(args, args.head, "names", *horizon(folder)) as server:
        fresh, restored = server.ask(*text), server.ask(*text)
        check("fresh and restored replies agree", fresh[0] == restored[0] and restored[1] > 0, (fresh, restored))
        subprocess.run(["chflags", "uappnd", folder], check=True)
        try:
            again = server.ask(*text)
        finally:
            subprocess.run(["chflags", "nouappnd", folder], check=True)
        left = {p.name: p.stat().st_size for p in folder.iterdir()}
        check("names can't be deleted: the prompt is read again, same reply", again == (fresh[0], 0), again)
        check("the files that keep a name are empty and logged",
              left and not any(left.values()) and server.said("could not be deleted") == len(left), len(left))
        started = threading.Event()
        request = shelves(478, "Write every line again."), 400, started
        killed = threading.Thread(target=server.ask, args=request)
        killed.start()
        started.wait()
        held = subprocess.run(["lsof", "-a", "-p", str(server.process.pid), "+L1"], capture_output=True, text=True)
        held = sum("/horizon-" in line for line in held.stdout.splitlines())
        server.process.kill()
        server.process.wait()
        killed.join()
        same = set(os.listdir(folder)) == set(left)
        check("killed with files open: no new name", held and same, f"{held} open files")
        others = {f"horizon-{server.process.pid}-99999.kv": "a server's name on another's file", "notes.txt": "notes"}
        for name, words in others.items():
            (folder / name).write_text(words)
    with Server(args, args.head, "swept", *horizon(folder)) as server:
        check("the next start deletes and logs the files that kept a name", not set(left) & set(os.listdir(folder))
              and server.said("left by a server that is gone") == len(left), len(left))
        warned = server.said(r"99999\.kv stays in the folder"), server.said("stays in the folder")
        check("and leaves every other file as it was, with a warning for the one that has a server's name",
              {p.name: p.read_text() for p in folder.iterdir()} == others and warned == (1, 1))
        check("and serves the same reply", server.ask(*text)[0] == fresh[0])
    for name in others:
        (folder / name).unlink()
    link = args.output / "link"
    link.symlink_to(folder)
    refused(args, "a link in the folder's place", link, "is missing or is a link")
    link.unlink()
    folder.chmod(0o770)
    refused(args, "others may write in the folder", folder, "others may write in it")
    folder.chmod(0o700)
    subprocess.run(["chflags", "uappnd", folder], check=True)
    refused(args, "names can't be deleted", folder, "a file this server made in the folder kept a name")
    subprocess.run(["chflags", "nouappnd", folder], check=True)
    left = list(folder.iterdir())
    check("the refused start leaves one empty file", [p.stat().st_size for p in left] == [0])
    for p in left:
        p.unlink()


def room(volume):
    return os.statvfs(volume).f_bavail * os.statvfs(volume).f_frsize >> 20


def fill(path):
    """Takes all the room of the volume, five times a second apart: APFS gives freed room back late."""
    with open(path, "wb", buffering=0) as f:
        for _ in range(5):
            try:
                while True:
                    f.write(b"\1" * (1 << 20))
            except OSError as e:
                if e.errno != errno.ENOSPC:
                    raise
            time.sleep(1)


def full(args):
    """A small APFS volume fills while two conversations are served."""
    image, volume = args.output / "small.dmg", Path(tempfile.mkdtemp())
    subprocess.run(["hdiutil", "create", "-quiet", "-size", "600m", "-fs", "APFS", image], check=True)
    subprocess.run(["hdiutil", "attach", "-quiet", "-nobrowse", "-mountpoint", volume, image], check=True)
    try:
        folder, filler = volume / "kv", volume / "filler"
        folder.mkdir(mode=0o700)
        long, short = (shelves(478, "Write every line again, oldest first."), 160), (COUNT, 1500)
        with Server(args, args.head, "full", *horizon(folder)) as server:
            want = server.ask(*long)[0], server.ask(*short)[0]
            fill(filler)
            more = shelves(478, "Write every line again, newest first."), 160
            other, ended, outlasted = server.beside(short, more)
            check("full volume: the reply that needs room ends", "HorizonWrite" in ended[0], ended[0])
            check("full volume: the reply beside it goes on after that", outlasted)
            check("full volume: and is the same as alone", other[0] == want[1], other[0][:16])
            filler.unlink()
            for _ in range(60):
                time.sleep(0 if room(volume) > 400 else 1)
            check("with room again: the same reply as before", server.ask(*long)[0] == want[0], want[0][:16])
    finally:
        subprocess.run(["hdiutil", "detach", "-quiet", "-force", volume], check=True)
        image.unlink()
        volume.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("tokens", "sampled", "long", "names", "full"))
    parser.add_argument("main", type=Path, help="main's tensorfold-native")
    parser.add_argument("head", type=Path, help="this change's tensorfold-native")
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="a folder on an APFS volume for logs and results")
    parser.add_argument("--table-in-memory", action="store_true", help="serve without --ple-on-ssd")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.folder = args.output.resolve() / "kv"
    args.folder.mkdir(mode=0o700, exist_ok=True)
    dict(tokens=tokens, sampled=sampled, long=long, names=names, full=full)[args.part](args)
    print(f"{'FAIL' if failed else 'PASS'}: {len(failed)} failed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
