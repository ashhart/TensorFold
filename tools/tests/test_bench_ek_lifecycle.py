"""F1 and F4: mocked campaign failures and signals, without a socket or GPU."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from ek_fixture import BOXQ, ek_prompts

STUB = '''#!{python}
import json, os, signal, subprocess, sys, time
from pathlib import Path
root = Path(os.environ["EK_STUB_ROOT"])
name = Path(sys.argv[0]).name
args = sys.argv[1:]
def mark(text):
    with (root / "events").open("a") as f: f.write(text + "\\n")
def hold(stage):
    mark(stage + " " + str(os.getpid()))
    while True: time.sleep(.02)
if name == "python3":
    if args[0] == "-B": args.pop(0)
    script = Path(args.pop(0)).name
    if script == "ek_run.py": os.execv(sys.executable, [sys.executable, str(Path(os.environ["EK_BOXQ"]) / script), *args])
    if script == "ek_sample.py": hold("sampler")
    if script == "ek_cells.py":
        if args[0] == "pin":
            (root / "pin-args.json").write_text(json.dumps(args))
            Path(args[args.index("--out") + 1]).write_text((root / "prompts.json").read_text())
        elif os.environ["EK_STAGE"] == "client": hold("client")
        sys.exit(0)
    if script == "ek_parse.py":
        if os.environ["EK_STAGE"] == "parse": hold("parse")
        sys.exit(1)
if name == "server":
    mark("server " + str(os.getpid()))
    if os.environ["EK_STAGE"] == "invalid": print("unknown option --bad", flush=True); sys.exit(2)
    if os.environ["EK_STAGE"] == "nofit":
        print("fixed --parallel exceeds the CUDA memory budget", flush=True); sys.exit(1)
    hold("startup")
if name == "curl":
    print("000" if os.environ["EK_STAGE"] in ("startup", "invalid", "nofit") else "200")
if name == "nvidia-smi":
    if "dmon" in args: time.sleep(.1); print("# gpu fb rxpci txpci\\n0 10 0 0")
    else: print("stub")
'''


@unittest.skipUnless(os.name == "posix", "the CUDA campaign supervisor requires POSIX process groups")
class Lifecycle(unittest.TestCase):
    def fixture(self, tmp, stage):
        root = Path(tmp)
        for name in ["python3", "server", "curl", "nvidia-smi"]:
            p = root / name
            p.write_text(STUB.format(python=sys.executable))
            p.chmod(0o755)
        prompts = {f"{kind}-{ctx}": dict(ids=[1, 2], sha256=ek_prompts.digest([1, 2]))
                   for kind in ["json", "code", "prose", "recall"] for ctx in [4096, 32768]}
        prompts.update(tool=dict(ids=[1, 2], sha256=ek_prompts.digest([1, 2])),
                       **{"admit-16384": dict(ids=[1, 2], sha256=ek_prompts.digest([1, 2]))})
        (root / "prompts.json").write_text(json.dumps(dict(schema=1, generate=6, prompts=prompts)))
        (root / "reference.jsonl").write_text("")
        env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"], EK_STUB_ROOT=str(root),
                   EK_BOXQ=str(BOXQ), EK_STAGE=stage, EK_HEAD="0123456789abcdef0123456789abcdef01234567")
        command = ["bash", str(BOXQ / "ek_matrix.sh"), "--model", str(root), "--bin", str(root / "server"),
                   "--out", str(root / "out"), "--batches", "1", "--contexts", "4096", "--long", "4096",
                   "--reference", str(root / "reference.jsonl"), "--prompts", str(root / "prompts.json")]
        return root, env, command

    def wait_marker(self, root, marker, proc):
        until = time.monotonic() + 12
        while time.monotonic() < until:
            text = (root / "events").read_text() if (root / "events").exists() else ""
            if any(l.startswith(marker + " ") for l in text.splitlines()): return text
            if proc.poll() is not None: self.fail("campaign exited before " + marker)
            time.sleep(.02)
        self.fail("no marker: " + marker)

    def test_signals_end_campaign_and_join_children(self):
        for stage in ["startup", "client", "parse"]:
            for sig in [signal.SIGINT, signal.SIGTERM]:
                with self.subTest(stage=stage, signal=sig), tempfile.TemporaryDirectory() as tmp:
                    root, env, command = self.fixture(tmp, stage)
                    proc = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                            start_new_session=True)
                    try:
                        before = self.wait_marker(root, stage, proc)
                        server_count = before.count("server ")
                        os.kill(proc.pid, sig)
                        try: code = proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            self.fail("signal did not end campaign")
                        self.assertEqual(code, 128 + sig)
                        manifest = json.loads((root / "out" / "campaign.json").read_text())
                        self.assertEqual(manifest["status"], "cancelled")
                        time.sleep(.1)
                        events = (root / "events").read_text()
                        self.assertEqual(events.count("server "), server_count)
                        for event in events.splitlines():
                            pid = int(event.split()[1])
                            with self.assertRaises(ProcessLookupError): os.kill(pid, 0)
                    finally:
                        try: os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                        proc.wait()
                        if (root / "events").exists():
                            for event in (root / "events").read_text().splitlines():
                                try: os.kill(int(event.split()[1]), signal.SIGKILL)
                                except ProcessLookupError: pass

    def test_invalid_option_is_not_nofit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env, command = self.fixture(tmp, "invalid")
            proc = subprocess.run(command, env=env, capture_output=True, timeout=20)
            self.assertNotEqual(proc.returncode, 0)
            text = (root / "out" / "servers.tsv").read_text()
            self.assertNotIn("\tnofit\t", text)
            self.assertIn("\tstartup_failed\t", text)

    def test_memory_admission_nofit_remains_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env, command = self.fixture(tmp, "nofit")
            proc = subprocess.run(command, env=env, capture_output=True, timeout=20)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("\tnofit\t", (root / "out" / "servers.tsv").read_text())
            manifest = json.loads((root / "out" / "campaign.json").read_text())
            self.assertTrue(all(s["status"] == "nofit" for s in manifest["servers"]))
            self.assertTrue(all(c["status"] == "skipped" for c in manifest["cells"]))

    def test_selected_long_context_is_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, env, command = self.fixture(tmp, "pin")
            command = command[:command.index("--prompts")]
            command[command.index("--long") + 1] = "32768"
            proc = subprocess.run(command, env=env, capture_output=True, timeout=20)
            args = json.loads((root / "pin-args.json").read_text())
            self.assertIn("32768", args[args.index("--contexts") + 1].split(","))
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
