"""Run a persisted EK plan and join all owned process groups on completion or cancellation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import ek_prompts
from ek_campaign import make_manifest
from ek_diagnostics import ADMISSION, NativeLog, WIRE_MODEL, diagnostic

HERE = Path(__file__).resolve().parent


class Cancelled(Exception):
    pass


class Children:
    def __init__(self):
        self.cancelled = 0
        self.owned = []
        self.captures = {}

    def interrupt(self, signum, frame):
        self.cancelled = signal.SIGINT

    def terminate(self, signum, frame):
        self.cancelled = signal.SIGTERM

    def check(self):
        for capture in self.captures.values():
            capture.drain()
        if self.cancelled:
            raise Cancelled()

    def start(self, argv, **kw):
        self.check()
        p = subprocess.Popen(argv, start_new_session=True, **kw)
        self.owned.append(p)
        self.check()
        return p

    def capture(self, argv, path, append=False, **kw):
        p = self.start(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
        self.captures[p] = NativeLog(p.stdout, path, append)
        return p

    def wait(self, p):
        while p.poll() is None:
            self.check()
            time.sleep(.02)
        self.check()
        return p.returncode

    def stop(self, processes=None):
        selected = list(processes if processes is not None else self.owned)
        for p in selected:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 2
        for p in selected:
            try:
                p.wait(timeout=max(.001, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        for p in selected:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            capture = self.captures.pop(p, None)
            if capture:
                capture.drain(final=True)
            if p in self.owned:
                self.owned.remove(p)

    def command(self, argv, **kw):
        p = self.start(argv, **kw)
        code = self.wait(p)
        self.stop([p])
        return code


def save(out, manifest):
    temporary = out / ".campaign.json"
    temporary.write_text(json.dumps(manifest, indent=1) + "\n")
    temporary.replace(out / "campaign.json")


def startup_status(text):
    return "nofit" if any(message in text for message in ADMISSION) else "startup_failed"


def run(a, children):
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "campaign.json").exists() or (out / "rows.jsonl").exists():
        raise ValueError("use a fresh output directory")
    (out / "plan.txt").write_text(a.plan_text + "\n")
    for name in ("rows.jsonl", "servers.tsv", "index.tsv"):
        (out / name).touch()
    plan = make_manifest(a.plan_text, ek_prompts.load(a.prompts)) if a.prompts else None
    if plan is None:
        plan = dict(schema=2, status="pinning", servers=[], cells=[], intended_plan=a.plan_text)
    save(out, plan)
    expert_bytes = sum(p.stat().st_size for p in Path(a.model).glob("moe_L*.tffp6"))
    meta = dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
                binary_sha256=hashlib.sha256(Path(a.bin).read_bytes()).hexdigest(), expert_bytes=expert_bytes,
                model=WIRE_MODEL)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    for args in (["nvidia-smi", "-L"], ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"]):
        hardware = children.capture(args, out / "hardware.txt", append=True)
        children.wait(hardware)
        children.stop([hardware])
    def server_start(server):
        name, par, ctx, drafter = (server[k] for k in ("name", "parallel", "context", "requested_drafter"))
        log = out / f"{name}.log"
        args = [a.bin, "serve", a.model, "--name", WIRE_MODEL, "--host", "127.0.0.1", "--port", a.port,
                "--context", str(ctx), "--no-update-check", "--prompt-cache-gib", "2" if any(c["server"] == name and c["mode"] == "gate" for c in plan["cells"]) else "0"]
        if par != "auto":
            args += ["--parallel", str(par)]
        if drafter == "dflash2":
            args += ["--drafter", a.drafter]
        env = dict(os.environ)
        for entry in server.get("env", []):
            k, v = entry.split("=", 1)
            env[k] = str((expert_bytes + (7 << 30) - 1) >> 30) if v == "auto" else v
        p = children.capture(args, log, env=env)
        sampler = children.start(["python3", "-B", str(HERE / "ek_sample.py"), str(p.pid), str(out / f"{name}.gpu.csv")])
        server["status"] = "starting"
        save(out, plan)
        until = time.monotonic() + 1800
        status = "timeout"
        while time.monotonic() < until:
            children.check()
            if p.poll() is not None:
                status = startup_status(log.read_text(errors="replace"))
                server["exit_code"] = p.returncode
                break
            health = out / ".health"
            with health.open("w") as stream:
                children.command(["curl", "--max-time", "2", "-s", "-o", os.devnull, "-w", "%{http_code}",
                                  f"http://127.0.0.1:{a.port}/health"], stdout=stream)
            if health.read_text().strip() == "200" and p.poll() is None:
                status = "ready"
                break
            time.sleep(.1)
        children.check()
        server.update(status=status, startup_bytes=log.stat().st_size)
        with (out / "servers.tsv").open("a") as stream:
            stream.write(f"{name}\t{status}\t{server.get('exit_code')}\n")
        save(out, plan)
        return p, sampler
    try:
        if not a.prompts:
            pin = dict(name="pin", parallel="1", context=4096, requested_drafter="mtp", env=[])
            plan["servers"].append(pin)
            processes = server_start(pin)
            if pin["status"] != "ready":
                raise ValueError("pinning server did not start")
            contexts = sorted(set([4096, a.long, *map(int, a.contexts.split(","))]))
            code = children.command(["python3", "-B", str(HERE / "ek_cells.py"), "pin", "--base",
                                     f"http://127.0.0.1:{a.port}", "--contexts", ",".join(map(str, contexts)),
                                     "--generate", "256", "--out", str(out / "prompts.json")])
            children.stop(processes)
            if code:
                raise ValueError("prompt pinning failed")
            a.prompts = out / "prompts.json"
            plan = make_manifest(a.plan_text, ek_prompts.load(a.prompts))
        elif Path(a.prompts).resolve() != out / "prompts.json":
            shutil.copyfile(a.prompts, out / "prompts.json")
        (out / "prompts.sha256").write_text(hashlib.sha256((out / "prompts.json").read_bytes()).hexdigest() + "\n")
        save(out, plan)
        for server in plan["servers"]:
            processes = server_start(server)
            for cell in (c for c in plan["cells"] if c["server"] == server["name"]):
                children.check()
                if server["status"] != "ready":
                    cell.update(status="skipped", exit_code=None)
                    save(out, plan)
                    continue
                log = out / f"{server['name']}.log"
                start, at = log.stat().st_size, time.time()
                cell["status"] = "running"
                save(out, plan)
                code = children.command(["python3", "-B", str(HERE / "ek_cells.py"), cell["mode"], "--base",
                                         f"http://127.0.0.1:{a.port}", "--prompts", str(out / "prompts.json"),
                                         "--out", str(out / "rows.jsonl"), "--cell-id", cell["id"], *cell["args"]])
                cell.update(exit_code=code, status="complete" if code == 0 else "failed")
                if processes[0].poll() is not None:
                    server.update(status="runtime_failed", exit_code=processes[0].returncode)
                fields = [cell["label"], server["name"], start, log.stat().st_size, at, time.time(),
                          cell["batch"], cell["context"], cell["id"]]
                with (out / "index.tsv").open("a") as stream:
                    stream.write("\t".join(map(str, fields)) + "\n")
                save(out, plan)
            if processes[0].poll() is not None and server["status"] == "ready":
                server.update(status="runtime_failed", exit_code=processes[0].returncode)
            children.stop(processes)
        plan["status"] = "finished"
        save(out, plan)
        command = ["python3", "-B", str(HERE / "ek_parse.py"), str(out), "--expert-bytes", str(expert_bytes)]
        if a.reference:
            command += ["--reference", a.reference]
        return children.command(command)
    except Cancelled:
        plan.update(status="cancelled", signal=children.cancelled)
        (out / "summary.json").write_text(json.dumps(dict(status="incomplete", gate_passed=False, reason="cancelled")) + "\n")
        for cell in plan["cells"]:
            if cell["status"] == "running":
                cell.update(status="cancelled", exit_code=128 + children.cancelled)
        save(out, plan)
        return 128 + children.cancelled
    except Exception as exc:
        plan.update(status="failed", error=diagnostic(exc, "campaign inputs"))
        (out / "summary.json").write_text(json.dumps(dict(status="incomplete", gate_passed=False, reason=plan["error"])) + "\n")
        save(out, plan)
        print(plan["error"])
        return 1
    finally:
        children.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bin", "plan-text", "contexts", "port"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--long", type=int, required=True)
    p.add_argument("--prompts", type=Path)
    p.add_argument("--drafter")
    p.add_argument("--reference")
    a = p.parse_args()
    children = Children()
    signal.signal(signal.SIGINT, children.interrupt)
    signal.signal(signal.SIGTERM, children.terminate)
    try:
        return run(a, children)
    except Cancelled:
        return 128 + children.cancelled
    except (ValueError, OSError) as exc:
        print(diagnostic(exc, "campaign inputs"))
        return 1
    finally:
        children.stop()


if __name__ == "__main__":
    raise SystemExit(main())
