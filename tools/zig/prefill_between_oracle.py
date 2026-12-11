"""Regenerate the TENSORFOLD_PREFILL_BETWEEN frozen-main oracle on main and a candidate; print a JSON receipt."""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

EPILOG = ("Each ref is exported with git archive. The overlay (the oracle test, its rig and one build step) comes from "
          "one fixed ref and is copied over it; no scheduler file is copied. The ref's build.zig gets one line at the top "
          "of build() adding test-prefill-between-oracle, which runs the script unset and with 0 and prints each count and "
          "digest. Example: python3 -I tools/zig/prefill_between_oracle.py --overlay HEAD main HEAD")
ROOT = Path(__file__).resolve().parents[2]
OVERLAY = ("zig/src/core/lane_host_between_oracle_test.zig", "zig/src/core/lane_host_between_rig.zig", "zig/build/prefill_between_oracle.zig")
STEP = "test-prefill-between-oracle"
OPEN = "pub fn build(b: *std.Build) void {\n"
HOOK = '    @import("zig/build/prefill_between_oracle.zig").steps(b); // the oracle overlay, before shared modules are wired\n'
LINE = re.compile(r"prefill between oracle: (\S+) (\S+): events (\d+) digest (0x[0-9a-f]+) ops (\{[^}]*\})")


def git(*args):
    return subprocess.run(("git", "-C", str(ROOT)) + args, check=True, capture_output=True).stdout


def run_ref(ref, overlay, build, keep):
    commit = git("rev-parse", "--verify", ref + "^{commit}").decode().strip()
    tree = git("rev-parse", commit + "^{tree}").decode().strip()
    work = Path(tempfile.mkdtemp(prefix="prefill-between-oracle-"))
    try:
        archive = work / "tree.tar"
        archive.write_bytes(git("archive", "--format=tar", commit))
        src = work / "src"
        with tarfile.open(archive) as t:
            t.extractall(src, filter="data")
        archive.unlink()
        own = {p: (src / p).is_file() for p in OVERLAY}
        for path, data in overlay.items():
            (src / path).parent.mkdir(parents=True, exist_ok=True)
            (src / path).write_bytes(data)
        text = (src / "build.zig").read_text()
        if text.count(OPEN) != 1:
            raise SystemExit(f"{ref}: build.zig has no single `{OPEN.strip()}`")
        hooked = text.replace(OPEN, OPEN + HOOK)
        (src / "build.zig").write_text(hooked)
        env = dict(os.environ)
        env.pop("TENSORFOLD_PREFILL_BETWEEN", None)
        command = build + [STEP, "--summary", "all"]
        done = subprocess.run(command, cwd=src, env=env, capture_output=True, text=True)
        text = done.stdout + done.stderr
        lines = [{"variant": m[1], "value": m[2], "events": int(m[3]), "digest": m[4], "ops": m[5]} for m in LINE.finditer(text)]
        return {"ref": ref, "commit": commit, "tree": tree, "overlay_already_in_tree": own,
                "hooked_build_zig_sha256": hashlib.sha256(hooked.encode()).hexdigest(), "command": " ".join(shlex.quote(c) for c in command),
                "exit_code": done.returncode, "results": lines, "output_tail": text.splitlines()[-12:]}
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=EPILOG)
    parser.add_argument("refs", nargs="+", help="commits to run, main first")
    parser.add_argument("--overlay", default="HEAD", help="the ref whose oracle test, rig and build step are used")
    parser.add_argument("--zig-build", default="zig build", help="the build command, split by shell rules")
    parser.add_argument("--keep", action="store_true", help="keep the exported trees")
    args = parser.parse_args()
    oc = git("rev-parse", "--verify", args.overlay + "^{commit}").decode().strip()
    overlay = {p: git("show", f"{oc}:{p}") for p in OVERLAY}
    receipt = {"overlay_ref": args.overlay, "overlay_commit": oc,
               "overlay_sha256": {p: hashlib.sha256(d).hexdigest() for p, d in overlay.items()},
               "runs": [run_ref(r, overlay, shlex.split(args.zig_build), args.keep) for r in args.refs]}
    json.dump(receipt, sys.stdout, indent=2)
    print()
    return 0 if all(r["exit_code"] == 0 and r["results"] for r in receipt["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
