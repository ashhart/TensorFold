"""Replay the generated Qwen4 GDN chain, its one-row and its final-state prompt kernels on the host; bits must agree."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
KERNELS = ROOT / "zig/kernels/cuda"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=shutil.which("clang++") or shutil.which("g++") or "c++")
    parser.add_argument("--zig", default="zig")
    args = parser.parse_args()
    unit = subprocess.run([args.zig, "run", "zig/qwen4_gdn_source.zig"], cwd=ROOT, check=True, stdout=subprocess.PIPE,
                          text=True)
    read = lambda name: (KERNELS / name).read_text()
    parts = [read("common/reduce.cuh"), read("common/act.cuh"), read("flashnext_shape.cuh"), unit.stdout,
             read("qwen4_gdn_m1.cuh"), read("qwen4_gdn_wide.cuh")]
    text = "\n".join(re.sub(r"(?m)^#(include|pragma once).*$", "", part) for part in parts)
    fixture = Path(__file__).with_name("qwen4_gdn_replay.cpp")
    with tempfile.TemporaryDirectory(prefix="qwen4-gdn-") as directory:
        work = Path(directory)
        (work / "qwen4_gdn.inc").write_text(text)
        # The unit builds with --fmad=false, so no contraction here either.
        subprocess.run([
            args.compiler, "-std=c++20", "-O1", "-g", "-ffp-contract=off", "-Wall", "-Werror",
            "-Wno-unknown-pragmas", "-Wno-unused-function", "-Wno-unused-variable", "-Wno-deprecated-declarations",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-I", str(work), "-I", str(fixture.parent),
            str(fixture), "-o", str(work / "replay"),
        ], check=True)
        subprocess.run([str(work / "replay")], check=True)


if __name__ == "__main__":
    main()
