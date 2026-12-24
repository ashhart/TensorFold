"""Replay the shipped int8_gs64 CUDA decode, split-K and Tensor Core bodies on the host under ASan and UBSan."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

KERNELS = Path(__file__).resolve().parents[2] / "zig/kernels/cuda"
SOURCES = ("common/reduce.cuh", "utq_int8_gs64.cuh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=None)
    args = parser.parse_args()
    compiler = args.compiler or next((c for c in ("clang++", "g++") if shutil.which(c)), "clang++")
    # The fixture stands in for the SDK and Tensor Core headers; kernel text is otherwise unchanged.
    text = "\n".join(re.sub(r"(?m)^#(include|pragma once).*$", "", (KERNELS / s).read_text()) for s in SOURCES)
    fixture = Path(__file__).with_name("utq_gs64_replay.cpp")
    with tempfile.TemporaryDirectory(prefix="utq-gs64-") as directory:
        work = Path(directory)
        (work / "utq_gs64.inc").write_text(text)
        subprocess.run([
            compiler, "-std=c++20", "-O1", "-g", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
            "-Wno-unknown-pragmas", "-Wno-unused-function", "-Wno-unused-variable",
            "-Wno-deprecated-declarations",
            "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-I", str(work),
            "-I", str(fixture.parent), str(fixture), "-o", str(work / "replay"),
        ], check=True)
        subprocess.run([str(work / "replay")], check=True)


if __name__ == "__main__":
    main()
