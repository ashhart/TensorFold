#!/usr/bin/env python3
"""Replay the production CUDA router's warp body on the host without a GPU."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


def function(source, name):
    start = source.index(name + "(")
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zig", default="zig")
    parser.add_argument("--optimize", choices=("Debug", "ReleaseSafe"), default="Debug")
    parser.add_argument("--source", type=Path, default=Path("zig/kernels/cuda/gemma4_moe.cu"))
    args = parser.parse_args()
    source = args.source.read_text()
    body = function(source, "tf_gemma4_router_topk")
    arrays = re.findall(r"\b\w+\s+\w+\s*\[\s*\d+\s*\][^;{}]*;", body)
    assert arrays == ["float v[4], ex[4], p[4];"], arrays
    guard = "    if (sel_id < 0 || sel_id >= E) sel_id = lane;\n"
    original = body.replace(guard, "")
    assert body.count(guard) <= 1
    spy = "const Scale& per_expert_scale"
    parameter = "const __nv_bfloat16* __restrict__ per_expert_scale"
    generated = "namespace tf_gemma4_moe { bool " + function(source, "beats") + " }\n"
    for name, text in (("original", original), ("candidate", body)):
        generated += "void " + text.replace("tf_gemma4_router_topk", name).replace(parameter, spy) + "\n"
    fixture = Path(__file__).with_name("gemma4_router_replay.cpp")
    with tempfile.TemporaryDirectory(prefix="gemma4-router-") as directory:
        work = Path(directory)
        (work / "router.inc").write_text(generated)
        executable = work / "replay"
        subprocess.run([
            args.zig, "cc", "-x", "c++", "-std=c++17", "-pthread", "-ffp-contract=off",
            "-fno-fast-math", "-fno-exceptions", "-fno-rtti",
            "-O0" if args.optimize == "Debug" else "-O2", "-UNDEBUG",
            "-I", str(work), str(fixture), "-o", str(executable),
        ], check=True, env=os.environ.copy())
        subprocess.run([str(executable)], check=True)
    print("PASS: original per-thread arrays unchanged: v[4], ex[4], p[4]")


if __name__ == "__main__":
    main()
