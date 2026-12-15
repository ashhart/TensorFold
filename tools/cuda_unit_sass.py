#!/usr/bin/env python3
"""Compare the SASS of CUDA units between two source trees, function by function.

Each unit (an image of zig/build's catalog) is compiled at both trees as zig/build/cuda_fatbin.zig
compiles it (torch_flags, the image's own flags, only the SMs in its [min_sm, max_sm] range, sm_<n>a for an
arch-specific image from its arch_specific_min_sm (sm_120) on, -Wno-deprecated-gpu-targets with sm_70; the
rules of tools/zig/cuda_sass_identity.py), disassembled with cuobjdump,
and each (arch, function)'s instructions are hashed without addresses. A unit the build embeds as
an empty image for the listed SMs (none in its range) is not compiled and has no functions. Exit 0 only when every
function on both sides is identical, none is only at the base, and the functions only at the
head are exactly the --new names (on every SM).

tools/zig/cuda_sass_compare.py is the identity gate: it qualifies a change only when no function
is changed, added or removed. This tool is for a change that adds named kernels to a unit and
must leave every existing function's instructions as they were.

    python3 tools/cuda_unit_sass.py --base ../main --head . --unit qwen35_kv8 --unit qwen35 \
        --new tf_q35_attn_rows8_w2_whole --nvcc /opt/cuda/bin/nvcc
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "zig"))
import cuda_sass_identity as sid  # noqa: E402

SMS = "80,86,110,120,121"
_ADDR = re.compile(r"/\*[0-9a-f]{4,}\*/")


def parse_sass(text: str) -> dict[tuple[str, str], str]:
    """(arch, function) -> sha256 of the function's instruction lines, addresses and encodings dropped."""
    out: dict[tuple[str, str], str] = {}
    arch, cur, buf = None, None, []

    def flush() -> None:
        if cur is not None:
            out[cur] = hashlib.sha256("".join(buf).encode()).hexdigest()

    for line in text.splitlines():
        m = re.match(r"\s*arch = (sm_\w+)", line)
        if m:
            arch = m.group(1)
            continue
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            flush()
            cur, buf = (arch or "?", m.group(1)), []
            continue
        if cur is not None and _ADDR.match(line.strip()):
            buf.append(" ".join(re.sub(r"/\*.*?\*/", "", line).split()) + "\n")
    flush()
    return out


def compare(base: dict, head: dict, new: list[str]) -> tuple[bool, list[str]]:
    """Whether head equals base up to the expected new functions, and a report."""
    both = sorted(set(base) & set(head))
    differ = [k for k in both if base[k] != head[k]]
    only_base = sorted(set(base) - set(head))
    only_head = sorted(set(head) - set(base))
    archs = sorted({a for a, _ in base} | {a for a, _ in head})

    def named(fn: str, n: str) -> bool:  # a function or a "unit:function" key
        return fn == n or fn.endswith(":" + n)

    unexpected = [k for k in only_head if not any(named(k[1], n) for n in new)]
    missing = [(a, n) for n in new for a in archs if not any(k[0] == a and named(k[1], n) for k in head)]
    lines = [f"functions: base {len(base)}, head {len(head)}, on both {len(both)}, identical {len(both) - len(differ)}, "
             f"differ {len(differ)}, only base {len(only_base)}, only head {len(only_head)}"]
    lines += [f"  DIFFER {a} {f}" for a, f in differ]
    lines += [f"  ONLY BASE {a} {f}" for a, f in only_base]
    lines += [f"  NEW {a} {f}" for a, f in only_head if (a, f) not in unexpected]
    lines += [f"  UNEXPECTED NEW {a} {f}" for a, f in unexpected]
    lines += [f"  MISSING NEW {a} {f}" for a, f in missing]
    ok = bool(both) and not differ and not only_base and not unexpected and not missing
    return ok, lines


def command(tree: str, unit: str, nvcc: str, sms: str, fatbin: str, ccbin: str | None) -> list[str] | None:
    """nvcc's line for the image `unit`, as cuda_sass_identity.build runs it (without its nice and setarch).

    None when no listed SM is in the image's [min_sm, max_sm] range: the build then embeds an inert empty image.
    """
    torch, images = sid.catalog(Path(tree))
    if unit not in images:
        raise SystemExit(f"{unit} is not an image of {tree}'s zig/build catalog")
    img = images[unit]
    try:
        gens = sid.gencodes(img, sms.split(","))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if not gens:
        return None
    host = ["-ccbin", ccbin] if ccbin else []
    return [nvcc, *host, "-fatbin", *sid.warnings(img, sms.split(",")), *torch, *img.flags,
            f"-I{tree}/zig/kernels/cuda", *gens, "-o", fatbin, f"{tree}/zig/kernels/cuda/{img.unit}.cu"]


def dump(tree: str, unit: str, nvcc: str, sms: str, out: str, ccbin: str | None) -> str:
    fatbin = out + ".fatbin"
    cmd = command(tree, unit, nvcc, sms, fatbin, ccbin)
    if cmd is None:
        sys.stderr.write(f"{tree} {unit}: no SM of {sms} is in its range; the build embeds an empty image\n")
        with open(out + ".sass", "w") as f:
            f.write("")
        return ""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit(f"nvcc failed on {tree} {unit}")
    cuobjdump = os.path.join(os.path.dirname(nvcc), "cuobjdump")
    sass = subprocess.run([cuobjdump, "-sass", fatbin], check=True, capture_output=True, text=True).stdout
    with open(out + ".sass", "w") as f:
        f.write(sass)
    return sass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the base tree (a checkout of main)")
    ap.add_argument("--head", required=True, help="the head tree")
    ap.add_argument("--unit", action="append", required=True, help="an image name of the zig/build catalog, repeatable")
    ap.add_argument("--new", action="append", default=[], help="a function expected only at the head, repeatable")
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--ccbin", help="host compiler for nvcc")
    ap.add_argument("--sm", default=SMS, help=f"comma-separated SMs (default {SMS})")
    ap.add_argument("--out", default="sass-compare", help="directory for the fatbins and SASS dumps")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    base: dict = {}
    head: dict = {}
    for unit in a.unit:
        for side, tree, into in (("base", a.base, base), ("head", a.head, head)):
            sass = dump(tree, unit, a.nvcc, a.sm, os.path.join(a.out, f"{unit}-{side}"), a.ccbin)
            into.update({(arch, f"{unit}:{fn}"): h for (arch, fn), h in parse_sass(sass).items()})
    ok, lines = compare(base, head, a.new)
    print("\n".join(lines))
    print("SASS IDENTICAL" if ok else "SASS DIFFERS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
