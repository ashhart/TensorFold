"""Replay a Lean-generated transition table against the host store and optionally Rattle."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def matrix():
    result = subprocess.run(["lean", "--run", HERE / "Slot.lean"], stdout=subprocess.PIPE,
                            encoding="utf-8", timeout=120)
    if result.returncode:
        sys.stderr.write(result.stdout)
        result.check_returncode()
    rows = [list(map(int, line.split())) for line in result.stdout.splitlines()]
    seeds = {0} | {k + offset for k in (1, 2, 3) for offset in (0, 4, 8, 20, 24)}
    if (len(rows) != len(seeds) or any(len(row) != 13 for row in rows)
            or {row[0] for row in rows} != seeds
            or any(not 0 <= x < 32 for row in rows for x in row)):
        raise ValueError("incomplete or invalid Lean transitions")
    return rows


def store(rows, tmp):
    table = tmp / "transitions.zig"
    body = "".join("    .{" + ", ".join(map(str, row)) + "},\n" for row in rows)
    table.write_text("pub const rows = [_][13]u8{\n" + body + "};\n")
    probe = subprocess.run([
        "zig", "test", "-lc", "--dep", "lanes", "--dep", "sys", "--dep", "profile",
        "--dep", "transitions", "-Mroot=zig/src/core/cache_proof_test.zig",
        "--dep", "sys", "--dep", "profile", "-Mlanes=zig/src/core/lanes/lanes.zig",
        "--dep", "sys", "-Mprofile=zig/src/core/profile.zig", "-Msys=zig/src/platform/sys.zig",
        f"-Mtransitions={table}", "--test-filter", "Lean cache transitions:",
    ], cwd=ROOT, timeout=300, stderr=subprocess.STDOUT, stdout=subprocess.PIPE, encoding="utf-8")
    sys.stderr.write(probe.stdout)
    probe.check_returncode()
    if "Lean cache transitions: one retained prefix...OK" not in probe.stdout:
        raise RuntimeError("Zig did not run the transition test")


def emit(rows, dest):
    source = (HERE / "slot.rt").read_text() + "\nfn main() -> u8 {\n"
    for seed, *targets in rows:
        packed = sum(value << (5 * i) for i, value in enumerate(targets))
        source += f"    if row({seed}) != {packed}u64 {{ return {seed + 1}; }}\n"
    with dest.open("x", encoding="utf-8", newline="\n") as out:
        out.write(source + "    0\n}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", type=Path, help="also write a standalone Rattle cross-check to a new file")
    args = parser.parse_args()
    values = matrix()
    with tempfile.TemporaryDirectory() as work:
        store(values, Path(work))
    if args.emit:
        emit(values, args.emit)
    print("PASS 16 states x 12 events against the prompt store")
