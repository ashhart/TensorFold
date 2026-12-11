"""Offline compiler-glue controls and Metal manifest compilation; no GPU is opened."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time


def output_path(command: list[str]) -> str | None:
    """The path a compiler command writes to: the argument after -o, or the rest of a -oPATH argument."""
    for i, arg in enumerate(command):
        if arg == "-o":
            return command[i + 1] if i + 1 < len(command) else ""
        if arg.startswith("-o") and len(arg) > 2:
            return arg[2:]
    return None


def reached(source: str, output: str) -> bool:
    """Whether the output holds an error located in the planted file: name:LINE (clang, metal) or name(LINE) (nvcc)."""
    located = re.compile(re.escape(Path(source).name) + r"(?::\d+|\(\d+\))[^\n]*\berror\b")
    return located.search(output) is not None


def expect_failure(source: str, target: str, command: list[str]) -> int:
    """A planted bad kernel must be rejected by the compiler itself; any setup failure fails the control."""
    out = output_path(command)
    if out is not None and (not out or not Path(out).parent.is_dir()):
        print(f"FAIL planted control setup: no output directory for {out!r}: {source} target {target}",
              file=sys.stderr)
        return 1
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        print(f"FAIL compiler for planted control {source} target {target}: {error}", file=sys.stderr)
        return 1
    output = done.stdout + done.stderr
    if output:
        print(output, end="" if output.endswith("\n") else "\n", file=sys.stderr)
    if done.returncode == 0:
        print(f"FAIL planted control was accepted: {source} target {target}", file=sys.stderr)
        return 1
    if done.returncode < 0:
        print(f"FAIL compiler ended by signal {-done.returncode} on planted control {source} target {target}",
              file=sys.stderr)
        return 1
    if not reached(source, output):
        print(f"FAIL compiler exited {done.returncode} with no error in the planted source: {source} target {target}",
              file=sys.stderr)
        return 1
    print(f"PASS planted control rejected: {source} target {target}")
    return 0


def metal_flags(language: int, math_mode: str, math_functions: str) -> list[str]:
    """The manifest's MTLCompileOptions as offline metal(1) arguments."""
    return [
        f"-std=metal{language >> 16}.{language & 0xffff}",
        f"-fmetal-math-mode={math_mode}",
        f"-fmetal-math-fp32-functions={math_functions}",
    ]


def compile_metal(target: str, directory: Path) -> int:
    """Compile every emitted runtime library for one Apple target with its recorded options."""
    started = time.monotonic()
    rows = (directory / "manifest.tsv").read_text(encoding="utf-8").splitlines()
    if not rows:
        print(f"FAIL Metal runtime source manifest is empty for {target}", file=sys.stderr)
        return 1
    for row in rows:
        name, family, library, mode, functions, language = row.split("\t")
        source = directory / name
        command = ["xcrun", "-sdk", "macosx", "metal"]
        command += metal_flags(int(language), mode, functions)
        command += ["-c", str(source), "-o", str(directory / f"{source.stem}.air")]
        try:
            done = subprocess.run(command, check=False)
        except OSError as error:
            print(f"FAIL Metal compiler for {source} target {target}: {error}", file=sys.stderr)
            return 1
        if done.returncode:
            print(f"FAIL Metal runtime source {source} ({family}/{library}) target {target}", file=sys.stderr)
            return 1
    elapsed = time.monotonic() - started
    print(f"PASS Metal runtime sources: {len(rows)} compiled for {target} in {elapsed:.2f}s")
    return 0


def main(args: list[str]) -> int:
    if len(args) == 3 and args[1] == "skip":
        print(f"SKIP {args[2]}")
        return 0
    if len(args) == 4 and args[1] == "metal":
        return compile_metal(args[2], Path(args[3]))
    if len(args) >= 6 and args[1] == "expect-failure" and args[4] == "--":
        return expect_failure(args[2], args[3], args[5:])
    print("usage: gpu_compile.py skip TEXT | metal TARGET DIRECTORY | expect-failure FILE TARGET -- COMMAND...", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
