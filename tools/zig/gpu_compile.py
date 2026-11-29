"""Offline compiler-glue controls and Metal manifest compilation; no GPU is opened."""
from pathlib import Path
import subprocess
import sys
import time


def expect_failure(source: str, target: str, command: list[str]) -> int:
    """A planted bad kernel must be rejected; report its source and target either way."""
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
