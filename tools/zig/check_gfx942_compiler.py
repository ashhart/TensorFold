"""Bind gfx942 resource measurements to the captured HIP and AMD clang identities."""
from pathlib import Path
import sys


def check(actual: str, expected: str) -> None:
    identifiers = [line for line in expected.splitlines()
                   if line.startswith(("HIP version:", "AMD clang version"))]
    if len(identifiers) != 2 or not all(line in actual.splitlines() for line in identifiers):
        raise ValueError("gfx942 resources require the recorded HIP and AMD clang compiler identities")


if __name__ == "__main__":
    check(Path(sys.argv[1]).read_text(), Path(sys.argv[2]).read_text())
    print("gfx942 compiler identity matches the measured resource profile")
