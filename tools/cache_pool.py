import argparse
from contextlib import contextmanager
import json
import os
import stat
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

UNSUPPORTED = "Shared cache pools require fcntl.flock, O_NOFOLLOW and O_NONBLOCK"


def supported():
    return hasattr(fcntl, "flock") and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_NONBLOCK")


def dimensions(unit, units, floor):
    if any(type(v) is not int for v in (unit, units, floor)):
        raise ValueError("Expected integer pool dimensions")
    if not (1 <= unit <= 4096 and 1 <= floor <= units <= 64):
        raise ValueError("Expected 1..4096 MiB per unit and 1 <= minimum units <= units <= 64")
    return unit, units, floor


def initialize(root, total, minimum, unit):
    root = Path(root)
    if any(type(v) is not int for v in (total, minimum, unit)):
        raise ValueError("Use whole integer MiB values for total, minimum and unit")
    if unit <= 0 or total % unit or minimum % unit:
        raise ValueError("Use whole multiples of the unit for total and minimum MiB")
    size, count, floor = dimensions(unit, total // unit, minimum // unit)
    if not supported():
        raise ValueError(UNSUPPORTED)
    root.mkdir(mode=0o700)
    for name in ["demand", *(f"unit-{i}" for i in range(count))]:
        (root / name).touch(mode=0o600, exist_ok=False)
    with os.fdopen(os.open(root / "layout", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(f"TFPOOL1 {size} {count} {floor}\n")


@contextmanager
def regular(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Expected private regular file {path.name}")
        yield fd
    finally:
        os.close(fd)


def _read_bounded(fd, limit):
    chunks = []
    total = 0
    while total < limit:
        part = os.read(fd, limit - total)
        if not part:
            break
        chunks.append(part)
        total += len(part)
    return b"".join(chunks)


def status(root):
    if not supported():
        raise ValueError(UNSUPPORTED)
    root = Path(root)
    info = os.lstat(root)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("Pool must be a directory")
    with regular(root / "layout") as fd:
        raw = _read_bounded(fd, 96)
        words = raw.split()
        if len(raw) >= 96 or len(words) != 4 or words[0] != b"TFPOOL1" or not all(w.isdigit() for w in words[1:]):
            raise ValueError("Invalid pool layout")
        unit, count, floor = dimensions(*map(int, words[1:]))
    with regular(root / "demand"):
        pass
    occupied = 0
    for i in range(count):
        with regular(root / f"unit-{i}") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                occupied += 1
    return dict(total_mib=count * unit, unit_mib=unit, minimum_mib=floor * unit,
                observed_reserved_mib=occupied * unit)


def main():
    cli = argparse.ArgumentParser(description="Create or inspect a local Gemma prompt snapshot budget")
    commands = cli.add_subparsers(dest="command", required=True)
    new = commands.add_parser("init", help="Create a fresh directory. Stop all participants before replacing it.")
    new.add_argument("directory", type=Path)
    new.add_argument("--total-mib", type=int, required=True)
    new.add_argument("--minimum-mib", type=int, required=True)
    new.add_argument("--unit-mib", type=int, default=16)
    commands.add_parser("status", help="Sample reserved units, which can change during the scan").add_argument(
        "directory", type=Path)
    args = cli.parse_args()
    path = args.directory.absolute()
    try:
        if args.command == "init":
            initialize(path, args.total_mib, args.minimum_mib, args.unit_mib)
        print(json.dumps(dict(directory=str(path), **status(path)), allow_nan=False))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
