import argparse
from contextlib import contextmanager
import fcntl
import json
import os
import stat
from pathlib import Path


def dimensions(unit, units, floor):
    if not (1 <= unit <= 4096 and 1 <= floor <= units <= 64):
        raise ValueError("Expected 1..4096 MiB per unit and 1 <= minimum units <= units <= 64")
    return unit, units, floor


def initialize(root, total, minimum, unit):
    if unit <= 0 or total % unit or minimum % unit:
        raise ValueError("Use whole multiples of the unit for total and minimum MiB")
    size, count, floor = dimensions(unit, total // unit, minimum // unit)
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


def status(root):
    if root.is_symlink():
        raise ValueError("Pool must be a directory")
    with regular(root / "layout") as fd:
        raw = os.read(fd, 96)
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
        print(json.dumps(dict(directory=str(path), **status(path))))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
