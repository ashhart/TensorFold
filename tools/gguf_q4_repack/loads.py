"""Record or verify Qwen3.5-9B Q4_0 host loads. See the GGUF Q4 host receipt for the protocol."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

MODEL_SHA = "17670346b4260ddcb0173965145155885024f3c9a4a24389a3370751edbcde24"
OUTPUT_SHA = "9fd8d284a6f078c9240cb05d8401fdfbef540071cb5ce96599db83f830634659"
MACHINES = ("spark", "gx10")
FIELDS = (
    "machine round position cache version core resident_pages total_pages "
    "major_faults minor_faults read_blocks cpu_user_s cpu_sys_s "
    "file_bytes tensors q4_count q4_bytes quant_bytes dense_bytes output_bytes "
    "map_ns open_ns ready_ns output_sha256"
).split()
SHAPE = (5379417312, 427, 173, 4120510464, 5364203520, 4245504, 7280838656)
# Supported Linux AArch64 base page sizes, in bytes.
PAGE_COUNTS = {(SHAPE[0] + size - 1) // size for size in (4096, 16384, 65536)}


def schedule(machine):
    flip = MACHINES.index(machine)
    for r in range(4):
        for j in range(2):
            cache = ("warm", "cold")[(j + r + flip) % 2]
            for pos, v in enumerate((0, 1, 1, 0)):
                yield str(r), str(pos), cache, ("base", "simd")[v ^ ((r + flip) % 2)]


def check(row, expected):
    if None in row or any(v is None or v == "" for v in row.values()):
        raise ValueError("unexpected CSV row")
    if tuple(row[k] for k in FIELDS[1:5]) != expected:
        raise ValueError("unexpected order")
    if tuple(int(row[k]) for k in FIELDS[13:20]) != SHAPE or row["output_sha256"] != OUTPUT_SHA:
        raise ValueError("different model geometry or prepared weights")
    pages = int(row["total_pages"])
    if pages not in PAGE_COUNTS or int(row["resident_pages"]) != (pages if row["cache"] == "warm" else 0):
        raise ValueError("inconsistent page cache")
    if not 0 < int(row["map_ns"]) <= int(row["open_ns"]) <= int(row["ready_ns"]):
        raise ValueError("invalid cumulative times")


def verify(path, both):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("unexpected CSV header")
        rows = list(reader)
    if not rows or any(row["machine"] not in MACHINES for row in rows):
        raise ValueError("expected GB10 measurements")
    if both and {row["machine"] for row in rows} != set(MACHINES):
        raise ValueError("missing machine in combined report")
    for machine in MACHINES:
        group = [row for row in rows if row["machine"] == machine]
        if not group:
            continue
        for row, expected in zip(group, schedule(machine), strict=True):
            check(row, expected)
        if len({(r["core"], r["total_pages"]) for r in group}) != 1:
            raise ValueError("CPU or page count changed")
        for cache in ("cold", "warm"):
            cells = [r for r in group if r["cache"] == cache]
            a, b = (median(int(r["ready_ns"]) for r in cells if r["version"] == v) / 1e9
                    for v in ("base", "simd"))
            print(f"{machine} {cache}  {a:.3f} s -> {b:.3f} s  {100 * (1-b/a):.1f}% saved  {a/b:.2f}x")


def prepare(f, size, cache):
    import ctypes
    import mmap
    import time

    fd = f.fileno()
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)

    def resident():
        bits = (ctypes.c_ubyte * pages)()
        with mmap.mmap(fd, size, access=mmap.ACCESS_COPY) as mapping:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            if libc.mincore(addr, size, bits):
                raise OSError(ctypes.get_errno(), "mincore")
        return sum(b & 1 for b in bits)

    if cache == "warm":
        if resident() != pages:
            buf = bytearray(4 << 20)
            f.seek(0)
            while f.readinto(buf):
                pass
        if resident() == pages:
            return pages, pages
    else:
        os.fsync(fd)
        for _ in range(6):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            time.sleep(0.1)
            if resident() == 0:
                return 0, pages
    raise RuntimeError("could not establish requested file cache state")


def run(machine, model, core):
    import resource

    info = model.lstat()
    if model.is_symlink() or not model.is_file() or info.st_uid != os.getuid() or info.st_nlink != 1:
        raise ValueError("provide a private, owned copy of the model")
    with model.open("rb", buffering=0) as f:
        if info.st_size != SHAPE[0] or hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("checkpoint mismatch")
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(FIELDS)
        for step in schedule(machine):
            _, _, cache, side = step
            if not os.path.samestat(info, model.stat()) or model.stat().st_mtime_ns != info.st_mtime_ns:
                raise RuntimeError("model changed")
            counts = prepare(f, info.st_size, cache)
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            raw = subprocess.check_output(["taskset", "-c", str(core), f"./{side}-load", model],
                                          text=True, timeout=120)
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            usage = [getattr(after, key) - getattr(before, key) for key in
                     ("ru_majflt", "ru_minflt", "ru_inblock", "ru_utime", "ru_stime")]
            data = [machine, *step, core, *counts, *usage, *raw.strip().split(",")]
            check(dict(zip(FIELDS, data, strict=True)), step)
            writer.writerow(data)
            sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    report = commands.add_parser("verify")
    report.add_argument("csv", type=Path)
    report.add_argument("--both", action="store_true", help="require all runs from both GB10 systems")
    bench = commands.add_parser("run")
    bench.add_argument("machine", choices=MACHINES)
    bench.add_argument("model", type=Path, help="private copy, file cache will be evicted")
    bench.add_argument("--cpu", type=int, default=7)
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.csv, args.both)
    elif sys.platform == "linux":
        run(args.machine, args.model, args.cpu)
    else:
        parser.error("recording requires Linux")
