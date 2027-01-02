#!/usr/bin/env python3
"""Compare saved Qwen4 node dumps without rounding or tolerances."""
import argparse
import json
from pathlib import Path
import struct
import sys


FORMATS = {"bf16": ("H", 2), "f32": ("I", 4), "i32": ("i", 4)}
FIELDS = ("name", "first", "rows", "width", "kind")
FORMAT_HELP = (
    "Each directory contains a nonempty manifest.json list and little-endian binary nodes. "
    "Entries name file, name, first, rows, width and kind (bf16, f32 or i32). "
    "Repeated nodes are compared in manifest order. Exit 0 means all metadata and stored bits match; "
    "1 means different dumps; 2 means invalid evidence."
)


def load(directory):
    root = directory.resolve()
    entries = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{directory}: manifest must be a nonempty list")
    nodes = []
    for index, entry in enumerate(entries):
        label = f"{directory}: node {index}"
        if not isinstance(entry, dict):
            raise ValueError(f"{label}: expected an object")
        if not isinstance(entry.get("name"), str) or not entry["name"]:
            raise ValueError(f"{label}: missing name")
        for field in ("first", "rows", "width"):
            value = entry.get(field)
            if type(value) is not int or value < (0 if field == "first" else 1):
                raise ValueError(f"{label}: invalid {field}")
        kind = entry.get("kind")
        if not isinstance(kind, str) or kind not in FORMATS:
            raise ValueError(f"{label}: unsupported kind")
        filename = entry.get("file")
        if not isinstance(filename, str) or not filename or Path(filename).is_absolute():
            raise ValueError(f"{label}: expected a relative binary filename")
        path = (root / filename).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"{label}: binary must be a file inside the dump directory")
        expected = entry["rows"] * entry["width"] * FORMATS[kind][1]
        if path.stat().st_size != expected:
            raise ValueError(f"{label}: binary size does not match rows, width and kind")
        nodes.append((entry, path, expected))
    return nodes


def ordered(value, bits):
    sign = 1 << (bits - 1)
    return -(value & (sign - 1)) if value & sign else value


def describe(left, right, kind, examples):
    """Bit differences decide equality; ULP distances are diagnostic only."""
    code, size = FORMATS[kind]
    unpack = struct.Struct("<" + code)
    count, maximum, samples = 0, 0, []
    for offset in range(0, len(left), size):
        a, b = unpack.unpack_from(left, offset)[0], unpack.unpack_from(right, offset)[0]
        if a == b:
            continue
        count += 1
        distance = abs(a - b) if kind == "i32" else abs(ordered(a, size * 8) - ordered(b, size * 8))
        maximum = max(maximum, distance)
        if len(samples) < examples:
            samples.append((offset // size, a, b))
    return count, maximum, samples


def compare(a, b, show_all=False, examples=6):
    left, right = load(a), load(b)
    different = len(left) != len(right)
    if different:
        print(f"NODE_COUNT A={len(left)} B={len(right)}")
    identical, differing, shown = 0, 0, 0
    for index, ((entry, pa, expected), (other, pb, other_size)) in enumerate(zip(left, right)):
        if any(entry[field] != other[field] for field in FIELDS):
            different = True
            print(f"MANIFEST #{index:04d} A={[entry[f] for f in FIELDS]} B={[other[f] for f in FIELDS]}")
            continue
        ra, rb = pa.read_bytes(), pb.read_bytes()
        if len(ra) != expected or len(rb) != other_size:
            raise ValueError(f"node {index}: binary changed size during comparison")
        if ra == rb:
            identical += 1
            continue
        different = True
        differing += 1
        if not show_all and shown >= 11:
            continue
        shown += 1
        count, maximum, samples = describe(ra, rb, entry["kind"], examples)
        tag = "FIRST" if differing == 1 else "NEXT"
        metric = "max_integer_distance" if entry["kind"] == "i32" else "max_ulp"
        print(f"{tag} #{index:04d} {entry['name']} differing={count}/{entry['rows'] * entry['width']} {metric}={maximum}")
        for element, va, vb in samples:
            print(f"  idx={element} A={va:#x} B={vb:#x}")
    print(f"compared nodes: identical={identical} differing_bits={differing}")
    print("DIFFERENT" if different else "IDENTICAL (manifest and all stored bits)")
    return int(different)


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=FORMAT_HELP)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--all", action="store_true", help="show every differing node")
    parser.add_argument("--examples", type=nonnegative, default=6)
    args = parser.parse_args(argv)
    try:
        return compare(args.a, args.b, args.all, args.examples)
    except (OSError, ValueError, OverflowError) as error:
        print(f"INVALID: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
