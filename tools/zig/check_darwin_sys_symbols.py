"""Reject Darwin wrapper objects that silently substitute non-native stubs."""
import struct
import sys
from pathlib import Path


def undefined_symbols(data: bytes) -> set[str]:
    if len(data) < 32 or struct.unpack_from("<I", data)[0] != 0xFEEDFACF:
        raise ValueError("expected a 64-bit little-endian Mach-O object")
    count = struct.unpack_from("<I", data, 16)[0]
    offset = 32
    symbols = set()
    for _ in range(count):
        command, size = struct.unpack_from("<II", data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError("invalid Mach-O load command")
        if command == 2:
            symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", data, offset + 8)
            strings = data[stroff:stroff + strsize]
            for index in range(nsyms):
                name, kind, _, _, value = struct.unpack_from("<IBBHQ", data, symoff + 16 * index)
                if kind & 0x0F == 1 and value == 0:
                    end = strings.index(b"\0", name)
                    symbols.add(strings[name:end].decode("ascii"))
        offset += size
    return symbols


def check(data: bytes) -> None:
    required = {"_mach_absolute_time", "_mach_timebase_info", "_sysctlbyname"}
    missing = required - undefined_symbols(data)
    if missing:
        raise ValueError("missing native Darwin API references: " + ", ".join(sorted(missing)))
    print("Darwin wrappers: all three native API references present")


if __name__ == "__main__":
    check(Path(sys.argv[1]).read_bytes())
