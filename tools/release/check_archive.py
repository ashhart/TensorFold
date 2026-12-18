#!/usr/bin/env python3
"""Inspect the finished archive's metadata and decoded file contents before publication."""
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


MAX_MEMBER_BYTES = 1 << 30
MAX_TOTAL_BYTES = 4 << 30
MAX_MEMBERS = 65536


def scan(checker, build_root, file):
    subprocess.run([checker, build_root, str(file)], check=True)


def _normalize_member_name(raw_name):
    if type(raw_name) is not str or not raw_name or "\0" in raw_name:
        raise ValueError("invalid member name")
    name = raw_name.replace("\\", "/")
    if name.startswith("/") or ".." in name.split("/") or (len(name) > 1 and name[1] == ":"):
        raise ValueError("nonrelative member name")
    parts = [part for part in name.split("/") if part and part != "."]
    if not parts:
        raise ValueError("empty relative member name")
    return "/".join(parts)


def check(checker, build_root, archive):
    if type(checker) is not str or not checker or "\0" in checker:
        raise ValueError("invalid path checker")
    if type(build_root) is not str or not build_root or "\0" in build_root:
        raise ValueError("invalid build root")
    archive = Path(archive)
    if archive.is_symlink() or not archive.is_file():
        raise ValueError("archive must be a regular file")
    with tempfile.TemporaryDirectory(prefix=".archive-privacy-", dir=archive.parent) as temporary:
        directory = Path(temporary)
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            if not members:
                raise ValueError("empty archive")
            if len(members) > MAX_MEMBERS:
                raise ValueError("too many archive members")
            listing = directory / "listing"
            with listing.open("wb") as out:
                for key, value in tar.pax_headers.items():
                    out.write(f"{key}={value}\0".encode("utf-8", "surrogateescape"))
                for member in members:
                    for value in [member.name, member.linkname, member.uname, member.gname]:
                        out.write(value.encode("utf-8", "surrogateescape") + b"\0")
                    for key, value in member.pax_headers.items():
                        out.write(f"{key}={value}\0".encode("utf-8", "surrogateescape"))
            scan(checker, build_root, listing)
            seen = set()
            total_bytes = 0
            for member in members:
                normalized = _normalize_member_name(member.name)
                if normalized in seen:
                    raise ValueError("duplicate archive member")
                seen.add(normalized)
                if not (member.isfile() or member.isdir()):
                    raise ValueError("nonregular archive member")
                if member.isdir():
                    continue
                if member.size < 0 or member.size > MAX_MEMBER_BYTES:
                    raise ValueError("oversized archive member")
                if total_bytes + member.size > MAX_TOTAL_BYTES:
                    raise ValueError("archive exceeds total size budget")
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError("unreadable archive member")
                payload = directory / "payload"
                written = 0
                with source, payload.open("wb") as out:
                    while block := source.read(1 << 20):
                        written += len(block)
                        if written > member.size or total_bytes + written > MAX_TOTAL_BYTES:
                            raise ValueError("archive member size overflow")
                        out.write(block)
                if written != member.size:
                    raise ValueError("truncated archive member")
                total_bytes += written
                scan(checker, build_root, payload)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 3:
        print("usage: check_archive.py CHECKER BUILD_ROOT ARCHIVE", file=sys.stderr)
        return 2
    try:
        check(args[0], args[1], Path(args[2]))
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        print(f"release privacy: archive refused ({type(error).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
