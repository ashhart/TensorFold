#!/usr/bin/env python3
"""Package and qualify the standalone release archives without changing native releases."""
import argparse
import gzip
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile

PLATFORMS = {
    "windows-x86_64-vulkan": ("vulkan_tf", "bin/vulkan_tf.exe", ".zip"),
    "macos-arm64-mlx_tf": ("mlx_tf", "bin/mlx_tf", ".tar.gz"),
}
TOKENIZER = "share/tensorfold/tokenizers/qwen4-ultra"
PINS = {
    "tokenizer.json": "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
    "chat_template.jinja": "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
    "LICENSE.qwen-tokenizer": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    "provenance.json": "4dd2585c73d0ee8b1640dd6c6524cb9265ca2b0f8a30d3726173df7f5dc861a1",
}
LEGAL = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "LICENSES/MIT.txt", "LICENSES/Apache-2.0.txt")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def valid_version(version):
    if not re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version):
        raise ValueError("version must be MAJOR.MINOR.PATCH")
    if any(int(part) > 0xFFFFFFFF for part in version.split(".")):
        raise ValueError("version component overflow")


def regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular release input: " + path.name)
    return path.read_bytes()


def binary_shape(data, platform):
    if platform.startswith("windows"):
        if len(data) < 64 or data[:2] != b"MZ":
            raise ValueError("expected an x86_64 Windows executable")
        offset = struct.unpack_from("<I", data, 60)[0]
        if offset + 26 > len(data) or data[offset:offset + 4] != b"PE\0\0":
            raise ValueError("missing PE header")
        if struct.unpack_from("<H", data, offset + 4)[0] != 0x8664 or struct.unpack_from("<H", data, offset + 24)[0] != 0x20B:
            raise ValueError("expected x86_64 PE32+")
    elif len(data) < 32 or data[:4] != b"\xcf\xfa\xed\xfe" or struct.unpack_from("<I", data, 4)[0] != 0x100000C:
        raise ValueError("expected an arm64 Mach-O executable")


def copy_input(source, target):
    data = regular(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def copy_tokenizer(source, stage):
    if source.is_symlink() or not source.is_dir():
        raise ValueError("expected tokenizer directory")
    destination = stage / TOKENIZER
    destination.mkdir(parents=True)
    for name, wanted in PINS.items():
        data = regular(source / name)
        if digest(data) != wanted:
            raise ValueError("unexpected Qwen4 release asset checksum: " + name)
        (destination / name).write_bytes(data)


def write_archive(stage, archive, extension):
    paths = sorted((p for p in stage.rglob("*") if p.is_file()), key=lambda p: p.relative_to(stage).as_posix())
    if extension == ".zip":
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as output:
            for path in paths:
                item = zipfile.ZipInfo(stage.name + "/" + path.relative_to(stage).as_posix(), (1980, 1, 1, 0, 0, 0))
                item.create_system = 3
                mode = 0o755 if path.parent == stage / "bin" else 0o644
                item.external_attr = (stat.S_IFREG | mode) << 16
                output.writestr(item, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    else:
        with archive.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as output:
                for path in paths:
                    item = tarfile.TarInfo(stage.name + "/" + path.relative_to(stage).as_posix())
                    item.size = path.stat().st_size
                    item.mode = 0o755 if path.parent == stage / "bin" else 0o644
                    output.addfile(item, io.BytesIO(path.read_bytes()))


def members(archive, extension):
    if extension == ".zip":
        with zipfile.ZipFile(archive) as source:
            for item in source.infolist():
                mode = item.external_attr >> 16
                if item.is_dir() or stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG)):
                    raise ValueError("nonregular ZIP member")
                if item.file_size > 1 << 30:
                    raise ValueError("oversized archive member")
                yield item.filename, source.read(item), mode & 0o777
    else:
        with tarfile.open(archive, "r:gz") as source:
            for item in source:
                if not item.isfile() or item.size > 1 << 30:
                    raise ValueError("nonregular or oversized tar member")
                yield item.name, source.extractfile(item).read(), item.mode


def unpack_checked(archive, version, platform, destination, companion=True):
    valid_version(version)
    engine, binary, extension = PLATFORMS[platform]
    name = f"tensorfold-{version}-{platform}"
    if archive.name != name + extension:
        raise ValueError("archive name does not match version and platform")
    if companion:
        expected = regular(archive.with_name(archive.name + ".sha256")).decode().splitlines()
        if expected != [digest(regular(archive)) + "  " + archive.name]:
            raise ValueError("archive companion checksum mismatch")
    files = {}
    modes = {}
    for member, data, mode in members(archive, extension):
        path = PurePosixPath(member)
        if "\\" in member or path.is_absolute() or ".." in path.parts or ":" in member or len(path.parts) < 2 or path.parts[0] != name:
            raise ValueError("nonrelative or unexpected archive member")
        relative = "/".join(path.parts[1:])
        if relative in files or str(path) != member:
            raise ValueError("duplicate or noncanonical archive member")
        files[relative] = data
        modes[relative] = mode
    required = {*LEGAL, binary, "VERSION", "SHA256SUMS", *(TOKENIZER + "/" + name for name in PINS)}
    if not required <= files.keys():
        raise ValueError("missing required archive files")
    if files["VERSION"] != (version + "\n").encode():
        raise ValueError("VERSION mismatch")
    recorded = {}
    for line in files["SHA256SUMS"].decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  \./(.+)", line)
        if not match or match[2] in recorded:
            raise ValueError("invalid internal checksum manifest")
        recorded[match[2]] = match[1]
    if set(recorded) != files.keys() - {"SHA256SUMS"}:
        raise ValueError("internal checksum coverage mismatch")
    if any(digest(files[path]) != wanted for path, wanted in recorded.items()):
        raise ValueError("internal checksum mismatch")
    for asset, wanted in PINS.items():
        if digest(files[TOKENIZER + "/" + asset]) != wanted:
            raise ValueError("tokenizer pin mismatch: " + asset)
    binary_shape(files[binary], platform)
    if not platform.startswith("windows") and modes[binary] & 0o111 != 0o111:
        raise ValueError("binary executable mode missing")
    for path, data in files.items():
        target = destination / name / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        mode = modes[path] & 0o777
        target.chmod(mode if mode else (0o755 if path == binary else 0o644))
    return destination / name, engine, binary


def package(args):
    valid_version(args.version)
    _, binary, extension = PLATFORMS[args.platform]
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"tensorfold-{args.version}-{args.platform}"
    with tempfile.TemporaryDirectory(prefix=".standalone-stage-", dir=args.output.parent) as scratch:
        scratch = Path(scratch)
        stage = scratch / name
        stage.mkdir()
        binary_shape(regular(args.binary), args.platform)
        copy_input(args.binary, stage / binary)
        (stage / binary).chmod(0o755)
        for legal in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
            copy_input(args.source / legal, stage / legal)
        licenses = args.source / "LICENSES"
        if licenses.is_symlink() or not licenses.is_dir():
            raise ValueError("expected license directory")
        for path in sorted(licenses.rglob("*")):
            if path.is_symlink():
                raise ValueError("symlink in license input")
            if path.is_file():
                copy_input(path, stage / "LICENSES" / path.relative_to(licenses))
        copy_tokenizer(args.tokenizer, stage)
        (stage / "VERSION").write_bytes((args.version + "\n").encode("ascii"))
        subprocess.run([str(args.path_checker), str(args.build_root), "--tree", str(stage)], check=True)
        sums = "".join(digest(p.read_bytes()) + "  ./" + p.relative_to(stage).as_posix() + "\n"
                       for p in sorted(stage.rglob("*"), key=lambda p: p.relative_to(stage).as_posix()) if p.is_file())
        (stage / "SHA256SUMS").write_bytes(sums.encode("ascii"))
        archive = scratch / (name + extension)
        write_archive(stage, archive, extension)
        unpacked, _, _ = unpack_checked(archive, args.version, args.platform, scratch / "checked", companion=False)
        subprocess.run([str(args.path_checker), str(args.build_root), "--tree", str(unpacked)], check=True)
        checksum = digest(archive.read_bytes()) + "  " + archive.name + "\n"
        final = args.output / archive.name
        checksum_file = scratch / (archive.name + ".sha256")
        checksum_file.write_bytes(checksum.encode("ascii"))
        os.replace(archive, final)
        os.replace(checksum_file, final.with_name(final.name + ".sha256"))
    print(final.name)


def qualify(args):
    expected_host = "win32" if args.platform.startswith("windows") else "darwin"
    if sys.platform != expected_host:
        raise ValueError("run executable qualification on the archive's operating system")
    scratch = Path(tempfile.mkdtemp(prefix="tensorfold-standalone-qualify-"))
    root, engine, binary = unpack_checked(args.archive.resolve(), args.version, args.platform, scratch / "unpacked")
    cwd = scratch / "empty"
    home = scratch / "home"
    cwd.mkdir()
    home.mkdir()
    env = {"PATH": os.defpath, "HOME": str(home), "USERPROFILE": str(home), "TMP": str(scratch), "TEMP": str(scratch)}
    if "SystemRoot" in os.environ:
        env["SystemRoot"] = os.environ["SystemRoot"]
    for flag in ("--version", "--help"):
        run = subprocess.run([str(root / binary), flag], cwd=cwd, env=env, capture_output=True, text=True, timeout=30, check=True)
        text = run.stdout + run.stderr
        (scratch / (flag[2:] + ".txt")).write_text(text)
        if flag == "--version" and text.strip() != f"TensorFold {engine} {args.version}":
            raise ValueError("binary release version mismatch")
        if flag == "--help" and (engine not in text or "serve" not in text):
            raise ValueError("missing executable help")
    print(f"PASS {args.archive.name}: hashes, VERSION, version/help from empty cwd; receipt {scratch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("package")
    check = commands.add_parser("qualify")
    for command in (pack, check):
        command.add_argument("--version", required=True)
        command.add_argument("--platform", choices=PLATFORMS, required=True)
    for name in ("binary", "source", "tokenizer", "output", "path-checker", "build-root"):
        pack.add_argument("--" + name, type=Path, required=True)
    check.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    try:
        (package if args.command == "package" else qualify)(args)
    except (ValueError, OSError, KeyError, UnicodeError, tarfile.TarError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        print(f"standalone release refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
