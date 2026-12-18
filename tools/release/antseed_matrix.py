#!/usr/bin/env python3
"""Deterministic multi-backend Antseed TensorFold release matrix tool."""
from __future__ import annotations

import argparse, errno, hashlib, hmac, json, os, re, stat, sys
from pathlib import Path

SCHEMA_VERSION, UINT32_MAX = 1, (1 << 32) - 1
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CANONICAL_TARGETS: tuple[dict[str, str | None], ...] = (
    {"label": "macos-arm64", "backend": "mlx_tf", "zig_target": "aarch64-macos", "hardware": "Apple Silicon Metal", "dockerfile": None},
    {"label": "linux-x86_64", "backend": "cuda", "zig_target": "x86_64-linux-gnu", "hardware": "NVIDIA CUDA 13 (RunPod/H100/RTX 5090)", "dockerfile": "deploy/colony-worker/cuda/Dockerfile"},
    {"label": "linux-aarch64", "backend": "cuda", "zig_target": "aarch64-linux-gnu", "hardware": "NVIDIA DGX Spark GB10 CUDA 13", "dockerfile": "deploy/colony-worker/dgx-spark/Dockerfile"},
    {"label": "linux-x86_64-vulkan", "backend": "vulkan_tf", "zig_target": "x86_64-linux-gnu", "hardware": "AMD RDNA/CDNA + Intel Arc/XPU", "dockerfile": "deploy/colony-worker/vulkan/Dockerfile"},
)
TARGET_BY_LABEL = {str(t["label"]): t for t in CANONICAL_TARGETS}
CANONICAL_BACKENDS = frozenset(str(t["backend"]) for t in CANONICAL_TARGETS)
DOCKER_MAPPINGS: tuple[tuple[str, str, str, bool], ...] = (
    ("cuda", "linux-x86_64", "deploy/colony-worker/cuda/Dockerfile", False),
    ("dgx-spark", "linux-aarch64", "deploy/colony-worker/dgx-spark/Dockerfile", False),
    ("tdx-cuda", "linux-x86_64", "deploy/colony-worker/tdx-cuda/Dockerfile", False),
    ("vulkan", "linux-x86_64-vulkan", "deploy/colony-worker/vulkan/Dockerfile", True),
)


def is_valid_version(version: object) -> bool:
    """Match zig/build/dist.zig validVersion: three canonical uint32 parts."""
    if not isinstance(version, str):
        return False
    parts = version.split(".")
    return len(parts) == 3 and all(p and not (len(p) > 1 and p[0] == "0") and p.isascii() and p.isdigit() and int(p) <= UINT32_MAX for p in parts)


def archive_name(version: str, label: str) -> str:
    return f"tensorfold-{version}-{label}.tar.gz"


def _open_regular_nofollow(path: Path):
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            raise FileNotFoundError(path.name) from exc
        raise ValueError(f"cannot open regular non-symlink file {path.name}: {exc.strerror}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"path is not a regular file: {path.name}")
    except Exception:
        os.close(fd)
        raise
    return os.fdopen(fd, "rb")


def hash_regular_file(path: Path) -> tuple[str, int]:
    h, size = hashlib.sha256(), 0
    with _open_regular_nofollow(path) as fh:
        while chunk := fh.read(65536):
            h.update(chunk); size += len(chunk)
    return h.hexdigest(), size


def _docker_args_for(version: str, targets: dict[str, dict[str, object]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for image, label, dockerfile, with_asset in DOCKER_MAPPINGS:
        if label not in targets: continue
        entry = {"TENSORFOLD_SHA256": str(targets[label]["sha256"]), "TENSORFOLD_VERSION": version, "dockerfile": dockerfile}
        if with_asset: entry["TENSORFOLD_ASSET"] = str(targets[label]["archive"])
        out[image] = entry
    return out


def generate_manifest(version: str, dist_dir: Path) -> dict[str, object]:
    if not is_valid_version(version): raise ValueError(f"invalid version (expected MAJOR.MINOR.PATCH): {version!r}")
    if not dist_dir.is_dir(): raise FileNotFoundError(f"dist directory not found: {dist_dir}")
    targets: dict[str, dict[str, object]] = {}
    for spec in CANONICAL_TARGETS:
        label, fname = str(spec["label"]), archive_name(version, str(spec["label"]))
        try:
            digest, size = hash_regular_file(dist_dir / fname)
        except FileNotFoundError:
            continue
        targets[label] = {
            "archive": fname, "backend": spec["backend"], "bytes": size, "dockerfile": spec["dockerfile"],
            "hardware": spec["hardware"], "sha256": digest, "zig_target": spec["zig_target"],
        }
    if not targets:
        raise ValueError(f"no canonical TensorFold {version} tarballs found in {dist_dir}")
    return {"antseed_docker_args": _docker_args_for(version, targets), "schema": SCHEMA_VERSION, "targets": targets, "version": version}


def _verify_recipes(recipes_path: Path, ver: str, errors: list[str]) -> None:
    try:
        with _open_regular_nofollow(recipes_path) as fh:
            doc = json.loads(fh.read().decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"failed to read recipes.json: {exc}"); return
    if not isinstance(doc, dict):
        errors.append("recipes.json must be a JSON object"); return
    if type(doc.get("schemaVersion")) is not int or doc.get("schemaVersion") != 1:
        errors.append(f"recipes.json schemaVersion must be 1, got {doc.get('schemaVersion')!r}")
    if ver and doc.get("tensorfoldVersion") != ver:
        errors.append(f"recipes.json tensorfoldVersion {doc.get('tensorfoldVersion')!r} != {ver!r}")
    vb = doc.get("validBackends")
    if not isinstance(vb, list) or not all(isinstance(b, str) for b in vb):
        errors.append("recipes.json missing validBackends string array"); return
    if frozenset(vb) != CANONICAL_BACKENDS:
        errors.append(f"recipes.json validBackends {sorted(vb)} != {sorted(CANONICAL_BACKENDS)}")
    recipes = doc.get("recipes")
    if not isinstance(recipes, list) or not recipes:
        errors.append("recipes.json must contain a non-empty recipes array"); return
    for r in recipes:
        if not isinstance(r, dict):
            errors.append("recipes.json contains non-object recipe"); continue
        rid, rb = r.get("id", "<unnamed>"), r.get("backends")
        if r.get("backend") not in CANONICAL_BACKENDS:
            errors.append(f"recipe {rid}: unsupported backend {r.get('backend')!r}")
        if not isinstance(rb, list) or not rb or not all(isinstance(b, str) and b in CANONICAL_BACKENDS for b in rb):
            errors.append(f"recipe {rid}: invalid backends list {rb!r}")


def verify_manifest(manifest: object, dist_dir: Path | None = None, recipes_path: Path | None = None) -> list[str]:
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]
    errors: list[str] = []
    if type(manifest.get("schema")) is not int or manifest.get("schema") != SCHEMA_VERSION:
        errors.append(f"schema must be {SCHEMA_VERSION}, got {manifest.get('schema')!r}")
    ver = str(manifest["version"]) if is_valid_version(manifest.get("version")) else ""
    if not ver:
        errors.append(f"invalid version (expected MAJOR.MINOR.PATCH): {manifest.get('version')!r}")
    targets = manifest.get("targets")
    if not isinstance(targets, dict):
        return [*errors, "targets must be an object"]
    missing = [str(t["label"]) for t in CANONICAL_TARGETS if t["label"] not in targets]
    extra = sorted(k for k in targets if k not in TARGET_BY_LABEL)
    if missing: errors.append(f"missing canonical targets: {', '.join(missing)}")
    if extra: errors.append(f"unexpected extra targets: {', '.join(extra)}")
    dist_resolved = dist_dir.resolve() if dist_dir is not None else None
    for spec in CANONICAL_TARGETS:
        label, entry = str(spec["label"]), targets.get(spec["label"])
        if not isinstance(entry, dict):
            if label in targets: errors.append(f"target {label}: entry must be an object")
            continue
        expected_arch, arch = (archive_name(ver, label) if ver else ""), entry.get("archive")
        arch_ok = bool(ver) and isinstance(arch, str) and arch == expected_arch and Path(arch).name == arch
        if ver and not arch_ok: errors.append(f"target {label}: archive {arch!r} != {expected_arch!r}")
        for field in ("backend", "zig_target"):
            if entry.get(field) != spec[field]: errors.append(f"target {label}: {field} {entry.get(field)!r} != {spec[field]!r}")
        sha, size = entry.get("sha256"), entry.get("bytes")
        if not isinstance(sha, str) or not SHA256_RE.match(sha): errors.append(f"target {label}: sha256 must be 64 lowercase hex chars")
        if type(size) is not int or size <= 0: errors.append(f"target {label}: bytes must be a positive integer")
        if dist_dir is not None and dist_resolved is not None and arch_ok:
            fpath = dist_dir / expected_arch
            if fpath.resolve().parent != dist_resolved:
                errors.append(f"target {label}: archive path escapes dist_dir")
            else:
                try:
                    actual_sha, actual_size = hash_regular_file(fpath)
                    if type(size) is int and actual_size != size: errors.append(f"target {label}: size mismatch ({actual_size} != {size})")
                    if isinstance(sha, str) and not hmac.compare_digest(actual_sha, sha): errors.append(f"target {label}: sha256 mismatch ({actual_sha} != {sha})")
                except (FileNotFoundError, ValueError) as exc:
                    errors.append(f"target {label}: tarball verification failed ({exc})")
    docker_args = manifest.get("antseed_docker_args")
    if not isinstance(docker_args, dict):
        errors.append("antseed_docker_args must be an object")
    elif ver and not missing and all(isinstance(targets[str(t["label"])], dict) for t in CANONICAL_TARGETS) and docker_args != _docker_args_for(ver, targets):
        errors.append("antseed_docker_args does not match canonical target digests and archives")
    if recipes_path is not None:
        _verify_recipes(recipes_path, ver, errors)
    return errors


def build_commands(version: str) -> list[dict[str, str]]:
    if not is_valid_version(version):
        raise ValueError(f"invalid version (expected MAJOR.MINOR.PATCH): {version!r}")
    dist_cmd = f'zig build dist -Dversion={version} -Ddist-fatbins="$TF_DIST_FATBINS" -Dxgrammar="$TF_XGRAMMAR_DIR"'
    vulkan_cmd = f"zig build -Dgpu=vulkan -Dtarget=x86_64-linux-gnu.2.28 -Doptimize=ReleaseFast -Dversion={version}"
    return [
        {"label": str(s["label"]), "backend": str(s["backend"]), "zig_target": str(s["zig_target"]),
         "archive": archive_name(version, str(s["label"])), "command": vulkan_cmd if s["backend"] == "vulkan_tf" else dist_cmd}
        for s in CANONICAL_TARGETS
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Antseed multi-backend TensorFold release matrix tool")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true"); mode.add_argument("--verify", type=Path, metavar="MANIFEST"); mode.add_argument("--print-build-commands", action="store_true")
    p.add_argument("--version"); p.add_argument("--dist-dir", type=Path); p.add_argument("--out", type=Path); p.add_argument("--recipes", type=Path)
    args = p.parse_args(argv)
    try:
        if args.generate:
            if not (args.version and args.dist_dir and args.out): p.error("--generate requires --version, --dist-dir, and --out")
            manifest = generate_manifest(args.version, args.dist_dir)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"Wrote release manifest ({len(manifest['targets'])} targets) to {args.out}")
            return 0
        if args.print_build_commands:
            if not args.version: p.error("--print-build-commands requires --version")
            for item in build_commands(args.version):
                print(f"[{item['label']}] backend={item['backend']} target={item['zig_target']} archive={item['archive']}\n  {item['command']}")
            return 0
        with _open_regular_nofollow(args.verify) as fh:
            manifest = json.loads(fh.read().decode("utf-8"))
        errors = verify_manifest(manifest, dist_dir=args.dist_dir, recipes_path=args.recipes)
        if errors:
            print("\n".join(f"FAIL: {e}" for e in errors), file=sys.stderr)
            return 1
        print(f"OK: verified TensorFold {manifest['version']} release matrix (4/4 targets)")
        return 0
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
