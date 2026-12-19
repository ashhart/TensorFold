#!/usr/bin/env python3
"""Unit tests for tools/release/antseed_matrix.py."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

RELEASE_DIR = Path(__file__).resolve().parent
if str(RELEASE_DIR) not in sys.path:
    sys.path.insert(0, str(RELEASE_DIR))

import antseed_matrix as matrix  # noqa: E402

SCRIPT_PATH = RELEASE_DIR / "antseed_matrix.py"


def make_fixture_dist(dist_dir: Path, version: str, skip: set[str] | None = None) -> dict[str, tuple[str, int]]:
    skip = skip or set()
    created: dict[str, tuple[str, int]] = {}
    for idx, spec in enumerate(matrix.CANONICAL_TARGETS):
        label = str(spec["label"])
        if label in skip:
            continue
        payload = f"synthetic-tarball:{version}:{label}:{idx}\n".encode("utf-8") * (idx + 3)
        path = dist_dir / matrix.archive_name(version, label)
        path.write_bytes(payload)
        created[label] = (hashlib.sha256(payload).hexdigest(), len(payload))
    return created


def make_fixture_recipes(version: str = "1.4.5") -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "revisionPinRequired": True,
        "tensorfoldVersion": version,
        "validBackends": ["mlx_tf", "cuda", "vulkan_tf"],
        "recipes": [
            {"id": "qwen3.5-2b", "backend": "mlx_tf", "backends": ["mlx_tf", "cuda", "vulkan_tf"]},
            {"id": "qwen3.8-27b", "backend": "cuda", "backends": ["cuda", "vulkan_tf"]},
            {"id": "gemma-27b", "backend": "vulkan_tf", "backends": ["vulkan_tf", "cuda", "mlx_tf"]},
        ],
    }


class AntseedMatrixTests(unittest.TestCase):
    def test_strict_semver_matches_dist_zig(self) -> None:
        for valid in ("0.0.0", "1.2.3", "1.4.5", "123.456.789", "4294967295.0.1"):
            self.assertTrue(matrix.is_valid_version(valid), valid)
        for bad in (
            "", "1.2", "1.2.3.4", "1..3", "01.2.3", "1.02.3", "1.2.3-rc1",
            "1.2.3+build", "v1.2.3", "1.2.-3", "1.2.3/", "4294967296.0.0",
            "\u0661.2.3", 123, None,
        ):
            self.assertFalse(matrix.is_valid_version(bad), repr(bad))

    def test_generate_and_verify_deterministic_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist_dir = root / "dist"
            dist_dir.mkdir()
            version = "1.4.5"
            expected = make_fixture_dist(dist_dir, version)
            out1, out2 = root / "manifest1.json", root / "manifest2.json"

            res1 = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--generate", "--version", version, "--dist-dir", str(dist_dir), "--out", str(out1)],
                capture_output=True, text=True, check=False,
            )
            res2 = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--generate", "--version", version, "--dist-dir", str(dist_dir), "--out", str(out2)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res1.returncode, 0, res1.stderr)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            raw1, raw2 = out1.read_text(encoding="utf-8"), out2.read_text(encoding="utf-8")
            self.assertEqual(raw1, raw2)

            doc = json.loads(raw1)
            self.assertEqual(doc["schema"], 1)
            self.assertEqual(doc["version"], version)
            self.assertEqual(set(doc["targets"].keys()), {"macos-arm64", "linux-x86_64", "linux-aarch64", "linux-x86_64-vulkan"})
            for label, (sha, size) in expected.items():
                self.assertEqual(doc["targets"][label]["sha256"], sha)
                self.assertEqual(doc["targets"][label]["bytes"], size)

            dargs = doc["antseed_docker_args"]
            self.assertEqual(dargs["cuda"]["TENSORFOLD_SHA256"], expected["linux-x86_64"][0])
            self.assertEqual(dargs["tdx-cuda"]["TENSORFOLD_SHA256"], expected["linux-x86_64"][0])
            self.assertEqual(dargs["dgx-spark"]["TENSORFOLD_SHA256"], expected["linux-aarch64"][0])
            self.assertEqual(dargs["vulkan"]["TENSORFOLD_SHA256"], expected["linux-x86_64-vulkan"][0])
            self.assertEqual(dargs["vulkan"]["TENSORFOLD_ASSET"], f"tensorfold-{version}-linux-x86_64-vulkan.tar.gz")

            verify = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--verify", str(out1), "--dist-dir", str(dist_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(verify.returncode, 0, verify.stderr)
            self.assertIn("4/4 targets", verify.stdout)

    def test_verify_fails_on_tarball_tamper_and_size_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist_dir = Path(tmp) / "dist"
            dist_dir.mkdir()
            version = "1.4.5"
            make_fixture_dist(dist_dir, version)
            manifest = matrix.generate_manifest(version, dist_dir)
            self.assertEqual(matrix.verify_manifest(manifest, dist_dir=dist_dir), [])

            target_file = dist_dir / matrix.archive_name(version, "linux-x86_64")
            orig = target_file.read_bytes()
            target_file.write_bytes(bytes([orig[0] ^ 0xFF]) + orig[1:])
            errs = matrix.verify_manifest(manifest, dist_dir=dist_dir)
            self.assertTrue(any("sha256 mismatch" in e for e in errs), errs)

            target_file.write_bytes(orig + b"!")
            errs2 = matrix.verify_manifest(manifest, dist_dir=dist_dir)
            self.assertTrue(any("size mismatch" in e for e in errs2), errs2)
            self.assertTrue(any("sha256 mismatch" in e for e in errs2), errs2)

    def test_verify_blocks_arbitrary_file_read_and_hash_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested_dist = root / "a" / "b" / "dist"
            nested_dist.mkdir(parents=True)
            secret_file = root / "a" / "secret"
            secret_bytes = b"top-secret-fixture-bytes-never-hash-me\n"
            secret_file.write_bytes(secret_bytes)
            secret_sha = hashlib.sha256(secret_bytes).hexdigest()

            version = "1.4.5"
            make_fixture_dist(nested_dist, version)
            base = matrix.generate_manifest(version, nested_dist)

            for bad_archive in ("/etc/passwd", "../../secret"):
                tampered = copy.deepcopy(base)
                tampered["targets"]["linux-x86_64"]["archive"] = bad_archive
                tampered["targets"]["linux-x86_64"]["sha256"] = "0" * 64
                tampered["targets"]["linux-x86_64"]["bytes"] = 1
                errs = matrix.verify_manifest(tampered, dist_dir=nested_dist)
                joined = "\n".join(errs)
                self.assertTrue(any("archive" in e for e in errs), errs)
                self.assertNotIn("sha256 mismatch", joined)
                self.assertNotIn("size mismatch", joined)
                self.assertNotIn(secret_sha, joined)
                self.assertNotIn(str(len(secret_bytes)), joined)
                if Path("/etc/passwd").is_file():
                    passwd_sha = hashlib.sha256(Path("/etc/passwd").read_bytes()).hexdigest()
                    self.assertNotIn(passwd_sha, joined)

    def test_verify_rejects_missing_extra_empty_and_malformed_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist_dir = Path(tmp) / "dist"
            dist_dir.mkdir()
            version = "1.4.5"
            make_fixture_dist(dist_dir, version)
            base = matrix.generate_manifest(version, dist_dir)

            missing = copy.deepcopy(base)
            del missing["targets"]["linux-x86_64-vulkan"]
            self.assertTrue(any("missing canonical targets" in e for e in matrix.verify_manifest(missing)))

            extra = copy.deepcopy(base)
            extra["targets"]["windows-x86_64"] = copy.deepcopy(base["targets"]["linux-x86_64"])
            self.assertTrue(any("unexpected extra targets" in e for e in matrix.verify_manifest(extra)))

            upper_sha = copy.deepcopy(base)
            upper_sha["targets"]["macos-arm64"]["sha256"] = upper_sha["targets"]["macos-arm64"]["sha256"].upper()
            self.assertTrue(any("64 lowercase hex" in e for e in matrix.verify_manifest(upper_sha)))

            empty_size = copy.deepcopy(base)
            empty_size["targets"]["linux-aarch64"]["bytes"] = 0
            self.assertTrue(any("positive integer" in e for e in matrix.verify_manifest(empty_size)))

            bool_size = copy.deepcopy(base)
            bool_size["targets"]["linux-aarch64"]["bytes"] = True
            self.assertTrue(any("positive integer" in e for e in matrix.verify_manifest(bool_size)))

            bad_docker = copy.deepcopy(base)
            bad_docker["antseed_docker_args"]["cuda"]["TENSORFOLD_SHA256"] = "0" * 64
            self.assertTrue(any("antseed_docker_args" in e for e in matrix.verify_manifest(bad_docker)))

            bad_ver = copy.deepcopy(base)
            bad_ver["version"] = "v1.4.5"
            self.assertTrue(any("invalid version" in e for e in matrix.verify_manifest(bad_ver)))

    def test_partial_dist_and_symlink_nofollow_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist_dir = root / "dist"
            dist_dir.mkdir()
            make_fixture_dist(dist_dir, "1.4.5", skip={"linux-aarch64"})
            partial = matrix.generate_manifest("1.4.5", dist_dir)
            self.assertNotIn("linux-aarch64", partial["targets"])
            errs = matrix.verify_manifest(partial, dist_dir=dist_dir)
            self.assertTrue(any("missing canonical targets: linux-aarch64" in e for e in errs), errs)

            # In-tree symlink and out-of-tree symlink must both be rejected via O_NOFOLLOW.
            in_tree_real = dist_dir / "real-target.bin"
            in_tree_real.write_bytes(b"real-payload")
            sym_path = dist_dir / matrix.archive_name("1.4.5", "linux-aarch64")
            sym_path.symlink_to(in_tree_real)
            with self.assertRaises(ValueError):
                matrix.generate_manifest("1.4.5", dist_dir)

            # Build valid manifest first, then swap a canonical file with an in-tree symlink.
            sym_path.unlink()
            make_fixture_dist(dist_dir, "1.4.5")
            manifest = matrix.generate_manifest("1.4.5", dist_dir)
            sym_path.unlink()
            sym_path.symlink_to(in_tree_real)
            sym_errs = matrix.verify_manifest(manifest, dist_dir=dist_dir)
            self.assertTrue(any("tarball verification failed" in e for e in sym_errs), sym_errs)

    def test_invalid_semver_cli_rejected(self) -> None:
        for cmd in (
            [sys.executable, str(SCRIPT_PATH), "--print-build-commands", "--version", "1.4.5-rc1"],
            [sys.executable, str(SCRIPT_PATH), "--generate", "--version", "01.4.5", "--dist-dir", ".", "--out", "m.json"],
        ):
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("invalid version", res.stderr)

    def test_print_build_commands_outputs_all_four_targets(self) -> None:
        res = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--print-build-commands", "--version", "1.4.5"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        for needle in (
            "[macos-arm64]", "[linux-x86_64]", "[linux-aarch64]", "[linux-x86_64-vulkan]",
            "zig build dist -Dversion=1.4.5", "zig build -Dgpu=vulkan",
            "tensorfold-1.4.5-macos-arm64.tar.gz", "tensorfold-1.4.5-linux-x86_64-vulkan.tar.gz",
        ):
            self.assertIn(needle, res.stdout)

    def test_recipes_alignment_version_pin_and_symlink_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist_dir = root / "dist"
            dist_dir.mkdir()
            version = "1.4.5"
            make_fixture_dist(dist_dir, version)
            manifest_path = root / "manifest.json"
            gen = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--generate", "--version", version, "--dist-dir", str(dist_dir), "--out", str(manifest_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)

            recipes_doc = make_fixture_recipes(version)
            recipes_path = root / "recipes.json"
            recipes_path.write_text(json.dumps(recipes_doc), encoding="utf-8")

            ok = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--verify", str(manifest_path), "--dist-dir", str(dist_dir), "--recipes", str(recipes_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)

            # Reject backend drift.
            bad_backend = copy.deepcopy(recipes_doc)
            bad_backend["validBackends"].append("rocm_unsupported")
            bad_backend_path = root / "bad-backend.json"
            bad_backend_path.write_text(json.dumps(bad_backend), encoding="utf-8")
            fail_b = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--verify", str(manifest_path), "--recipes", str(bad_backend_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(fail_b.returncode, 0)
            self.assertIn("validBackends", fail_b.stderr)

            # Reject tensorfoldVersion drift.
            bad_ver = copy.deepcopy(recipes_doc)
            bad_ver["tensorfoldVersion"] = "1.4.6"
            bad_ver_path = root / "bad-ver.json"
            bad_ver_path.write_text(json.dumps(bad_ver), encoding="utf-8")
            fail_v = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--verify", str(manifest_path), "--recipes", str(bad_ver_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(fail_v.returncode, 0)
            self.assertIn("tensorfoldVersion", fail_v.stderr)

            # Reject symlink recipes.json via O_NOFOLLOW.
            sym_recipes = root / "recipes-link.json"
            sym_recipes.symlink_to(recipes_path)
            fail_s = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--verify", str(manifest_path), "--recipes", str(sym_recipes)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(fail_s.returncode, 0)
            self.assertIn("recipes.json", fail_s.stderr)

            # Optional env-provided external recipes.json check.
            env_recipes = os.environ.get("ANTSEED_RECIPES_PATH")
            if env_recipes:
                ext_path = Path(env_recipes)
                ext_doc = json.loads(ext_path.read_text(encoding="utf-8"))
                ext_ver = str(ext_doc["tensorfoldVersion"])
                ext_dist = root / "ext-dist"
                ext_dist.mkdir()
                make_fixture_dist(ext_dist, ext_ver)
                ext_manifest = matrix.generate_manifest(ext_ver, ext_dist)
                self.assertEqual(matrix.verify_manifest(ext_manifest, dist_dir=ext_dist, recipes_path=ext_path), [])


if __name__ == "__main__":
    unittest.main()
