#!/usr/bin/env python3
"""smoke.sh refuses an archive that lacks any of the legal files it checks."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

SMOKE = Path(__file__).with_name("smoke.sh")
VERSION = "1.2.3"
NAME = f"tensorfold-{VERSION}-linux-x86_64"
LEGAL = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "LICENSES/MIT.txt", "LICENSES/Apache-2.0.txt",
         "LICENSES/MiaAI-Lab-MIT.txt")
# Answers the three calls smoke.sh makes; the Darwin-only Mach-O import check is out of scope.
NATIVE = f"""#!/bin/sh
case "$*" in
    --version) echo 'tensorfold-native {VERSION}' ;;
    --help) echo 'tensorfold-native serve MODEL' ;;
    'serve --help') echo 'usage: tensorfold serve MODEL' ;;
    *) exit 2 ;;
esac
"""


MYELIN_NATIVE = f"""#!/bin/sh
case "$*" in
    --version) echo 'tensorfold-native {VERSION}' ;;
    --help) echo 'tensorfold-native serve MODEL' ;;
    'serve --help') echo 'usage: tensorfold serve MODEL' ;;
    'settings hive status') echo 'Myelin Hive off' ;;
    'settings hive status --json') echo '{{"schema":"tensorfold.myelin.hive.v1","mode":"off"}}' ;;
    'settings hive --help') echo 'status contribute fetch sync off' ;;
    *) exit 2 ;;
esac
"""


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("sh"), "smoke.sh fixture runs on Linux")
class SmokeLegalFileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="smoke-legal-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def archive(self, omit=None, platform="linux-x86_64", dsv41=None, dsv41_mode=0o755, native=NATIVE):
        archive_name = f"tensorfold-{VERSION}-{platform}"
        label = "-".join(p for p in [platform, (omit or "all").replace("/", "-"), "dsv41" if dsv41 is not None else "no-dsv41", oct(dsv41_mode)] if p)
        build = self.root / ("build-" + label)
        stage = build / archive_name
        files = {"bin/tensorfold-native": native.encode(), "VERSION": (VERSION + "\n").encode()}
        if dsv41 is not None:
            files["bin/tensorfold-dsv41"] = dsv41.encode()
        for name in LEGAL:
            if name != omit:
                files[name] = ("synthetic legal fixture: " + name + "\n").encode()
        for name, data in files.items():
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            (stage / name).write_bytes(data)
        (stage / "bin/tensorfold-native").chmod(0o755)
        if dsv41 is not None:
            (stage / "bin/tensorfold-dsv41").chmod(dsv41_mode)
        sums = "".join(f"{hashlib.sha256(files[name]).hexdigest()}  ./{name}\n" for name in sorted(files))
        (stage / "SHA256SUMS").write_text(sums)
        archive = build / (archive_name + ".tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(stage, arcname=archive_name)
        archive.with_name(archive.name + ".sha256").write_text(
            f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n")
        return archive

    def smoke(self, archive):
        receipts = self.root / "receipts"
        receipts.mkdir(exist_ok=True)
        env = {"PATH": "/usr/bin:/bin", "TMPDIR": str(receipts)}
        return subprocess.run(["sh", str(SMOKE), str(archive), VERSION], env=env, capture_output=True, text=True)

    def test_complete_archive_passes(self):
        run = self.smoke(self.archive())
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("PASS " + NAME, run.stdout)

    def test_each_missing_legal_file_is_refused(self):
        for name in LEGAL:
            with self.subTest(missing=name):
                run = self.smoke(self.archive(omit=name))
                self.assertNotEqual(run.returncode, 0, run.stdout)
                self.assertNotIn("PASS", run.stdout)

    def test_macos_archive_requires_executable_dsv41_and_checks_version(self):
        missing = self.smoke(self.archive(platform="macos-arm64"))
        self.assertNotEqual(missing.returncode, 0, missing.stdout)
        self.assertIn("missing executable bin/tensorfold-dsv41", missing.stderr)

        valid = self.smoke(self.archive(platform="macos-arm64", dsv41=NATIVE))
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertIn(f"PASS tensorfold-{VERSION}-macos-arm64", valid.stdout)

        bad_version = self.smoke(self.archive(platform="macos-arm64", dsv41=NATIVE.replace(VERSION, "0.0.0")))
        self.assertNotEqual(bad_version.returncode, 0, bad_version.stdout)

        non_exec = self.smoke(self.archive(platform="macos-arm64", dsv41=NATIVE, dsv41_mode=0o644))
        self.assertNotEqual(non_exec.returncode, 0, non_exec.stdout)

    def test_linux_archive_verifies_bundled_dsv41_when_present(self):
        for platform in ("linux-x86_64", "linux-aarch64"):
            with self.subTest(platform=platform):
                valid = self.smoke(self.archive(platform=platform, dsv41=NATIVE))
                self.assertEqual(valid.returncode, 0, valid.stderr)
                self.assertIn(f"PASS tensorfold-{VERSION}-{platform}", valid.stdout)

                bad_version = self.smoke(self.archive(platform=platform, dsv41=NATIVE.replace(VERSION, "0.0.0")))
                self.assertNotEqual(bad_version.returncode, 0, bad_version.stdout)

                non_exec = self.smoke(self.archive(platform=platform, dsv41=NATIVE, dsv41_mode=0o644))
                self.assertNotEqual(non_exec.returncode, 0, non_exec.stdout)


    def test_myelin_archive_verifies_hive_cli_and_standard_archive_refuses_it(self):
        myelin_ok = self.smoke(self.archive(platform="linux-x86_64-myelin", native=MYELIN_NATIVE))
        self.assertEqual(myelin_ok.returncode, 0, myelin_ok.stderr)
        self.assertIn(f"PASS tensorfold-{VERSION}-linux-x86_64-myelin", myelin_ok.stdout)

        myelin_missing_hive = self.smoke(self.archive(platform="linux-x86_64-myelin", native=NATIVE))
        self.assertNotEqual(myelin_missing_hive.returncode, 0, myelin_missing_hive.stdout)

        standard_with_hive = self.smoke(self.archive(platform="linux-x86_64", native=MYELIN_NATIVE))
        self.assertNotEqual(standard_with_hive.returncode, 0, standard_with_hive.stdout)
        self.assertIn("standard zero-Myelin archive unexpectedly accepted", standard_with_hive.stderr)


if __name__ == "__main__":
    unittest.main()
