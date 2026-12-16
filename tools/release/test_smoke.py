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


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("sh"), "smoke.sh fixture runs on Linux")
class SmokeLegalFileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="smoke-legal-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def archive(self, omit=None):
        build = self.root / ("build-" + (omit or "all").replace("/", "-"))
        stage = build / NAME
        files = {"bin/tensorfold-native": NATIVE.encode(), "VERSION": (VERSION + "\n").encode()}
        for name in LEGAL:
            if name != omit:
                files[name] = ("synthetic legal fixture: " + name + "\n").encode()
        for name, data in files.items():
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            (stage / name).write_bytes(data)
        (stage / "bin/tensorfold-native").chmod(0o755)
        sums = "".join(f"{hashlib.sha256(files[name]).hexdigest()}  ./{name}\n" for name in sorted(files))
        (stage / "SHA256SUMS").write_text(sums)
        archive = build / (NAME + ".tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(stage, arcname=NAME)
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


if __name__ == "__main__":
    unittest.main()
