import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cache_pool as pool


class PoolTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name) / "credits"

    def test_units_must_be_representable(self):
        for dims in [(0, 0, 16), (96, 0, 16), (96, 100, 16), (96, 70, 16), (95, 64, 16),
                     (96, 64, 0), (65, 4, 1), (8192, 8192, 8192)]:
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                pool.initialize(self.root, *dims)
            self.assertFalse(self.root.exists())

    @unittest.skipUnless(pool.supported(), pool.UNSUPPORTED)
    def test_live_layout_cannot_be_replaced(self):
        import fcntl

        pool.initialize(self.root, 192, 64, 16)
        with self.assertRaises(FileExistsError):
            pool.initialize(self.root, 96, 64, 16)
        self.assertEqual(b"TFPOOL1 16 12 4\n", (self.root / "layout").read_bytes())
        self.assertEqual(0, self.root.stat().st_mode & 0o077)
        for f in self.root.iterdir():
            self.assertEqual(0, f.stat().st_mode & 0o077)
        with (self.root / "unit-0").open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertEqual(16, pool.status(self.root)["observed_reserved_mib"])
            self.assertEqual(16, pool.status(self.root)["observed_reserved_mib"])
        self.assertEqual(0, pool.status(self.root)["observed_reserved_mib"])

    @unittest.skipUnless(pool.supported(), pool.UNSUPPORTED)
    def test_missing_or_aliased_unit(self):
        pool.initialize(self.root, 128, 64, 16)
        path = self.root / "unit-4"
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            pool.status(self.root)
        path.symlink_to("unit-5")
        with self.assertRaises(OSError):
            pool.status(self.root)
        path.unlink()
        os.link(self.root / "unit-5", path)
        with self.assertRaises(ValueError):
            pool.status(self.root)

    @unittest.skipUnless(pool.supported(), pool.UNSUPPORTED)
    def test_crash_returns_credits(self):
        pool.initialize(self.root, 192, 64, 16)
        child = ("import fcntl,sys,time; f = open(sys.argv[1], 'rb'); "
                 "fcntl.flock(f, fcntl.LOCK_EX); print('ok', flush=True); time.sleep(30)")
        with subprocess.Popen([sys.executable, "-c", child, self.root / "unit-7"],
                              stdout=subprocess.PIPE) as proc:
            try:
                self.assertEqual(proc.stdout.readline(), b"ok\n")
                self.assertEqual(16, pool.status(self.root)["observed_reserved_mib"])
            finally:
                proc.kill()
        self.assertEqual(0, pool.status(self.root)["observed_reserved_mib"])

    def test_bool_and_float_dimensions_are_rejected_without_creating_root(self):
        for dims in [(True, True, True), (192.0, 64.0, 16.0), (192, 64.0, 16), (192, True, 16)]:
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                pool.initialize(self.root, *dims)
            self.assertFalse(self.root.exists())
        for dims in [(True, 1, 1), (16.0, 12, 4), (16, 12.0, 4), (16, 12, False)]:
            with self.subTest(raw_dims=dims), self.assertRaises(ValueError):
                pool.dimensions(*dims)

    @unittest.skipUnless(pool.supported(), pool.UNSUPPORTED)
    def test_status_rejects_regular_file_and_handles_short_reads(self):
        regular_file = self.root.parent / "not-a-dir"
        regular_file.write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "directory"):
            pool.status(regular_file)

        pool.initialize(str(self.root), 64, 32, 16)
        real_read = os.read

        def one_byte_read(fd, n):
            return real_read(fd, min(n, 3))

        original = pool.os.read
        try:
            pool.os.read = one_byte_read
            got = pool.status(str(self.root))
        finally:
            pool.os.read = original
        self.assertEqual(got["total_mib"], 64)
        self.assertEqual(got["minimum_mib"], 32)
        self.assertEqual(got["unit_mib"], 16)


if __name__ == "__main__":
    unittest.main()
