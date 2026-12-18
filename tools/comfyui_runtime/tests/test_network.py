import http.client
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tf_installer import network, pins

ARCHIVE_URL = f"{pins.RELEASE_BASE}/v1.0.0/tensorfold-1.0.0-linux-aarch64.tar.gz"


class FakeResponse:
    def __init__(self, chunks, status=200, url=ARCHIVE_URL, headers=None, error=None):
        self.chunks = list(chunks)
        self.status = status
        self._url = url
        self.headers = headers or {}
        self.error = error

    def geturl(self):
        return self._url

    def read1(self, n=-1):
        if self.chunks:
            return self.chunks.pop(0)
        if self.error is not None:
            raise self.error
        return b""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    def __init__(self, response):
        self.response = response

    def open(self, request, timeout=None):
        return self.response


class NetworkTests(unittest.TestCase):
    def test_checked_url_rejects_empty_userinfo(self):
        for bad in (
            "https://@github.com/ashhart/TensorFold",
            "https://:@github.com/ashhart/TensorFold",
            "https://user:@github.com/ashhart/TensorFold",
        ):
            with self.subTest(url=bad), self.assertRaises(pins.InstallError):
                network.checked_url(bad)

    def test_download_wraps_http_exception_and_removes_partial_file(self):
        for exc in (http.client.IncompleteRead(b"part", 10), http.client.RemoteDisconnected("closed")):
            with self.subTest(exc=type(exc).__name__), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "archive.tar.gz"
                opener = FakeOpener(FakeResponse([b"partial"], error=exc))
                with self.assertRaises(pins.InstallError):
                    network.download(ARCHIVE_URL, dest, limit=1024, opener=opener)
                self.assertFalse(dest.exists())

    def test_download_removes_partial_file_on_validation_failures(self):
        cases = (
            ("status", FakeResponse([], status=500)),
            ("redirect_host", FakeResponse([b"x"], url="https://example.com/a.tar.gz")),
            ("bad_length", FakeResponse([b"x"], headers={"Content-Length": "not-a-number"})),
            ("oversized", FakeResponse([b"123456"], headers={"Content-Length": "6"})),
            ("truncated", FakeResponse([b"12"], headers={"Content-Length": "5"})),
        )
        for name, resp in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "archive.tar.gz"
                with self.assertRaises(pins.InstallError):
                    network.download(ARCHIVE_URL, dest, limit=4, opener=FakeOpener(resp))
                self.assertFalse(dest.exists())

    def test_download_rejects_invalid_timeout_and_limit(self):
        opener = FakeOpener(FakeResponse([b"ok"]))
        for kwargs in (
            {"limit": 16, "timeout": 0},
            {"limit": 16, "timeout": -1},
            {"limit": 16, "timeout": float("nan")},
            {"limit": 16, "timeout": float("inf")},
            {"limit": 16, "timeout": True},
            {"limit": -1, "timeout": 5},
            {"limit": True, "timeout": 5},
        ):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "archive.tar.gz"
                with self.assertRaises(pins.InstallError):
                    network.download(ARCHIVE_URL, dest, opener=opener, **kwargs)
                self.assertFalse(dest.exists())

    def test_fetch_release_wraps_non_ascii_checksum_as_install_error(self):
        filename = "tensorfold-1.0.0-linux-aarch64.tar.gz"
        release = {
            "version": "1.0.0",
            "filename": filename,
            "assets": {
                filename: {"browser_download_url": ARCHIVE_URL, "size": 4},
                filename + ".sha256": {"browser_download_url": ARCHIVE_URL + ".sha256", "size": 16},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)

            def fake_fetch(url, path, limit):
                path.write_bytes(b"\xff\xfe" + b"0" * 64)
                return path

            with self.assertRaises(pins.InstallError):
                network.fetch_release(work, release, fetch=fake_fetch)


if __name__ == "__main__":
    unittest.main()
