#!/usr/bin/env python3
"""Ensure release version defaults stay synchronized across build.zig.zon and Dockerfile."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent.parent


class ReleaseVersionSyncTest(unittest.TestCase):
    def test_dockerfile_default_matches_build_zig_zon(self) -> None:
        zon = (ROOT / "build.zig.zon").read_text(encoding="utf-8")
        m_zon = re.search(r'\.version\s*=\s*"([^"]+)"', zon)
        self.assertIsNotNone(m_zon, "build.zig.zon missing .version")

        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        m_doc = re.search(r"^ARG\s+TENSORFOLD_VERSION=([^\s]+)", dockerfile, re.MULTILINE)
        self.assertIsNotNone(m_doc, "Dockerfile missing ARG TENSORFOLD_VERSION")

        self.assertEqual(
            m_doc.group(1),
            m_zon.group(1),
            f"Dockerfile ARG TENSORFOLD_VERSION={m_doc.group(1)} lags build.zig.zon {m_zon.group(1)}",
        )


if __name__ == "__main__":
    unittest.main()
