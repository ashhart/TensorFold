"""drama3_codec_bytes refusals: codec error sites read from git at a revision, and a revision git cannot read."""
import contextlib
import io
import os
import subprocess
import tempfile
import unittest

import drama3_codec_bytes as d3


class Drama3Refusals(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        g = ["git", "-C", self.root, "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(["git", "init", "-q", self.root], check=True)
        path = os.path.join(self.root, "zig/src/families/drama3/cuda/codec.zig")
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            f.write("fn decode() !void {\n    return error.EmptyCodes;\n}\n")
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", "codec"], check=True)

    def refusals(self, rev):
        with contextlib.redirect_stdout(io.StringIO()):
            return d3.refusals(self.root, rev)

    def test_sites_at_a_commit(self):
        self.assertEqual(self.refusals("HEAD"), {"cuda": ["error.EmptyCodes"], "metal": []})

    def test_a_revision_git_cannot_read_is_refused(self):
        with self.assertRaises(SystemExit) as caught:
            self.refusals("no-such-rev")
        self.assertIn("no-such-rev", str(caught.exception.code))


if __name__ == "__main__":
    unittest.main()
