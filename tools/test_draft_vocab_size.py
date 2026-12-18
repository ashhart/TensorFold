"""draft_vocab text mode with a stand-in tokenizer: a --size the vocabulary cannot fill is refused by name."""
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import draft_vocab


class FakeTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab

    def encode(self, text):
        return types.SimpleNamespace(ids=[1024 + (ord(c) % 8) for c in text])

    def get_vocab_size(self):
        return self.vocab


class DraftVocabSize(unittest.TestCase):
    def run_tool(self, vocab, size):
        fake = types.ModuleType("tokenizers")
        fake.Tokenizer = types.SimpleNamespace(from_file=lambda path: FakeTokenizer(vocab))
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.txt").write_text("draft vocabulary text " * 20, encoding="utf-8")
            out = Path(d, "vocab.txt")
            argv = ["draft_vocab.py", "tok.json", str(out), os.path.join(d, "*.txt"), "--size", str(size),
                    "--keep-below", "16", "--min-count", "1"]
            with mock.patch.dict(sys.modules, {"tokenizers": fake}), mock.patch.object(sys, "argv", argv), \
                    mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                try:
                    draft_vocab.text_main()
                    code = 0
                except SystemExit as exc:
                    code = exc.code
            return code, out.read_text().split() if out.exists() else None

    def test_size_within_the_vocabulary_writes_that_many_ids(self):
        code, ids = self.run_tool(vocab=2048, size=1500)
        self.assertEqual(code, 0)
        self.assertEqual(len(ids), 1500)

    def test_size_above_the_vocabulary_is_refused(self):
        code, ids = self.run_tool(vocab=2048, size=4096)
        self.assertEqual(code, 2)
        self.assertIsNone(ids)


if __name__ == "__main__":
    unittest.main()
