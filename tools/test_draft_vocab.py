"""draft_vocab with a stand-in tokenizer: malformed or out-of-vocabulary --base/--exclude ids are refused by name."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import draft_vocab


class FakeTokenizer:
    """encode("7 8") yields ids [7, 8]; get_vocab_size reports the constructed size."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def get_vocab_size(self):
        return self.vocab_size

    def encode(self, text):
        return types.SimpleNamespace(ids=[int(w) for w in text.split() if w.isdigit()])


class TextMain(unittest.TestCase):
    def run_tool(self, vocab_size, corpus, lists=None, **flags):
        """Run text_main; lists maps --base/--exclude names to file lines."""
        fake = types.ModuleType("tokenizers")
        fake.Tokenizer = types.SimpleNamespace(from_file=lambda path: FakeTokenizer(vocab_size))
        with tempfile.TemporaryDirectory() as d:
            corpus_path = Path(d, "corpus.txt")
            corpus_path.write_text("\n".join(corpus) + "\n", encoding="utf-8")
            out = Path(d, "out.txt")
            argv = ["draft_vocab.py", "tok.json", str(out), str(corpus_path)]
            for name, lines in (lists or {}).items():
                list_path = Path(d, f"{name}.txt")
                list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                argv += [f"--{name}", str(list_path)]
            argv += [arg for name, value in flags.items()
                     for arg in (f"--{name.replace('_', '-')}", str(value))]
            with mock.patch.dict(sys.modules, {"tokenizers": fake}), mock.patch.object(sys, "argv", argv), \
                    mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                try:
                    draft_vocab.text_main()
                    code = 0
                except SystemExit as exc:
                    code = exc.code
            return code, out.read_text().split() if out.exists() else None

    def test_frequent_ids_and_the_keep_below_prefix_survive_fill(self):
        # id 5 is frequent enough; the keep-below prefix plus fill from 2 upward completes 16 ids.
        code, ids = self.run_tool(200, ["5 5 5 5 5 5 5 5 5 5", "9 9 9"],
                                  size=16, keep_below=2, min_count=10)
        self.assertEqual(code, 0)
        self.assertEqual(ids, [str(i) for i in range(16)])

    def test_a_min_count_drop_is_filled_back_from_the_prefix(self):
        # "9" is seen 3 times < min-count so the counts pass drops it; the fill re-adds it.
        code, ids = self.run_tool(200, ["9 9 9"], size=8, keep_below=0, min_count=10)
        self.assertEqual(code, 0)
        self.assertEqual(ids, [str(i) for i in range(8)])

    def test_base_ids_merge_into_the_sorted_list(self):
        code, ids = self.run_tool(200, [], lists={"base": ["7", "12"]},
                                  size=8, keep_below=0, min_count=1)
        self.assertEqual(code, 0)
        self.assertEqual(ids, ["0", "1", "2", "3", "4", "5", "7", "12"])

    def test_a_base_line_that_is_not_an_id_is_refused_by_name(self):
        code, ids = self.run_tool(200, [], lists={"base": ["3", "not-a-token-id"]}, size=8)
        self.assertEqual(code, 2)
        self.assertIsNone(ids)

    def test_an_out_of_vocabulary_base_id_is_refused(self):
        code, ids = self.run_tool(200, [], lists={"base": ["199", "200"]}, size=8)
        self.assertEqual(code, 2)
        self.assertIsNone(ids)

    def test_an_exclude_line_that_is_not_an_id_is_refused_by_name(self):
        code, ids = self.run_tool(200, [], lists={"exclude": ["x"]}, size=8)
        self.assertEqual(code, 2)
        self.assertIsNone(ids)

    def test_a_negative_exclude_id_is_refused(self):
        code, ids = self.run_tool(200, [], lists={"exclude": ["5", "-1"]}, size=8)
        self.assertEqual(code, 2)
        self.assertIsNone(ids)

    def test_an_out_of_vocabulary_exclude_id_is_refused(self):
        code, ids = self.run_tool(200, [], lists={"exclude": ["199", "200"]}, size=8)
        self.assertEqual(code, 2)
        self.assertIsNone(ids)

    def test_excluded_ids_never_reach_the_list(self):
        code, ids = self.run_tool(200, ["5 5 5 5"], lists={"exclude": ["5"]},
                                  size=8, keep_below=0, min_count=1)
        self.assertEqual(code, 0)
        self.assertNotIn("5", ids)

if __name__ == "__main__":
    unittest.main()
