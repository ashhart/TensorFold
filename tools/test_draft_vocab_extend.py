"""draft_vocab_extend with a stand-in tokenizer: every character's script counts, and a base list
that is not in-vocabulary ids is refused by name."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import draft_vocab_extend

CJK = draft_vocab_extend.SCRIPTS["cjk"]
HANGUL = draft_vocab_extend.SCRIPTS["hangul"]


class InScripts(unittest.TestCase):
    def test_empty_text_is_never_in_a_script(self):
        self.assertFalse(draft_vocab_extend.in_scripts("", CJK))

    def test_a_character_in_a_range_anywhere_in_the_text(self):
        self.assertTrue(draft_vocab_extend.in_scripts("hello世界", CJK))
        self.assertTrue(draft_vocab_extend.in_scripts("가", HANGUL))

    def test_latin_text_is_not_cjk(self):
        self.assertFalse(draft_vocab_extend.in_scripts("plain ascii", CJK))

    def test_an_unnamed_or_other_script_character_fails(self):
        self.assertFalse(draft_vocab_extend.in_scripts("∀x∈ℝ", CJK))
        self.assertFalse(draft_vocab_extend.in_scripts("字", HANGUL))

    def test_a_cjk_named_character_after_the_first_counts(self):
        # U+2E80 CJK RADICAL REPEAT and U+30000 CJK UNIFIED IDEOGRAPH-30000 sit outside
        # SCRIPTS["cjk"]: only the Unicode name check admits them, and it must not stop
        # at text[0] or a token like "a⺀" drafts nothing.
        self.assertTrue(draft_vocab_extend.in_scripts("a⺀", CJK))
        self.assertTrue(draft_vocab_extend.in_scripts("ok\U00030000", CJK))

    def test_the_name_check_only_fires_for_a_cjk_range(self):
        self.assertFalse(draft_vocab_extend.in_scripts("⺀", HANGUL))
        self.assertFalse(draft_vocab_extend.in_scripts("\U00030000", HANGUL))


class FakeTokenizer:
    """Decodes id i to texts[i] ("" past the list), matching the calls the tool makes."""

    def __init__(self, texts):
        self.texts = texts

    def get_vocab_size(self, with_added_tokens=True):
        return len(self.texts)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.texts[i] for i in ids if 0 <= i < len(self.texts))


class ExtendMain(unittest.TestCase):
    def run_tool(self, texts, base_lines, *scripts):
        fake = types.ModuleType("tokenizers")
        fake.Tokenizer = types.SimpleNamespace(from_file=lambda path: FakeTokenizer(texts))
        with tempfile.TemporaryDirectory() as d:
            base = Path(d, "base.txt")
            base.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
            out = Path(d, "out.txt")
            argv = ["draft_vocab_extend.py", "tok.json", str(base), str(out)]
            argv += [arg for script in scripts for arg in ("--script", script)]
            with mock.patch.dict(sys.modules, {"tokenizers": fake}), mock.patch.object(sys, "argv", argv), \
                    mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                try:
                    draft_vocab_extend.main()
                    code = 0
                except SystemExit as exc:
                    code = exc.code
            return code, out.read_text().split() if out.exists() else None

    def test_script_ids_merge_into_the_sorted_base(self):
        code, ids = self.run_tool(["a", "字", "b", "你"], ["0"], "cjk")
        self.assertEqual(code, 0)
        self.assertEqual(ids, ["0", "1", "3"])

    def test_a_multi_character_token_is_seen_whole(self):
        # id 2 decodes to "a⺀": the CJK radical is not first, so only the whole-text
        # name check keeps the id draftable.
        code, ids = self.run_tool(["x", "y", "a⺀"], ["0"], "cjk")
        self.assertEqual(code, 0)
        self.assertEqual(ids, ["0", "2"])

    def test_several_scripts_stack(self):
        code, ids = self.run_tool(["a", "字", "가", "b"], ["0"], "cjk", "hangul")
        self.assertEqual(code, 0)
        self.assertEqual(ids, ["0", "1", "2"])

    def test_a_base_id_outside_the_vocabulary_is_refused(self):
        code, ids = self.run_tool(["a", "字"], ["1", "99"], "cjk")
        self.assertEqual(code, 2)
        self.assertIsNone(ids)

    def test_a_negative_base_id_is_refused(self):
        code, ids = self.run_tool(["a", "字"], ["-4"], "cjk")
        self.assertEqual(code, 2)
        self.assertIsNone(ids)

    def test_a_non_numeric_base_line_is_refused(self):
        code, ids = self.run_tool(["a", "字"], ["1", "oops"], "cjk")
        self.assertEqual(code, 2)
        self.assertIsNone(ids)


if __name__ == "__main__":
    unittest.main()
