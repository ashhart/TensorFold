"""bench_prompt16_smallm_tokens builds its default prompt set on tokenizers that split digits."""
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_prompt16_smallm_tokens as prompt16

SOURCE = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")
SPLITS = {"single digits": r"\d", "up to three digits": r"\d{1,3}"}


def tokenizer(digits):
    pattern = re.compile(r"[^\r\n\w]?[^\W\d_]+|" + digits + r"| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    vocab = {}
    return lambda base, text, api_key: [vocab.setdefault(piece, len(vocab)) for piece in pattern.findall(text)]


class FirstTokenTests(unittest.TestCase):
    def test_default_lengths_and_repeats_get_distinct_first_tokens(self):
        for name, digits in SPLITS.items():
            with self.subTest(split=name), patch.object(prompt16, "tokenize", tokenizer(digits)):
                prompts = prompt16.make_prompts("http://127.0.0.1:9", SOURCE, [17, 32, 64, 128], 3, None)
                self.assertEqual(len(prompts), 12)
                self.assertEqual(len({p["prompt_ids"][0] for p in prompts}), 12)
                self.assertEqual([len(p["prompt_ids"]) for p in prompts], [p["rows"] for p in prompts])
                again = prompt16.make_prompts("http://127.0.0.1:9", SOURCE, [17, 32, 64, 128], 3, None,
                                              prior={"prompts": prompts})
                self.assertEqual(again, prompts)


if __name__ == "__main__":
    unittest.main()
