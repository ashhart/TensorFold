import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from living_weights_v2.schema import ManifestError, load_manifest


class ProbeOverlapTests(unittest.TestCase):
    def load(self, near_misses):
        fact = {"subject": "Example Workshop", "relation": "city", "answer": "North Harbor",
                "text": "Example Workshop is in North Harbor.", "evidence": "Fictional fixture",
                "questions": ["Where is Example Workshop?", "Which city is the workshop in?"],
                "near_misses": near_misses}
        value = {"schema_version": 1, "model": "local-model", "asserted_by_user": True,
                 "facts": [fact], "anchors": ["What is two plus three?"], "source": "Fixture"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lesson.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            return load_manifest(path)

    def test_positive_probe_cannot_also_be_a_near_miss(self):
        for question in ("Where is Example Workshop?", "  WHERE   is Example Workshop?  "):
            with self.subTest(question=question), self.assertRaisesRegex(ManifestError, "overlap"):
                self.load([question])

    def test_distinct_near_misses_remain_valid(self):
        result = self.load(["Where is Other Workshop?"])
        self.assertEqual(result.facts[0].near_misses, ("Where is Other Workshop?",))
        self.assertEqual(len(result.digest), 64)


if __name__ == "__main__":
    unittest.main()
