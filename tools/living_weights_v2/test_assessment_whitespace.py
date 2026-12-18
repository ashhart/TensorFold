import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from living_weights_v2.assessment import Observation, affirmative_answer, assess
from living_weights_v2.schema import Fact


class RecallWhitespaceTests(unittest.TestCase):
    def test_negation_survives_line_breaks_and_answer_spacing(self):
        for response in ("It is not\nNorth Harbor.", "It is not North   Harbor.",
                         "It is not\tNorth\nHarbor.", "It is not North Harbor."):
            with self.subTest(response=response):
                self.assertFalse(affirmative_answer(response, "North Harbor"))

    def test_uncertainty_survives_wrapped_text(self):
        self.assertFalse(affirmative_answer("I do not\nknow. North Harbor is a guess.", "North Harbor"))
        self.assertFalse(affirmative_answer("Not\tsure; North Harbor.", "North Harbor"))

    def test_assessment_rejects_negated_recall_and_keeps_affirmative_answers(self):
        fact = Fact("Workshop", "city", "North Harbor", "Workshop is in North Harbor.", "Fixture",
                    ("Where is it?", "Which city?"), ("Where is the other workshop?",))
        positives = (Observation("Where is it?", "It is not\nNorth Harbor.", "after-positive"),)
        result = assess(fact, (), positives, (), (), (), ())
        self.assertEqual(result.positives, 0)
        self.assertFalse(result.passed)
        self.assertTrue(affirmative_answer("It is in North\n  Harbor.", "North Harbor"))
        self.assertFalse(affirmative_answer("North Harborish", "North Harbor"))


if __name__ == "__main__":
    unittest.main()
