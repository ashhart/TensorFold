import unittest

from run_receipt import token_equal


class TokenDigestValidationTests(unittest.TestCase):
    def observation(self, digest, **fields):
        return {"complete": True, "token_sha256": digest, **fields}

    def test_matching_malformed_digests_are_unverified(self):
        for digest in ("bad", "a" * 63, "a" * 65, "g" * 64, "a" * 64 + "\n", True, 123, [1]):
            with self.subTest(digest=digest):
                self.assertIsNone(token_equal(self.observation(digest), self.observation(digest)))

    def test_valid_digests_preserve_equal_and_unequal_results(self):
        left = self.observation("a" * 64)
        self.assertIs(token_equal(left, left), True)
        self.assertIs(token_equal(left, self.observation("b" * 64)), False)

    def test_missing_incomplete_and_failed_evidence_remains_unverified(self):
        valid = self.observation("a" * 64)
        for other in ({"complete": True}, self.observation("a" * 64, complete=False),
                      self.observation("a" * 64, error="interrupted")):
            with self.subTest(other=other):
                self.assertIsNone(token_equal(valid, other))


if __name__ == "__main__":
    unittest.main()
