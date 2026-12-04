import json
import unittest

from tensorfold_web import diagnostic, settings


class FieldValidation(unittest.TestCase):
    def test_model_rejects_controls_and_bounds(self):
        for value in ("repo\nline", "repo\rline", "repo\tline", "repo\x1b[31m", "repo\x7f", "repo\x85",
                      "repo\u2028line", "repo\u2029line", "repo\u202eline", "repo\ud800", "x" * 4097):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                settings.validate({"model": value})

    def test_model_preserves_repositories_copies_and_paths(self):
        for value in ("owner/model", "living:my-copy", "/models/Mon mod\u00e8le", "/models/private-\ue000",
                      "C:\\models\\my model", "x" * 4096, None):
            self.assertEqual(settings.validate({"model": value})["model"], value)

    def test_key_rejects_controls_nonascii_and_bounds(self):
        for value in ("key\n", "\tkey", "key\r\nX: value", "key\x1b", "key\x7f", "\u00e9", "x" * 401):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                settings.validate({"api_key": value})

    def test_printable_keys_and_forgetting_keep_their_behavior(self):
        for value in ("q", "short", "x" * 400, "!key~", None):
            self.assertEqual(settings.validate({"api_key": value})["api_key"], value)
        self.assertEqual(settings.validate({"api_key": " key "})["api_key"], "key")


class ShortSecrets(unittest.TestCase):
    def test_short_secrets_and_overlaps_are_redacted_once(self):
        self.assertEqual(diagnostic.redact("q9 u8v w7x6 z5y4x", ["q9", "u8v", "w7x6", "z5y4x"]),
                         "[redacted] [redacted] [redacted] [redacted]")
        self.assertEqual(diagnostic.redact("a abc abcdef", ["a", "abc", "abcdef", "e", ""]),
                         "[redacted] [redacted] [redacted]")
        self.assertEqual(diagnostic.redact("Bearer unknown-token a", ["a"]), "Be[redacted]rer [redacted] [redacted]")

    def test_report_redacts_short_and_escaped_secrets_without_breaking_json(self):
        for secret in ("q9", "u8v", "w7x6", "z5y4x", '"', "\\", "\n", "\u00e9"):
            with self.subTest(secret=repr(secret)):
                doc = diagnostic.report(checks=[], machine={"chip": "prefix " + secret},
                                        info={"error": ["prefix " + secret]}, settings={}, studio_version="test",
                                        log=["bare " + secret, json.dumps(secret)], peers=[], usage={}, secrets=[secret])
                encoded = json.dumps(doc)
                self.assertIsInstance(json.loads(encoded), dict)
                self.assertEqual(doc["engine_log"], ["bare [redacted]", '"[redacted]"'] if secret != '"' else
                                 ["bare [redacted]", "[redacted][redacted][redacted]"])
                self.assertEqual(doc["machine"]["chip"], "prefix [redacted]")


if __name__ == "__main__":
    unittest.main()
