import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bulk_json


class BulkJsonGuardTests(unittest.TestCase):
    def test_loads_rejects_deep_nesting_and_non_text_inputs(self):
        with self.assertRaisesRegex(ValueError, "nesting"):
            bulk_json.loads("[" * 1500 + "0" + "]" * 1500)
        for bad in (None, 123, bytearray(b"{}")):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(ValueError):
                bulk_json.loads(bad)

    def test_dumps_rejects_surrogates_and_deep_nesting(self):
        with self.assertRaises(ValueError):
            bulk_json.dumps({"text": "\ud800"})
        nested = 0
        for _ in range(1500):
            nested = [nested]
        with self.assertRaises(ValueError):
            bulk_json.dumps(nested)

    def test_origin_rejects_empty_query_fragment_port_and_malformed_hosts(self):
        bad_urls = (
            "http://127.0.0.1?",
            "http://127.0.0.1#",
            "http://127.0.0.1/v1?",
            "http://127.0.0.1:",
            "http://[::1]:",
            "http://127.0.0.1:00080",
            "http://127.0.0.1:8_0",
            "http://127.0.0.1:+80",
            "http://[not-ipv6]:8080",
            "http://foo[bar]:8080",
            "http://..",
            "http://-bad",
            "http://host..example",
        )
        for url in bad_urls:
            with self.subTest(url=url), self.assertRaises(ValueError):
                bulk_json.origin(url)
        self.assertEqual(bulk_json.origin("http://[::1]:8011"), "http://[::1]:8011")
        self.assertEqual(bulk_json.origin("https://localhost:443/v1"), "https://localhost")

    def test_entry_rejects_control_characters_in_model(self):
        row = {
            "custom_id": "row-1",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"model": "demo\nheader"},
        }
        with self.assertRaises(ValueError):
            bulk_json.entry(row)

    def test_redact_payload_handles_deep_nesting_tuples_and_invalid_keys(self):
        deep = "sk-secret"
        for _ in range(1500):
            deep = [deep]
        redacted = bulk_json.redact_payload(deep, "sk-secret")
        cur = redacted
        for _ in range(1500):
            cur = cur[0]
        self.assertEqual(cur, "[REDACTED]")
        self.assertEqual(
            bulk_json.redact_payload({"k": ("sk-secret", {"sk-secret": "ok"})}, "sk-secret"),
            {"k": ("[REDACTED]", {"[REDACTED]": "ok"})},
        )
        with self.assertRaises(ValueError):
            bulk_json.redact_payload({"a": "b"}, 123)


if __name__ == "__main__":
    unittest.main()
