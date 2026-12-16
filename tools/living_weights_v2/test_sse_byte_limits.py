import io
import json
import sys
from pathlib import Path
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from living_weights_v2 import transport


class SSEByteLimitTests(unittest.TestCase):
    def events(self, payload):
        client = transport.Client.__new__(transport.Client)
        with mock.patch.object(client, "_open", return_value=io.BytesIO(payload)):
            return tuple(client.events("/fixture", "POST", {}))

    def stream(self, text, repeats=1):
        content = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
        return (b"data: " + content + b"\n\n") * repeats + b"data: [DONE]\n\n", len(content)

    def test_stream_budget_counts_utf8_bytes(self):
        payload, size = self.stream("\u00e9" * 20, 2)
        with mock.patch.object(transport, "SSE_STREAM_LIMIT", size * 2 - 1):
            with self.assertRaisesRegex(transport.TransportError, "SSE stream exceeds"):
                self.events(payload)

    def test_exact_stream_byte_budget_remains_accepted(self):
        payload, size = self.stream("\u00e9" * 20, 2)
        with mock.patch.object(transport, "SSE_STREAM_LIMIT", size * 2):
            events = self.events(payload)
        self.assertEqual([event.data["text"] for event in events], ["\u00e9" * 20] * 2)

    def test_multiline_event_budget_counts_utf8_bytes_and_joined_newlines(self):
        lines = ['{"first":"' + "\u00e9" * 12 + '",', '"second":"' + "\u00e9" * 12 + '"}']
        payload = b"".join(b"data: " + line.encode("utf-8") + b"\n" for line in lines) + b"\ndata: [DONE]\n\n"
        size = len("\n".join(lines).encode("utf-8"))
        with mock.patch.object(transport, "SSE_LINE_LIMIT", size - 1):
            with self.assertRaisesRegex(transport.TransportError, "oversized SSE event"):
                self.events(payload)

    def test_exact_multiline_event_byte_budget_remains_accepted(self):
        lines = ['{"first":"' + "\u00e9" * 12 + '",', '"second":"' + "\u00e9" * 12 + '"}']
        payload = b"".join(b"data: " + line.encode("utf-8") + b"\n" for line in lines) + b"\ndata: [DONE]\n\n"
        with mock.patch.object(transport, "SSE_LINE_LIMIT", len("\n".join(lines).encode("utf-8"))):
            self.assertEqual(len(self.events(payload)), 1)


if __name__ == "__main__":
    unittest.main()
