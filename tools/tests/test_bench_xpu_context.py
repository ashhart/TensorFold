"""Model-free checks of the exact-length context probe's pass verdict."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_concurrent
import bench_xpu_context

CASE = {"name": "context-4", "kind": "completion", "prompt": [11, 12, 13, 14]}


def reply(pieces):
    chunks = [{"choices": [{"index": 0, "text": piece}]} for piece in pieces]
    chunks.append({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": len(pieces),
                                            "prompt_tokens_details": {"cached_tokens": 0}},
                   "tensorfold": {"token_sha256": "c" * 64}})
    wire = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
    return io.BytesIO(wire + b"data: [DONE]\n\n")


class ObserveTests(unittest.TestCase):
    def observe(self, pieces):
        with patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=lambda *a, **k: reply(pieces)):
            return bench_xpu_context.observe("http://127.0.0.1:8080", "fixture", CASE, len(pieces), 1, False)

    def test_reply_too_short_to_time_fails_instead_of_crashing(self):
        result = self.observe(["a", "b"])
        self.assertFalse(result["passed"])
        self.assertIsNone(result["requests"][0]["decode_tps"])
        self.assertEqual(result["requests"][0]["tokens"], 2)


if __name__ == "__main__":
    unittest.main()
