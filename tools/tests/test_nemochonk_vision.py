"""Set NEMOCHONK_VISION_URL to a Nano server started with --vision --prompt-cache-gib 0 and native drafts."""

import base64
import json
import os
from pathlib import Path
import unittest
import urllib.request


IMAGES = Path(__file__).resolve().parents[1] / "fixtures" / "nemochonk"
URL = os.environ.get("NEMOCHONK_VISION_URL", "").rstrip("/")
# mistral-common 1.13.1, encode_chat_completion on Nano revision 734979ee6f2e51b194a223139ce58b00f7a6dde2.
PREFIX = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3]
DESCRIBE = ("Describe this image.", [159287, 1769, 6040, 1046, 4])
# The synthetic PNGs have different image grids. Store each repeated row of [IMG] tokens as a width.
CASES = (
    ("chart", 17, 12, "Which fruit sold the most, and how many?",
     [72975, 29338, 19862, 1327, 4633, 1044, 1413, 4087, 5750, 1063, 4]),
    ("scene", 15, 10, "What colour is the sail of the boat?",
     [14603, 43949, 1460, 1327, 108068, 1398, 1327, 54651, 1063, 4]),
    ("code", 21, 9, "What does this code print?", [14603, 4609, 1769, 4830, 4123, 1063, 4]),
)


def cases():
    for name, width, height, question, suffix in CASES:
        png = (IMAGES / f"{name}.png").read_bytes()
        uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        image = {"type": "image_url", "image_url": {"url": uri}}
        grid = ([10] * width + [12]) * (height - 1) + [10] * width + [13]
        for text, tail in (DESCRIBE, (question, suffix)):
            content = [image, {"type": "text", "text": text}]
            yield name, [{"role": "user", "content": content}], PREFIX + grid + tail


def post(path, **body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def reply_ids(response, prompt_length, draft):
    usage, counts = response["usage"], response["speculative"]
    if usage["prompt_tokens"] != prompt_length or usage["prompt_tokens_details"]["cached_tokens"] != 0:
        raise ValueError("expected the full, uncached image prompt")
    ids = response["tensorfold"]["token_ids"]
    if not isinstance(ids, list) or not ids or not all(type(i) is int and i >= 0 for i in ids):
        raise ValueError("missing or malformed reply IDs")
    if len(ids) != usage["completion_tokens"]:
        raise ValueError("incomplete reply IDs")
    proposed, accepted = counts["drafted"], counts["accepted"]
    if type(proposed) is not int or type(accepted) is not int or not 0 <= accepted <= min(proposed, len(ids)):
        raise ValueError("invalid draft counts")
    if draft and not accepted:
        raise ValueError("no draft was accepted")
    if not draft and proposed:
        raise ValueError("plain reply used drafts")
    return ids


class VisionEvidence(unittest.TestCase):
    def test_frozen_prompts(self):
        self.assertEqual([len(ids) for _, _, ids in cases()], [235, 241, 179, 184, 217, 219])

    def test_rejects_unexercised_comparisons(self):
        response = {"usage": {"prompt_tokens": 235, "completion_tokens": 2,
                              "prompt_tokens_details": {"cached_tokens": 0}},
                    "tensorfold": {"token_ids": [42, 76]}, "speculative": {"drafted": 2, "accepted": 1}}
        self.assertEqual(reply_ids(response, 235, True), [42, 76])
        with self.assertRaisesRegex(ValueError, "plain reply"):
            reply_ids(response, 235, False)
        response["speculative"]["accepted"] = 0
        with self.assertRaisesRegex(ValueError, "no draft"):
            reply_ids(response, 235, True)
        response["speculative"]["drafted"] = 0
        self.assertEqual(reply_ids(response, 235, False), [42, 76])
        response["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "uncached"):
            reply_ids(response, 235, False)
        response["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        response["tensorfold"]["token_ids"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            reply_ids(response, 235, False)


@unittest.skipUnless(URL, "set NEMOCHONK_VISION_URL to exercise a vision server")
class ServedVision(unittest.TestCase):
    def test_image_prompts(self):
        for name, messages, expected in cases():
            with self.subTest(image=name, question=messages[0]["content"][1]["text"]):
                tokenized = post("/tokenize", messages=messages)
                self.assertEqual(tokenized.get("tokens") or tokenized.get("ids"), expected)

    def test_drafted_matches_plain(self):
        for name, messages, _ in cases():
            with self.subTest(image=name, question=messages[0]["content"][1]["text"]):
                tokenized = post("/tokenize", messages=messages)
                prompt = tokenized.get("tokens") or tokenized.get("ids")
                self.assertIn(13, prompt, "missing [IMG_END]")
                replies = []
                for draft in (False, True):
                    response = post("/v1/chat/completions", messages=messages, temperature=0, max_tokens=48,
                                    return_token_ids=True, draft=draft)
                    replies.append(reply_ids(response, len(prompt), draft))
                self.assertEqual(replies[0], replies[1])


if __name__ == "__main__":
    unittest.main()
