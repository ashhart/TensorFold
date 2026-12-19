"""Set NEMOCHONK_IMAGE_CHATS_URL to an isolated original Nano server with --vision --prompt-cache-gib 0."""

import base64
import json
import os
import struct
import unittest
from unittest.mock import Mock
import urllib.request
import zlib


URL = os.environ.get("NEMOCHONK_IMAGE_CHATS_URL", "").rstrip("/")


def swatch(width, height, rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = (b"\0" + bytes(rgb) * width) * height
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def user(*parts):
    content = [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]
    return {"role": "user", "content": content}


RED = swatch(168, 112, (255, 0, 0))
GREEN = swatch(112, 168, (0, 255, 0))
BLUE = swatch(140, 84, (0, 0, 255))

# mistral-common 1.13.1 encode_chat_completion, Nano tekken.json at 734979ee6f2e51b194a223139ce58b00f7a6dde2.
PREFIX = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3]
# Frozen rows: [IMG] patches, [IMG_BREAK] between rows, [IMG_END] on the final row.
RED_IDS = ([10] * 6 + [12]) * 3 + [10] * 6 + [13]
GREEN_IDS = ([10] * 4 + [12]) * 5 + [10] * 4 + [13]
BLUE_IDS = ([10] * 5 + [12]) * 2 + [10] * 5 + [13]


def pair(first, second):
    return [user("First:", first, "Second:", second, "Name the colours in order.")]


PAIR_START = PREFIX + [12826, 1058]
PAIR_END = [2239, 1327, 98979, 1320, 5706, 1046, 4]
FORWARD = pair(RED, GREEN), PAIR_START + RED_IDS + [17744, 1058] + GREEN_IDS + PAIR_END
REVERSE = pair(GREEN, RED), PAIR_START + GREEN_IDS + [17744, 1058] + RED_IDS + PAIR_END

# A fixed assistant turn keeps the next prompt independent of the model's wording.
HISTORY = [user("Remember this image.", RED), {"role": "assistant", "content": "OK."}]
NEXT_TURN = PREFIX + RED_IDS + [124187, 1769, 6040, 1046, 4, 9372, 1046, 2, 3]
RECALL = HISTORY + [user("What colour was it?")], NEXT_TURN + [14603, 43949, 2117, 1732, 1063, 4]
COMPARE = "Compare the two colours."
COMPARE_IDS = [58705, 1327, 4195, 98979, 1046, 4]
TRAILING = HISTORY + [user(COMPARE, GREEN)], NEXT_TURN + GREEN_IDS + COMPARE_IDS
REPLACED = HISTORY + [user(COMPARE, BLUE)], NEXT_TURN + BLUE_IDS + COMPARE_IDS
LEADING = HISTORY + [user(GREEN, COMPARE)], NEXT_TURN + GREEN_IDS + COMPARE_IDS


def post(path, **body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


class ImageChats(unittest.TestCase):
    def reply(self, case, send):
        messages, expected = case
        request = {"messages": messages, "reasoning_effort": "high"}
        prompt = send("/tokenize", **request)
        self.assertTrue(all(type(i) is int for i in prompt["tokens"]))
        self.assertEqual(prompt["tokens"], expected)
        self.assertEqual(prompt["count"], len(expected))
        response = send("/v1/chat/completions", **request, temperature=0, max_tokens=32, draft=False,
                        return_token_ids=True)
        usage = response["usage"]
        self.assertEqual(usage["prompt_tokens"], len(expected))
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        self.assertIs(type(cached), int)
        self.assertEqual(cached, 0)
        ids = response["tensorfold"]["token_ids"]
        self.assertIsInstance(ids, list)
        self.assertTrue(ids and all(type(i) is int and 0 <= i < 262144 for i in ids))
        self.assertIs(type(usage["completion_tokens"]), int)
        self.assertEqual(len(ids), usage["completion_tokens"])
        return ids

    def test_frozen_grids_match_pngs_in_message_order(self):
        for messages, expected in (FORWARD, REVERSE, RECALL, TRAILING, REPLACED, LEADING):
            urls = [p["image_url"]["url"] for m in messages if m["role"] == "user"
                    for p in m["content"] if p["type"] == "image_url"]
            self.assertEqual(len(set(urls)), len(urls))
            self.assertEqual(expected.count(13), len(urls))
            start = 0
            for url in urls:
                png = base64.b64decode(url.removeprefix("data:image/png;base64,"), validate=True)
                width, height = struct.unpack_from(">II", png, 16)
                rows = ([10] * (width // 28) + [12]) * (height // 28)
                rows[-1] = 13
                end = expected.index(13, start) + 1
                self.assertEqual(expected[expected.index(10, start):end], rows)
                start = end

    def test_rejects_reordered_images_even_with_the_right_count(self):
        swapped = {"tokens": REVERSE[1], "count": len(FORWARD[1])}
        self.assertEqual(len(swapped["tokens"]), swapped["count"])
        with self.assertRaises(AssertionError):
            self.reply(FORWARD, Mock(return_value=swapped))

    def test_replacement_sends_the_same_history_to_both_routes(self):
        prompt = {"tokens": REPLACED[1], "count": 75}
        usage = {"prompt_tokens": 75, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}}
        response = {"usage": usage, "tensorfold": {"token_ids": [51, 52]}}
        send = Mock(side_effect=[prompt, response])
        self.assertEqual(self.reply(REPLACED, send), [51, 52])
        self.assertEqual([c.args[0] for c in send.call_args_list], ["/tokenize", "/v1/chat/completions"])
        for call in send.call_args_list:
            messages = call.kwargs["messages"]
            self.assertEqual(messages[:-1], RECALL[0][:-1])
            self.assertEqual(messages[-1], user(COMPARE, BLUE))

        for length, cached, ids in ((87, 0, [51, 52]), (75, 1, [51, 52]), (75, 0, [51]), (75, 0, [51, True])):
            usage["prompt_tokens"] = length
            usage["prompt_tokens_details"]["cached_tokens"] = cached
            response["tensorfold"]["token_ids"] = ids
            with self.subTest(length=length, cached=cached, ids=ids), self.assertRaises(AssertionError):
                self.reply(REPLACED, Mock(side_effect=[prompt, response]))

    @unittest.skipUnless(URL, "set NEMOCHONK_IMAGE_CHATS_URL for served image chats")
    def test_interleaved_images(self):
        for name, case in (("red then green", FORWARD), ("green then red", REVERSE)):
            with self.subTest(order=name):
                self.reply(case, post)

    @unittest.skipUnless(URL, "set NEMOCHONK_IMAGE_CHATS_URL for served image chats")
    def test_followup_and_replacement(self):
        self.reply(RECALL, post)
        before = self.reply(TRAILING, post)
        self.reply(REPLACED, post)
        # Tekken v15 moves a lone trailing image ahead of text. Only compare replies for equivalent inputs.
        self.assertEqual(self.reply(LEADING, post), before)


if __name__ == "__main__":
    unittest.main()
