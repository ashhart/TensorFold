import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import image_cache_turns as ict
from lfm3.serve_check import solid_png


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


class ChangedImageTests(unittest.TestCase):
    def run_changed(self, cached=(0, 3, 96, 4), *, fresh=False, drift=False, altered_length=False, opener=100):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.png"
            a.write_bytes(solid_png(255, 0, 0))
            b.write_bytes(solid_png(0, 0, 255))
            args = ["image_cache_turns.py", "--only", "changed", "--image", str(a), "--image-b", str(b)]
            if fresh:
                args += ["--fresh-url", "http://fresh"]
            seen, references = [], []
            image_b = ict.data_url(b)

            def ask(base, model, messages, tokens, key):
                first = messages[0]["content"]
                picture = None if isinstance(first, str) else first[0]["image_url"]["url"]
                changed = picture == image_b
                reference = base == "http://fresh"
                (references if reference else seen).append(messages)
                if not picture:
                    index = 0
                elif changed:
                    index = 3
                else:
                    index = 1 if len(messages) == 1 else 2
                return {"complete": True, "cached_tokens": 0 if reference else cached[index],
                        "prompt_tokens": (20, opener, 160, 160 + int(altered_length))[index],
                        "token_sha256": ("b" if reference and changed and drift else "a") * 64}

            with patch.object(sys, "argv", args), patch.object(ict, "ask", side_effect=ask), \
                    patch.object(ict, "memory", return_value={}), contextlib.redirect_stdout(io.StringIO()) as log, \
                    patch.object(ict.urllib.request, "urlopen", return_value=FakeResponse(b'{"data":[{"id":"m"}]}')):
                status = ict.main()
            if fresh:
                self.assertEqual(references, seen)
            return status, log.getvalue(), seen

    def test_changed_alone_primes_and_replays_a_before_editing_only_the_image(self):
        status, _, seen = self.run_changed(fresh=True)
        self.assertEqual(status, 0)
        self.assertEqual(len(seen), 4)
        control, prime, warm, edit = seen
        self.assertEqual(control, [ict.user(ict.QUESTIONS[0])])
        self.assertEqual(prime, warm[:1])
        self.assertEqual(warm[1:], edit[1:])
        self.assertNotEqual(warm[0]["content"][0], edit[0]["content"][0])

    def test_changed_rejects_stale_reuse_even_with_identical_replies(self):
        for fresh in (False, True):
            with self.subTest(fresh=fresh):
                status, log, _ = self.run_changed((0, 3, 96, 96), fresh=fresh)
                self.assertEqual(status, 1)
                self.assertIn("FAIL changed", log)

    def test_changed_requires_informative_reuse_and_matched_lengths(self):
        for counts in ((0, 0, 0, 0), (0, 3, 4, 0), (0, 3, 96, None), (0, 3, True, 0)):
            with self.subTest(counts=counts):
                self.assertEqual(self.run_changed(counts)[0], 1)
        self.assertEqual(self.run_changed(altered_length=True)[0], 1)
        self.assertEqual(self.run_changed(opener=32)[0], 1)

    def test_changed_checks_the_edited_reply_against_fresh(self):
        status, log, _ = self.run_changed(fresh=True, drift=True)
        self.assertEqual(status, 1)
        self.assertIn("turn 4:", log)
        self.assertIn("equal_fresh False", log)

    def test_changed_rejects_identical_bytes_despite_different_mime_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.jpg"
            a.write_bytes(solid_png(255, 0, 0))
            b.write_bytes(a.read_bytes())
            args = ["image_cache_turns.py", "--only", "changed", "--image", str(a), "--image-b", str(b)]
            with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()) as log, \
                    patch.object(ict.urllib.request, "urlopen", side_effect=AssertionError("unexpected request")), \
                    self.assertRaises(SystemExit) as caught:
                ict.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("different", log.getvalue())


class ImageCacheTurnsGuardTests(unittest.TestCase):
    def test_ask_accepts_compact_done_and_null_choices_and_null_error(self):
        stream = b"".join([
            b'data: {"choices": null, "error": null}\n',
            b'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],'
            b' "usage": {"prompt_tokens": 10, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 4}},'
            b' "tensorfold": {"token_ids": [7], "prefill_seconds": 0.1}}\n',
            b"data:[DONE]\n",
        ])
        with patch.object(ict.urllib.request, "urlopen", return_value=FakeResponse(stream)):
            out = ict.ask("http://127.0.0.1:8080/", "m", [{"role": "user", "content": "hi"}], 8, None)
        self.assertTrue(out["complete"])
        self.assertNotIn("error", out)
        self.assertEqual(out["computed_tokens"], 6)
        self.assertEqual(out["prefill_s"], 0.1)

    def test_ask_guards_non_dict_chunk_and_invalid_cached_tokens(self):
        bad_chunk = b'data: ["not-a-dict"]\ndata: [DONE]\n'
        with patch.object(ict.urllib.request, "urlopen", return_value=FakeResponse(bad_chunk)):
            out = ict.ask("http://127.0.0.1:8080", "m", [{"role": "user", "content": "hi"}], 8, None)
        self.assertFalse(out["complete"])
        self.assertIn("error", out)

        bad_usage = b"".join([
            b'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],'
            b' "usage": {"prompt_tokens": 10, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 20}},'
            b' "tensorfold": "not-a-dict"}\n',
            b"data: [DONE]\n",
        ])
        with patch.object(ict.urllib.request, "urlopen", return_value=FakeResponse(bad_usage)):
            out2 = ict.ask("http://127.0.0.1:8080", "m", [{"role": "user", "content": "hi"}], 8, None)
        self.assertIsNone(out2.get("computed_tokens"))
        self.assertIsNone(out2.get("prefill_s"))

    def test_scenarios_and_unexercised_reject_invalid_turns_booleans_and_empty_rows(self):
        for bad_turns in (0, -1, True):
            with self.subTest(bad_turns=bad_turns), self.assertRaises(ValueError):
                ict.scenarios("data:image/png;base64,AA==", None, bad_turns)
        self.assertIsNotNone(ict.unexercised("text", [], 0))
        bool_fresh = [{"turn": 1, "fresh_cached_tokens": False, "cached_tokens": 0}]
        self.assertIsNotNone(ict.unexercised("text", bool_fresh, 0))
        bool_cached = [
            {"turn": 1, "fresh_cached_tokens": 0, "cached_tokens": 0},
            {"turn": 2, "fresh_cached_tokens": 0, "cached_tokens": True},
        ]
        self.assertIsNotNone(ict.unexercised("text", bool_cached, 0))
        str_cached = [
            {"turn": 1, "fresh_cached_tokens": 0, "cached_tokens": 0},
            {"turn": 2, "fresh_cached_tokens": 0, "cached_tokens": "5"},
        ]
        self.assertIsNotNone(ict.unexercised("text", str_cached, 0))

    def test_main_validates_cli_flags_and_counts_incomplete_streams_as_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "a.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            for extra in (["--turns", "0"], ["--tokens", "0"], ["--only", "bogus"]):
                with self.subTest(extra=extra), patch.object(
                    sys, "argv", ["image_cache_turns.py", "--image", str(img), *extra]
                ), patch.object(
                    ict.urllib.request, "urlopen", side_effect=AssertionError("urlopen must not run")
                ), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        ict.main()
                    self.assertEqual(caught.exception.code, 2)

            seen_urls = []
            def fake_urlopen(req, timeout=30):
                seen_urls.append(req.full_url)
                if req.full_url.endswith("/v1/models"):
                    return FakeResponse(json.dumps({"data": [{"id": "m1"}]}).encode())
                if req.full_url.endswith("/v1/memory"):
                    return FakeResponse(b"{}")
                return FakeResponse(b'data: {"choices": [{"delta": {"content": "cut"}}]}\n')

            with patch.object(
                sys, "argv",
                ["image_cache_turns.py", "--url", "http://127.0.0.1:8080/", "--image", str(img), "--turns", "1", "--only", "text"],
            ), patch.object(ict.urllib.request, "urlopen", side_effect=fake_urlopen), contextlib.redirect_stdout(io.StringIO()):
                rc = ict.main()
            self.assertEqual(rc, 1)
            self.assertTrue(all("//v1/" not in u for u in seen_urls))

            def empty_models(req, timeout=30):
                return FakeResponse(b'{"data": []}')

            with patch.object(
                sys, "argv", ["image_cache_turns.py", "--image", str(img), "--turns", "1", "--only", "text"]
            ), patch.object(ict.urllib.request, "urlopen", side_effect=empty_models), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    ict.main()
                self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
