"""Regression tests for SSE JSON depth, chunk/token type, timing, and CLI guards in bench_cache_contention.py."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_cache_contention


def _sse_line(payload, prefix: bytes = b"data: ") -> bytes:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    return prefix + raw + b"\n"


def _sse_chunk(offset, token_ids, extra=None, prefix: bytes = b"data: ") -> bytes:
    payload = {"object": "tensorfold.token.chunk", "version": 1, "offset": offset, "token_ids": token_ids}
    if extra:
        payload.update(extra)
    return _sse_line(payload, prefix=prefix)


def _nested_obj(depth: int) -> bytes:
    return (b'{"a":' * depth) + b"1" + (b"}" * depth)


def _complete_stream(prefixes=(b"data: ",), extra_text="ok", extra_chunk=None, done_prefix=b"data: "):
    lines = [b": sse-comment\n", b"\n"]
    for i in range(6):
        prefix = prefixes[i % len(prefixes)]
        lines.append(_sse_chunk(i, [i + 1], extra=extra_chunk if i == 0 else None, prefix=prefix))
    lines.append(_sse_line({"choices": [{"delta": {"content": extra_text}, "finish_reason": "stop"}]}, prefix=prefixes[-1]))
    lines.append(_sse_line({
        "usage": {"prompt_tokens": 10, "completion_tokens": 6, "prompt_tokens_details": {"cached_tokens": 4}},
    }, prefix=prefixes[0]))
    lines.append(done_prefix + b"[DONE]\n")
    return lines


class BenchCacheContentionGuardsTests(unittest.TestCase):
    def _run_competing(self, lines, parsed_result=None, monotonic_values=None, use_real_parse=True):
        def fake_exchange(_sock, _path, _body, parser):
            return parser(lines)

        def fake_parse(stream, _start):
            list(stream)
            return parsed_result

        recorded = []
        contender_calls = []
        patches = [
            mock.patch.object(bench_cache_contention.client, "exchange", side_effect=fake_exchange),
            mock.patch.object(bench_cache_contention.bench, "record", side_effect=lambda **kw: recorded.append(kw)),
            mock.patch.object(bench_cache_contention.bench, "request", side_effect=lambda *a: contender_calls.append(a)),
        ]
        if not use_real_parse:
            patches.append(mock.patch.object(bench_cache_contention.client, "parse", side_effect=fake_parse))
        if monotonic_values is not None:
            patches.append(mock.patch.object(bench_cache_contention.time, "monotonic", side_effect=monotonic_values))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            bench_cache_contention.competing((None, Path("a.sock")), (None, Path("b.sock")))
        return recorded, contender_calls

    def test_competing_guards_all_sse_spacing_depth_and_escape_boundaries_with_real_parser(self):
        deep_129 = _nested_obj(129)
        cases = (
            ("no_space_deep_129", b"data:" + deep_129 + b"\n", "depth limit"),
            ("multi_space_deep_129", b"data:   \t" + deep_129 + b"\n", "depth limit"),
            ("standard_deep_129", b"data: " + deep_129 + b"\n", "depth limit"),
            ("no_space_nan", b'data:{"object": "tensorfold.token.chunk", "x": NaN}\n', "non-finite"),
            ("multi_space_overflow_float", b'data:   {"object": "tensorfold.token.chunk", "x": 1e309}\n', "non-finite"),
            ("no_space_dup_key", b'data:{"offset": 0, "offset": 1}\n', "duplicate JSON key"),
            ("no_space_non_dict", b"data:[1, 2, 3]\n", "JSON object"),
            ("multi_space_primitive", b"data:  42\n", "JSON object"),
            ("bool_offset", _sse_chunk(True, [1, 2, 3, 4, 5], prefix=b"data:"), "offset must be a non-negative integer"),
            ("neg_offset", _sse_chunk(-1, [1], prefix=b"data:  "), "offset must be a non-negative integer"),
            ("bool_token", _sse_chunk(0, [True], prefix=b"data:"), "token_ids must be a list of uint32"),
            ("missing_tokens", b'data:{"object": "tensorfold.token.chunk", "version": 1, "offset": 0}\n', "token_ids must be a list of uint32"),
        )
        real_loads = json.loads

        def guarded_only_loads(text, *args, **kwargs):
            if "object_pairs_hook" not in kwargs:
                raise AssertionError("raw decoder reached")
            return real_loads(text, *args, **kwargs)

        for label, line, pattern in cases:
            with (
                self.subTest(case=label),
                mock.patch.object(bench_cache_contention.client.json, "loads", side_effect=guarded_only_loads),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                self._run_competing([line], use_real_parse=True)

        nested_127 = json.loads(_nested_obj(127).decode("utf-8"))
        escaped_brackets = ('\\"[' * 100) + '\\\\"' + ("]" * 100)
        for done_prefix in (b"data:", b"data:  "):
            with self.subTest(done_prefix=done_prefix):
                lines = _complete_stream(
                    prefixes=(b"data:", b"data:   \t", b"data: "),
                    extra_text=escaped_brackets,
                    extra_chunk={"meta": nested_127, "note": "[" * 200},
                    done_prefix=done_prefix,
                )
                recorded, contender_calls = self._run_competing(lines, use_real_parse=True)
                self.assertEqual(len(contender_calls), 1)
                self.assertEqual(len(recorded), 1)
                self.assertEqual(recorded[0]["ids"], [1, 2, 3, 4, 5, 6])
                self.assertEqual(recorded[0]["finish"], "stop")

    def test_competing_guards_result_ids_text_and_clock_deltas(self):
        valid_lines = _complete_stream()
        for label, bad_result in (
            ("bool_ids", {"ids": [True, 2], "text": "ok", "usage": {}, "first": 0.1, "finish": "stop"}),
            ("overflow_id", {"ids": [1 << 32], "text": "ok", "usage": {}, "first": 0.1, "finish": "stop"}),
            ("non_str_text", {"ids": [1], "text": 123, "usage": {}, "first": 0.1, "finish": "stop"}),
            ("non_dict", ["not-a-dict"]),
        ):
            with self.subTest(case=label), self.assertRaises(ValueError):
                self._run_competing(valid_lines, parsed_result=bad_result, use_real_parse=False)

        with self.assertRaises(ValueError):
            self._run_competing(
                valid_lines,
                monotonic_values=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, float("nan")],
                use_real_parse=True,
            )

    def test_cli_validates_variants_and_paths_before_creating_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "server"
            exe.write_bytes(b"stub\n")
            model = root / "model"
            model.mkdir()
            logs = root / "logs"

            for argv in (
                [str(exe), str(model), str(logs), "--variants", "   ", "ok"],
                [str(exe), str(model), str(logs), "--variants", "ok", "bad\nval"],
                [str(root / "missing-exe"), str(model), str(logs)],
                [str(exe), str(root / "missing-model"), str(logs)],
            ):
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    bench_cache_contention.main(argv)
                self.assertEqual(caught.exception.code, 2)
                self.assertFalse(logs.exists())


if __name__ == "__main__":
    unittest.main()
