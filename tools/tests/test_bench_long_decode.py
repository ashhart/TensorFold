"""bench_long_decode's fixture and verdict, without a model."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_long_decode as bld


def row(sha="a" * 64, output="c" * 64, state="reused", cached=150000, t=0, complete=True, tool=None):
    return {"complete": complete, "tokens": 256, "cache_state": state, "cached_tokens": cached, "token_sha": sha[:12],
            "token_sha256": sha, "output_sha256": output, "tool_sha256": tool, "error": None, "temperature": t}


FIRST = {"complete": True, "error": None}


class LongDecode(unittest.TestCase):
    def test_fixture_repeats_and_depends_on_size_and_seed(self):
        a = bld.fixture(1000, 1234)
        self.assertEqual(a, bld.fixture(1000, 1234))
        self.assertNotEqual(a[1], bld.fixture(1001, 1234)[1])
        self.assertNotEqual(a[1], bld.fixture(1000, 1235)[1])
        self.assertEqual(len(a[0].split("\n\n")[1].split()), 1000)
        self.assertTrue(a[0].endswith(bld.QUESTION))

    def test_every_reply_must_reuse_the_long_cache(self):
        self.assertTrue(bld.qualify(FIRST, [row(), row()], 139264))
        self.assertFalse(bld.qualify(FIRST, [row(), row(cached=100000)], 139264))
        self.assertFalse(bld.qualify(FIRST, [row(state="cold")]))
        self.assertFalse(bld.qualify(FIRST, [row(complete=False)]))
        self.assertFalse(bld.qualify(FIRST, []))
        self.assertFalse(bld.qualify({"complete": False}, [row()]))

    def test_reference_hashes_must_match_reply_by_reply(self):
        rows = [row(), row(sha="b" * 64, t=1)]
        self.assertTrue(bld.qualify(FIRST, rows, 0, [row(), row(sha="b" * 64, t=1)]))
        self.assertFalse(bld.qualify(FIRST, rows, 0, [row(), row(t=1)]))
        self.assertFalse(bld.qualify(FIRST, rows, 0, [row(), row(sha="b" * 64, t=0)]))
        self.assertFalse(bld.qualify(FIRST, rows, 0, rows[:1]))

    def test_equal_tokens_with_another_output_or_tool_call_fail(self):
        self.assertFalse(bld.qualify(FIRST, [row()], 0, [row(output="d" * 64)]))
        self.assertFalse(bld.qualify(FIRST, [row(output=None)]))
        self.assertFalse(bld.qualify(FIRST, [row(tool="e" * 64)], 0, [row()]))
        self.assertTrue(bld.qualify(FIRST, [row(tool="e" * 64)], 0, [row(tool="e" * 64)]))

    def test_median_decode_speed_by_temperature(self):
        rows = [dict(row(), decode_tps=v) for v in (100, 130, 120)] + [dict(row(t=1), decode_tps=90)]
        self.assertEqual(bld.median_tps(rows, 0), 120)
        self.assertEqual(bld.median_tps(rows, 1), 90)
        self.assertIsNone(bld.median_tps(rows, 0.6))


if __name__ == "__main__":
    unittest.main()
