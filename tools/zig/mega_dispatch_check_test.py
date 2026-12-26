"""The engines launch what their rounds say, and the checker notices when either of them moves."""
from copy import deepcopy
import re
import unittest

import mega_dispatch_check as check


class MegaDispatchCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.programs = check.programs((check.ROOT / check.PROGRAMS).read_text())
        cls.sources = {w.path: (check.ROOT / w.path).read_text() for w in check.WALKS}

    def problems(self, programs=None, sources=None):
        return check.problems(check.ROOT, programs or self.programs, {**self.sources, **(sources or {})})

    def spots(self, w):
        """Where a walk's calls start in its file."""
        text, at = self.sources[w.path], 0
        for name, (_, call) in zip([w.functions[0]] + [None] * len(w.calls), w.calls):
            at = text.index(call, re.search(rf"\bfn {name}\(", text).start() if name else at)
            yield at, call
            at += len(call)

    def test_every_engine_follows_its_round(self):
        self.assertEqual(self.problems(), [])
        self.assertEqual(set(self.programs), {"deepseek_v41", "qwen4_moe", "muse_glimmer", "nemochonk"})

    def test_two_calls_that_change_places_are_noticed(self):
        for w in check.WALKS:
            text, spots = self.sources[w.path], list(self.spots(w))
            for (i, a), (j, b), (left, _), (right, _) in zip(spots, spots[1:], w.calls, w.calls[1:]):
                if left == right:
                    continue
                moved = text[:i] + b + text[i + len(a):j] + a + text[j + len(b):]
                with self.subTest(path=w.path, first=a, second=b):
                    self.assertTrue(self.problems(sources={w.path: moved}))

    def test_a_call_that_is_commented_out_is_gone(self):
        for w in check.WALKS:
            text, (at, call) = self.sources[w.path], list(self.spots(w))[-1]
            if text.count(call) == 1:
                line = text.rindex("\n", 0, at) + 1
                with self.subTest(path=w.path, call=call):
                    self.assertTrue(self.problems(sources={w.path: text[:line] + "//" + text[line:]}))

    def test_a_stop_that_leaves_a_program_or_joins_it_is_noticed(self):
        walked = {(w.family, part) for w in check.WALKS for part in (w.blocks if w.tail == ("-",) else ("open", *w.blocks))}
        for family, program in self.programs.items():
            for part, stops in program.items():
                if (family, part) not in walked:
                    continue
                for i in range(len(stops)):
                    for change in (stops[:i] + stops[i + 1:], stops[:i] + ["mask"] + stops[i:]):
                        programs = deepcopy(self.programs)
                        programs[family][part] = change
                        with self.subTest(family=family, part=part, stops=change):
                            self.assertTrue(self.problems(programs))

    def test_a_part_without_a_walk_and_a_lost_function_are_named(self):
        programs = deepcopy(self.programs)
        programs["muse_glimmer"]["experts"] = ["route"]
        self.assertEqual(self.problems(programs), ["muse_glimmer: no walk covers its experts blocks"])
        path = check.NEMO + "layer.zig"
        found = self.problems(sources={path: self.sources[path].replace("fn runGdp(", "fn runGdpOld(")})
        self.assertIn(f"{path}: no function runGdp", found)

    def test_swapped_calls_are_noticed_even_with_duplicate_fallback_branch(self):
        path = check.QWEN + "gpu_routed.zig"
        text = self.sources[path]
        w = next(w for w in check.WALKS if w.path == path)
        spots = list(self.spots(w))
        for k in (1, 2):
            (i, a), (j, b) = spots[k], spots[k + 1]
            moved = text[:i] + b + text[i + len(a):j] + a + text[j + len(b):]
            found = self.problems(sources={path: moved})
            self.assertTrue(any("appears before" in m for m in found), found)


if __name__ == "__main__":
    unittest.main()
