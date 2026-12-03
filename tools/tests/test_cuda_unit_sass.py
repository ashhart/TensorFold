"""cuda_unit_sass: per-function SASS hashes ignore addresses and encodings; any change, loss or surprise fails."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cuda_unit_sass as sc  # noqa: E402

SASS = """
\tcode for sm_120
\t\tFunction : kept
\t.headerflags\t@"EF_CUDA_VIRTUAL_SM(EF_CUDA_SM120)"
        /*0000*/                   LDC R1, c[0x0][0x37c] ;              /* 0x0000df00ff017b82 */
        /*0010*/                   EXIT ;                               /* 0x000000000000794d */
\t\t..........
\t\tFunction : {fn}
        /*0000*/                   {op} R2, R2, 0x1 ;                     /* 0x0000000102027810 */
\t\t..........
"""


def dump(fn="extra", op="IADD3"):
    return SASS.replace("{fn}", fn).replace("{op}", op)


def parsed(*texts):
    out = {}
    for arch, text in texts:
        for (_, fn), h in sc.parse_sass(text).items():
            out[(arch, fn)] = h
    return out


class ParseTest(unittest.TestCase):
    def test_functions_hash_instructions_without_addresses(self):
        a = sc.parse_sass(dump())
        self.assertEqual({"kept", "extra"}, {fn for _, fn in a})
        moved = dump().replace("/*0010*/", "/*0020*/").replace("0x000000000000794d", "0x000000000000794e")
        self.assertEqual(a, sc.parse_sass(moved))

    def test_a_changed_instruction_changes_the_hash(self):
        self.assertNotEqual(sc.parse_sass(dump(op="IADD3"))[("?", "extra")], sc.parse_sass(dump(op="IMAD"))[("?", "extra")])


class CompareTest(unittest.TestCase):
    def test_identical_trees_pass(self):
        b = parsed(("sm_120", dump()))
        ok, lines = sc.compare(b, dict(b), [])
        self.assertTrue(ok, lines)

    def test_expected_new_function_passes_on_every_arch(self):
        b = {("sm_86", "u:kept"): "1", ("sm_120", "u:kept"): "2"}
        h = {**b, ("sm_86", "u:w2"): "3", ("sm_120", "u:w2"): "4"}
        self.assertTrue(sc.compare(b, h, ["w2"])[0])

    def test_changed_function_fails(self):
        ok, lines = sc.compare({("sm_120", "u:kept"): "1"}, {("sm_120", "u:kept"): "2"}, [])
        self.assertFalse(ok)
        self.assertIn("  DIFFER sm_120 u:kept", lines)

    def test_unexpected_missing_and_dropped_functions_fail(self):
        b = {("sm_86", "u:kept"): "1", ("sm_120", "u:kept"): "2", ("sm_120", "u:gone"): "5"}
        self.assertFalse(sc.compare(b, {**b, ("sm_120", "u:surprise"): "3"}, [])[0])
        self.assertFalse(sc.compare(b, {**b, ("sm_120", "u:w2"): "3"}, ["w2"])[0])  # missing on sm_86
        h = {k: v for k, v in b.items() if k[1] != "u:gone"}
        ok, lines = sc.compare(b, h, [])
        self.assertFalse(ok)
        self.assertIn("  ONLY BASE sm_120 u:gone", lines)

    def test_nothing_in_common_fails(self):
        self.assertFalse(sc.compare({}, {}, [])[0])


if __name__ == "__main__":
    unittest.main()
