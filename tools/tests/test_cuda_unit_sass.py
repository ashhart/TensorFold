"""cuda_unit_sass: per-function SASS hashes ignore addresses and encodings; any change, loss or surprise fails."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cuda_unit_sass as sc  # noqa: E402

CATALOG = """pub const torch_flags = [_][]const u8{ "-D__CUDA_NO_HALF_OPERATORS__", "-std=c++20" };
const glue = &[_][]const u8{ "-O3", "--fmad=false" };
pub const kernels = [_]Kernel{
    .{ .name = "fast", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 86 },
    .{ .name = "fast_alt", .src = "fast", .flags = &.{ "-O3", "-DALT" } },
    .{ .name = "mma", .flags = glue, .arch_specific = true },
    .{ .name = "volta", .flags = &.{"-O3"}, .min_sm = 70, .max_sm = 70 },
    .{ .name = "thor", .src = "mma", .flags = glue, .arch_specific = true, .arch_specific_min_sm = 110, .min_sm = 80 },
};
"""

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


class CommandTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tree = Path(d.name)
        (self.tree / "zig/build").mkdir(parents=True)
        (self.tree / "zig/kernels/cuda").mkdir(parents=True)
        (self.tree / "zig/build/cuda_kernels.zig").write_text(CATALOG)
        for unit in ("fast", "mma", "volta"):
            (self.tree / f"zig/kernels/cuda/{unit}.cu").write_text("")

    def cmd(self, image, sms):
        return sc.command(str(self.tree), image, "nvcc", sms, "out.fatbin", None)

    def test_the_image_flags_and_its_lowest_sm(self):
        cmd = self.cmd("fast", "80,86,121")
        torch = ["-D__CUDA_NO_HALF_OPERATORS__", "-std=c++20"]
        self.assertEqual(cmd[1:6], ["-fatbin", *torch, "-O3", "--use_fast_math"])
        self.assertEqual([a for a in cmd if a.startswith("-gencode")],
                         ["-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_121,code=sm_121"])
        self.assertEqual(cmd[-1], f"{self.tree}/zig/kernels/cuda/fast.cu")

    def test_an_image_on_another_unit_and_named_flags(self):
        self.assertEqual(self.cmd("fast_alt", "86")[4:6], ["-O3", "-DALT"])
        self.assertEqual(self.cmd("fast_alt", "86")[-1], f"{self.tree}/zig/kernels/cuda/fast.cu")
        self.assertEqual(self.cmd("mma", "86")[4:6], ["-O3", "--fmad=false"])

    def test_arch_specific_images_take_sm_a_from_120(self):
        self.assertEqual([a for a in self.cmd("mma", "86,120,121") if a.startswith("-gencode")],
                         ["-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_120a,code=sm_120a",
                          "-gencode=arch=compute_121a,code=sm_121a"])

    def test_an_unknown_image_or_no_sm_stops(self):
        with self.assertRaises(SystemExit):
            self.cmd("tfq9", "121")
        with self.assertRaises(SystemExit):
            self.cmd("fast", "80")

    def test_a_maximum_sm_keeps_only_the_targets_production_builds(self):
        gens = [a for a in self.cmd("volta", "70,80") if a.startswith("-gencode")]
        self.assertEqual(gens, ["-gencode=arch=compute_70,code=sm_70"])
        with self.assertRaises(SystemExit):
            self.cmd("volta", sc.SMS)  # every default SM is above max_sm 70

    def test_arch_specific_min_sm_moves_the_a_suffix(self):
        self.assertEqual([a for a in self.cmd("thor", "86,110,121") if a.startswith("-gencode")],
                         ["-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_110a,code=sm_110a",
                          "-gencode=arch=compute_121a,code=sm_121a"])

    def test_the_repository_volta_images_keep_their_bound(self):
        root = str(Path(__file__).resolve().parents[2])
        for image in ("qmm_volta", "prefill_attention_volta"):
            gens = [a for a in sc.command(root, image, "nvcc", "70,80", "out.fatbin", None) if a.startswith("-gencode")]
            self.assertEqual(gens, ["-gencode=arch=compute_70,code=sm_70"])
            with self.assertRaises(SystemExit):
                sc.command(root, image, "nvcc", sc.SMS, "out.fatbin", None)

    def test_the_same_nvcc_line_as_the_identity_gate(self):
        sms = ",".join(str(s) for s in sc.sid.SMS)
        for image in ("fast", "fast_alt", "mma"):
            torch, images = sc.sid.catalog(self.tree)
            failed = mock.Mock(returncode=1, stdout="", stderr="")
            with mock.patch.object(sc.sid.subprocess, "run", return_value=failed) as run:
                sc.sid.build(self.tree, torch, images[image], self.tree / f"{image}.fatbin")
            gate = run.call_args[0][0]
            ours = sc.command(str(self.tree), image, sc.sid.NVCC, sms, str(self.tree / f"{image}.fatbin"), None)
            self.assertEqual(gate[gate.index(sc.sid.NVCC):], ours)


if __name__ == "__main__":
    unittest.main()
