"""cuda_unit_sass: per-function SASS hashes ignore addresses and encodings; any change, loss or surprise fails."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cuda_unit_sass as sc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

CATALOG = """pub const torch_flags = [_][]const u8{ "-D__CUDA_NO_HALF_OPERATORS__", "-std=c++20" };
const glue = &[_][]const u8{ "-O3", "--fmad=false" };
pub const kernels = [_]Kernel{
    .{ .name = "fast", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 86 },
    .{ .name = "fast_alt", .src = "fast", .flags = &.{ "-O3", "-DALT" } },
    .{ .name = "mma", .flags = glue, .arch_specific = true },
    .{ .name = "volta", .flags = &.{"-O3"}, .min_sm = 70, .max_sm = 70 },
    .{ .name = "mid", .flags = glue, .min_sm = 80, .max_sm = 86 },
    .{ .name = "thor", .flags = glue, .arch_specific = true, .arch_specific_min_sm = 110, .min_sm = 110, .max_sm = 110 },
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
        for unit in ("fast", "mma", "volta", "mid", "thor"):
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

    def gens(self, image, sms):
        cmd = self.cmd(image, sms)
        return None if cmd is None else [a.split("code=")[-1] for a in cmd if a.startswith("-gencode")]

    def test_an_unknown_image_or_sm_stops(self):
        with self.assertRaises(SystemExit):
            self.cmd("tfq9", "121")
        with self.assertRaises(SystemExit):
            self.cmd("fast", "sm_86")

    def test_no_sm_in_range_is_the_builds_empty_image(self):
        self.assertIsNone(self.cmd("fast", "80"))
        self.assertIsNone(self.cmd("volta", sc.SMS))
        self.assertIsNone(self.cmd("thor", "80,86,120,121"))

    def test_the_upper_bound_drops_every_sm_past_max_sm(self):
        self.assertEqual(self.gens("volta", "70,80"), ["sm_70"])
        self.assertEqual(self.gens("mid", "75,80,86,89,120"), ["sm_80", "sm_86"])
        self.assertEqual(self.gens("thor", sc.SMS), ["sm_110a"])

    def test_sm_70_adds_the_deprecated_target_flag_after_fatbin(self):
        self.assertEqual(self.cmd("volta", "70,80")[1:3], ["-fatbin", "-Wno-deprecated-gpu-targets"])
        self.assertNotIn("-Wno-deprecated-gpu-targets", self.cmd("mid", "70,80,86"))

    def test_a_given_a_suffix_is_kept_and_not_doubled(self):
        self.assertEqual(self.gens("fast", "120a,121"), ["sm_120a", "sm_121"])
        self.assertEqual(self.gens("mma", "120a,121"), ["sm_120a", "sm_121a"])

    def test_an_empty_image_is_not_compiled(self):
        with mock.patch.object(sc.subprocess, "run") as run:
            out = os.path.join(self.tree, "volta-head")
            self.assertEqual(sc.dump(str(self.tree), "volta", "nvcc", sc.SMS, out, None), "")
        run.assert_not_called()
        self.assertEqual(Path(out + ".sass").read_text(), "")

    def test_the_same_nvcc_line_as_the_identity_gate(self):
        sms = ",".join(str(s) for s in sc.sid.SMS)
        for image in ("fast", "fast_alt", "mma", "mid"):
            torch, images = sc.sid.catalog(self.tree)
            failed = mock.Mock(returncode=1, stdout="", stderr="")
            with mock.patch.object(sc.sid.subprocess, "run", return_value=failed) as run:
                sc.sid.build(self.tree, torch, images[image], self.tree / f"{image}.fatbin")
            gate = run.call_args[0][0]
            ours = sc.command(str(self.tree), image, sc.sid.NVCC, sms, str(self.tree / f"{image}.fatbin"), None)
            self.assertEqual(gate[gate.index(sc.sid.NVCC):], ours)
        self.assertEqual(self.gens("mid", sms), ["sm_80", "sm_86"])


class BuildCatalogTest(unittest.TestCase):
    """The checkout's own catalog: the Volta images cuda_kernels.zig bounds to sm_70 and its profile tests' cases."""

    def setUp(self):
        self.torch, self.images = sc.sid.catalog(ROOT)

    def gens(self, image, sms):
        cmd = sc.command(str(ROOT), image, "nvcc", sms, "out.fatbin", None)
        return None if cmd is None else [a for a in cmd if a.startswith("-gencode")]

    def test_volta_images_keep_their_upper_bound(self):
        self.assertEqual(self.images["qmm_volta"], sc.sid.Image("qmm_volta", ["-O3"], False, 70, 70))
        self.assertEqual(self.images["prefill_attention_volta"].max_sm, 70)
        self.assertEqual(self.images["qmm"].max_sm, 0)

    def test_qmm_volta_at_sm_70_and_80_builds_only_sm_70(self):
        cmd = sc.command(str(ROOT), "qmm_volta", "nvcc", "70,80", "out.fatbin", None)
        self.assertEqual(self.gens("qmm_volta", "70,80"), ["-gencode=arch=compute_70,code=sm_70"])
        self.assertEqual(cmd[1:3 + len(self.torch) + 1], ["-fatbin", "-Wno-deprecated-gpu-targets", *self.torch, "-O3"])
        self.assertEqual(cmd[-1], f"{ROOT}/zig/kernels/cuda/qmm_volta.cu")

    def test_qmm_volta_at_the_default_sms_is_the_empty_image(self):
        self.assertIsNone(self.gens("qmm_volta", sc.SMS))
        self.assertIsNone(self.gens("prefill_attention_volta", sc.SMS))
        self.assertEqual(sc.sid.gencodes(self.images["qmm_volta"], sc.sid.SMS), [])
        self.assertEqual(len(self.gens("qmm", sc.SMS)), 5)

    def test_the_cases_of_cuda_kernels_zig_profile_tests(self):
        img = sc.sid.Image
        ck, plain, volta = img("ck", [], True, 0), img("p", [], False, 80), img("v", [], False, 70, 70)
        thor_opt, thor_only = img("ta", [], True, 80, 0, 110), img("to", [], True, 110, 110, 110)
        sm = sc.sid.targets
        self.assertEqual(sm(ck, ["120", "121", "86"]), [("120", 120, "a"), ("121", 121, "a"), ("86", 86, "")])
        self.assertEqual(sm(plain, ["120", "75"]), [("120", 120, "")])
        self.assertEqual(sm(volta, ["70", "86"]), [("70", 70, "")])
        self.assertEqual(sm(volta, "80,86,110,120,121".split(",")), [])
        release = "80,86,110,120,121".split(",")
        self.assertEqual([t[0] + t[2] for t in sm(thor_opt, release)], ["80", "86", "110a", "120a", "121a"])
        self.assertEqual([t[0] + t[2] for t in sm(thor_only, release)], ["110a"])


if __name__ == "__main__":
    unittest.main()
