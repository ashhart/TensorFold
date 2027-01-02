"""Differential checks and optional AnTT/Rattle replay for formal/rattle/bf16_affine4."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = ROOT / "formal" / "rattle" / "bf16_affine4"
ANTT_LIMITS = ["--step-limit", "10000000000", "--memory-limit", "9GiB", "-j", "3"]
THEOREMS = [
    "Bf16Affine4.Bf16Round.non_nan_no_u32_overflow",
    "Bf16Affine4.Bf16Round.non_nan_preserves_sign",
    "Bf16Affine4.Bf16Round.rne_below_half",
    "Bf16Affine4.Bf16Round.rne_above_half",
    "Bf16Affine4.Bf16Round.rne_tie_even",
    "Bf16Affine4.Bf16Round.rne_tie_odd",
    "Bf16Affine4.Bf16Round.round_idempotent",
    "Bf16Affine4.Bf16Round.nan_stays_quiet_nan",
    "Bf16Affine4.Bf16Round.bf16_bits_in_u16",
    "Bf16Affine4.Bf16Round.plain_corrupts_snan_to_inf",
    "Bf16Affine4.Bf16Round.plain_corrupts_neg_nan_to_zero",
    "Bf16Affine4.Bf16Round.fixed_keeps_neg_nan_quiet",
    "Bf16Affine4.Affine4Pack.pack8_in_u32",
    "Bf16Affine4.Affine4Pack.unpack_lane_lt_16",
    "Bf16Affine4.Affine4Pack.unpack_pack8_all",
    "Bf16Affine4.Affine4Pack.pack8_injective",
    "Bf16Affine4.Affine4Pack.group64_word_ratio",
]


def _bf16_bits(u: int) -> int:
    u &= 0xFFFF_FFFF
    if (u & 0x7FFF_FFFF) > 0x7F80_0000:
        return ((u >> 16) | 0x40) & 0xFFFF
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _pack8(codes):
    word = 0
    for i, q in enumerate(codes):
        word |= (q & 0xF) << (4 * i)
    return word


def _unpack_lane(word: int, lane: int) -> int:
    return (word >> (4 * lane)) & 0xF


def _antt_env():
    antt = os.environ.get("ANTT_BIN")
    core = os.environ.get("ANTT_CORE_BIN")
    std = os.environ.get("ANTT_STD")
    if not (antt and core and std):
        return None
    paths = [Path(antt), Path(core), Path(std)]
    if not all(p.exists() for p in paths):
        return None
    return paths[0], paths[1], paths[2]


class FormalBf16Affine4Test(unittest.TestCase):
    def test_spec_files_exist_and_avoid_host_paths(self):
        required = [
            SPEC_DIR / "README.md",
            SPEC_DIR / "oracle.rt",
            SPEC_DIR / "src" / "Lib.antt",
            SPEC_DIR / "src" / "Bf16Round.antt",
            SPEC_DIR / "src" / "Affine4Pack.antt",
        ]
        for path in required:
            self.assertTrue(path.is_file(), f"missing {path}")
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/" + "home/", text)
            self.assertNotIn("/" + "Users/", text)

    def test_python_reference_model_bf16_and_affine4(self):
        cases = [
            (0x0000_0000, 0x0000),
            (0x8000_0000, 0x8000),
            (0x3F80_0000, 0x3F80),
            (0x3F80_8000, 0x3F80),  # tie to even
            (0x3F80_8001, 0x3F81),  # just past tie
            (0x3F81_8000, 0x3F82),  # tie to odd -> rounds up
            (0x7F80_0000, 0x7F80),  # +Inf
            (0xFF80_0000, 0xFF80),  # -Inf
            (0x7F80_0001, 0x7FC0),  # sNaN -> quiet NaN
            (0xFFFF_FFFF, 0xFFFF),  # negative NaN preserved
            (0x7FFF_8001, 0x7FFF),  # positive NaN does not overflow to -0
        ]
        for u, want in cases:
            self.assertEqual(_bf16_bits(u), want, f"u=0x{u:08x}")

        codes = [0, 1, 2, 7, 8, 13, 14, 15]
        word = _pack8(codes)
        self.assertLess(word, 1 << 32)
        for lane, q in enumerate(codes):
            self.assertEqual(_unpack_lane(word, lane), q)

    def test_antt_dual_kernel_and_planted_negative_controls(self):
        cfg = _antt_env()
        if cfg is None:
            self.skipTest("set ANTT_BIN, ANTT_CORE_BIN, and ANTT_STD to replay AnTT proofs")
        antt, core, std = cfg
        with tempfile.TemporaryDirectory(prefix="tf-bf16-affine4-antt-") as tmp:
            work = Path(tmp)
            shutil.copytree(SPEC_DIR / "src", work / "src")
            project = {
                "name": "Bf16Affine4",
                "mounts": {"std": str(std), "native": str(std / "native")},
                "native-extensions": ["nat"],
            }
            (work / "antt-project.json").write_text(json.dumps(project), encoding="utf-8")
            cache = work / "cache"
            env = dict(os.environ, ANTT_CACHE_DIR=str(cache))
            subprocess.run([str(antt), "check", *ANTT_LIMITS, str(work / "src")], env=env, check=True, timeout=180)
            show = [opt for name in THEOREMS for opt in ("--show", name)]
            replay = subprocess.run(
                [str(core), "--kernel", "both", "--allow-native-ext", "nat", *ANTT_LIMITS, *show, str(cache)],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
            lines = replay.stdout.splitlines()
            self.assertEqual([l for l in lines if l.startswith("kernel:")], ["kernel: new", "kernel: proved"])
            self.assertEqual(lines[-1], "passed")
            checked = []
            for idx, line in enumerate(lines):
                if line.startswith("-- it rests on "):
                    self.assertTrue(line.endswith("axioms: none"), line)
                    checked.append(lines[idx - 1].split('"')[1])
            self.assertEqual(checked, THEOREMS)

            # Planted negative controls: wrong RNE rounding bias, dropped NaN quiet bit, or wrong nibble shift.
            mutations = [
                ("Bf16Round.antt", "bf16_non_nan u = (u + 32767 + (u / 2 ^ 16) % 2) / 2 ^ 16", "bf16_non_nan u = (u + 32768) / 2 ^ 16"),
                ("Bf16Round.antt", "bf16_nan_bits u = bit_or (u / 2 ^ 16) 64", "bf16_nan_bits u = u / 2 ^ 16"),
                ("Affine4Pack.antt", "+ q1 * 16", "+ q1 * 8"),
            ]
            for filename, old, new in mutations:
                target = work / "src" / filename
                orig = target.read_text(encoding="utf-8")
                self.assertEqual(orig.count(old), 1)
                try:
                    target.write_text(orig.replace(old, new, 1), encoding="utf-8")
                    res = subprocess.run(
                        [str(antt), "check", *ANTT_LIMITS, str(work / "src")],
                        env=env,
                        text=True,
                        capture_output=True,
                        timeout=180,
                    )
                    self.assertEqual(res.returncode, 1, f"mutation in {filename} was not rejected")
                finally:
                    target.write_text(orig, encoding="utf-8")

    def test_rattle_arm64_validate_and_run(self):
        validator = os.environ.get("RATTLE_VALIDATE")
        if not validator or not Path(validator).exists():
            self.skipTest("set RATTLE_VALIDATE to validate and execute oracle.rt")
        with tempfile.TemporaryDirectory(prefix="tf-bf16-affine4-rt-") as tmp:
            out = Path(tmp) / "out"
            res = subprocess.run(
                [validator, str(SPEC_DIR / "oracle.rt"), str(out)],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
            self.assertIn("PASS application words", res.stdout)
            run = subprocess.run([str(out / "app")], check=False, timeout=30)
            self.assertEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
