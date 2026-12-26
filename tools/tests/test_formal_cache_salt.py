"""Differential checks and optional AnTT/Rattle replay for formal/rattle/cache_salt."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = ROOT / "formal" / "rattle" / "cache_salt"
ANTT_LIMITS = ["--step-limit", "10000000000", "--memory-limit", "9GiB", "-j", "3"]
THEOREMS = [
    "CacheSalt.SaltKey.word0_sets_disk_bit",
    "CacheSalt.SaltKey.word0_in_u32",
    "CacheSalt.SaltKey.word0_injective",
    "CacheSalt.SaltKey.word0_mask_injective",
    "CacheSalt.SaltKey.word_later_injective",
    "CacheSalt.SaltKey.word_later_in_u32",
    "CacheSalt.SaltKey.high_bit_word0_collides",
    "CacheSalt.SaltKey.tail_preserved",
    "CacheSalt.CacheRoom.budget_le_cap",
    "CacheSalt.CacheRoom.budget_le_req",
    "CacheSalt.CacheRoom.restoring_never_evicted",
    "CacheSalt.CacheRoom.borrowed_never_evicted",
    "CacheSalt.CacheRoom.evict_strictly_decreases",
    "CacheSalt.CacheRoom.credit_count_bounds",
    "CacheSalt.CacheRoom.credit_count_covers_bytes",
]


def _salt_word0(word: int, mask: int) -> int:
    return 0x8000_0000 | ((word ^ mask) & 0x7FFF_FFFF)


def _salt_word_later(word: int, mask: int) -> int:
    return (word & 0xFFFF_FFFF) ^ (mask & 0xFFFF_FFFF)


def _credit_count(unit: int, units: int, byte_count: int) -> int:
    return min(units, (max(byte_count - 1, 0) // unit) + 1)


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


class FormalCacheSaltTest(unittest.TestCase):
    def test_spec_files_exist_and_avoid_host_paths(self):
        required = [
            SPEC_DIR / "README.md",
            SPEC_DIR / "policy.rt",
            SPEC_DIR / "src" / "Lib.antt",
            SPEC_DIR / "src" / "SaltKey.antt",
            SPEC_DIR / "src" / "CacheRoom.antt",
        ]
        for path in required:
            self.assertTrue(path.is_file(), f"missing {path}")
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("/" + "home/", text)
            self.assertNotIn("/" + "Users/", text)

    def test_python_reference_model_and_planted_controls(self):
        mask = 0x1234_5678
        seen0 = set()
        for w in [0, 1, 2, 42, 0x3FFF_FFFF, 0x7FFF_FFFE, 0x7FFF_FFFF]:
            out = _salt_word0(w, mask)
            self.assertTrue(out & 0x8000_0000)
            self.assertLess(out, 1 << 32)
            self.assertNotIn(out, seen0)
            seen0.add(out)
            self.assertEqual(out, _salt_word0(w | 0x8000_0000, mask))
            self.assertNotEqual(_salt_word_later(w, mask), _salt_word_later(w | 0x8000_0000, mask))

        for unit in (1, 1024, 1 << 20):
            for units in (1, 4, 64):
                cap = unit * units
                for byte_count in (0, 1, unit, unit + 1, cap, cap + 1):
                    cnt = _credit_count(unit, units, byte_count)
                    self.assertGreaterEqual(cnt, 1)
                    self.assertLessEqual(cnt, units)
                    if byte_count <= cap:
                        self.assertLessEqual(byte_count, cnt * unit)

    def test_antt_dual_kernel_and_planted_negative_controls(self):
        cfg = _antt_env()
        if cfg is None:
            self.skipTest("set ANTT_BIN, ANTT_CORE_BIN, and ANTT_STD to replay AnTT proofs")
        antt, core, std = cfg
        with tempfile.TemporaryDirectory(prefix="tf-cache-salt-antt-") as tmp:
            work = Path(tmp)
            shutil.copytree(SPEC_DIR / "src", work / "src")
            project = {
                "name": "CacheSalt",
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

            # Planted negative controls: broken specs must be rejected by AnTT.
            mutations = [
                ("SaltKey.antt", "salt_word0 w m = bit_or (2 ^ 31) (bit_and (bit_xor w m) (2 ^ 31 - 1))", "salt_word0 w m = bit_and (bit_xor w m) (2 ^ 31 - 1)"),
                ("CacheRoom.antt", "clamped_budget cap req = min cap req", "clamped_budget cap req = req"),
                ("CacheRoom.antt", "evictable is_restoring is_borrowed = not is_restoring && not is_borrowed", "evictable is_restoring is_borrowed = not is_borrowed"),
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
            self.skipTest("set RATTLE_VALIDATE to validate and execute policy.rt")
        with tempfile.TemporaryDirectory(prefix="tf-cache-salt-rt-") as tmp:
            out = Path(tmp) / "out"
            res = subprocess.run(
                [validator, str(SPEC_DIR / "policy.rt"), str(out)],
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
