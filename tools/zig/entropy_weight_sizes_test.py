"""The reference coder of zig/src/core/entropy_weight.zig: bytes come back, streams equal the Zig test's."""
from array import array
from collections import Counter
import contextlib
import io
import itertools
import json
from pathlib import Path
import random
import struct
import tempfile
import unittest
import zlib

import entropy_weight_sizes as ew

# K3's magnitudes and scales and a Qwen FP8 layer's exponents, in 64ths: the same mixes as entropy_weight_test.zig.
MAGNITUDES = (7, 14, 12, 10, 10, 7, 3, 1)
SCALES = (1, 8, 52, 3)
EXPONENTS = (0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 5, 9, 15, 19, 11, 1)


class Draw:
    """xorshift32, as the Zig test draws."""

    def __init__(self, seed):
        self.s = seed

    def next(self):
        self.s ^= self.s << 13 & 0xFFFFFFFF
        self.s ^= self.s >> 17
        self.s ^= self.s << 5 & 0xFFFFFFFF
        return self.s

    def pick(self, weights):
        left = self.next() >> 26
        for i, w in enumerate(weights):
            if left < w:
                return i
            left -= w
        raise AssertionError("weights do not add up to 64")


def sample(kind, rows, groups, chains, blocks, seed=18):
    d, codes, scales = Draw(seed), bytearray(), b""
    for _ in range(rows * groups * (16 if kind == "mxfp4" else 32)):
        if kind == "mxfp4":
            lo, hi, r = d.pick(MAGNITUDES), d.pick(MAGNITUDES), d.next()
            codes.append(lo | hi << 4 | r >> 28 & 0x08 | r >> 23 & 0x80)
        else:
            e, r = d.pick(EXPONENTS), d.next()
            code = e << 3 | r >> 29 | r >> 21 & 0x80
            codes.append(code ^ 1 if code & 127 == 127 else code)
    if kind == "mxfp4":
        scales = bytes(116 + d.pick(SCALES) for _ in range(rows * groups))
    return ew.Tensor(kind, groups, bytes(codes), scales, chains, blocks)


def coded(t):
    bits = [ew.lengths(n, limit) for _, n, limit in t.counts()]
    stream, starts = ew.encode(t, bits, range(t.strips))
    return bits, stream, starts


def back(t, bits, stream, starts):
    codes, scales = bytearray(len(t.codes)), bytearray(len(t.scales))
    for g, v, s in ew.decode(t, bits, stream, starts, range(t.strips)):
        codes[t.width * g:t.width * (g + 1)] = v
        if s is not None:
            scales[g] = s
    return bytes(codes), bytes(scales)


def crc(values):
    return zlib.crc32(array("I", values).tobytes())


class EntropyWeightTests(unittest.TestCase):
    def test_streams_are_the_ones_the_zig_test_pins(self):
        for kind, want in (("mxfp4", GOLDEN_MXFP4), ("fp8", GOLDEN_FP8)):
            t = sample(kind, 36, 24, 8, 4)
            bits, stream, starts = coded(t)
            self.assertEqual((t.codes, t.scales), back(t, bits, stream, starts))
            stream.extend([0] * ew.LANES)
            self.assertEqual(want, (len(stream), crc(stream), crc(starts), crc(ew.table(t, bits))), kind)

    def test_every_chain_count_and_a_short_last_strip_come_back(self):
        shapes = ((4, 8, 8, 1), (36, 8, 8, 4), (16, 6, 2, 1), (3, 32, 32, 2), (10, 16, 16, 3), (8, 4, 4, 1), (32, 3, 1, 2))
        for kind, shape in itertools.product(("mxfp4", "fp8"), shapes):
            t = sample(kind, *shape, seed=7)
            self.assertEqual((t.codes, t.scales), back(t, *coded(t)), (kind, shape))

    def test_a_changed_word_changes_the_bytes_or_is_refused(self):
        rng = random.Random(3)
        for kind in ("mxfp4", "fp8"):
            t = sample(kind, 8, 16, 8, 1)
            bits, stream, starts = coded(t)
            for at in rng.sample(range(2 * ew.LANES), 12):
                damaged = stream[:] + array("I", [0] * 4096)
                damaged[at] ^= 1 << rng.randrange(32)
                try:
                    self.assertNotEqual((t.codes, t.scales), back(t, bits, damaged, starts))
                except ValueError:
                    continue

    def test_ties_go_to_the_leaf_and_to_the_lower_symbol(self):
        self.assertEqual({1: 3, 2: 3, 3: 2, 4: 2, 5: 2}, ew.lengths({1: 1, 2: 1, 3: 1, 4: 1, 5: 2}, 8))

    def test_limited_codes_are_complete_and_cheapest(self):
        rng = random.Random(5)
        for _ in range(60):
            counts = {s: rng.choice((1, 1, 2, 3, 5, 8, 40, 300)) for s in range(rng.randrange(2, 8))}
            limit = rng.choice((3, 4))
            got = ew.lengths(counts, limit)
            self.assertEqual(1 << limit, sum(1 << limit - n for n in got.values()))
            cost = sum(counts[s] * n for s, n in got.items())
            self.assertEqual(cost, cheapest(sorted(counts.values(), reverse=True), limit))

    def test_a_file_is_measured_and_a_nan_code_is_refused(self):
        t = sample("mxfp4", 64, 32, 8, 4)
        f = sample("fp8", 64, 32, 8, 4)
        nan = bytes([127]) + f.codes[1:]
        parts = {"a.weight_packed": ("U8", [64, 512], t.codes), "a.weight_scale": ("U8", [64, 32], t.scales),
                 "b.weight": ("F8_E4M3", [64, 1024], f.codes), "c.weight": ("F8_E4M3", [64, 1024], nan)}
        header, at = {}, 0
        for name, (dtype, shape, raw) in parts.items():
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(raw)]}
            at += len(raw)
        text = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.safetensors"
            path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(raw for _, _, raw in parts.values()))
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(0, ew.main([str(path), "a.weight_packed", "b.weight", "--jobs", "2"]))
                self.assertEqual(1, ew.main([str(path), "c.weight", "--jobs", "1"]))
        for line, x in zip(out.getvalue().splitlines()[1:3], (t, f)):
            bits, stream, starts = coded(x)
            size = 4 * (len(stream) + ew.LANES + len(starts) + len(ew.table(x, bits)))
            self.assertIn(f" | {len(x.codes) + len(x.scales)} | {size} | ", line)
        self.assertIn("NaN", err.getvalue())


def cheapest(counts, limit):
    """The least cost of any complete code, by trying every sorted list of lengths."""
    best = None
    for sizes in itertools.combinations_with_replacement(range(1, limit + 1), len(counts)):
        if sum(1 << limit - n for n in sizes) == 1 << limit:
            cost = sum(n * c for n, c in zip(sizes, counts))
            best = cost if best is None else min(best, cost)
    return best


GOLDEN_MXFP4 = (3412, 0xCDB69022, 0x4F28FE99, 0x5E80A0E6)
GOLDEN_FP8 = (5842, 0x144530F1, 0x540BCCE0, 0xC5049C53)

if __name__ == "__main__":
    unittest.main()
