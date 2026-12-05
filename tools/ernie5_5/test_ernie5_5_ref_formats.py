"""The FP64 reference's stored formats: bf16 rounding, the E4M3 table, block FP8 scales and MXFP4 nibbles."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from ernie5_5_ref_formats import E4M3, bf16, fp32, fp8_blocks, from_bf16_bits, mxfp4


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class Bf16Tests(unittest.TestCase):
    def test_every_finite_pattern_is_kept_and_each_midpoint_goes_to_the_even_side(self):
        raw = np.arange(0x7f80, dtype=np.uint16)
        values = from_bf16_bits(raw)
        np.testing.assert_array_equal(bf16(values), values)
        np.testing.assert_array_equal(bf16(-values), -values)
        middle = (values[:-1] + values[1:]) / 2
        even = np.where((raw[:-1] & 1) == 0, values[:-1], values[1:])
        np.testing.assert_array_equal(bf16(middle), even)
        nudge = (values[1:] - values[:-1]) / 1024
        np.testing.assert_array_equal(bf16(middle - nudge), values[:-1])
        np.testing.assert_array_equal(bf16(middle + nudge), values[1:])

    def test_overflow_infinity_nan_and_the_float64_step(self):
        top = from_bf16_bits(0x7f7f)
        self.assertEqual(bf16(top * (1 + 2.0 ** -9)), top)
        self.assertEqual(bf16(top * (1 + 2.0 ** -8)), np.inf)
        self.assertEqual(bf16(-np.inf), -np.inf)
        self.assertTrue(np.isnan(bf16(np.nan)))
        x = 1 + 2.0 ** -8 + 2.0 ** -30  # just above a tie: fp32 first would land on the tie and round to 1
        self.assertEqual(bf16(x), 1 + 2.0 ** -7)
        self.assertEqual(bf16(fp32(x)), 1.0)


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class StoredWeightTests(unittest.TestCase):
    def test_e4m3_codes(self):
        known = {0x00: 0.0, 0x01: 2.0 ** -9, 0x08: 2.0 ** -6, 0x38: 1.0, 0x7e: 448.0, 0xfe: -448.0}
        for code, value in known.items():
            self.assertEqual(E4M3[code], value)
        self.assertTrue(np.isnan(E4M3[0x7f]) and np.isnan(E4M3[0xff]))
        self.assertEqual(np.signbit(E4M3[0x80]), True)
        self.assertEqual(np.isfinite(E4M3).sum(), 254)

    def test_fp8_block_scales_change_at_128(self):
        codes = np.full((130, 260), 0x38, dtype=np.uint8)  # 1.0 everywhere
        scale = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        w = fp8_blocks(codes, scale)
        self.assertEqual((w[127, 127], w[127, 128], w[128, 255], w[129, 259]), (1.0, 2.0, 5.0, 6.0))
        with self.assertRaises(ValueError):
            fp8_blocks(codes, scale[:, :2])

    def test_mxfp4_low_nibble_first_and_e8m0_scales(self):
        packed = np.zeros((1, 16), dtype=np.int8)
        packed[0, 0] = np.uint8(0x9f).view(np.int8)  # input 0: 0xf (-6), input 1: 0x9 (-0.5)
        packed[0, 1] = 0x21  # input 2: 0x1 (0.5), input 3: 0x2 (1.0)
        w = mxfp4(packed, np.array([[128]], dtype=np.uint8))  # 2^(128 - 127)
        np.testing.assert_array_equal(w[0, :4], [-12.0, -1.0, 1.0, 2.0])
        self.assertTrue(np.all(w[0, 4:] == 0))
        self.assertTrue(np.isnan(mxfp4(packed, np.array([[255]], dtype=np.uint8))[0, 0]))
        with self.assertRaises(ValueError):
            mxfp4(packed.astype(np.int16), np.array([[127]], dtype=np.uint8))


if __name__ == '__main__':
    unittest.main()
