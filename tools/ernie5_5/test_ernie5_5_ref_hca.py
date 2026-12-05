"""The FP64 HCA block's structure: the release's config, YaRN, the turn, sinks, causality and what each row sees."""
import json
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from ernie5_5_ref_formats import bf16, fp32
    from ernie5_5_ref_hca import HcaConfig, attend, compress, hca_block, rms_norm, turn, yarn_inv_freq

CONFIG = Path(__file__).resolve().parents[2] / 'zig/src/families/ernie5_5/fixtures/config.json'
TINY = dict(hidden=24, q_lora=12, heads=4, head_dim=16, rope_dim=8, window=2, ratio=4, groups=2, o_lora=6)


def weights(cfg, seed):
    """Random float64 weights by role at cfg's widths."""
    g = np.random.default_rng(seed)
    d, heads = cfg.head_dim, cfg.heads
    shapes = {'q_down': (cfg.q_lora, cfg.hidden), 'kv': (d, cfg.hidden), 'q_up': (heads * d, cfg.q_lora),
              'c_wkv': (d, cfg.hidden), 'c_wgate': (d, cfg.hidden), 'ape': (cfg.ratio, d),
              'wo_a': (cfg.groups * cfg.o_lora, heads // cfg.groups * d), 'gate': (cfg.groups * cfg.o_lora, cfg.q_lora),
              'wo_b': (cfg.hidden, cfg.groups * cfg.o_lora), 'vha_u': (heads, 3), 'vha_v': (heads, 3)}
    w = {k: g.normal(size=s) / np.sqrt(s[-1]) for k, s in shapes.items()}
    for k, n in (('q_norm', cfg.q_lora), ('kv_norm', d), ('c_norm', d)):
        w[k] = 1 + 0.1 * g.normal(size=n)
    w['sinks'] = g.normal(size=heads)
    return w


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class PieceTests(unittest.TestCase):
    def test_the_defaults_are_the_release_config(self):
        self.assertEqual(HcaConfig.from_config(json.loads(CONFIG.read_text(encoding='utf-8'))), HcaConfig())

    def test_yarn_keeps_dims_up_to_15_and_interpolates_from_25(self):
        c = HcaConfig()
        inv = yarn_inv_freq(c.theta, c.rope_dim, c.factor, c.original, c.beta_fast, c.beta_slow)
        plain = 1 / c.theta ** (np.arange(0, 64, 2) / 64)
        np.testing.assert_array_equal(inv[:16], plain[:16])
        np.testing.assert_allclose(inv[25:], plain[25:] / 16, rtol=1e-15)
        self.assertTrue(np.all((inv[16:25] < plain[16:25]) & (inv[16:25] > plain[16:25] / 16)))
        np.testing.assert_allclose(yarn_inv_freq(c.theta, 64, 1.0, c.original, 32, 1), plain, rtol=1e-15)

    def test_the_fp32_frequencies_turn_by_a_float32_table(self):
        c = HcaConfig()
        args = (c.theta, c.rope_dim, c.factor, c.original, c.beta_fast, c.beta_slow)
        inv, inv32 = yarn_inv_freq(*args), yarn_inv_freq(*args, fp32=True)
        self.assertEqual(inv32.dtype, np.float32)
        np.testing.assert_allclose(inv32, inv, rtol=2 ** -21)  # a few float32 roundings from the float64 steps
        x = np.zeros((3, 64))
        x[:, 0::2] = 1  # every pair (1, 0): the turn writes cos and sin
        pos = np.array([1, 4096, 65535])
        y, y64 = turn(x, inv32, pos), turn(x, inv, pos)
        np.testing.assert_array_equal(fp32(y), y)
        a = (pos.astype(np.float32)[:, None] * inv32).astype(np.float64)  # the angle rounded to float32, then cos
        np.testing.assert_array_equal(y[:, 0::2], fp32(np.cos(a)))
        np.testing.assert_allclose(y, y64, rtol=0, atol=1e-2)
        self.assertGreater(np.abs(y[2] - y64[2]).max(), 1e-6)  # at 65535 the float32 angle has moved

    def test_the_turn_moves_only_the_last_columns_and_turns_back(self):
        x = np.random.default_rng(1).normal(size=(5, 3, 16))
        inv = yarn_inv_freq(1e4, 8, 1.0, 4096, 32, 1)
        pos = np.arange(5)[:, None] * 7
        y = turn(x, inv, pos)
        np.testing.assert_array_equal(y[..., :8], x[..., :8])
        np.testing.assert_array_equal(y[0], x[0])
        np.testing.assert_allclose(turn(y, inv, pos, inverse=True), x, rtol=0, atol=1e-14)
        np.testing.assert_allclose(y[..., 8::2] ** 2 + y[..., 9::2] ** 2, x[..., 8::2] ** 2 + x[..., 9::2] ** 2)

    def test_a_sink_is_one_more_zero_valued_key(self):
        keys = np.random.default_rng(2).normal(size=(6, 16))
        q = np.zeros((2, 16))
        np.testing.assert_allclose(attend(q, keys, np.array([-np.inf, 0.0]), 1.0),
                                   [keys.mean(axis=0), keys.sum(axis=0) / 7], rtol=1e-14)

    def test_compressed_rows_come_from_full_blocks_turned_at_their_start(self):
        cfg = HcaConfig(**TINY)
        w = weights(cfg, 3)
        h = np.random.default_rng(4).normal(size=(11, cfg.hidden))
        inv = yarn_inv_freq(cfg.theta, cfg.rope_dim, cfg.factor, cfg.original, cfg.beta_fast, cfg.beta_slow)
        rows = compress(h, w, cfg, inv)
        self.assertEqual(rows.shape, (2, cfg.head_dim))
        flat = dict(w, c_wgate=np.zeros_like(w['c_wgate']), ape=np.zeros_like(w['ape']))  # equal scores: the mean
        mean = (h[4:8] @ w['c_wkv'].T).mean(axis=0)
        np.testing.assert_allclose(compress(h, flat, cfg, inv)[1], turn(rms_norm(mean, w['c_norm'], cfg.eps), inv, 4))
        self.assertEqual(compress(h[:3], w, cfg, inv).shape, (0, cfg.head_dim))


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class BlockTests(unittest.TestCase):
    def setUp(self):
        self.cfg = HcaConfig(**TINY)
        self.w = weights(self.cfg, 5)
        self.h = np.random.default_rng(6).normal(size=(12, self.cfg.hidden))
        self.out = hca_block(self.h, self.w, self.cfg)

    def changed_rows(self, row):
        h = self.h.copy()
        h[row] += 1.0
        return np.any(hca_block(h, self.w, self.cfg) != self.out, axis=1)

    def test_shape_and_causality(self):
        self.assertEqual(self.out.shape, (12, self.cfg.hidden))
        self.assertTrue(np.all(np.isfinite(self.out)))
        np.testing.assert_array_equal(self.changed_rows(7)[:7], False)

    def test_a_row_reaches_later_rows_through_the_window_then_its_block(self):
        # row 0 is in rows 0 and 1's windows (2 wide), then from row 3 on in compressed row 0 (tokens 0 .. 3)
        np.testing.assert_array_equal(self.changed_rows(0), [True, True, False] + [True] * 9)
        # row 5 is in rows 5 and 6's windows, then from row 7 on in compressed row 1 (tokens 4 .. 7)
        np.testing.assert_array_equal(self.changed_rows(5), [False] * 5 + [True] * 7)

    def test_the_post_mix_at_rank_zero_mixes_nothing(self):
        cfg = self.cfg
        w = dict(self.w, vha_u=np.zeros_like(self.w['vha_u']))
        mixed = dict(self.w, vha_v=np.zeros_like(self.w['vha_v']))
        np.testing.assert_array_equal(hca_block(self.h, w, cfg), hca_block(self.h, mixed, cfg))
        self.assertFalse(np.array_equal(hca_block(self.h, w, cfg), self.out))


    def test_the_bf16_points_land_on_bf16_near_the_float64_block(self):
        rounded = hca_block(self.h, self.w, self.cfg, bf16)
        np.testing.assert_array_equal(bf16(rounded), rounded)
        rel = np.abs(rounded - self.out) / np.sqrt(np.mean(self.out ** 2, axis=1, keepdims=True))
        self.assertTrue(0 < rel.max() < 0.05)


if __name__ == '__main__':
    unittest.main()
