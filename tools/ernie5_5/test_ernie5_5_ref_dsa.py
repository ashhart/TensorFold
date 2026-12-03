"""The FP64 DSA block's structure: the release config, NeoX's turn, the key lists, causality and the indexer's reach."""
import json
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from ernie5_5_ref_dsa import DsaConfig, dsa_block, keys_of, layer_norm, neox

CONFIG = Path(__file__).resolve().parents[2] / 'zig/src/families/ernie5_5/fixtures/config.json'
TINY = dict(hidden=24, q_lora=12, kv_lora=10, nope=6, rope=4, v=5, heads=4, index_heads=3, index_dim=8, topk=3,
            window=2)


def weights(cfg, seed):
    """Random float64 weights by role at cfg's widths."""
    g = np.random.default_rng(seed)
    hd = cfg.nope + cfg.rope
    shapes = {'q_a': (cfg.q_lora, cfg.hidden), 'kv_a': (cfg.kv_lora + cfg.rope, cfg.hidden),
              'q_b': (cfg.heads * hd, cfg.q_lora), 'kv_b': (cfg.heads * (cfg.nope + cfg.v), cfg.kv_lora),
              'gate': (cfg.heads * cfg.v, cfg.q_lora), 'wo_b': (cfg.hidden, cfg.heads * cfg.v),
              'ix_wq': (cfg.index_heads * cfg.index_dim, cfg.q_lora), 'ix_wk': (cfg.index_dim, cfg.hidden),
              'ix_w': (cfg.index_heads, cfg.hidden), 'vha_u': (cfg.heads, 3), 'vha_v': (cfg.heads, 3)}
    w = {k: g.normal(size=s) / np.sqrt(s[-1]) for k, s in shapes.items()}
    for k, n in (('q_a_norm', cfg.q_lora), ('kv_a_norm', cfg.kv_lora), ('ix_k_norm', cfg.index_dim)):
        w[k] = 1 + 0.1 * g.normal(size=n)
    w['ix_k_bias'] = 0.1 * g.normal(size=cfg.index_dim)
    w['sinks'] = g.normal(size=cfg.heads)
    return w


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class PieceTests(unittest.TestCase):
    def test_the_defaults_are_the_release_config(self):
        self.assertEqual(DsaConfig.from_config(json.loads(CONFIG.read_text(encoding='utf-8'))), DsaConfig())

    def test_neox_turns_the_leading_halves_only(self):
        x = np.random.default_rng(11).normal(size=(4, 2, 10))
        inv = 1 / 8e6 ** (np.arange(0, 4, 2) / 4)
        pos = np.arange(4)[:, None] * 5
        y = neox(x, inv, pos)
        np.testing.assert_array_equal(y[..., 4:], x[..., 4:])
        np.testing.assert_array_equal(y[0], x[0])
        np.testing.assert_allclose(y[..., :2] ** 2 + y[..., 2:4] ** 2, x[..., :2] ** 2 + x[..., 2:4] ** 2)

    def test_layer_norm(self):
        y = layer_norm(np.array([[1.0, 2.0, 6.0]]), np.ones(3), np.zeros(3), 0.0)
        np.testing.assert_allclose([y.mean(), y.var()], [0, 1], atol=1e-15)

    def test_a_row_keeps_its_window_and_the_best_older_rows(self):
        cfg = DsaConfig(topk=2, window=3)
        scores = np.array([0.5, 3.0, 1.0, 2.0, 9.0, 9.0, 9.0, 9.0])
        np.testing.assert_array_equal(keys_of(1, scores, cfg), [0, 1])
        np.testing.assert_array_equal(keys_of(3, scores, cfg), [0, 1, 2, 3])  # one older row: row 0
        np.testing.assert_array_equal(keys_of(6, scores, cfg), [1, 3, 4, 5, 6])  # rows 0 .. 3 older: 1 and 3 best


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class BlockTests(unittest.TestCase):
    def setUp(self):
        self.cfg = DsaConfig(**TINY)
        self.w = weights(self.cfg, 12)
        self.h = np.random.default_rng(13).normal(size=(9, self.cfg.hidden))

    def changed_rows(self, cfg, row):
        h = self.h.copy()
        h[row] += 1.0
        return np.any(dsa_block(h, self.w, cfg) != dsa_block(self.h, self.w, cfg), axis=1)

    def test_shape_and_causality(self):
        out = dsa_block(self.h, self.w, self.cfg)
        self.assertEqual(out.shape, (9, self.cfg.hidden))
        self.assertTrue(np.all(np.isfinite(out)))
        np.testing.assert_array_equal(self.changed_rows(self.cfg, 5)[:5], False)

    def test_past_the_window_a_row_reaches_only_through_the_indexer(self):
        np.testing.assert_array_equal(self.changed_rows(replace(self.cfg, topk=0), 0), [True, True] + [False] * 7)
        np.testing.assert_array_equal(self.changed_rows(replace(self.cfg, topk=9), 0), [True] * 9)


if __name__ == '__main__':
    unittest.main()
