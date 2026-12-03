"""The FP64 mHC's structure: the release config, Sinkhorn's sums, each RMS form, the broadcast, post and MultiMax."""
import json
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from ernie5_5_ref_hca import rms_norm
    from ernie5_5_ref_mhc import MhcConfig, hc_head, multimax, post, pre, sigmoid, streams

CONFIG = Path(__file__).resolve().parents[2] / 'zig/src/families/ernie5_5/fixtures/config.json'


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class MhcTests(unittest.TestCase):
    def setUp(self):
        self.cfg = MhcConfig()
        g = np.random.default_rng(7)
        self.h = 8
        s = self.cfg.streams
        self.residual = g.normal(size=(5, s, self.h))
        self.fn = g.normal(size=(s * (2 + s), s * self.h)) * 0.3
        self.scale = np.array([1.0, 0.7, 1.3])
        self.base = g.normal(size=s * (2 + s)) * 0.1
        self.norm = 1 + 0.1 * g.normal(size=self.h)

    def test_the_defaults_are_the_release_config(self):
        self.assertEqual(MhcConfig.from_config(json.loads(CONFIG.read_text(encoding='utf-8'))), self.cfg)

    def test_sinkhorn_ends_on_columns(self):
        _, comb, _ = pre(self.residual, self.fn, self.scale, self.base, self.norm, self.cfg)
        self.assertTrue(np.all(comb > 0))
        np.testing.assert_allclose(comb.sum(axis=-2), 1, atol=1e-5)
        np.testing.assert_allclose(comb.sum(axis=-1), 1, atol=1e-3)

    def test_pre_divides_by_sqrt_plus_eps_and_hc_head_by_rsqrt_of_mean_plus_eps(self):
        cfg = replace(self.cfg, rms_eps=0.5, hc_eps=0.0)  # a large eps tells the two forms apart, as the vendor's test
        residual = np.array([[[1.0, -1.0], [1.0, -1.0]]])  # mean of squares 1
        fn = np.zeros((8, 4))
        fn[2, 0] = fn[0, 0] = 1.0  # stream 0's post and pre mixes: 1
        post_mix, _, _ = pre(residual, fn, np.ones(3), np.zeros(8), np.ones(2), replace(cfg, streams=2))
        self.assertAlmostEqual(post_mix[0, 0], 2 * sigmoid(1 / 1.5), places=15)
        last = np.array([[[1.0, -1.0], [2.0, -2.0]]])  # mean of squares 2.5
        head_fn = np.array([[1.0, 0, 0, 0], [0, 0, 0, 0]])  # stream 0's weight mix 1, stream 1's 0
        head = hc_head(last, head_fn, np.ones(1), np.zeros(2), np.ones(2), replace(cfg, streams=2))
        w = sigmoid(np.array([1.0, 0.0]) / np.sqrt(2.5 + 0.5))
        np.testing.assert_allclose(head[0], rms_norm(w[0] * last[0, 0] + w[1] * last[0, 1], np.ones(2), 0.5))

    def test_the_broadcast_streams_give_the_normed_row(self):
        row = np.random.default_rng(8).normal(size=(3, self.h))
        _, _, x = pre(streams(row, self.cfg), self.fn, self.scale, self.base, self.norm, self.cfg)
        np.testing.assert_allclose(x, rms_norm(row, self.norm, 0.0), rtol=1e-5)

    def test_post_with_the_identity_and_no_post_mix_keeps_the_streams(self):
        t, s, _ = self.residual.shape
        comb = np.broadcast_to(np.eye(s), (t, s, s))
        out = np.random.default_rng(9).normal(size=(t, self.h))
        np.testing.assert_array_equal(post(out, self.residual, np.zeros((t, s)), comb), self.residual)
        moved = post(out, self.residual, np.ones((t, s)), comb)
        np.testing.assert_allclose(moved - self.residual, np.repeat(out[:, None, :], s, axis=1))

    def test_multimax_pieces(self):
        x = np.array([-2.0, -0.5, 0.0, 0.5, 3.0])
        np.testing.assert_array_equal(multimax(x, np.zeros(4), np.zeros(4)), x)
        np.testing.assert_array_equal(multimax(x, np.array([0.0, 9, -9, 9]), np.array([1.0, 0, 0, 0])),
                                      [0, 0, 0, 0.5, 3])
        np.testing.assert_array_equal(multimax(x, np.array([-9.0, 9, -9, 1]), np.array([0.0, 0, 0, 1])),
                                      [-2, -0.5, 0, 0.5, 7])
        self.assertTrue(np.isnan(multimax(np.array([np.nan]), np.zeros(4), np.ones(4))[0]))


if __name__ == '__main__':
    unittest.main()
