"""The FP64 feed-forward's structure: the release config, SiTU's limits, routing's picks and weights, the MoE sum."""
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
    from ernie5_5_ref_moe import MoeConfig, mlp, moe, route, sigmoid, situ_glu

CONFIG = Path(__file__).resolve().parents[2] / 'zig/src/families/ernie5_5/fixtures/config.json'


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class MoeTests(unittest.TestCase):
    def test_the_defaults_are_the_release_config_and_other_forms_are_refused(self):
        c = json.loads(CONFIG.read_text(encoding='utf-8'))
        self.assertEqual(MoeConfig.from_config(c), MoeConfig())
        for key, value in (('moe_shared_expert_gate', True), ('n_group', 2), ('hidden_act', 'silu')):
            with self.assertRaises(ValueError):
                MoeConfig.from_config(dict(c, **{key: value}))

    def test_situ_is_gate_sigmoid_gate_up_near_zero_and_saturates_at_the_betas(self):
        cfg = MoeConfig()
        g, u = np.array([1e-3, -2e-3]), np.array([3e-3, 1e-3])
        np.testing.assert_allclose(situ_glu(g, u, cfg), g * sigmoid(g) * u, rtol=1e-6)
        self.assertAlmostEqual(situ_glu(np.array(200.0), np.array(2000.0), cfg), 4.0 * 25.0, places=10)
        self.assertAlmostEqual(situ_glu(np.array(-200.0), np.array(1.0), cfg), 0.0, places=10)

    def test_routing_picks_by_score_plus_bias_and_weights_by_score(self):
        cfg = MoeConfig(experts=4, top_k=2)
        router = np.array([[2.0], [1.0], [0.0], [-1.0], [2.0], [1.0], [0.0], [-1.0]])  # both halves alike
        score = 2 * sigmoid(np.array([2.0, 1.0, 0.0, -1.0]))
        ids, weights = route(np.ones((1, 1)), router, np.zeros(4), np.ones(4), cfg)
        self.assertEqual(sorted(ids[0]), [0, 1])
        np.testing.assert_allclose(weights[0], score[ids[0]] / score[[0, 1]].sum())
        ids, weights = route(np.ones((1, 1)), router, np.array([0, 0, 0, 5.0]), np.array([1, 1, 1, 3.0]), cfg)
        self.assertEqual(sorted(ids[0]), [0, 3])
        by_id = dict(zip(ids[0], weights[0]))
        self.assertAlmostEqual(by_id[3], 3 * score[3] / (score[0] + score[3]), places=15)

    def test_the_layer_is_fc2_of_the_normed_weighted_experts_plus_the_shared_expert(self):
        cfg = MoeConfig(experts=5, top_k=2)
        g = np.random.default_rng(10)
        hid, lat, inter = 6, 4, 5
        w = {'router': g.normal(size=(10, hid)), 'bias': g.normal(size=5) * 0.1, 'scale': 1 + g.random(5),
             'fc1': g.normal(size=(lat, hid)), 'latent_norm': 1 + 0.1 * g.normal(size=lat),
             'fc2': g.normal(size=(hid, lat)), 's_gate': g.normal(size=(inter, hid)),
             's_up': g.normal(size=(inter, hid)), 's_down': g.normal(size=(hid, inter))}
        ex = [(g.normal(size=(inter, lat)), g.normal(size=(inter, lat)), g.normal(size=(lat, inter))) for _ in range(5)]
        asked = []
        h = g.normal(size=(7, hid))
        out = moe(h, w, lambda e: asked.append(e) or ex[e], cfg)
        ids, weights = route(h, w['router'], w['bias'], w['scale'], cfg)
        self.assertEqual(sorted(asked), sorted(set(ids.ravel().tolist())))
        for t in range(7):
            x = h[t:t + 1] @ w['fc1'].T
            routed = sum(a * mlp(x, *ex[e], cfg) for e, a in zip(ids[t], weights[t]))
            want = rms_norm(routed, w['latent_norm'], cfg.eps) @ w['fc2'].T
            want = want + mlp(h[t:t + 1], w['s_gate'], w['s_up'], w['s_down'], cfg)
            np.testing.assert_allclose(out[t], want[0], rtol=1e-12)


if __name__ == '__main__':
    unittest.main()
