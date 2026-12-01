"""The FP64 DSpark draft on the tiny checkpoint plus one draft layer: every release name read, the block's reach."""
import re
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from ernie5_5_ref_dspark import draft, hidden
    from ernie5_5_ref_load import Checkpoint
    from ernie5_5_ref_model import logits
    from test_ernie5_5_ref_model import FIXTURES, H, S, VOCAB, counting, pattern, tensors, write

DRAFT = {'dspark_target_layer_ids': [0, 1], 'dspark_block_size': 3, 'dspark_noise_token_id': 7}


def draft_tensors(g, t):
    """The draft's tensors in the release's names, added to the target's t: one draft layer and the DSpark heads."""
    target = 'model.layers.1.'
    for name, value in list(t.items()):  # the draft layer's mHC, norms and MoE as the target's layer 1 holds them
        if name.startswith(target) and '.self_attn.' not in name:
            t['model.mtp.0.' + name[len(target):]] = value
    for name, value in list(t.items()):  # its attention as the target's HCA layer 0, without the compressor
        if name.startswith('model.layers.0.self_attn.') and '.compressor.' not in name:
            t['model.mtp.0.' + name[len('model.layers.0.'):]] = value
    bf = lambda *shape: ('BF16', (np.asarray(g.normal(size=shape) / np.sqrt(shape[-1]), dtype=np.float32)  # noqa: E731
                                  .view(np.uint32) >> 16).astype(np.uint16))
    t['model.mtp.feature_projection.weight'] = ('F8_E4M3', g.integers(0x28, 0x48, size=(H, 2 * H)).astype(np.uint8))
    t['model.mtp.feature_projection.weight_scale_inv'] = ('F32', np.full((1, 1), 1 / np.sqrt(2 * H), np.float32))
    t['model.mtp.feature_norm.weight'] = ('BF16', np.full(H, 0x3f80, np.uint16))
    t['model.mtp.norm.weight'] = ('BF16', np.full(H, 0x3f80, np.uint16))
    t['model.mtp.mhc_contract.hc_head_base'] = ('F32', np.zeros(S, np.float32))
    t['model.mtp.mhc_contract.hc_head_fn'] = ('F32', (0.05 * g.normal(size=(S * H, S))).astype(np.float32))
    t['model.mtp.mhc_contract.hc_head_scale'] = ('F32', np.ones(1, np.float32))
    t['model.mtp.markov_head.markov_w1.weight'] = bf(4, VOCAB)
    t['model.mtp.markov_head.markov_w2.weight'] = bf(VOCAB, 4)
    t['model.mtp.confidence_head.projection.weight'] = bf(1, H + 4)
    return t


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class DsparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls.dir.name)
        cls.t = draft_tensors(np.random.default_rng(15), tensors(np.random.default_rng(14)))
        cls.config = dict(write(cls.root, cls.t), **DRAFT)
        cls.ck = counting(cls.root)
        cls.context = [3, 1, 4, 1, 5]
        cls.tokens, cls.confidence = draft(cls.context, 9, cls.ck, cls.config)
        logits(cls.context, cls.ck, cls.config)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_every_release_name_is_read(self):
        self.assertEqual(self.ck.read, set(self.t))
        release = {line.split()[0] for line in (FIXTURES / 'release_header.txt').read_text(encoding='utf-8')
                   .splitlines()[1:]}
        self.assertEqual({re.sub(r'^model\.mtp\.\d+\.', 'model.mtp.{L}.', pattern(n)) for n in self.t}, release)

    def test_a_block_of_tokens_and_confidences(self):
        self.assertEqual(len(self.tokens), 3)
        self.assertTrue(all(0 <= x < VOCAB for x in self.tokens))
        self.assertEqual(len(self.confidence), 3)
        self.assertTrue(all(0 < c < 1 for c in self.confidence))
        self.assertEqual(len(draft(self.context, 9, Checkpoint(self.root), self.config, n=2)[0]), 2)

    def test_the_block_is_not_causal(self):
        ck = Checkpoint(self.root)
        head, _ = hidden(self.context, 9, ck, self.config)
        other, _ = hidden(self.context, 9, ck, dict(self.config, dspark_noise_token_id=2))
        self.assertGreater(np.abs(other[0] - head[0]).max(), 1e-9)  # row 0 sees the later rows' noise tokens


if __name__ == '__main__':
    unittest.main()
