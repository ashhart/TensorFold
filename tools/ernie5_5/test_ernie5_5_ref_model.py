"""The FP64 model on a tiny 2-layer checkpoint in the release's names and formats: reads, coverage, causality, CLI."""
import json
import re
import struct
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from ernie5_5_ref_formats import E4M3, bf16, fp8_blocks, mxfp4
    from ernie5_5_ref_load import Checkpoint
    from ernie5_5_ref_model import logits, main, teacher_forced

FIXTURES = Path(__file__).resolve().parents[2] / 'zig/src/families/ernie5_5/fixtures'
H, S, VOCAB = 16, 4, 10
TINY = {'hidden_size': H, 'q_lora_rank': 8, 'num_attention_heads': 4, 'head_dim': 8, 'qk_rope_head_dim': 4,
        'sliding_window': 2, 'compress_ratios': [2, -2], 'o_groups': 2, 'o_lora_rank': 4,
        'hybrid_mla_q_lora_rank': 8, 'hybrid_mla_kv_lora_rank': 6, 'hybrid_mla_qk_nope_head_dim': 4,
        'hybrid_mla_qk_rope_head_dim': 4, 'hybrid_mla_v_head_dim': 4, 'hybrid_mla_num_attention_heads': 4,
        'index_n_heads': 2, 'index_head_dim': 8, 'index_topk': 2, 'n_routed_experts': 4, 'num_experts_per_tok': 2,
        'moe_latent_size': 32, 'moe_intermediate_size': 32, 'intermediate_size': 12, 'num_hidden_layers': 2,
        'first_k_dense_replace': 1, 'vocab_size': VOCAB}


def tensors(g):
    """The tiny model's tensors in the release's names: (dtype, stored array) by name."""
    t = {}

    def bf(name, *shape, center=0.0, spread=None):
        x = center + g.normal(size=shape) * (spread if spread is not None else 1 / np.sqrt(shape[-1]))
        t[name] = ('BF16', (bf16(x).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))

    def f32(name, *shape, center=0.0, spread=0.1):
        t[name] = ('F32', (center + spread * g.normal(size=shape)).astype(np.float32))

    def fp8(name, rows, cols, scale_name=None):
        codes = (g.integers(0x28, 0x48, size=(rows, cols)) | (g.integers(0, 2, size=(rows, cols)) << 7))
        t[name] = ('F8_E4M3', codes.astype(np.uint8))
        f32(scale_name or name + '_scale_inv', (rows + 127) // 128, (cols + 127) // 128, center=1 / np.sqrt(cols))

    def fp4(name, rows, cols):
        t[name + '.weight'] = ('I8', g.integers(0, 256, size=(rows, cols // 2)).astype(np.uint8).view(np.int8))
        t[name + '.weight_scale_inv'] = ('F8_E8M0', np.full((rows, cols // 32), 124, dtype=np.uint8))

    for layer in (0, 1):
        p = f'model.layers.{layer}.'
        for norm in ('input_layernorm', 'post_attention_layernorm'):
            bf(p + norm + '.weight', H, center=1.0, spread=0.1)
        for kind in ('self_attention', 'mlp'):
            hc = f'{p}{kind}_hyper_connection.'
            for a in ('pre', 'post', 'res'):
                f32(hc + f'alpha_{a}', 1, center=1.0)
            f32(hc + 'bias', S * (2 + S))
            f32(hc + 'mapping_proj.weight', S * H, S * (2 + S), spread=0.05)
        a = p + 'self_attn.'
        bf(a + 'vha_postmix_U', 4, 3)
        bf(a + 'vha_postmix_V', 4, 3)
    a, c = 'model.layers.0.self_attn.', 'model.layers.0.self_attn.core_attention.'
    f32(c + 'attn_sink', 4, spread=1.0)
    f32(c + 'compressor.ape', 2, 8)
    bf(c + 'compressor.linear_wgate.weight', 8, H)
    bf(c + 'compressor.linear_wkv.weight', 8, H)
    bf(c + 'compressor.norm.weight', 8, center=1.0, spread=0.1)
    bf(a + 'kv_layernorm.weight', 8, center=1.0, spread=0.1)
    bf(a + 'q_layernorm.weight', 8, center=1.0, spread=0.1)
    for name, rows, cols in (('gate_proj.weight', 8, 8), ('linear_kv_proj.weight', 8, H), ('o_proj.weight', H, 8),
                             ('linear_q_down_proj.weight', 8, H), ('linear_q_up_proj.weight', 32, 8)):
        fp8(a + name, rows, cols)
    fp8(a + 'linear_o_group_proj', 8, 16, a + 'linear_o_group_proj_scale_inv')
    m = 'model.layers.0.mlp.'
    fp8(m + 'gate_proj.weight', 12, H)
    fp8(m + 'up_proj.weight', 12, H)
    fp8(m + 'down_proj.weight', H, 12)
    a, i = 'model.layers.1.self_attn.', 'model.layers.1.self_attn.core_attention.indexer.'
    bf(i + 'k_norm.bias', 8, spread=0.1)
    bf(i + 'k_norm.weight', 8, center=1.0, spread=0.1)
    bf(i + 'weights_proj.weight', 2, H)
    bf(i + 'wk.weight', 8, H)
    fp8(i + 'wq_b.weight', 16, 8)
    bf(a + 'core_attention.softmax_offset', 4, spread=1.0)
    bf(a + 'kv_a_layernorm.weight', 6, center=1.0, spread=0.1)
    bf(a + 'q_a_layernorm.weight', 8, center=1.0, spread=0.1)
    for name, rows, cols in (('gate_proj.weight', 16, 8), ('kv_a_proj_with_mqa.weight', 10, H),
                             ('kv_b_proj.weight', 32, 6), ('o_proj.weight', H, 16), ('q_a_proj.weight', 8, H),
                             ('q_b_proj.weight', 32, 8)):
        fp8(a + name, rows, cols)
    e = 'model.layers.1.block_sparse_moe.'
    f32(e + 'e_score_correction_bias', 4)
    f32(e + 'gate.routed_scaling_factor_param', 4, center=1.0)
    bf(e + 'gate.weight', 4, H)
    bf(e + 'gate.weight_1', 4, H)
    bf(e + 'latent_norm.weight', 32, center=1.0, spread=0.1)
    fp8(e + 'fc1_latent_proj.weight', 32, H)
    fp8(e + 'fc2_latent_proj.weight', H, 32)
    for w, rows, cols in (('w1', 32, H), ('w3', 32, H), ('w2', H, 32)):
        fp8(e + f'shared_experts.{w}.weight', rows, cols)
    for x in range(4):
        for w in ('w1', 'w3', 'w2'):
            fp4(e + f'experts.{x}.{w}', 32, 32)
    bf('lm_head.weight', VOCAB, H)
    bf('model.embed_tokens.weight', VOCAB, H, spread=1.0)
    t['model.lm_head.multimax_ranges'] = ('BF16', np.array([0xc0a0, 0x40a0, 0xc120, 0x4120], dtype=np.uint16))
    t['model.lm_head.multimax_ts'] = ('BF16', np.array([0x3dcd, 0x3dcd, 0x3c24, 0x3c24], dtype=np.uint16))
    f32('model.mhc_contract.hc_head_base', S)
    f32('model.mhc_contract.hc_head_fn', S * H, S, spread=0.05)
    f32('model.mhc_contract.hc_head_scale', 1, center=1.0)
    bf('model.norm.weight', H, center=1.0, spread=0.1)
    return t


def write(root, t):
    """One safetensors file and its config.json."""
    header, blobs, at = {}, [], 0
    for name, (dtype, a) in t.items():
        b = np.ascontiguousarray(a).tobytes()
        header[name] = {'dtype': dtype, 'shape': list(a.shape), 'data_offsets': [at, at + len(b)]}
        blobs.append(b)
        at += len(b)
    h = json.dumps(header).encode()
    (root / 'model.safetensors').write_bytes(struct.pack('<Q', len(h)) + h + b''.join(blobs))
    config = dict(json.loads((FIXTURES / 'config.json').read_text(encoding='utf-8')), **TINY)
    (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    return config


def counting(root):
    """The checkpoint, keeping each name it reads in .read."""
    ck = Checkpoint(root)
    ck.read, raw = set(), ck.raw

    def read(name, rows=None):
        ck.read.add(name)
        return raw(name, rows)
    ck.raw = read
    return ck


def pattern(name):
    """A name as the release header writes it: layers as {L}, experts as {E}."""
    return re.sub(r'experts\.\d+\.', 'experts.{E}.', re.sub(r'^model\.layers\.\d+\.', 'model.layers.{L}.', name))


@unittest.skipIf(np is None, 'NumPy is required for the FP64 reference')
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls.dir.name)
        cls.t = tensors(np.random.default_rng(14))
        cls.config = write(cls.root, cls.t)
        cls.ids = [3, 1, 4, 1, 5, 9, 2]
        cls.ck = counting(cls.root)
        cls.lg = logits(cls.ids, cls.ck, cls.config)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_loader_decodes_each_stored_format(self):
        ck = Checkpoint(self.root)
        name = 'model.layers.0.self_attn.linear_q_up_proj.weight'
        np.testing.assert_array_equal(ck.f64(name), fp8_blocks(self.t[name][1], self.t[name + '_scale_inv'][1]))
        self.assertTrue(np.all(np.isfinite(E4M3[self.t[name][1]])))
        e = 'model.layers.1.block_sparse_moe.experts.2.w3'
        np.testing.assert_array_equal(ck.mxfp4(e), mxfp4(self.t[e + '.weight'][1], self.t[e + '.weight_scale_inv'][1]))
        rows = ck.f64('model.embed_tokens.weight', rows=np.array([4, 4, 0]))
        np.testing.assert_array_equal(rows[0], rows[1])
        np.testing.assert_array_equal(rows[2], ck.f64('model.embed_tokens.weight')[0])

    def test_the_model_reads_every_tensor_and_the_names_are_the_releases(self):
        self.assertEqual(self.ck.read, set(self.t))
        release = {line.split()[0] for line in (FIXTURES / 'release_header.txt').read_text(encoding='utf-8')
                   .splitlines()[1:] if not line.startswith('model.mtp.')}
        self.assertEqual({pattern(n) for n in self.t}, release)

    def test_logits_are_causal_and_finite(self):
        self.assertEqual(self.lg.shape, (len(self.ids), VOCAB))
        self.assertTrue(np.all(np.isfinite(self.lg)))
        other = logits(self.ids[:4] + [0, 0, 0], Checkpoint(self.root), self.config)
        # the earlier rows agree up to the matmuls' summation order (an expert's batch of rows changes with the ids)
        np.testing.assert_allclose(other[:4], self.lg[:4], rtol=1e-12, atol=1e-14)
        self.assertGreater(np.abs(other[4:] - self.lg[4:]).max(), 1e-6)

    def test_teacher_forced_rows_and_the_cli(self):
        rows = teacher_forced(self.ids, self.lg)
        self.assertEqual([r['row'] for r in rows], list(range(len(self.ids) - 1)))
        self.assertTrue(all(r['margin'] >= 0 and r['next'] == self.ids[r['row'] + 1] for r in rows))
        (self.root / 'ids.json').write_text(json.dumps(self.ids), encoding='utf-8')
        out = self.root / 'out.json'
        self.assertEqual(main([str(self.root), str(self.root / 'ids.json'), '--layers', '1', '--out', str(out)]), 0)
        report = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual((report['layers'], len(report['top5']), len(report['top5'][0])), (1, len(self.ids), 5))


if __name__ == '__main__':
    unittest.main()
