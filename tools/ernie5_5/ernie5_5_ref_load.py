"""ERNIE 5.5's checkpoint for the FP64 reference: safetensors read directly, each block's tensors by role as float64."""
# Names from the release header (zig/src/families/ernie5_5/fixtures) and the vendor's ernie5_5_mapper (model.py).
import json
import struct
from pathlib import Path

import numpy as np

from ernie5_5_ref_formats import fp8_blocks, from_bf16_bits, mxfp4

DTYPES = {'BF16': np.uint16, 'F32': np.float32, 'F8_E4M3': np.uint8, 'I8': np.int8, 'F8_E8M0': np.uint8}


class Checkpoint:
    """A model directory's safetensors shards, each tensor read by name through the index (or the one file)."""

    def __init__(self, root):
        root = Path(root)
        index = root / 'model.safetensors.index.json'
        files = ['model.safetensors']
        if index.exists():
            files = sorted(set(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values()))
        self.tensors = {}
        for f in files:
            path = root / f
            with open(path, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]
                header = json.loads(fh.read(n))
            for name, t in header.items():
                if name != '__metadata__':
                    self.tensors[name] = (path, 8 + n, t)

    def has(self, name):
        """Whether the checkpoint holds `name`."""
        return name in self.tensors

    def shape(self, name):
        """The tensor's stored shape."""
        return tuple(self.tensors[name][2]['shape'])

    def raw(self, name, rows=None):
        """The stored tensor in its numpy dtype (bf16 as uint16, E4M3 and E8M0 as uint8), or just `rows` of it."""
        path, base, t = self.tensors[name]
        dtype, shape = np.dtype(DTYPES[t['dtype']]), tuple(t['shape'])
        start, end = t['data_offsets']
        m = np.memmap(path, dtype=dtype, mode='r', offset=base + start, shape=((end - start) // dtype.itemsize,))
        m = m.reshape(shape)
        return np.array(m if rows is None else m[rows])

    def f64(self, name, rows=None):
        """The tensor as float64: bf16 and fp32 widened, block FP8 times its scale_inv (whole tensors only)."""
        dtype = self.tensors[name][2]['dtype']
        if dtype == 'BF16':
            return from_bf16_bits(self.raw(name, rows))
        if dtype == 'F32':
            return self.raw(name, rows).astype(np.float64)
        if dtype == 'F8_E4M3' and rows is None:
            return fp8_blocks(self.raw(name), self.raw(name + '_scale_inv'))
        raise ValueError(f'{name}: no float64 form for {dtype}' + (' by rows' if rows is not None else ''))

    def mxfp4(self, name):
        """An I8 E2M1 matrix with its E8M0 scale_inv, as float64."""
        return mxfp4(self.raw(name + '.weight'), self.raw(name + '.weight_scale_inv'))


def is_dsa(config, layer):
    """Layers whose compress ratio is not positive run DSA; the others HCA (the vendor's is_dsa_layer)."""
    return config['compress_ratios'][layer] <= 0


def hca_weights(ck, prefix):
    """An HCA layer's attention weights by ernie5_5_ref_hca's roles; prefix as 'model.layers.3.'."""
    p = prefix + 'self_attn.'
    c = p + 'core_attention.'
    names = {'q_down': p + 'linear_q_down_proj.weight', 'kv': p + 'linear_kv_proj.weight',
             'q_up': p + 'linear_q_up_proj.weight', 'q_norm': p + 'q_layernorm.weight',
             'kv_norm': p + 'kv_layernorm.weight', 'sinks': c + 'attn_sink', 'vha_u': p + 'vha_postmix_U',
             'vha_v': p + 'vha_postmix_V', 'wo_a': p + 'linear_o_group_proj', 'gate': p + 'gate_proj.weight',
             'wo_b': p + 'o_proj.weight'}
    if ck.has(c + 'compressor.ape'):  # DSpark's layers attend over a window only, with no compressor
        names.update({'c_wkv': c + 'compressor.linear_wkv.weight', 'c_wgate': c + 'compressor.linear_wgate.weight',
                      'c_norm': c + 'compressor.norm.weight', 'ape': c + 'compressor.ape'})
    return {k: ck.f64(v) for k, v in names.items()}


def dsa_weights(ck, prefix):
    """A DSA layer's attention and indexer weights by ernie5_5_ref_dsa's roles."""
    p = prefix + 'self_attn.'
    i = p + 'core_attention.indexer.'
    names = {'q_a': p + 'q_a_proj.weight', 'kv_a': p + 'kv_a_proj_with_mqa.weight',
             'q_a_norm': p + 'q_a_layernorm.weight', 'kv_a_norm': p + 'kv_a_layernorm.weight',
             'q_b': p + 'q_b_proj.weight', 'kv_b': p + 'kv_b_proj.weight', 'gate': p + 'gate_proj.weight',
             'wo_b': p + 'o_proj.weight', 'sinks': p + 'core_attention.softmax_offset', 'vha_u': p + 'vha_postmix_U',
             'vha_v': p + 'vha_postmix_V', 'ix_wq': i + 'wq_b.weight', 'ix_wk': i + 'wk.weight',
             'ix_w': i + 'weights_proj.weight', 'ix_k_norm': i + 'k_norm.weight', 'ix_k_bias': i + 'k_norm.bias'}
    return {k: ck.f64(v) for k, v in names.items()}


def mhc_weights(ck, prefix, kind):
    """A sublayer's mixes (kind self_attention or mlp): fn from mapping_proj [in, out], scale the alphas, its norm."""
    hc = f'{prefix}{kind}_hyper_connection.'
    scale = np.concatenate([ck.f64(hc + f'alpha_{a}') for a in ('pre', 'post', 'res')])
    norm = 'input_layernorm' if kind == 'self_attention' else 'post_attention_layernorm'
    return {'fn': ck.f64(hc + 'mapping_proj.weight').T, 'base': ck.f64(hc + 'bias'), 'scale': scale,
            'norm': ck.f64(f'{prefix}{norm}.weight')}


def dense_weights(ck, prefix):
    """Layer 0's dense MLP: gate, up and down."""
    p = prefix + 'mlp.'
    return tuple(ck.f64(p + f'{k}_proj.weight') for k in ('gate', 'up', 'down'))


def moe_weights(ck, prefix):
    """A latent MoE layer's weights by ernie5_5_ref_moe's roles, and the callable giving expert e's gate, up, down."""
    p = prefix + 'block_sparse_moe.'
    w = {'router': np.concatenate([ck.f64(p + 'gate.weight'), ck.f64(p + 'gate.weight_1')]),
         'bias': ck.f64(p + 'e_score_correction_bias'), 'scale': ck.f64(p + 'gate.routed_scaling_factor_param'),
         'fc1': ck.f64(p + 'fc1_latent_proj.weight'), 'fc2': ck.f64(p + 'fc2_latent_proj.weight'),
         'latent_norm': ck.f64(p + 'latent_norm.weight'), 's_gate': ck.f64(p + 'shared_experts.w1.weight'),
         's_up': ck.f64(p + 'shared_experts.w3.weight'), 's_down': ck.f64(p + 'shared_experts.w2.weight')}
    return w, lambda e: tuple(ck.mxfp4(p + f'experts.{e}.{k}') for k in ('w1', 'w3', 'w2'))


def head_weights(ck, prefix='model.'):
    """hc_head's fn (stored [in, out]), base and scale, and the final norm."""
    h = prefix + 'mhc_contract.hc_head_'
    return {'fn': ck.f64(h + 'fn').T, 'base': ck.f64(h + 'base'), 'scale': ck.f64(h + 'scale'),
            'norm': ck.f64(prefix + 'norm.weight')}
