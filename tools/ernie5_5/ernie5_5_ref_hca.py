"""ERNIE 5.5's HCA attention block in float64 from its published definition: h in, the block's out before mHC post."""
# Read from baidu/vLLM-ERNIE ba322a5 (Ernie5_5HCAAttentionMixin, VHAPostMix) and vLLM 0.32.0's deepseek_v4.
from dataclasses import dataclass

import numpy as np

from ernie5_5_ref_formats import fp32 as fp32_round


@dataclass(frozen=True)
class HcaConfig:
    """The HCA layer's widths and rope, as config.json gives them."""
    hidden: int = 4096
    q_lora: int = 1024
    heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    window: int = 128
    ratio: int = 128
    groups: int = 8
    o_lora: int = 1024
    eps: float = 1e-6
    theta: float = 160000.0
    factor: float = 16.0
    original: int = 65536
    beta_fast: float = 32.0
    beta_slow: float = 1.0

    @classmethod
    def from_config(cls, c):
        """The released config.json's HCA values: compress_rope_theta and rope_scaling's YaRN."""
        y = c['rope_scaling']
        if y.get('type', y.get('rope_type')) != 'yarn' or 'attention_factor' in y:
            raise ValueError(f'expected plain YaRN rope_scaling for the HCA layers, got {y}')
        hca = [r for r in c['compress_ratios'] if r > 1]
        return cls(hidden=c['hidden_size'], q_lora=c['q_lora_rank'], heads=c['num_attention_heads'],
                   head_dim=c['head_dim'], rope_dim=c['qk_rope_head_dim'], window=c['sliding_window'],
                   ratio=hca[0], groups=c['o_groups'], o_lora=c['o_lora_rank'], eps=c['rms_norm_eps'],
                   theta=c['compress_rope_theta'], factor=y['factor'], original=y['original_max_position_embeddings'],
                   beta_fast=y['beta_fast'], beta_slow=y['beta_slow'])


def rms_norm(x, w, eps):
    """x / sqrt(mean(x^2) + eps) over the last axis, times w (None: no weight)."""
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y if w is None else y * w


def yarn_inv_freq(theta, rope_dim, factor, original, beta_fast, beta_slow, fp32=False):
    """DeepSeek's YaRN inverse frequencies (mscale 1): interpolated past beta_slow's dim, kept below beta_fast's.
    fp32: vLLM's float32 steps (DeepseekScalingRotaryEmbedding), each rounded once, as float32 for turn's table."""
    c = fp32_round if fp32 else (lambda v: v)
    base = c(theta ** c(np.arange(0, rope_dim, 2) / rope_dim))
    extra, inter = c(1 / base), c(1 / c(factor * base))

    def dim(rotations):
        return rope_dim * np.log(original / (rotations * 2 * np.pi)) / (2 * np.log(theta))
    low, high = max(np.floor(dim(beta_fast)), 0), min(np.ceil(dim(beta_slow)), rope_dim - 1)
    keep = c(1 - np.clip(c((np.arange(rope_dim // 2) - low) / (high - low if high != low else 0.001)), 0, 1))
    out = c(c(inter * c(1 - keep)) + c(extra * keep))
    return out.astype(np.float32) if fp32 else out


def turn(x, inv_freq, pos, inverse=False):
    """GPT-J's pairs (2i, 2i + 1) of x's last 2 len(inv_freq) columns turned by pos inv_freq[i]; pos per row of x.
    A float32 inv_freq turns by vLLM's float32 cos_sin_cache: the angle and its cos and sin each rounded to float32."""
    r = 2 * len(inv_freq)
    if inv_freq.dtype == np.float32:
        a = (np.asarray(pos, dtype=np.float32)[..., None] * inv_freq).astype(np.float64)
        cos, sin = fp32_round(np.cos(a)), fp32_round(np.sin(a))
    else:
        a = np.asarray(pos, dtype=np.float64)[..., None] * inv_freq
        cos, sin = np.cos(a), np.sin(a)
    sin = -sin if inverse else sin
    out = np.array(x, dtype=np.float64)
    even, odd = out[..., -r::2].copy(), out[..., -r + 1::2].copy()
    out[..., -r::2] = even * cos - odd * sin
    out[..., -r + 1::2] = odd * cos + even * sin
    return out


def compress(h, w, cfg, inv_freq):
    """One row per full block of `ratio` tokens: softmax over the block of score + ape, weighted kv, RMSNorm, turn."""
    n = len(h) // cfg.ratio
    kv = (h @ w['c_wkv'].T)[:n * cfg.ratio].reshape(n, cfg.ratio, cfg.head_dim)
    score = (h @ w['c_wgate'].T + w['ape'][np.arange(len(h)) % cfg.ratio])[:n * cfg.ratio].reshape(kv.shape)
    p = np.exp(score - score.max(axis=1, keepdims=True))
    rows = (p * kv).sum(axis=1) / p.sum(axis=1)
    return turn(rms_norm(rows, w['c_norm'], cfg.eps), inv_freq, np.arange(n) * cfg.ratio)


def attend(q, keys, sinks, scale):
    """Each head's softmax over scale q . keys with its sink as one more, zero-valued key: q [H, D], keys [n, D]."""
    s = scale * keys @ q.T
    m = np.maximum(s.max(axis=0), sinks)
    e = np.exp(s - m)
    return (e.T @ keys) / (e.sum(axis=0) + np.exp(sinks - m))[:, None]


def hca_qkv(h, w, cfg, inv_freq, pos, r):
    """qr (q-LoRA, normed), q (each head normed, turned) and kv (normed, turned) for h's rows at pos."""
    qr = r(rms_norm(r(h @ w['q_down'].T), w['q_norm'], cfg.eps))
    kv = r(rms_norm(r(h @ w['kv'].T), w['kv_norm'], cfg.eps))
    q = r(turn(rms_norm(r(qr @ w['q_up'].T).reshape(len(h), cfg.heads, -1), None, cfg.eps), inv_freq, pos[:, None]))
    return qr, q, r(turn(kv, inv_freq, pos))


def hca_out(o, qr, w, cfg, inv_freq, pos, r):
    """From the heads' attention to the block's out: the post-mix, the turn back, wo_a by groups, the gate, wo_b."""
    o = r(np.einsum('hg,tgd->thd', np.eye(cfg.heads) + w['vha_v'] @ w['vha_u'].T, o))
    o = r(turn(o, inv_freq, pos[:, None], inverse=True)).reshape(len(o), cfg.groups, -1)
    z = r(np.einsum('tgk,gnk->tgn', o, w['wo_a'].reshape(cfg.groups, cfg.o_lora, -1)).reshape(len(o), -1))
    gate = r(1 / (1 + np.exp(-r(qr @ w['gate'].T))))
    return r(r(z * gate) @ w['wo_b'].T)


def hca_block(h, w, cfg, r=None):
    """The block for h's rows at positions 0 .. len(h) - 1, weights by role as float64; r rounds the stored points."""
    table = r is not None  # with the vendor's storage points, its float32 rope table too
    r = r or (lambda x: x)  # the vendor's bf16 storage points when r is given (ernie5_5_ref_formats.bf16)
    pos = np.arange(len(h))
    inv_freq = yarn_inv_freq(cfg.theta, cfg.rope_dim, cfg.factor, cfg.original, cfg.beta_fast, cfg.beta_slow, table)
    qr, q, window = hca_qkv(h, w, cfg, inv_freq, pos, r)
    comp = r(compress(h, w, cfg, inv_freq))
    o = np.empty(q.shape)
    for t in range(len(h)):
        keys = np.concatenate([window[max(0, t - cfg.window + 1):t + 1], comp[:(t + 1) // cfg.ratio]])
        o[t] = r(attend(q[t], keys, w['sinks'], cfg.head_dim ** -0.5))
    return hca_out(o, qr, w, cfg, inv_freq, pos, r)
