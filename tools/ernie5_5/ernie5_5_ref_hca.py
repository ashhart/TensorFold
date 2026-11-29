"""ERNIE 5.5's HCA attention block in float64 from its published definition: h in, the block's out before mHC post."""
# Read from baidu/vLLM-ERNIE ba322a5 (Ernie5_5HCAAttentionMixin, VHAPostMix) and vLLM 0.32.0's deepseek_v4.
from dataclasses import dataclass

import numpy as np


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


def yarn_inv_freq(theta, rope_dim, factor, original, beta_fast, beta_slow):
    """DeepSeek's YaRN inverse frequencies (mscale 1): interpolated past beta_slow's dim, kept below beta_fast's."""
    base = theta ** (np.arange(0, rope_dim, 2) / rope_dim)
    extra, inter = 1 / base, 1 / (factor * base)

    def dim(rotations):
        return rope_dim * np.log(original / (rotations * 2 * np.pi)) / (2 * np.log(theta))
    low, high = max(np.floor(dim(beta_fast)), 0), min(np.ceil(dim(beta_slow)), rope_dim - 1)
    keep = 1 - np.clip((np.arange(rope_dim // 2) - low) / (high - low if high != low else 0.001), 0, 1)
    return inter * (1 - keep) + extra * keep


def turn(x, inv_freq, pos, inverse=False):
    """GPT-J's pairs (2i, 2i + 1) of x's last 2 len(inv_freq) columns turned by pos inv_freq[i]; pos per row of x."""
    r = 2 * len(inv_freq)
    a = np.asarray(pos, dtype=np.float64)[..., None] * inv_freq
    cos, sin = np.cos(a), -np.sin(a) if inverse else np.sin(a)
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


def hca_block(h, w, cfg):
    """The block for h's rows at positions 0 .. len(h) - 1; w holds the dequantized weights by role, as float64."""
    t_all, d = len(h), cfg.head_dim
    pos = np.arange(t_all)
    inv_freq = yarn_inv_freq(cfg.theta, cfg.rope_dim, cfg.factor, cfg.original, cfg.beta_fast, cfg.beta_slow)
    qr = rms_norm(h @ w['q_down'].T, w['q_norm'], cfg.eps)
    kv = rms_norm(h @ w['kv'].T, w['kv_norm'], cfg.eps)
    q = turn(rms_norm((qr @ w['q_up'].T).reshape(t_all, cfg.heads, d), None, cfg.eps), inv_freq, pos[:, None])
    window, comp = turn(kv, inv_freq, pos), compress(h, w, cfg, inv_freq)
    o = np.empty((t_all, cfg.heads, d))
    for t in range(t_all):
        keys = np.concatenate([window[max(0, t - cfg.window + 1):t + 1], comp[:(t + 1) // cfg.ratio]])
        o[t] = attend(q[t], keys, w['sinks'], d ** -0.5)
    o = np.einsum('hg,tgd->thd', np.eye(cfg.heads) + w['vha_v'] @ w['vha_u'].T, o)
    o = turn(o, inv_freq, pos[:, None], inverse=True).reshape(t_all, cfg.groups, -1)
    z = np.einsum('tgk,gnk->tgn', o, w['wo_a'].reshape(cfg.groups, cfg.o_lora, -1)).reshape(t_all, -1)
    gate = 1 / (1 + np.exp(-(qr @ w['gate'].T)))
    return (z * gate) @ w['wo_b'].T
