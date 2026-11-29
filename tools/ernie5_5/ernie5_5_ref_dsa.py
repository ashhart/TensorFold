"""ERNIE 5.5's DSA attention block in float64 from its published definition: h in, the block's out before mHC post."""
# Read from baidu/vLLM-ERNIE ba322a5 (Ernie5_5DSAAttention, Ernie5_5Indexer, merge_swa_topk) and vLLM 0.32.0.
from dataclasses import dataclass

import numpy as np

from ernie5_5_ref_hca import rms_norm, turn


@dataclass(frozen=True)
class DsaConfig:
    """The DSA layer's MLA, indexer and window widths, as config.json gives them (plain RoPE at rope_theta)."""
    hidden: int = 4096
    q_lora: int = 1024
    kv_lora: int = 512
    nope: int = 192
    rope: int = 64
    v: int = 256
    heads: int = 64
    index_heads: int = 64
    index_dim: int = 128
    topk: int = 2048
    window: int = 128
    theta: float = 8e6
    eps: float = 1e-6

    @classmethod
    def from_config(cls, c):
        """The released config.json's hybrid_mla_* and index_* values."""
        return cls(hidden=c['hidden_size'], q_lora=c['hybrid_mla_q_lora_rank'], kv_lora=c['hybrid_mla_kv_lora_rank'],
                   nope=c['hybrid_mla_qk_nope_head_dim'], rope=c['hybrid_mla_qk_rope_head_dim'],
                   v=c['hybrid_mla_v_head_dim'], heads=c['hybrid_mla_num_attention_heads'],
                   index_heads=c['index_n_heads'], index_dim=c['index_head_dim'], topk=c['index_topk'],
                   window=c['sliding_window'], theta=c['rope_theta'], eps=c['rms_norm_eps'])


def neox(x, inv_freq, pos):
    """NeoX's halves of x's first 2 len(inv_freq) columns, column i with i + len, turned by pos inv_freq[i]."""
    r = len(inv_freq)
    a = np.asarray(pos, dtype=np.float64)[..., None] * inv_freq
    out = np.array(x, dtype=np.float64)
    first, second = out[..., :r].copy(), out[..., r:2 * r].copy()
    out[..., :r] = first * np.cos(a) - second * np.sin(a)
    out[..., r:2 * r] = second * np.cos(a) + first * np.sin(a)
    return out


def layer_norm(x, w, b, eps):
    """(x - mean) / sqrt(var + eps) over the last axis, times w, plus b."""
    c = x - x.mean(axis=-1, keepdims=True)
    return c / np.sqrt(np.mean(c * c, axis=-1, keepdims=True) + eps) * w + b


def index_scores(h, q_c, w, cfg, inv_freq):
    """The lightning indexer's scores [T, T]: the sum over its heads of weight relu(q . k), q from q-LoRA, k from h."""
    t_all, pos = len(h), np.arange(len(h))
    q = neox((q_c @ w['ix_wq'].T).reshape(t_all, cfg.index_heads, cfg.index_dim), inv_freq, pos[:, None])
    k = neox(layer_norm(h @ w['ix_wk'].T, w['ix_k_norm'], w['ix_k_bias'], 1e-6), inv_freq, pos)
    weights = (h @ w['ix_w'].T) * cfg.index_dim ** -0.5 * cfg.index_heads ** -0.5
    return np.einsum('th,ths->ts', weights, np.maximum(np.einsum('thd,sd->ths', q, k), 0))


def keys_of(t, scores, cfg):
    """Row t's keys: the top min(topk, t + 1 - window) of rows 0 .. t - window by score, then its window."""
    old = max(t + 1 - cfg.window, 0)
    picked = np.argsort(-scores[:old], kind='stable')[:cfg.topk]
    return np.concatenate([picked, np.arange(t + 1 - min(t + 1, cfg.window), t + 1)])


def dsa_block(h, w, cfg):
    """The block for h's rows at positions 0 .. len(h) - 1; w holds the dequantized weights by role, as float64."""
    t_all, pos = len(h), np.arange(len(h))
    inv_freq = 1 / cfg.theta ** (np.arange(0, cfg.rope, 2) / cfg.rope)
    q_c = rms_norm(h @ w['q_a'].T, w['q_a_norm'], cfg.eps)
    kv_a = h @ w['kv_a'].T
    kv_c, k_pe = rms_norm(kv_a[:, :cfg.kv_lora], w['kv_a_norm'], cfg.eps), turn(kv_a[:, cfg.kv_lora:], inv_freq, pos)
    q = turn((q_c @ w['q_b'].T).reshape(t_all, cfg.heads, -1), inv_freq, pos[:, None])
    kvb = (kv_c @ w['kv_b'].T).reshape(t_all, cfg.heads, -1)
    k = np.concatenate([kvb[..., :cfg.nope], np.repeat(k_pe[:, None, :], cfg.heads, axis=1)], axis=-1)
    v = kvb[..., cfg.nope:]
    scores = index_scores(h, q_c, w, cfg, inv_freq)
    o = np.empty((t_all, cfg.heads, cfg.v))
    for t in range(t_all):
        ids = keys_of(t, scores[t], cfg)
        s = np.einsum('nhd,hd->nh', k[ids], q[t]) * (cfg.nope + cfg.rope) ** -0.5
        m = np.maximum(s.max(axis=0), w['sinks'])
        e = np.exp(s - m)
        o[t] = np.einsum('nh,nhd->hd', e, v[ids]) / (e.sum(axis=0) + np.exp(w['sinks'] - m))[:, None]
    o = np.einsum('hg,tgd->thd', np.eye(cfg.heads) + w['vha_v'] @ w['vha_u'].T, o)
    gate = 1 / (1 + np.exp(-(q_c @ w['gate'].T)))
    return (o.reshape(t_all, -1) * gate) @ w['wo_b'].T
