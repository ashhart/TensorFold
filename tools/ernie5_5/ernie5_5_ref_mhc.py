"""ERNIE 5.5's mHC in float64 from its published definition: pre (and layer 0's broadcast), post, hc_head, MultiMax."""
# Read from baidu/vLLM-ERNIE ba322a5 (its mHC test's torch reference, the decoder layer, the head) and vLLM 0.32.0.
from dataclasses import dataclass

import numpy as np

from ernie5_5_ref_hca import rms_norm


@dataclass(frozen=True)
class MhcConfig:
    """The residual streams and their mixes' constants, as config.json gives them (post's 2.0 is the vendor's)."""
    streams: int = 4
    iters: int = 20
    hc_eps: float = 1e-6
    rms_eps: float = 1e-6
    post_alpha: float = 2.0

    @classmethod
    def from_config(cls, c):
        """The released config.json's hc_mult, hc_sinkhorn_iters, hc_eps and rms_norm_eps."""
        return cls(streams=c['hc_mult'], iters=c['hc_sinkhorn_iters'], hc_eps=c['hc_eps'], rms_eps=c['rms_norm_eps'])


def sigmoid(x):
    """1 / (1 + e^-x)."""
    return 1 / (1 + np.exp(-x))


def streams(row, cfg):
    """Layer 0's residual: the embedding row copied into each stream (the vendor's broadcast entry)."""
    return np.repeat(np.asarray(row, dtype=np.float64)[:, None, :], cfg.streams, axis=1)


def pre(residual, fn, scale, base, norm_w, cfg):
    """post mix [T, S], comb [T, S, S] and the sublayer's input [T, H], normed: mixes over x / (sqrt(mean) + eps)."""
    t, s, _ = residual.shape
    x = residual.reshape(t, -1)
    mixes = (x @ fn.T) / (np.sqrt(np.mean(x * x, axis=-1, keepdims=True)) + cfg.rms_eps)
    pre_mix = sigmoid(mixes[:, :s] * scale[0] + base[:s]) + cfg.hc_eps
    post_mix = sigmoid(mixes[:, s:2 * s] * scale[1] + base[s:2 * s]) * cfg.post_alpha
    logits = mixes[:, 2 * s:].reshape(t, s, s) * scale[2] + base[2 * s:].reshape(s, s)
    comb = np.exp(logits - logits.max(axis=-1, keepdims=True))
    comb = comb / comb.sum(axis=-1, keepdims=True) + cfg.hc_eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + cfg.hc_eps)
    for _ in range(cfg.iters - 1):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + cfg.hc_eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + cfg.hc_eps)
    return post_mix, comb, rms_norm((pre_mix[..., None] * residual).sum(axis=1), norm_w, cfg.rms_eps)


def post(out, residual, post_mix, comb):
    """The streams after a sublayer: stream j is sum_i comb[i, j] residual[i] + post_mix[j] out."""
    return np.einsum('tij,tih->tjh', comb, residual) + post_mix[..., None] * out[:, None, :]


def hc_head(residual, fn, scale, base, norm_w, cfg):
    """The last streams in one row (vLLM's hc_head, sigmoid weights over x rsqrt(mean + eps)), then norm_w if given."""
    x = residual.reshape(len(residual), -1)
    r = 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + cfg.rms_eps)
    weights = sigmoid((x @ fn.T) * r * scale[0] + base) + cfg.hc_eps
    row = (weights[..., None] * residual).sum(axis=1)
    return row if norm_w is None else rms_norm(row, norm_w, cfg.rms_eps)


def multimax(logits, ranges, ts):
    """The head's learned piecewise temperature on its logits: x + t0 relu(r0 - x) + t1 relu(x - r1) + squared terms."""
    x = np.asarray(logits, dtype=np.float64)
    a, b = np.maximum(ranges[0] - x, 0), np.maximum(x - ranges[1], 0)
    c, d = np.maximum(ranges[2] - x, 0), np.maximum(x - ranges[3], 0)
    return x + ts[0] * a + ts[1] * b + ts[2] * c * c + ts[3] * d * d
