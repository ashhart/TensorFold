"""ERNIE 5.5's feed-forward in float64 from its published definition: SiTU-GLU (layer 0, shared) and the latent MoE."""
# Read from baidu/vLLM-ERNIE ba322a5 (Ernie5_5MLP, Ernie5_5MoE, ernie5_5_routing) and vLLM 0.32.0 (SituAndMul, MoE).
from dataclasses import dataclass

import numpy as np

from ernie5_5_ref_hca import rms_norm


@dataclass(frozen=True)
class MoeConfig:
    """The routed experts and SiTU's constants, as config.json gives them."""
    experts: int = 512
    top_k: int = 10
    beta: float = 4.0
    linear_beta: float = 25.0
    eps: float = 1e-6
    renormalize: bool = True

    @classmethod
    def from_config(cls, c):
        """The released config.json's values; refuses the forms the vendor's MoE refuses or leaves out."""
        wrong = {'hidden_act': c.get('hidden_act') != 'situ', 'n_group': c.get('n_group', 1) != 1,
                 'moe_shared_expert_gate': bool(c.get('moe_shared_expert_gate')),
                 'moe_split_feature_routing': not c.get('moe_split_feature_routing'),
                 'routed_scaling_factor_learnable': not c.get('routed_scaling_factor_learnable')}
        if any(wrong.values()):
            raise ValueError(f'unsupported MoE config: {[k for k, v in wrong.items() if v]}')
        return cls(experts=c['n_routed_experts'], top_k=c['num_experts_per_tok'], beta=c['activation_situ_beta'],
                   linear_beta=c['activation_situ_linear_beta'], eps=c['rms_norm_eps'], renormalize=c['norm_topk_prob'])


def sigmoid(x):
    """1 / (1 + e^-x)."""
    return 1 / (1 + np.exp(-x))


def situ_glu(gate, up, cfg):
    """SiTU-GLU: beta tanh(gate / beta) sigmoid(gate) times linear_beta tanh(up / linear_beta)."""
    return cfg.beta * np.tanh(gate / cfg.beta) * sigmoid(gate) * cfg.linear_beta * np.tanh(up / cfg.linear_beta)


def mlp(x, w_gate, w_up, w_down, cfg):
    """A SiTU-GLU feed-forward: layer 0's dense MLP, the shared expert and each routed expert."""
    return situ_glu(x @ w_gate.T, x @ w_up.T, cfg) @ w_down.T


def route(h, router, bias, scale, cfg):
    """Each row's top_k experts by score + bias, score = sigmoid(l0) + sigmoid(l1); weights the renormalized scores."""
    logits = h @ router.T
    score = sigmoid(logits[:, :cfg.experts]) + sigmoid(logits[:, cfg.experts:])
    ids = np.argsort(-(score + bias), axis=-1, kind='stable')[:, :cfg.top_k]
    weights = np.take_along_axis(score, ids, axis=-1)
    if cfg.renormalize:
        weights = weights / np.maximum(weights.sum(axis=-1, keepdims=True), 1e-20)
    return ids, weights * scale[ids]


def moe(h, w, expert, cfg):
    """The latent MoE: fc1, the routed experts' weighted sum, the latent RMSNorm and fc2, plus the shared expert."""
    ids, weights = route(h, w['router'], w['bias'], w['scale'], cfg)
    x = h @ w['fc1'].T
    routed = np.zeros_like(x)
    for e in np.unique(ids):
        rows, slot = np.nonzero(ids == e)
        routed[rows] += weights[rows, slot][:, None] * mlp(x[rows], *expert(int(e)), cfg)
    out = rms_norm(routed, w['latent_norm'], cfg.eps) @ w['fc2'].T
    return out + mlp(h, w['s_gate'], w['s_up'], w['s_down'], cfg)
