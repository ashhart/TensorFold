"""ERNIE 5.5's bundled DSpark draft in float64 from its published definition: greedy block tokens after a context."""
# Read from baidu/vLLM-ERNIE ba322a5 (dspark.py) and vLLM 0.32.0 (the DSpark speculator, DFlash's inputs, DSpark's SWA).
from dataclasses import replace

import numpy as np

from ernie5_5_ref_hca import attend, hca_out, hca_qkv, rms_norm, turn, yarn_inv_freq
from ernie5_5_ref_load import hca_weights, head_weights, mhc_weights, moe_weights
from ernie5_5_ref_mhc import hc_head, multimax, post, pre, sigmoid, streams
from ernie5_5_ref_model import configs, lm_head, run
from ernie5_5_ref_moe import moe

D = 'model.mtp.'


def features(kept, ck, config, eps):
    """The draft's context rows: the target layers' averaged streams side by side, feature_projection, feature_norm."""
    x = np.concatenate([kept[i] for i in config['dspark_target_layer_ids']], axis=-1)
    return rms_norm(x @ ck.f64(D + 'feature_projection.weight').T, ck.f64(D + 'feature_norm.weight'), eps)


def draft_layers(ck):
    """How many draft layers the checkpoint holds (model.mtp.0., model.mtp.1., ...)."""
    n = 0
    while ck.has(f'{D}{n}.input_layernorm.weight'):
        n += 1
    return n


def same(x):
    """No rounding."""
    return x


def block_attention(h, w, cfg, inv_freq, pos, context):
    """A draft layer's attention: each block row sees the window of context rows before the block, and the block."""
    qr, q, kv = hca_qkv(h, w, cfg, inv_freq, pos, same)
    keys = np.concatenate([context[max(0, pos[0] - cfg.window):pos[0]], kv])
    o = np.stack([attend(q[t], keys, w['sinks'], cfg.head_dim ** -0.5) for t in range(len(h))])
    return hca_out(o, qr, w, cfg, inv_freq, pos, same)


def hidden(context_ids, bonus, ck, config, n=None):
    """The draft's head rows [N, H] (hc_head's, before the norm) for the block after context_ids, and that norm."""
    cfg = configs(config)
    hca = replace(cfg['hca'], theta=config['rope_theta'], factor=1.0)  # the draft layers' plain RoPE at rope_theta
    inv = yarn_inv_freq(hca.theta, hca.rope_dim, 1.0, hca.original, hca.beta_fast, hca.beta_slow)
    q0, n = len(context_ids), n or config['dspark_block_size']  # serve's num_speculative_tokens; trained at 7
    _, kept = run(context_ids, ck, config, keep=set(config['dspark_target_layer_ids']))
    main_x = features(kept, ck, config, hca.eps)
    block = [bonus] + [config['dspark_noise_token_id']] * (n - 1)
    pos = q0 + np.arange(n)
    residual = streams(ck.f64('model.embed_tokens.weight', rows=np.asarray(block)), cfg['mhc'])
    for i in range(draft_layers(ck)):
        p = f'{D}{i}.'
        a = mhc_weights(ck, p, 'self_attention')
        post_mix, comb, h = pre(residual, a['fn'], a['scale'], a['base'], a['norm'], cfg['mhc'])
        w = hca_weights(ck, p)
        context = turn(rms_norm(main_x @ w['kv'].T, w['kv_norm'], hca.eps), inv, np.arange(q0))
        residual = post(block_attention(h, w, hca, inv, pos, context), residual, post_mix, comb)
        f = mhc_weights(ck, p, 'mlp')
        post_mix, comb, h = pre(residual, f['fn'], f['scale'], f['base'], f['norm'], cfg['mhc'])
        mw, expert = moe_weights(ck, p)
        residual = post(moe(h, mw, expert, cfg['moe']), residual, post_mix, comb)
    hw = head_weights(ck, D)
    return hc_head(residual, hw['fn'], hw['scale'], hw['base'], None, cfg['mhc']), hw['norm']


def draft(context_ids, bonus, ck, config, n=None):
    """Greedy tokens for positions q0 + 1 .. q0 + N: lm_head plus the previous token's Markov bias, then MultiMax."""
    head, norm = hidden(context_ids, bonus, ck, config, n)
    base = lm_head(rms_norm(head, norm, config['rms_norm_eps']), ck)
    w1, w2 = ck.f64(D + 'markov_head.markov_w1.weight'), ck.f64(D + 'markov_head.markov_w2.weight')  # [r, V], [V, r]
    ranges, ts = ck.f64('model.lm_head.multimax_ranges'), ck.f64('model.lm_head.multimax_ts')
    proj = ck.f64(D + 'confidence_head.projection.weight') if ck.has(D + 'confidence_head.projection.weight') else None
    prev, tokens, confidence = bonus, [], []
    for i in range(len(head)):
        e = w1[:, prev]
        if proj is not None:
            confidence.append(float(sigmoid(proj @ np.concatenate([head[i], e]))[0]))
        prev = int(np.argmax(multimax(base[i] + w2 @ e, ranges, ts)))
        tokens.append(prev)
    return tokens, confidence
