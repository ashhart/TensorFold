"""ERNIE 5.5 in float64 from its published definition: token ids to MultiMax logits, and a teacher-forced read."""
# The order is the vendor's (Ernie5_5Model.forward and Ernie5_5DecoderLayer.forward). Usage: see main's docstring.
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from ernie5_5_ref_dsa import DsaConfig, dsa_block  # noqa: E402
from ernie5_5_ref_hca import HcaConfig, hca_block  # noqa: E402
from ernie5_5_ref_load import (Checkpoint, dense_weights, dsa_weights, hca_weights, head_weights, is_dsa,  # noqa: E402
                               mhc_weights, moe_weights)
from ernie5_5_ref_mhc import MhcConfig, hc_head, multimax, post, pre, streams  # noqa: E402
from ernie5_5_ref_moe import MoeConfig, mlp, moe  # noqa: E402

VOCAB_CHUNK = 8192


def configs(config):
    """Each block's constants from config.json."""
    return {'hca': HcaConfig.from_config(config), 'dsa': DsaConfig.from_config(config),
            'moe': MoeConfig.from_config(config), 'mhc': MhcConfig.from_config(config)}


def layer(residual, ck, config, index, cfg):
    """One decoder layer on the streams: mHC pre, attention, mHC post, then mHC pre, the feed-forward, mHC post."""
    p = f'model.layers.{index}.'
    a = mhc_weights(ck, p, 'self_attention')
    post_mix, comb, h = pre(residual, a['fn'], a['scale'], a['base'], a['norm'], cfg['mhc'])
    if is_dsa(config, index):
        out = dsa_block(h, dsa_weights(ck, p), cfg['dsa'])
    else:
        out = hca_block(h, hca_weights(ck, p), cfg['hca'])
    residual = post(out, residual, post_mix, comb)
    f = mhc_weights(ck, p, 'mlp')
    post_mix, comb, h = pre(residual, f['fn'], f['scale'], f['base'], f['norm'], cfg['mhc'])
    if index < config['first_k_dense_replace']:
        out = mlp(h, *dense_weights(ck, p), cfg['moe'])
    else:
        w, expert = moe_weights(ck, p)
        out = moe(h, w, expert, cfg['moe'])
    return post(out, residual, post_mix, comb)


def run(ids, ck, config, layers=None, keep=()):
    """The streams after the first `layers` layers (default all), and each kept layer's streams averaged."""
    cfg = configs(config)
    residual = streams(ck.f64('model.embed_tokens.weight', rows=np.asarray(ids)), cfg['mhc'])
    kept = {}
    for index in range(config['num_hidden_layers'] if layers is None else layers):
        residual = layer(residual, ck, config, index, cfg)
        if index in keep:
            kept[index] = residual.mean(axis=1)
    return residual, kept


def lm_head(x, ck):
    """x times lm_head's rows, in vocab chunks."""
    vocab = ck.shape('lm_head.weight')[0]
    out = np.empty((len(x), vocab))
    for r in range(0, vocab, VOCAB_CHUNK):
        out[:, r:r + VOCAB_CHUNK] = x @ ck.f64('lm_head.weight', rows=slice(r, r + VOCAB_CHUNK)).T
    return out


def logits(ids, ck, config, layers=None):
    """MultiMax logits [T, vocab] for ids at positions 0 .. T - 1, through the first `layers` layers (default all)."""
    cfg = configs(config)
    residual, _ = run(ids, ck, config, layers)
    hw = head_weights(ck)
    x = hc_head(residual, hw['fn'], hw['scale'], hw['base'], hw['norm'], cfg['mhc'])
    return multimax(lm_head(x, ck), ck.f64('model.lm_head.multimax_ranges'), ck.f64('model.lm_head.multimax_ts'))


def teacher_forced(ids, lg):
    """For rows 0 .. T - 2: the top token, the next id, and how far the next id's logit falls below the top's."""
    top = lg[:-1].argmax(axis=1)
    return [{'row': t, 'top': int(a), 'next': int(b), 'margin': float(lg[t, a] - lg[t, b])}
            for t, (a, b) in enumerate(zip(top, ids[1:]))]


def main(argv=None):
    """MODEL_DIR IDS_JSON [--layers N] [--out OUT_JSON]: each row's top 5 and the teacher-forced rows, as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('ids_json', help='a JSON list of token ids')
    ap.add_argument('--layers', type=int, help='run only the first N layers, then the head (a cut-down check)')
    ap.add_argument('--out', help='where to write the JSON (default: stdout)')
    a = ap.parse_args(argv)
    root = Path(a.model_dir)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    ids = [int(i) for i in json.loads(Path(a.ids_json).read_text(encoding='utf-8'))]
    lg = logits(ids, Checkpoint(root), config, a.layers)
    top5 = np.argsort(-lg, axis=1, kind='stable')[:, :5]
    report = {'ids': ids, 'layers': config['num_hidden_layers'] if a.layers is None else a.layers,
              'top5': [[[int(i), float(lg[t, i])] for i in row] for t, row in enumerate(top5)],
              'teacher_forced': teacher_forced(ids, lg)}
    text = json.dumps(report, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding='utf-8')
    else:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
