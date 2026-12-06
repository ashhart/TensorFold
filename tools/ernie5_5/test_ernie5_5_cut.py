"""The cut on a tiny 4-layer checkpoint in three shards: what stays, byte for byte, config, index and refusals."""
import json
import struct
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

from ernie5_5_cut import main

# shard: (name, bytes) in stored order; the second shard keeps some tensors, the others all or none
SHARDS = {
    'model-00001-of-00003.safetensors': [('model.embed_tokens.weight', 12),
                                         ('model.layers.0.mlp.up_proj.weight', 6),
                                         ('model.layers.1.self_attn.wq_a.weight', 10)],
    'model-00002-of-00003.safetensors': [('model.layers.2.self_attn.wq_a.weight', 8),
                                         ('model.layers.3.mlp.gate.weight', 4), ('lm_head.weight', 12),
                                         ('model.layers.3.self_attn.wq_a.weight', 2)],
    'model-00003-of-00003.safetensors': [('model.mtp.0.self_attn.wq_a.weight', 6), ('model.mtp.markov_head.weight', 4)],
}
CONFIG = {'num_hidden_layers': 4, 'compress_ratios': [4, 4, -2, 4], 'dspark_target_layer_ids': [1, 2, 3],
          'hc_eps': 1e-06}


def write_shard(path, tensors):
    head, at, data = {'__metadata__': {'format': 'pt'}}, 0, b''
    for i, (name, n) in enumerate(tensors):
        head[name] = {'dtype': 'U8', 'shape': [n], 'data_offsets': [at, at + n]}
        data += bytes((i * 31 + j) % 251 for j in range(n))
        at += n
    text = json.dumps(head).encode()
    text += b' ' * (-len(text) % 8)  # padded as the release's shards are
    path.write_bytes(struct.pack('<Q', len(text)) + text + data)


def read_shard(path):
    """Each tensor's bytes by name, after checking the header pads to 8 and the data has no holes."""
    raw = path.read_bytes()
    n = struct.unpack('<Q', raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    head.pop('__metadata__', None)
    spans = sorted(t['data_offsets'] for t in head.values())
    assert n % 8 == 0 and spans[0][0] == 0 and spans[-1][1] == len(raw) - 8 - n
    assert all(a[1] == b[0] for a, b in pairwise(spans))
    return {k: raw[8 + n + t['data_offsets'][0]:8 + n + t['data_offsets'][1]] for k, t in head.items()}


class Cut(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name) / 'src'
        (self.src / 'flashindexer').mkdir(parents=True)
        (self.src / 'flashindexer' / 'kernel.cu').write_text('// kept\n')
        (self.src / 'tokenizer.json').write_text('{}\n')
        (self.src / 'config.json').write_text(json.dumps(CONFIG))
        for f, tensors in SHARDS.items():
            write_shard(self.src / f, tensors)
        weight_map = {name: f for f, tensors in SHARDS.items() for name, _ in tensors}
        index = {'metadata': {'total_size': 64}, 'weight_map': weight_map}
        (self.src / 'model.safetensors.index.json').write_text(json.dumps(index))

    def tearDown(self):
        self.tmp.cleanup()

    def test_three_layers_keep_their_tensors_bytes_and_the_draft(self):
        dst = Path(self.tmp.name) / 'cut'
        main([str(self.src), str(dst), '--layers', '3'])
        c = json.loads((dst / 'config.json').read_text())
        self.assertEqual((c['num_hidden_layers'], c['compress_ratios'], c['dspark_target_layer_ids'], c['hc_eps']),
                         (3, [4, 4, -2], [0, 1, 2], 1e-06))
        index = json.loads((dst / 'model.safetensors.index.json').read_text())
        source = {k: v for f in SHARDS for k, v in read_shard(self.src / f).items()}
        got = {}
        for f in sorted(set(index['weight_map'].values())):
            got.update(read_shard(dst / f))
        dropped = {'model.layers.3.mlp.gate.weight', 'model.layers.3.self_attn.wq_a.weight'}
        self.assertEqual(set(got), set(source) - dropped)
        self.assertEqual(index['weight_map'], {k: v for k, v in json.loads(
            (self.src / 'model.safetensors.index.json').read_text())['weight_map'].items() if k in got})
        for k, v in got.items():
            self.assertEqual(v, source[k], k)
        self.assertEqual(index['metadata']['total_size'], sum(map(len, got.values())))
        for f in ('model-00001-of-00003.safetensors', 'model-00003-of-00003.safetensors'):
            self.assertEqual((dst / f).read_bytes(), (self.src / f).read_bytes(), f)
        self.assertEqual((dst / 'flashindexer' / 'kernel.cu').read_text(), '// kept\n')
        self.assertTrue((dst / 'tokenizer.json').exists())

    def test_a_single_tap_cuts_to_one_layer(self):
        dst = Path(self.tmp.name) / 'cut'
        with self.assertRaises(SystemExit):
            main([str(self.src), str(dst), '--layers', '2'])  # fewer layers than the draft's three taps
        self.assertFalse(dst.exists())
        (self.src / 'config.json').write_text(json.dumps(dict(CONFIG, dspark_target_layer_ids=[3])))
        main([str(self.src), str(dst), '--layers', '1'])
        index = json.loads((dst / 'model.safetensors.index.json').read_text())
        self.assertNotIn('model.layers.1.self_attn.wq_a.weight', index['weight_map'])
        self.assertEqual(json.loads((dst / 'config.json').read_text())['dspark_target_layer_ids'], [0])

    def test_refusals(self):
        dst = Path(self.tmp.name) / 'cut'
        for layers in ('5', '0'):
            with self.assertRaises(SystemExit):
                main([str(self.src), str(dst), '--layers', layers])
        dst.mkdir()
        with self.assertRaises(SystemExit):
            main([str(self.src), str(dst), '--layers', '3'])

    def test_a_shard_named_outside_the_folder_is_refused_before_any_write(self):
        index_path = self.src / 'model.safetensors.index.json'
        index = json.loads(index_path.read_text())
        name = 'model-00003-of-00003.safetensors'
        write_shard(Path(self.tmp.name) / name, SHARDS[name])
        index['weight_map'] = {k: '../' + v if v == name else v for k, v in index['weight_map'].items()}
        index_path.write_text(json.dumps(index))
        dst = Path(self.tmp.name) / 'out' / 'deep' / 'cut'
        with self.assertRaises(SystemExit):
            main([str(self.src), str(dst), '--layers', '3'])
        self.assertFalse((dst.parent / name).exists())
        self.assertFalse(dst.exists())


if __name__ == '__main__':
    unittest.main()
