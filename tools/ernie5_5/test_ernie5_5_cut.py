"""The cut on a tiny 4-layer checkpoint in three shards: what stays, byte for byte, config, index and refusals."""
import json
import struct
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

from ernie5_5_cut import main, shard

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

    def test_a_new_folder_inside_the_source_is_refused_before_any_write(self):
        before = sorted(p.relative_to(self.src) for p in self.src.rglob('*'))
        for dst in (self.src / 'cut', self.src / 'flashindexer' / 'cut', self.src / 'out' / 'cut'):
            with self.assertRaises(SystemExit, msg=dst) as refusal:
                main([str(self.src), str(dst), '--layers', '3'])
            self.assertIn('is inside', str(refusal.exception.code))
            self.assertEqual(sorted(p.relative_to(self.src) for p in self.src.rglob('*')), before)

    def reindex(self, old, new):
        """The index with shard `old` named `new`."""
        path = self.src / 'model.safetensors.index.json'
        index = json.loads(path.read_text())
        index['weight_map'] = {k: new if f == old else f for k, f in index['weight_map'].items()}
        path.write_text(json.dumps(index))

    def test_an_index_name_outside_the_folders_is_refused_before_any_write(self):
        second = 'model-00002-of-00003.safetensors'  # the shard that is rewritten, not copied whole
        root = Path(self.tmp.name)
        victim = root / 'victim.safetensors'  # outside both folders: src/../victim and cut/../victim are this file
        write_shard(victim, SHARDS[second])
        before = victim.read_bytes()
        source = {f: (self.src / f).read_bytes() for f in SHARDS}
        dst = root / 'cut'
        nested = self.src / 'sub'
        nested.mkdir()
        write_shard(nested / 'inner.safetensors', SHARDS[second])
        for name in ('../victim.safetensors', str(victim), 'sub/inner.safetensors', '..', ''):
            self.reindex(second, name)
            with self.assertRaises(SystemExit, msg=name) as refusal:
                main([str(self.src), str(dst), '--layers', '3'])
            self.assertIn('plain file name', str(refusal.exception.code))
            self.assertFalse(dst.exists(), name)
            self.assertEqual(victim.read_bytes(), before, name)
            self.reindex(name, second)
        self.reindex(second, 'missing.safetensors')
        with self.assertRaises(SystemExit):
            main([str(self.src), str(dst), '--layers', '3'])
        self.assertFalse(dst.exists())
        self.assertEqual({f: (self.src / f).read_bytes() for f in SHARDS}, source)

    def test_a_linked_shard_is_read_through_its_link_and_never_written(self):
        second = 'model-00002-of-00003.safetensors'
        blob = Path(self.tmp.name) / 'blobs' / 'stored'  # a snapshot keeps its shards as links to stored files
        blob.parent.mkdir()
        (self.src / second).rename(blob)
        (self.src / second).symlink_to(blob)
        before = blob.read_bytes()
        dst = Path(self.tmp.name) / 'cut'
        main([str(self.src), str(dst), '--layers', '3'])
        self.assertEqual(blob.read_bytes(), before)
        self.assertFalse((dst / second).is_symlink())
        self.assertEqual(set(read_shard(dst / second)), {'model.layers.2.self_attn.wq_a.weight', 'lm_head.weight'})

    def test_a_shard_is_never_written_onto_an_existing_file(self):
        for f in ('model-00001-of-00003.safetensors', 'model-00002-of-00003.safetensors'):  # copied whole, rewritten
            before = (self.src / f).read_bytes()
            with self.assertRaises(FileExistsError):
                shard(self.src / f, self.src / f, 3)
            self.assertEqual((self.src / f).read_bytes(), before, f)


if __name__ == '__main__':
    unittest.main()
