"""ERNIE 5.5 cut to its first layers: the release's tensors, bytes and shards, fewer layers, for runs on one machine."""
# The draft head (model.mtp.*) stays, as the loader maps it; its taps move to the last kept layers.
import argparse
import json
import re
import shutil
import struct
from pathlib import Path

LAYER = re.compile(r'^model\.layers\.(\d+)\.')
CHUNK = 64 << 20


def kept(name, layers):
    """Whether the cut keeps tensor `name`: everything outside the layers, and the first `layers` layers."""
    m = LAYER.match(name)
    return m is None or int(m.group(1)) < layers


def config(src, layers):
    """The release config with `layers` layers, their compress ratios, and the draft's taps on the last of them."""
    c = json.loads((src / 'config.json').read_text(encoding='utf-8'))
    taps = len(c['dspark_target_layer_ids'])
    if not taps <= layers <= c['num_hidden_layers']:
        raise SystemExit(f'--layers {layers}: keep from {taps} (the draft taps) to {c["num_hidden_layers"]} layers')
    c['num_hidden_layers'] = layers
    c['compress_ratios'] = c['compress_ratios'][:layers]
    c['dspark_target_layer_ids'] = list(range(layers - taps, layers))
    return c


def shard(src, dst, layers):
    """Writes `src`'s kept tensors to `dst` in their stored order, contiguous; returns their names and data bytes."""
    with open(src, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        head = json.loads(f.read(n))
    meta = head.pop('__metadata__', None)
    names = [k for k in sorted(head, key=lambda k: head[k]['data_offsets'][0]) if kept(k, layers)]
    size = sum(head[k]['data_offsets'][1] - head[k]['data_offsets'][0] for k in names)
    if not names:
        return [], 0
    if len(names) == len(head):
        shutil.copyfile(src, dst)
        return names, size
    out, at = ({'__metadata__': meta} if meta is not None else {}), 0
    for k in names:
        b, e = head[k]['data_offsets']
        out[k] = dict(head[k], data_offsets=[at, at + e - b])
        at += e - b
    text = json.dumps(out, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 8)
    with open(src, 'rb') as f, open(dst, 'wb') as g:
        g.write(struct.pack('<Q', len(text)) + text)
        for k in names:
            b, e = head[k]['data_offsets']
            f.seek(8 + n + b)
            left = e - b
            while left:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    raise SystemExit(f'{src}: {k} ends past the file')
                g.write(chunk)
                left -= len(chunk)
    return names, size


def write_json(path, value):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(value, indent=2) + '\n')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path, help='the release folder, a snapshot of baidu/ERNIE-5.5-Flash-Preview')
    p.add_argument('dst', type=Path, help='a new folder for the cut checkpoint')
    p.add_argument('--layers', type=int, default=8, help='layers kept from the first (8: dense, six HCA, one DSA)')
    a = p.parse_args(argv)
    if a.dst.exists():
        raise SystemExit(f'{a.dst} exists')
    c = config(a.src, a.layers)
    index = json.loads((a.src / 'model.safetensors.index.json').read_text(encoding='utf-8'))
    files = sorted(set(index['weight_map'].values()))
    for f in files:
        if f in ('', '..') or Path(f).name != f:
            raise SystemExit(f'the index names shard {f!r}: shards are files in the folder itself')
    a.dst.mkdir(parents=True)
    weight_map, total = {}, 0
    for f in files:
        names, size = shard(a.src / f, a.dst / f, a.layers)
        weight_map.update(dict.fromkeys(names, f))
        total += size
    if set(weight_map) != {k for k in index['weight_map'] if kept(k, a.layers)}:
        raise SystemExit('the shards and the index disagree on the kept tensors')
    for item in a.src.iterdir():
        if item.name not in ('config.json', 'model.safetensors.index.json') and item.suffix != '.safetensors':
            (shutil.copytree if item.is_dir() else shutil.copyfile)(item, a.dst / item.name)
    write_json(a.dst / 'config.json', c)
    meta = {**index.get('metadata', {}), 'total_size': total}
    index = {'metadata': meta, 'weight_map': dict(sorted(weight_map.items()))}
    write_json(a.dst / 'model.safetensors.index.json', index)
    shards = len(set(weight_map.values()))
    print(f'{a.dst}: {a.layers} layers, {len(weight_map)} tensors, {total} bytes in {shards} shards')


if __name__ == '__main__':
    main()
