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


def shard_paths(src, dst, files):
    """Each index shard name with its source file and new path; refuses a name or file that could reach elsewhere."""
    out = dst.resolve()
    paths = []
    for f in files:
        if not isinstance(f, str) or f in ('', '.', '..') or '/' in f or '\\' in f or Path(f).name != f:
            raise SystemExit(f'{f!r}: an index shard name must be a plain file name inside the checkpoint folder')
        s = (src / f).resolve()  # a snapshot's link to its stored file is followed: the source is only read
        if not s.is_file():
            raise SystemExit(f'{f}: the shard is not a file in {src}')
        if s == out or out in s.parents:
            raise SystemExit(f'{f}: the shard is stored inside the new folder {dst}')
        paths.append((f, s, out / f))
    return paths


def shard(src, dst, layers):
    """Writes `src`'s kept tensors to the new file `dst` in stored order, contiguous; returns names and data bytes."""
    with open(src, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        head = json.loads(f.read(n))
    meta = head.pop('__metadata__', None)
    names = [k for k in sorted(head, key=lambda k: head[k]['data_offsets'][0]) if kept(k, layers)]
    size = sum(head[k]['data_offsets'][1] - head[k]['data_offsets'][0] for k in names)
    if not names:
        return [], 0
    if len(names) == len(head):
        with open(src, 'rb') as f, open(dst, 'xb') as g:  # 'x': never onto an existing file, the source least of all
            shutil.copyfileobj(f, g, CHUNK)
        return names, size
    out, at = ({'__metadata__': meta} if meta is not None else {}), 0
    for k in names:
        b, e = head[k]['data_offsets']
        out[k] = dict(head[k], data_offsets=[at, at + e - b])
        at += e - b
    text = json.dumps(out, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 8)
    with open(src, 'rb') as f, open(dst, 'xb') as g:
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
    if a.src.resolve() in a.dst.resolve().parents:
        raise SystemExit(f'{a.dst} is inside {a.src}, whose other files and folders are copied into the new folder')
    c = config(a.src, a.layers)
    index = json.loads((a.src / 'model.safetensors.index.json').read_text(encoding='utf-8'))
    paths = shard_paths(a.src, a.dst, sorted(set(index['weight_map'].values())))  # all checked before any write
    a.dst.mkdir(parents=True)
    weight_map, total = {}, 0
    for f, src, dst in paths:
        names, size = shard(src, dst, a.layers)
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
