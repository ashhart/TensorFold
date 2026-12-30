"""Cut a Nemotron checkpoint's BF16 Mamba and attention matrices into one safetensors file for TFQ's converter."""
import json
import re
import struct
import sys
from pathlib import Path

USAGE = """python3 cut_mixers.py CHECKPOINT OUT/model.safetensors
tfq6-convert-cuda --input OUT/model.safetensors --output SHARDS --bits 6.0 --quality exact --eq sinkhorn --a8

in_proj, out_proj and o_proj go as stored; q, k and v are stacked by rows as qkv_proj, the way the engine projects them.
An MTP head's matrices are left out: the engine reads those from the checkpoint."""
MIXER = re.compile(r"((?:language_model\.)?backbone\.layers\.(\d+)\.mixer)\.(in_proj|out_proj|q_proj|k_proj|v_proj|o_proj)\.weight")
MAMBA = [("in_proj",), ("out_proj",)]
ATTENTION = [("q_proj", "k_proj", "v_proj"), ("o_proj",)]


def tensors(folder):
    """Name to (file, offset, bytes, dtype, shape), from the index's shards or else the folder's model*.safetensors."""
    folder, out = Path(folder), {}
    index = folder / "model.safetensors.index.json"
    places = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.exists() else None
    paths = {folder / p for p in places.values()} if places is not None else set(folder.glob("model*.safetensors"))
    for path in sorted(paths):
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(size))
        for name, t in head.items():
            if name == "__metadata__" or places is not None and folder / places.get(name, "") != path:
                continue
            if name in out:
                sys.exit(f"{name} is in two files")
            start, end = t["data_offsets"]
            out[name] = (path, 8 + size + start, end - start, t["dtype"], t["shape"])
    lost = [n for n in places or () if n not in out and MIXER.fullmatch(n)]
    if lost:
        sys.exit(f"the index names {lost[0]}, which its file does not hold")
    return out


def plan(names):
    """The matrices to write in layer order: (name, the stored tensors stacked into it)."""
    layers = {}
    for m in filter(None, map(MIXER.fullmatch, names)):
        layers.setdefault((int(m[2]), m[1]), set()).add(m[3])
    out = []
    for (_, mixer), leaves in sorted(layers.items()):
        groups = next((g for g in (MAMBA, ATTENTION) if {x for part in g for x in part} == leaves), None)
        if groups is None:
            sys.exit(f"{mixer} holds {sorted(leaves)}, neither a Mamba layer's matrices nor an attention layer's")
        for group in groups:
            leaf = "qkv_proj" if len(group) == 3 else group[0]
            out.append((f"{mixer}.{leaf}.weight", [f"{mixer}.{g}.weight" for g in group]))
    return out


def main(folder, target):
    have = tensors(folder)
    todo = plan(have)
    head, at = {}, 0
    for name, parts in todo:
        dtypes, widths = {have[p][3] for p in parts}, {have[p][4][1] for p in parts}
        if dtypes != {"BF16"} or len(widths) != 1:
            sys.exit(f"{name}: {dtypes} of widths {widths}, not BF16 of one width")
        size = sum(have[p][2] for p in parts)
        shape = [sum(have[p][4][0] for p in parts), widths.pop()]
        head[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [at, at + size]}
        at += size
    if not todo:
        sys.exit(f"no Mamba or attention matrix in {folder}")
    raw = json.dumps(head).encode()
    raw += b" " * (-len(raw) % 8)
    with open(target, "xb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        for path, start, size, *_ in (have[p] for _, parts in todo for p in parts):
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(size)
            if len(data) != size:
                sys.exit(f"{path} ends inside a tensor; {target} is not whole")
            out.write(data)
    print(f"{len(todo)} matrices, {at / 2**30:.2f} GiB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(USAGE)
    main(*sys.argv[1:])
