#!/usr/bin/env python3
"""Compact supplied TFQ prefixes without dropping any CUDA preflight field."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import tarfile


REVISIONS = {
    "4.05": "00db803b63", "3.00": "998d66fbec", "2.50": "3767450bb1",
    "2.00": "e452f940f1", "4.60": "ecc9af014a",
}
SUFFIXES = ("gate", "up", "down")


def compact(archive, ultra):
    sources = {}
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile() or not re.fullmatch(r"[0-9]\.[0-9]{2}/moe_L[0-9]{2}\.meta", member.name):
                continue
            pack, name = member.name.split("/")
            key = (pack, int(name[5:7]))
            assert key not in sources, key
            sources[key] = tar.extractfile(member).read()
    assert set(sources) == {(p, layer) for p in REVISIONS for layer in range(40)}
    sources[("ultra", 0)] = Path(ultra).read_bytes()
    common_header = None
    templates = None
    rows = []
    for (pack, layer), raw in sorted(sources.items()):
        assert len(raw) == 64 + 771 * 128, (pack, layer, len(raw))
        h = struct.unpack_from("<4I6Q", raw)
        metas = [struct.unpack_from("<56s10I4Q", raw, 64 + 128 * i) for i in range(771)]
        fields = [[SUFFIXES[i], *m[1:5], m[6]] for i, m in enumerate(metas[:3])]
        if common_header is None:
            common_header, templates = h[:6], fields
        assert h[:6] == common_header, (pack, layer, "header")
        assert fields == templates, (pack, layer, "templates")
        rates = []
        for i, m in enumerate(metas):
            suffix, *geometry_flags = templates[i % 3]
            expert = f"e{i // 3:03}" if i < 768 else "shared"
            assert m[0] == f"{expert}.{suffix}".encode().ljust(56, b"\0"), (pack, layer, i, "name")
            assert [*m[1:5], m[6]] == geometry_flags, (pack, layer, i, "geometry/flags")
            assert 0 <= m[5] <= 15, (pack, layer, i, "rate encoding")
            rates.append(format(m[5], "x"))
        declared_length = (h[7] + 4 * h[9] + 16383) // 16384 * 16384
        revision = "76b5c11840" if pack == "ultra" else REVISIONS[pack]
        rows.append([pack, revision, layer, hashlib.sha256(raw).hexdigest(), h[7], declared_length, "".join(rates)])
    metadata = {
        "header_fields": ["magic", "version", "num_tensors", "flags", "off_meta", "off_scales"],
        "header": common_header,
        "tensor_fields": ["suffix", "r", "c", "orig_r", "orig_c", "flags"],
        "tensor_templates": templates,
        "tensor_order": "e000 through e255, then shared; gate, up, down for each",
        "row_fields": ["pack", "revision", "layer", "prefix_sha256", "off_weights", "declared_length", "rate_x2_hex"],
    }
    lines = ["{"] + [f'"{k}":{json.dumps(v, separators=(",", ":"))},' for k, v in metadata.items()]
    lines += ['"rows":[']
    lines += [json.dumps(row, separators=(",", ":")) + ("," if i + 1 < len(rows) else "")
              for i, row in enumerate(rows)]
    result = ("\n".join(lines) + "\n]}\n").encode()
    assert len(result) < 200000, len(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("ultra_prefix")
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compact(args.archive, args.ultra_prefix)
    if args.check:
        assert args.output.read_bytes() == data, "fixture differs from supplied prefixes"
    else:
        args.output.write_bytes(data)
    print(f"201 prefixes (200 V2b + 1 Ultra); {len(data)} fixture bytes; SHA256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
