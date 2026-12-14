#!/usr/bin/env python3
"""Writes zig/tests/fixtures/malformed/: one small file per malformed header field, for loader_corpus_host.zig."""
import json
import os
import struct
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "zig", "tests", "fixtures", "malformed")
BIG = 1 << 62


def gguf_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def gguf(nt, nk, meta=b"", tensors=b"", tail=b""):
    return b"GGUF" + struct.pack("<IQQ", 3, nt, nk) + meta + tensors + tail


def gguf_tensor(name, dims, kind=0, offset=0):
    return gguf_str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", kind, offset)


def st(header, data=b"", length=None):
    h = header if isinstance(header, bytes) else json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(h) if length is None else length) + h + data


def tfp5(num_tensors=0, off_meta=64, off_scales=16384, off_su_sv=16384, off_weights=16384, halfs=0, words=0, size=16384):
    h = struct.pack("<IIIIQQQQQQ", 0x35504654, 5, num_tensors, 0, off_meta, off_scales, off_su_sv, off_weights, halfs, words)
    return h + bytes(max(0, size - len(h)))


def tfpw(experts=1, hidden=128, inter=128, words=0, halfs=0, off_meta=144, off_scales=16384, off_weights=16384, size=16384):
    h = struct.pack("<8I", 0x57504654, 3, 0, experts, experts * 3 & 0xFFFFFFFF, hidden, inter, 0)
    h += struct.pack("<QQQQQQ", 0, words, halfs, off_meta, off_scales, off_weights) + bytes(32) + bytes(32)
    return h + bytes(max(0, size - len(h)))


GLM = dict(hidden=4096, inter=2048, off_scales=16384, off_weights=32768, size=49152)
FN = dict(experts=512, hidden=2560, inter=640, off_scales=49152, off_weights=49152, size=49152)

CASES = {
    # GGUF: counts, string and array lengths, shapes, offsets and a cut header
    "gguf-truncated-header.gguf": b"GGUF" + struct.pack("<I", 3) + b"\x01\x00",
    "gguf-tensor-count.gguf": gguf(BIG, 0),
    "gguf-metadata-count.gguf": gguf(0, BIG),
    "gguf-key-length.gguf": gguf(0, 1, struct.pack("<Q", BIG) + b"key" + bytes(16)),
    "gguf-string-length.gguf": gguf(0, 1, gguf_str("a") + struct.pack("<IQ", 8, BIG) + b"x"),
    "gguf-array-count.gguf": gguf(0, 1, gguf_str("a") + struct.pack("<IIQ", 9, 0, BIG) + b"x"),
    "gguf-shape-overflow.gguf": gguf(1, 0, tensors=gguf_tensor("t", [1 << 32, 1 << 32, 1 << 32, 1 << 32]), tail=bytes(64)),
    "gguf-rank.gguf": gguf(1, 0, tensors=gguf_tensor("t", [1] * 9), tail=bytes(64)),
    "gguf-offset-past-eof.gguf": gguf(1, 0, tensors=gguf_tensor("t", [4], offset=1 << 40), tail=bytes(64)),
    # safetensors: header length, shapes, offsets and a cut header
    "st-short-file.safetensors": b"\x10\x00\x00",
    "st-header-length.safetensors": st(b"{}", length=1 << 63),
    "st-header-past-eof.safetensors": st(b"{}", length=1 << 20),
    "st-shape-overflow.safetensors": st({"a": {"dtype": "F32", "shape": [1 << 40, 1 << 40, 1 << 40], "data_offsets": [0, 4]}}, bytes(4)),
    "st-offsets-past-eof.safetensors": st({"a": {"dtype": "U8", "shape": [1 << 40], "data_offsets": [0, 1 << 40]}}, bytes(4)),
    "st-offsets-reversed.safetensors": st({"a": {"dtype": "U8", "shape": [0], "data_offsets": [4, 0]}}, bytes(4)),
    "st-truncated-json.safetensors": st(b'{"a":{"dtype":"U8","shape":[4],"data_of', bytes(4)),
    "st-negative-dim.safetensors": st({"a": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 0]}}),
    "st-rank.safetensors": st({"a": {"dtype": "U8", "shape": [1] * 9, "data_offsets": [0, 1]}}, bytes(1)),
    # model.safetensors.index.json: the map's shape and its shard names
    "index-not-object.json": b'{"weight_map":[1,2]}',
    "index-shard-escape.json": b'{"weight_map":{"a":"../outside.safetensors"}}',
    "index-shard-number.json": b'{"weight_map":{"a":7}}',
    # EXL3: a trellis whose rows times 16 wrap past 2^64 (its zero middle dim gives safetensors 0 bytes)
    "exl3-trellis-rows.safetensors": st({
        "x.trellis": {"dtype": "I16", "shape": [(1 << 60) + 8, 0, 32], "data_offsets": [0, 0]},
        "x.suh": {"dtype": "F16", "shape": [128], "data_offsets": [0, 256]},
        "x.svh": {"dtype": "F16", "shape": [128], "data_offsets": [256, 512]},
    }, bytes(512)),
    # TFQ5 shards and tables
    "tfq5-truncated.tfp5": tfp5()[:40],
    "tfq5-tensor-count.tfp5": tfp5(num_tensors=0xFFFFFFFF),
    "tfq5-weight-words.tfp5": tfp5(words=(1 << 64) - 1),
    "tfq5-weights-past-eof.tfp5": tfp5(off_weights=1 << 40),
    "tfq5-meta-past-eof.tfp5": tfp5(num_tensors=1, off_meta=1 << 62),
    "tfq5tables-truncated.bin": struct.pack("<II", 0x35565750, 5) + bytes(8),
    # TFQ3 layer files (TFPW) and tables
    "tfq3-truncated.tffpw": tfpw()[:100],
    "tfq3-expert-count.tffpw": tfpw(experts=0xFFFFFFFF),
    "tfq3-stream-words.tffpw": tfpw(words=(1 << 64) - 1),
    "tfq3-weights-past-eof.tffpw": tfpw(off_weights=1 << 40),
    "tfq3-meta-past-eof.tffpw": tfpw(off_meta=1 << 62),
    "tfq3tables-truncated.bin": struct.pack("<II", 0x33565750, 3) + bytes(8),
    # the same three refusals at GLM's routed shape (one expert of 4096 x 2048) and Flash Next's (512 of 2560 x 640)
    "tfq3glm-stream-words.tffpw": tfpw(**dict(GLM, words=(1 << 64) - 1)),
    "tfq3glm-weights-past-eof.tffpw": tfpw(**dict(GLM, off_weights=1 << 40)),
    "tfq3glm-meta-past-eof.tffpw": tfpw(**dict(GLM, off_meta=1 << 62)),
    "tfq3fn-stream-words.tffpw": tfpw(**FN, words=(1 << 64) - 1),
    "tfq3fn-weights-past-eof.tffpw": tfpw(**dict(FN, off_weights=1 << 40)),
    "tfq3fn-meta-past-eof.tffpw": tfpw(**dict(FN, off_meta=1 << 62)),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, data in CASES.items():
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(data)
    print(f"{len(CASES)} files, {sum(len(d) for d in CASES.values())} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
