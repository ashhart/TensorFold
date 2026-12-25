"""Writes pocket.gguf for the browser demo: a small llama GGUF that gives the page and native the same prompt.

Without --source it downloads stories260K (1.2 MB) and checks its SHA-256. The tensors are copied byte for byte.
"""

import argparse
import hashlib
import os
import struct
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/ggml-org/models-moved/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81"
    "/tinyllamas/stories260K.gguf"
)
SHA256 = "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"
SIZE = 1_185_376

# The page tokenizes the raw prompt after one BOS, so the server has to render it the same way.
TEMPLATE = "{{ bos_token }}{{ messages[-1]['content'] }}"

UINT32, STRING, ARRAY = 4, 8, 9
SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.at = 0

    def take(self, size: int) -> bytes:
        end = self.at + size
        if end > len(self.data):
            raise ValueError("the GGUF file is cut short")
        part = self.data[self.at : end]
        self.at = end
        return part

    def number(self, code: str) -> int:
        return struct.unpack("<" + code, self.take(struct.calcsize("<" + code)))[0]

    def string(self) -> bytes:
        return self.take(self.number("Q"))

    def skip_value(self, kind: int) -> None:
        if kind == STRING:
            self.string()
        elif kind == ARRAY:
            item, count = self.number("I"), self.number("Q")
            if item in SCALAR_SIZES:
                self.take(SCALAR_SIZES[item] * count)
            else:
                for _ in range(count):
                    self.skip_value(item)
        elif kind in SCALAR_SIZES:
            self.take(SCALAR_SIZES[kind])
        else:
            raise ValueError(f"unknown GGUF value type {kind}")


def text(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def prepare(source: bytes) -> bytes:
    """The same model with TEMPLATE as its chat template and without the -1 ids that native refuses."""
    reader = Reader(source)
    if reader.take(4) != b"GGUF" or (version := reader.number("I")) != 3:
        raise ValueError("not a GGUF version 3 file")
    tensors, entries = reader.number("Q"), reader.number("Q")
    alignment = 32
    kept = []
    for _ in range(entries):
        start = reader.at
        key = reader.string()
        kind = reader.number("I")
        value = reader.at
        reader.skip_value(kind)
        raw = source[value : reader.at]
        if key == b"general.alignment":
            alignment = int.from_bytes(raw, "little")
        unset = kind == UINT32 and key.endswith(b"_token_id") and raw == b"\xff" * 4
        if key != b"tokenizer.chat_template" and not unset:
            kept.append(source[start : reader.at])
    kept.append(text("tokenizer.chat_template") + struct.pack("<I", STRING) + text(TEMPLATE))
    start = reader.at
    for _ in range(tensors):
        reader.string()
        reader.take(8 * reader.number("I") + 12)
    head = b"GGUF" + struct.pack("<IQQ", version, tensors, len(kept)) + b"".join(kept) + source[start : reader.at]
    data = reader.at + -reader.at % alignment
    return head + bytes(-len(head) % alignment) + source[data:]


def download() -> bytes:
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("the download is not the expected file, so nothing was written")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, help="a dense llama GGUF to prepare instead of the download")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("pocket.gguf"))
    args = parser.parse_args()
    try:
        prepared = prepare(args.source.read_bytes() if args.source else download())
        part = args.output.with_name(args.output.name + ".part")
        part.write_bytes(prepared)
        os.replace(part, args.output)
    except (OSError, ValueError) as error:
        print(f"prepare_model.py: {error}", file=sys.stderr)
        return 1
    print(f"wrote {args.output} ({len(prepared):,} bytes), sha256 {hashlib.sha256(prepared).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
