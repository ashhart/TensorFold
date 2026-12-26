#!/usr/bin/env python3
"""Generate the synthetic LFM3-VL image fixture and its token fixture, and check both against their pinned identities.

Every pixel comes from integer formulas in this file and the PNG is written with stored (uncompressed) deflate blocks, so
the bytes do not depend on a zlib build. The committed PNG is a 6x-downsampled 50 x 34 view kept small in the checkout, so the
pins are the 1/36 of the raster that file carries. Nothing here is third-party content; see tools/tests/fixtures/evidence/.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import struct
import sys
import tempfile
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tools" / "tests" / "fixtures" / "evidence"
MANIFEST = FIXTURES / "synthetic-image-fixture.json"
PNG = FIXTURES / "synthetic-image-input.png"
PHOTO_RECEIPT = FIXTURES / "real-image-fp64.json"
WIDTH, HEIGHT = 300, 200
PNG_STEP = 6  # The committed PNG samples every sixth row and column of the generator raster.
IMAGE_ROWS = 70  # a 14 x 20 patch grid after the processor's 65,536-pixel floor, merged 2 x 2
ANSWER = "The image contains a circle."
PHOTO_ANSWER = "The image contains a cat."
_MAX_JSON_DEPTH = 128
_UINT32_LIMIT = 1 << 32
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _check_json_depth(text: str, limit: int = _MAX_JSON_DEPTH) -> None:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "]}":
            if depth > 0:
                depth -= 1


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {token}")
    return value


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _loads_json_object(text: str, label: str) -> dict:
    _check_json_depth(text)
    loaded = json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_pairs,
    )
    if not isinstance(loaded, dict):
        raise ValueError(f"{label} must be a JSON object")
    return loaded


def _valid_uint32(value, name: str) -> int:
    if type(value) is not int or value < 0 or value >= _UINT32_LIMIT:
        raise ValueError(f"{name} must be a uint32 integer")
    return value


def _valid_pos_int(value, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _valid_sha256(value, name: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a 64-hex SHA-256 string")
    return value


def _write_bytes_atomic(path: pathlib.Path, payload: bytes) -> None:
    target = pathlib.Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.resolve().parent, prefix=".synthetic-image-", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(payload)
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def pixel(x: int, y: int) -> tuple[int, int, int]:
    """A gradient sky, a shaded red disc, a yellow bordered rectangle and a black and white checker strip."""
    if y >= 160:
        return (250, 250, 250) if (x // 10 + (y - 160) // 10) % 2 == 0 else (16, 16, 16)
    dx, dy = x - 105, y - 96
    squared = dx * dx + dy * dy
    if squared <= 56 * 56:
        shade = squared * 70 // (56 * 56)
        return 235 - shade, 40 + shade // 2, 36 + shade // 2
    if 190 <= x < 272 and 38 <= y < 112:
        edge = x < 193 or x >= 269 or y < 41 or y >= 109
        return (120, 90, 10) if edge else (244, 204, 36)
    return 24 + x * 40 // (WIDTH - 1), 60 + y * 120 // (HEIGHT - 1), 190 - y * 90 // (HEIGHT - 1)


def rgb() -> bytes:
    """The raster, row by row, three bytes a pixel."""
    return bytes(c for y in range(HEIGHT) for x in range(WIDTH) for c in pixel(x, y))


def sampled() -> bytes:
    """The raster every sixth row and column, row by row, three bytes a pixel."""
    return bytes(c for y in range(0, HEIGHT, PNG_STEP) for x in range(0, WIDTH, PNG_STEP) for c in pixel(x, y))


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _stored_blocks(data: bytes) -> bytes:
    """Stored deflate blocks with Adler-32 appended: the payload a zlib wrapper carries."""
    out = bytearray()
    for at in range(0, max(len(data), 1), 65535):
        block = data[at:at + 65535]
        out += struct.pack("<BHH", int(at + 65535 >= len(data)), len(block), len(block) ^ 0xFFFF) + block
    return bytes(out) + struct.pack(">I", zlib.adler32(data))


def stored_zlib(data: bytes) -> bytes:
    """A zlib stream of stored blocks: byte-identical on every platform."""
    return b"\x78\x01" + _stored_blocks(data)


def png() -> bytes:
    """The committed 50 x 34 PNG: every sixth row and column of the raster, filter 0, stored deflate blocks."""
    return png_of(sampled(), len(range(0, WIDTH, PNG_STEP)), len(range(0, HEIGHT, PNG_STEP)))


def png_of(raster: bytes, width: int, height: int) -> bytes:
    """A filter-0 PNG of one RGB raster, held as a committed fixture so it costs stored deflate bytes, not a zlib build."""
    stride = width * 3
    rows = b"".join(b"\x00" + raster[y * stride:(y + 1) * stride] for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", stored_zlib(rows)) + chunk(b"IEND", b"")


def npy_u4(values: list[int]) -> bytes:
    """What numpy.save writes for a little-endian uint32 vector."""
    if not isinstance(values, (list, tuple)):
        raise ValueError("values must be a list or tuple of uint32 integers")
    checked = [_valid_uint32(v, "token_id") for v in values]
    header = "{'descr': '<u4', 'fortran_order': False, 'shape': (%d,), }" % len(checked)
    header += " " * ((64 - (10 + len(header) + 1) % 64) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1") + struct.pack(f"<{len(checked)}I", *checked)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def byte_unicode() -> dict[int, str]:
    """GPT-2's reversible byte to printable character map, which the LFM3 tokenizer's vocabulary is written in."""
    kept = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = iter(range(256, 256 + 256 - len(kept)))
    return {b: chr(b if b in kept else next(extra)) for b in range(256)}


class Tokenizer:
    """The checkpoint's byte-level BPE, applied to one pre-token at a time, with its added tokens by name."""

    def __init__(self, tokenizer_json: dict, config: dict):
        if not isinstance(tokenizer_json, dict) or not isinstance(config, dict):
            raise ValueError("tokenizer_json and config must be JSON objects")
        model = tokenizer_json.get("model")
        if not isinstance(model, dict) or model.get("type") != "BPE":
            raise ValueError("expected a BPE tokenizer")
        vocab = model.get("vocab")
        if not isinstance(vocab, dict):
            raise ValueError("tokenizer vocab must be a JSON object")
        self.vocab = {}
        for token, token_id in vocab.items():
            if type(token) is not str:
                raise ValueError("tokenizer vocab keys must be strings")
            self.vocab[token] = _valid_uint32(token_id, "vocab token id")
        merges = model.get("merges")
        if not isinstance(merges, list):
            raise ValueError("tokenizer merges must be a list")
        self.rank = {}
        for i, pair in enumerate(merges):
            if isinstance(pair, str):
                parts = pair.split(" ")
            elif isinstance(pair, (list, tuple)):
                parts = list(pair)
            else:
                raise ValueError("tokenizer merge entry must be a string or pair")
            if len(parts) != 2 or any(type(p) is not str for p in parts):
                raise ValueError("tokenizer merge entry must contain exactly two strings")
            self.rank[(parts[0], parts[1])] = i
        added = tokenizer_json.get("added_tokens")
        if not isinstance(added, list):
            raise ValueError("tokenizer added_tokens must be a list")
        self.added = {}
        for entry in added:
            if not isinstance(entry, dict) or type(entry.get("content")) is not str:
                raise ValueError("added_tokens entries must be objects with string content")
            self.added[entry["content"]] = _valid_uint32(entry.get("id"), "added token id")
        for key in ("vision_start_token_id", "image_token_id", "vision_end_token_id"):
            _valid_uint32(config.get(key), key)
        self.config = config
        self.letters = byte_unicode()

    def piece(self, text: str) -> int:
        """The one token a pre-token is; BPE merging it to anything else is an error, not a guess."""
        symbols = [self.letters[b] for b in text.encode()]
        while len(symbols) > 1:
            rank, at = min((self.rank.get((symbols[i], symbols[i + 1]), 1 << 60), i) for i in range(len(symbols) - 1))
            if rank == 1 << 60:
                break
            symbols[at:at + 2] = [symbols[at] + symbols[at + 1]]
        if len(symbols) != 1 or symbols[0] not in self.vocab:
            raise ValueError(f"{text!r} is not a single token")
        return self.vocab[symbols[0]]

    def words(self, text: str) -> list[int]:
        """ASCII words, each with its leading space, and full stops: the pre-tokens the processor's regular expression gives."""
        pieces = re.findall(r" ?[A-Za-z]+|\.", text)
        if "".join(pieces) != text:
            raise ValueError("only ASCII words, single spaces and full stops are supported")
        return [self.piece(p) for p in pieces]

    def prompt(self, answer: str) -> list[int]:
        """The teacher-forced image prompt: one image of 70 rows at position 4, a question and the answer."""
        c = self.config
        return ([self.added["<|im_start|>"], self.piece("user"), self.piece("\n"), c["vision_start_token_id"]]
                + [c["image_token_id"]] * IMAGE_ROWS
                + [c["vision_end_token_id"], *self.words("Describe this image."), self.added["<|im_end|>"], self.piece("\n"),
                   self.added["<|im_start|>"], self.piece("assistant"), self.piece("\n"), *self.words(answer)])


def _load_tokenizer_bytes(tokenizer_bytes: bytes, config_text: str) -> Tokenizer:
    return Tokenizer(
        _loads_json_object(tokenizer_bytes.decode("utf-8"), "tokenizer.json"),
        _loads_json_object(config_text, "config.json"),
    )


def load_tokenizer(model_dir: pathlib.Path) -> Tokenizer:
    model_dir = pathlib.Path(model_dir)
    return _load_tokenizer_bytes(
        (model_dir / "tokenizer.json").read_bytes(),
        (model_dir / "config.json").read_text(encoding="utf-8"),
    )


def identities() -> dict:
    """What a fresh generation produces; model-independent."""
    data = png()
    return {"png_sha256": sha256(data), "png_bytes": len(data), "pixels_sha256": sha256(rgb())}


def check_png(manifest: dict) -> list[str]:
    """Differences between the generator, the committed file and the pins."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("image"), dict):
        raise ValueError("manifest must contain an image object")
    pinned = manifest["image"]
    expected = {
        "png_sha256": _valid_sha256(pinned.get("png_sha256"), "image.png_sha256"),
        "png_bytes": _valid_pos_int(pinned.get("png_bytes"), "image.png_bytes"),
        "pixels_sha256": _valid_sha256(pinned.get("pixels_sha256"), "image.pixels_sha256"),
    }
    fresh, found = identities(), []
    for key in ("png_sha256", "png_bytes", "pixels_sha256"):
        if fresh[key] != expected[key]:
            found.append(f"generator {key} {fresh[key]} differs from the pinned {expected[key]}")
    if not PNG.is_file():
        found.append(f"{PNG} is missing")
    elif PNG.read_bytes() != png():
        found.append(f"{PNG} is not what the generator writes")
    return found


def check_tokens(manifest: dict, model_dir: pathlib.Path) -> list[str]:
    """The fixture's pins against this checkpoint's tokenizer, and the tokenizer against the retained photograph fixture."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("token_fixture"), dict):
        raise ValueError("manifest must contain a token_fixture object")
    pinned = manifest["token_fixture"]
    want_tok_sha = _valid_sha256(pinned.get("tokenizer_json_sha256"), "token_fixture.tokenizer_json_sha256")
    want_npy_sha = _valid_sha256(pinned.get("npy_sha256"), "token_fixture.npy_sha256")
    want_count = _valid_pos_int(pinned.get("count"), "token_fixture.count")
    found = []
    model_dir = pathlib.Path(model_dir)
    tokenizer_bytes = (model_dir / "tokenizer.json").read_bytes()
    tokenizer = _load_tokenizer_bytes(tokenizer_bytes, (model_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer_sha = sha256(tokenizer_bytes)
    if tokenizer_sha != want_tok_sha:
        found.append(f"tokenizer.json {tokenizer_sha} differs from the pinned {want_tok_sha}")
    tokens = tokenizer.prompt(ANSWER)
    if sha256(npy_u4(tokens)) != want_npy_sha or len(tokens) != want_count:
        found.append("the synthetic token fixture differs from its pin")
    photo_doc = _loads_json_object(PHOTO_RECEIPT.read_text(encoding="utf-8"), "photo receipt")
    historical = _valid_sha256(photo_doc.get("token_fixture_sha256"), "photo_receipt.token_fixture_sha256")
    if sha256(npy_u4(tokenizer.prompt(PHOTO_ANSWER))) != historical:
        found.append("this tokenizer path does not reproduce the retained photograph token fixture")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    image = sub.add_parser("image", help="check the committed PNG and the generator against the pins, or write it")
    image.add_argument("--write", type=pathlib.Path, help="write the PNG here (the committed fixture is PNG's default path)")
    tokens = sub.add_parser("tokens", help="build the 90-token fixture from a checkpoint's tokenizer and check it")
    tokens.add_argument("--model-dir", type=pathlib.Path, required=True)
    tokens.add_argument("--output", type=pathlib.Path, help="write the fixture as a little-endian uint32 .npy")
    args = parser.parse_args(argv)
    manifest = _loads_json_object(MANIFEST.read_text(encoding="utf-8"), "manifest")
    if args.command == "image":
        if args.write:
            _write_bytes_atomic(args.write, png())
        found = check_png(manifest) if not args.write or args.write != PNG else []
        print("identities:", json.dumps(identities(), allow_nan=False))
    else:
        found = check_tokens(manifest, args.model_dir)
        if args.output:
            _write_bytes_atomic(args.output, npy_u4(load_tokenizer(args.model_dir).prompt(ANSWER)))
    for line in found:
        print("MISMATCH", line)
    print("synthetic fixture matches its pins" if not found else f"{len(found)} mismatches")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
