"""Exact device bytes of tensors coded as zig/src/core/entropy_weight.zig codes them, every byte decoded back."""
import argparse
from array import array
from collections import Counter
import json
import mmap
from multiprocessing import Pool
import os
from pathlib import Path
import struct
import sys

LANES = 32
SCALES = (("weight_packed", "weight_scale"), ("_blocks", "_scales"), (".weight", ".scale"))


def lengths(counts, limit):
    """Code length by symbol: package-merge over (count, symbol), a leaf before an equal package."""
    rare = sorted((n, s) for s, n in counts.items() if n)
    if len(rare) == 1:
        return {rare[0][1]: 1}
    below, leaves = [], []
    for _ in range(limit):
        pairs = [below[i] + below[i + 1] for i in range(0, len(below) - 1, 2)]
        level = sorted([(n, 0, i) for i, (n, _) in enumerate(rare)] + [(n, 1, i) for i, n in enumerate(pairs)])
        below = [n for n, _, _ in level]
        leaves.append([not package for _, package, _ in level])
    out, take = Counter(), 2 * len(rare) - 2
    for level in reversed(leaves):
        kept = sum(level[:take])
        out.update(s for _, s in rare[:kept])
        take = 2 * (take - kept)
    return dict(out)


def words(bits, limit):
    """Each symbol's code by (length, symbol), its first bit lowest."""
    out, code = {}, 0
    for size in range(1, limit + 1):
        for s in sorted(s for s, n in bits.items() if n == size):
            out[s] = int(format(code, f"0{size}b")[::-1], 2)
            code += 1
        code *= 2
    return out


def place(what, s):
    """A symbol's bits where the kernels use them: a half2's exponents or magnitudes, or a scale times 2^14."""
    if what == "scales":
        return (s + 14) << 23
    low, high, at = (s & 15, s >> 4, 10) if what == "exponents" else (s & 7, s >> 4 & 7, 9)
    return low << at | high << at + 16


def rotr(v, n):
    return (v >> n | v << 32 - n) & 0xFFFFFFFF if n else v


def store(kind, v):
    """The stored word of 8 FP8 codes (signs, mantissas) or of 16 MXFP4 bytes (signs)."""
    out = 0
    if kind == "mxfp4":
        for i, b in enumerate(v):
            out |= ((b >> 3 & 1) << 15 | b >> 7 << 31) >> i
        return out
    for k in range(4):
        lo, hi = v[2 * k], v[2 * k + 1]
        out |= rotr((lo & 7) << 7 | (hi & 7) << 23, 3 * k) | rotr(lo >> 7 << 15 | hi >> 7 << 31, 2 + k)
    return out


class Tensor:
    """Codes and scales with the shape the kernels walk: a strip is `blocks` blocks of 32 / chains rows."""

    def __init__(self, kind, groups, codes, scales, chains=8, blocks=4):
        self.kind, self.groups, self.codes, self.scales = kind, groups, codes, scales
        self.chains, self.blocks, self.width = chains, blocks, 16 if kind == "mxfp4" else 32
        self.rows, self.outs, self.tiles = len(codes) // (groups * self.width), LANES // chains, groups // chains
        if self.rows % self.outs or groups % chains or len(codes) != self.rows * groups * self.width:
            raise ValueError(f"{self.rows} rows of {groups} groups do not split over {chains} chains")
        if kind == "mxfp4" and len(scales) != self.rows * groups:
            raise ValueError("an MXFP4 tensor needs a scale for every 32 codes")
        if kind == "mxfp4" and max(scales) > 240 or kind == "fp8" and any(c & 127 == 127 for c in set(codes)):
            raise ValueError("a scale above 240 or a NaN code: the kernels do not take it")
        self.strips = -(-self.rows // (self.outs * blocks))

    def depth(self, strip):
        return min(self.rows // self.outs - strip * self.blocks, self.blocks) * self.tiles

    def group(self, strip, n, lane):
        """The group a lane codes `n`th in a strip."""
        row = (strip * self.blocks + n // self.tiles) * self.outs + lane // self.chains
        return row * self.groups + n % self.tiles * self.chains + lane % self.chains

    def counts(self):
        """What each table codes, how often each symbol occurs, and the longest code."""
        if self.kind == "mxfp4":
            pairs = Counter()
            for b, n in Counter(self.codes).items():
                pairs[b & 0x77] += n
            return [("magnitudes", pairs, 8), ("scales", Counter(self.scales), 8)]
        pairs = Counter()
        for (v,), n in Counter(struct.iter_unpack("<H", self.codes)).items():
            pairs[v >> 3 & 15 | v >> 7 & 0xF0] += n
        return [("exponents", pairs, 10)]


def rounds(kind, beat):
    """Symbols a lane decodes from each window of a beat: half an FP8 group, or an MXFP4 group."""
    return (3, 3, 2) if kind == "fp8" else (4,) * (5 if beat % 4 == 0 else 4)


def lane(t, code, strip, i):
    """One lane of a strip: its bits as one integer, the bits of every round, and its stored words."""
    hold = at = 0
    sizes, stored = [], []

    def put(symbols, table):
        nonlocal hold, at
        start = at
        for s in symbols:
            word, size = table[s]
            hold |= word << at
            at += size
        sizes.append(at - start)

    depth = t.depth(strip)
    for n in range(depth):
        g = t.group(strip, n, i)
        v = t.codes[t.width * g:t.width * (g + 1)]
        if t.kind == "fp8":
            for h in (v[:16], v[16:]):
                stored += [store("fp8", h[:8]), store("fp8", h[8:])]
                e = [h[j] >> 3 & 15 | h[j + 1] << 1 & 0xF0 for j in range(0, 16, 2)]
                for part in (e[:3], e[3:6], e[6:]):
                    put(part, code[0])
            continue
        stored.append(store("mxfp4", v))
        if n % 4 == 0:
            put([t.scales[t.group(strip, min(n + k, depth - 1), i)] for k in range(4)], code[1])
        for q in range(0, 16, 4):
            put([b & 0x77 for b in v[q:q + 4]], code[0])
    return hold, sizes, stored


def encode(t, bits, strips):
    """The streams of some strips: two words a lane, then every beat's stored words and its rounds' refills."""
    code = [{s: (w, b[s]) for s, w in words(b, limit).items()} for b, (_, _, limit) in zip(bits, t.counts())]
    planes, out, starts = 2 if t.kind == "fp8" else 1, array("I"), [0]
    for strip in strips:
        runs = [lane(t, code, strip, i) for i in range(LANES)]
        for k in (0, 32):
            out.extend(r[0] >> k & 0xFFFFFFFF for r in runs)
        bit, taken, n = [0] * LANES, [64] * LANES, 0
        for beat in range(len(runs[0][2]) // planes):
            for k in range(planes):
                out.extend(r[2][planes * beat + k] for r in runs)
            for _ in rounds(t.kind, beat):
                for i, (hold, sizes, _) in enumerate(runs):
                    if bit[i] > 31:
                        out.append(hold >> taken[i] & 0xFFFFFFFF)
                        taken[i] += 32
                        bit[i] -= 32
                    bit[i] += sizes[n]
                n += 1
        starts.append(len(out))
    return out, starts


def decode(t, bits, stream, starts, strips):
    """Yields every group of some strips as (group, codes, scale) from the stream alone."""
    look = []
    for b, (_, _, limit) in zip(bits, t.counts()):
        table = [None] * (1 << limit)
        for s, w in words(b, limit).items():
            table[w::1 << b[s]] = [(s, b[s])] * len(table[w::1 << b[s]])
        look.append(table)
    fp8 = t.kind == "fp8"
    for strip, at, end in zip(strips, starts, starts[1:]):
        hold = [stream[at + i] | stream[at + LANES + i] << 32 for i in range(LANES)]
        bit, at, ahead = [0] * LANES, at + 2 * LANES, [()] * LANES
        halves = [b""] * LANES
        for beat in range(t.depth(strip) * (2 if fp8 else 1)):
            stored = [stream[at + k * LANES:at + (k + 1) * LANES] for k in range(2 if fp8 else 1)]
            at += LANES * len(stored)
            got = [[] for _ in range(LANES)]
            for r, take in enumerate(rounds(t.kind, beat)):
                scales = not fp8 and beat % 4 == 0 and r == 0
                table = look[1 if scales else 0]
                for i in range(LANES):
                    if bit[i] > 31:
                        hold[i] = hold[i] >> 32 | stream[at] << 32
                        at += 1
                        bit[i] -= 32
                    symbols = []
                    for _ in range(take):
                        s, size = table[hold[i] >> bit[i] & len(table) - 1]
                        symbols.append(s)
                        bit[i] += size
                    if scales:
                        ahead[i] = symbols
                    else:
                        got[i] += symbols
            for i in range(LANES):
                if not fp8:
                    w = stored[0][i]
                    v = bytes(s | (w >> 15 - j & 1) << 3 | (w >> 31 - j & 1) << 7 for j, s in enumerate(got[i]))
                    yield t.group(strip, beat, i), v, ahead[i][beat % 4]
                    continue
                v = bytearray()
                for j, s in enumerate(got[i]):
                    w, k = stored[j // 4][i], j % 4
                    m, sign = rotr(w, 32 - 3 * k), rotr(w, 30 - k)
                    v += bytes(((s & 15) << 3 | m >> 7 & 7 | sign >> 8 & 128, s >> 4 << 3 | m >> 23 & 7 | sign >> 24 & 128))
                halves[i] += bytes(v)
                if beat % 2:
                    yield t.group(strip, beat // 2, i), halves[i], None
                    halves[i] = b""
        if at != end:
            raise ValueError(f"strip {strip} ends at word {at}, not {end}")


def table(t, bits):
    """The kernels' table: for every window the code's length and its symbol's bits in place, or 1."""
    out = []
    for b, (what, _, limit) in zip(bits, t.counts()):
        part = [1] * (1 << limit)
        for s, w in words(b, limit).items():
            part[w::1 << b[s]] = [place(what, s) | b[s]] * len(part[w::1 << b[s]])
        out += part
    return out


def find(path, name, scales=None):
    """A tensor in a safetensors file: its kind, groups a row, and the file ranges of its codes and scales."""
    with open(path, "rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    entry = header[name]
    start, end = (8 + size + v for v in entry["data_offsets"])
    row = entry["shape"][-1] * (entry["shape"][-2] if name.endswith("_blocks") else 1)
    if entry["dtype"] == "F8_E4M3":
        return "fp8", row // 32, (start, end), (0, 0)
    if entry["dtype"] not in ("U8", "I8"):
        raise ValueError(f"{name} is {entry['dtype']}, not FP8 or packed MXFP4")
    scales = scales or next((name.replace(a, b) for a, b in SCALES if a in name and name.replace(a, b) in header), None)
    if scales not in header:
        raise ValueError(f"no scales found for {name}; name them with --scales")
    return "mxfp4", row // 16, (start, end), tuple(8 + size + v for v in header[scales]["data_offsets"])


def part(job):
    """Whole strips of a tensor, read, coded and decoded: their words, or an error at the first changed byte."""
    path, kind, groups, at, scales_at, count, chains, blocks, bits = job
    width = 16 if kind == "mxfp4" else 32
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        codes = m[at:at + count * groups * width]
        t = Tensor(kind, groups, codes, m[scales_at:scales_at + count * groups] if kind == "mxfp4" else b"", chains, blocks)
    stream, starts = encode(t, bits, range(t.strips))
    seen = 0
    for g, v, scale in decode(t, bits, stream, starts, range(t.strips)):
        if v != codes[width * g:width * (g + 1)] or kind == "mxfp4" and scale != t.scales[g]:
            raise ValueError(f"group {g} does not come back")
        seen += 1
    if seen != count * groups:
        raise ValueError(f"{seen} of {count * groups} groups came back")
    return len(stream), t.strips


def measure(path, name, args, pool):
    """One tensor's row of the table; every byte of it was decoded and compared."""
    kind, groups, (a, b), (c, _) = find(path, name, args.scales)
    width = 16 if kind == "mxfp4" else 32
    rows = min((b - a) // (groups * width), args.rows or 1 << 60)
    chains = args.chains or next(n for n in ((8, 4, 2, 1) if kind == "mxfp4" or groups <= 256 else (16, 32)) if groups % n == 0)
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        whole = Tensor(kind, groups, m[a:a + rows * groups * width], m[c:c + rows * groups] if kind == "mxfp4" else b"", chains, args.blocks)
    bits = [lengths(n, limit) for _, n, limit in whole.counts()]
    step = LANES // chains * args.blocks
    chunk = step * max(1, whole.strips // (4 * args.jobs))
    jobs = [(path, kind, groups, a + r * groups * width, c + r * groups, min(chunk, rows - r), chains, args.blocks, bits)
            for r in range(0, rows, chunk)]
    got = pool.map(part, jobs, chunksize=1)
    coded = 4 * (sum(n for n, _ in got) + LANES + whole.strips + 1 + len(table(whole, bits)))
    return kind, rows, groups * 32, chains, whole.strips, len(whole.codes) + len(whole.scales), coded


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, help="a safetensors file")
    p.add_argument("tensor", nargs="+", help="F8_E4M3 weights, or packed MXFP4 weights that have a scale tensor")
    p.add_argument("--scales", help="the MXFP4 scale tensor, when its name does not follow from the weights'")
    p.add_argument("--rows", type=int, help="only the first ROWS rows")
    p.add_argument("--chains", type=int, help="sum chains a row, 1 to 32 (default: 8 where the width allows)")
    p.add_argument("--blocks", type=int, default=4, help="row blocks a strip (default 4)")
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="processes")
    args = p.parse_args(argv)
    print("tensor | kind | rows x columns | chains | strips | source bytes | coded bytes | coded / source | weight a byte read")
    with Pool(args.jobs) as pool:
        for name in args.tensor:
            try:
                kind, rows, k, chains, strips, source, coded = measure(args.file, name, args, pool)
            except (KeyError, ValueError) as e:
                print(f"{name}: {e}", file=sys.stderr)
                return 1
            print(f"{name} | {kind} | {rows}x{k} | {chains} | {strips} | {source} | {coded} | {coded / source:.4f} | {source / coded:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
