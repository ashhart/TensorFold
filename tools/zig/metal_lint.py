"""Lint assembled runtime Metal text; diagnostics retain the compiler's program_source line numbers."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import metal_lint_preprocess as preprocess

# Metal scalar/vector constructors and language operators are handled separately from callable library APIs.
STANDARD = set("""
abs acos acosh all any asin asinh atan atan2 atanh ceil clamp copysign cos cosh cospi cross degrees determinant
exp exp2 exp10 expm1 fabs fast_distance fast_length fast_normalize floor fma fmax fmin fmod fract frexp
isfinite isinf isnan length lgamma log log2 log10 log1p mad max min mix modf normalize pow pown powr radians
rcp reflect refract remainder rint round rsqrt saturate select sign sin sinh sincos sinpi smoothstep sqrt step
tan tanh tgamma trunc distance dot transpose popcount clz ctz reverse_bits rotate extract_bits insert_bits
as_type get_simdgroup_size simd_sum simd_max simd_min simd_product simd_and simd_or simd_xor simd_all simd_any
quad_sum simd_broadcast simd_broadcast_first simd_shuffle simd_shuffle_xor simd_shuffle_up simd_shuffle_down
simd_prefix_exclusive_sum simd_prefix_inclusive_sum simd_vote simd_ballot simd_is_first
simdgroup_barrier threadgroup_barrier atomic_load_explicit atomic_store_explicit atomic_exchange_explicit
atomic_fetch_add_explicit atomic_fetch_sub_explicit atomic_fetch_min_explicit atomic_fetch_max_explicit
atomic_fetch_or_explicit atomic_fetch_and_explicit atomic_fetch_xor_explicit atomic_compare_exchange_weak_explicit
atomic_compare_exchange_strong_explicit simdgroup_load simdgroup_store simdgroup_multiply
simdgroup_multiply_accumulate make_filled_simdgroup_matrix get_thread_elements get_num_simdgroups
memcpy memset mem_flags
""".split())
STANDARD |= set("divide signbit ldexp atomic_thread_fence __metal_exp __metal_fabs get_destination_cooperative_tensor get_left_input_cooperative_tensor get_right_input_cooperative_tensor".split())
MEMBERS = set("load store run slice get_extents get_rank get_dim_size get_shape thread_elements get_multidimensional_index read write sample get_width get_height".split())
MEMBERS |= {"get_capacity", "is_valid_element"}
STANDARD.add("ilogb")
STANDARD.add("nextafter")
STANDARD.add("unpack")
STANDARD_TYPES = set("tensor tensor_view simdgroup_matrix simdgroup_float8x8 simdgroup_half8x8 simdgroup_bfloat8x8 vec array matmul2d_descriptor dextents extents atomic_uint atomic_int atomic_ulong atomic_long atomic_float atomic_bool vote_t".split())
KEYWORDS = set("if for while switch return sizeof alignof decltype static_assert static_cast reinterpret_cast const_cast dynamic_cast constexpr else _Pragma __attribute__ coherent alignas".split())
QUALIFIERS = set("const constexpr static inline volatile device constant thread threadgroup packed signed unsigned typename class struct".split())
DIMENSIONS = set("""thread_position_in_grid thread_position_in_threadgroup threadgroup_position_in_grid
threads_per_grid threads_per_threadgroup threadgroups_per_grid grid_origin grid_size dispatch_threads_per_threadgroup""".split())
SCALARS = set("void bool char uchar short ushort int uint long ulong half bfloat float double size_t ptrdiff_t auto".split())
IDENT = re.compile(r"[A-Za-z_]\w*\Z")
TYPE = re.compile(r"(?:packed_)?(?:bool|u?char|u?short|u?int|u?long|half|bfloat|float|double)(?:[234](?:x[234])?)?\Z|u?int(?:8|16|32|64)_t\Z")
TOKEN = re.compile(r"[A-Za-z_]\w*|(?:\d[\w.']*)|::|->|<<|>>|<=|>=|\S")
COMMENTS = re.compile(r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\])*\"|(?<!\w)(?:u8|[uUL])?'(?:\\.|[^'\\\n])*'", re.S)
_RE_STRUCT = re.compile(r"\b(?:struct|class|typename)\s+(\w+)")
_RE_USING = re.compile(r"\busing\s+(\w+)\s*=")
_RE_TYPEDEF = re.compile(r"\btypedef\b[^;{}]*\b(\w+)\s*;")
_RE_LAMBDA = re.compile(r"\bauto\s+(\w+)\s*=\s*\[[^]]*\]\s*\(")
_RE_ALIAS_USING = re.compile(r"\busing\s+(\w+)\s*=\s*(\w+)\s*;")
_RE_ALIAS_TYPEDEF = re.compile(r"\btypedef\s+(\w+)\s+(\w+)\s*;")

@dataclass(frozen=True)
class Finding:
    line: int
    rule: str
    name: str

def _blank_keep_newlines(match):
    s = match[0]
    if "\n" not in s:
        return " " * len(s)
    return "\n".join(" " * len(part) for part in s.split("\n"))

def mask(text):
    """Blank comments, strings and directives without moving any source character or newline."""
    masked = COMMENTS.sub(_blank_keep_newlines, text)
    return preprocess.scan(masked)[0]

def pairs(tokens, opening, closing):
    stack, result = [], {}
    for i, word in enumerate(tokens):
        if word == opening:
            stack.append(i)
        elif word == closing and stack:
            start = stack.pop()
            result[start] = i
    return result

def angle(tokens, start):
    depth = 0
    for i in range(start, len(tokens)):
        if tokens[i] in (";", "{", "}"):
            break
        depth += (tokens[i] == "<") - (tokens[i] == ">") - 2 * (tokens[i] == ">>")
        if depth == 0:
            return i
    return start

def declarations(tokens, types, type_hits=None):
    """Names introduced by typed declarations, including pointers, templates and comma-separated arrays."""
    out = set()
    if type_hits is None:
        type_hits = {}
    for i, word in enumerate(tokens[:-1]):
        if word == "decltype" and tokens[i + 1] == "(":
            depth, j = 1, i + 2
            while j < len(tokens) and depth:
                depth += (tokens[j] == "(") - (tokens[j] == ")")
                j += 1
        elif word not in types:
            hit = type_hits.get(word)
            if hit is None:
                hit = bool(TYPE.fullmatch(word))
                type_hits[word] = hit
            if not hit:
                continue
            j = i + 1
        else:
            j = i + 1
        if j < len(tokens) and tokens[j] == "<":
            j = angle(tokens, j) + 1
        while j < len(tokens) and (tokens[j] in QUALIFIERS or tokens[j] in ("*", "&")):
            j += 1
        if j + 2 < len(tokens) and tokens[j] == "(" and tokens[j + 1] in ("*", "&"):
            j += 2
        if j >= len(tokens) or not IDENT.fullmatch(tokens[j]) or tokens[j] in QUALIFIERS:
            continue
        out.add(tokens[j])
        depth = 0
        for k in range(j + 1, len(tokens) - 1):
            if depth == 0 and tokens[k] in (";", "}"):
                break
            depth += tokens[k] in ("(", "[", "{")
            depth -= tokens[k] in (")", "]", "}")
            if depth == 0 and tokens[k] == ",":
                following = k + 1
                while tokens[following] in ("*", "&"):
                    following += 1
                if IDENT.fullmatch(tokens[following]):
                    out.add(tokens[following])
    return out

def input_widths(parameter, structures, aliases):
    kind = next((aliases.get(v, v) for v in parameter if TYPE.fullmatch(aliases.get(v, v))), None)
    if kind:
        match = re.search(r"([234])$", kind)
        return [int(match[1]) if match else 1]
    structure = next((structures[v] for v in parameter if v in structures), [])
    fields, start = [], 0
    for i, word in enumerate(structure):
        if word == ";":
            field = structure[start:i]
            start = i + 1
            linear = any(v.endswith(("index_in_simdgroup", "index_in_threadgroup", "simdgroups_per_threadgroup")) for v in field)
            if not linear and "*" not in field:
                fields.extend(input_widths(field, {}, aliases))
    return fields

def lint(text, metal_version=400):
    clean, macro_values = preprocess.scan(COMMENTS.sub(_blank_keep_newlines, text), metal_version)
    matches = list(TOKEN.finditer(clean))
    tokens, origins = preprocess.expand([m[0] for m in matches], [m.start() for m in matches], macro_values, TOKEN)
    clean = " ".join(tokens)
    parens, braces = pairs(tokens, "(", ")"), pairs(tokens, "{", "}")
    attributes = set()
    n_tok = len(tokens)
    for i in range(n_tok - 1):
        if tokens[i] == "[" and tokens[i + 1] == "[":
            j = i + 2
            while j < n_tok - 1 and not (tokens[j] == "]" and tokens[j + 1] == "]"):
                j += 1
            if j < n_tok - 1:
                attributes.update(range(i, j + 2))
    functions, declared_functions = [], set()
    for start, end in parens.items():
        name_at = start - 1
        if name_at >= 0 and tokens[name_at] == ">":
            depth, j = 1, name_at - 1
            while j >= 0 and depth:
                depth += (tokens[j] == ">") - (tokens[j] == "<")
                j -= 1
            name_at = j
        if name_at < 0 or not IDENT.fullmatch(tokens[name_at]) or tokens[name_at] in KEYWORDS or name_at in attributes:
            continue
        after = end + 1
        while after < len(tokens) and (after in attributes or tokens[after] in ("const", "noexcept")):
            after += 1
        if after not in braces:
            continue
        header = name_at
        while header > 0 and tokens[header - 1] not in (";", "{", "}"):
            header -= 1
        kernel = "kernel" in tokens[header:start]
        functions.append((tokens[name_at], start, end, after, braces[after], kernel))
        declared_functions.add(name_at)
    types = SCALARS | STANDARD_TYPES | set(_RE_STRUCT.findall(clean))
    types |= set(_RE_USING.findall(clean))
    types |= set(_RE_TYPEDEF.findall(clean))
    definitions = {f[0] for f in functions} | set(_RE_LAMBDA.findall(clean))
    owners = [None] * len(tokens)
    hidden = set()
    for f in functions:
        hidden.update(range(f[1], f[4] + 1))
        owners[f[3] + 1:f[4]] = [f] * (f[4] - f[3] - 1)
    type_hits = {}
    global_tokens = [word for i, word in enumerate(tokens) if i not in hidden]
    globals_ = declarations(global_tokens, types, type_hits)
    symbols = {}
    for f in functions:
        symbols[f[3]] = declarations(tokens[f[3]:f[4]], types, type_hits) | set(tokens[f[1] + 1:f[2]]) | globals_
    newlines = []
    pos = text.find("\n")
    while pos != -1:
        newlines.append(pos)
        pos = text.find("\n", pos + 1)
    found = set()
    def note(i, rule, name):
        found.add(Finding(bisect_right(newlines, origins[i]) + 1, rule, name))
    structures = {tokens[i + 1]: tokens[i + 3:braces[i + 2]] for i, v in enumerate(tokens[:-2])
                  if v == "struct" and i + 2 in braces}
    aliases = dict(_RE_ALIAS_USING.findall(clean))
    aliases.update((name, kind) for kind, name in _RE_ALIAS_TYPEDEF.findall(clean))
    for f in functions:
        if not f[5]:
            continue
        widths = []
        for i in range(f[1] + 1, f[2]):
            if tokens[i] not in DIMENSIONS | {"stage_in"} or i not in attributes:
                continue
            before = i - 1
            while before > f[1] and tokens[before] not in (",", "("):
                before -= 1
            # Attribute parentheses can contain commas; the actual type is before this attribute's opening [[.
            parameter = tokens[before + 1:i]
            widths.extend((i, width) for width in input_widths(parameter, structures if tokens[i] == "stage_in" else {}, aliases))
        if len({width for _, width in widths}) > 1:
            for i, _ in widths:
                note(i, "input-width", tokens[i])
    known_calls = definitions | STANDARD | KEYWORDS | QUALIFIERS | types
    known_index = {k: v | types for k, v in symbols.items()}
    ident_hits = {}
    def is_ident(w):
        hit = ident_hits.get(w)
        if hit is None:
            hit = bool(IDENT.fullmatch(w))
            ident_hits[w] = hit
        return hit
    def is_type(w):
        hit = type_hits.get(w)
        if hit is None:
            hit = bool(TYPE.fullmatch(w))
            type_hits[w] = hit
        return hit
    for i, word in enumerate(tokens):
        if i in attributes:
            continue
        owner = owners[i]
        if word == "threadgroup":
            view_argument = i >= 2 and tokens[i - 1] == "<" and tokens[i - 2] in ("tensor", "tensor_view")
            end = next((j for j in range(i + 1, n_tok) if tokens[j] in (";", "=")), n_tok)
            declaration = tokens[i + 1:end]
            if not view_argument and (owner is None or not owner[5]) and not any(v in declaration for v in ("*", "&")):
                # Address-space parameters and aliases do not allocate threadgroup storage.
                if owner is not None or not any(f[1] < i < f[2] for f in functions):
                    note(i, "threadgroup-scope", "threadgroup")
        if i + 1 >= n_tok or not is_ident(word):
            continue
        call_at = i + 1
        if tokens[call_at] == "<" and not (owner and word in symbols[owner[3]]):
            closing = angle(tokens, call_at)
            if closing > call_at:
                call_at = closing + 1
        if call_at < n_tok and tokens[call_at] == "(" and i not in declared_functions:
            member_call = i > 0 and word in MEMBERS and (
                tokens[i - 1] in (".", "->") or
                (tokens[i - 1] == "template" and i > 1 and tokens[i - 2] in (".", "->"))
            )
            if word not in known_calls and not member_call and not is_type(word):
                declaration = i > 0 and (tokens[i - 1] in types or is_type(tokens[i - 1]))
                constructor = owner and word in symbols[owner[3]] and i > 0 and tokens[i - 1] in (">", ">>", ",")
                if not declaration and not constructor:
                    note(i, "unknown-call", word)
        if owner and tokens[i + 1] == "[" and i + 1 not in attributes:
            if word not in known_index[owner[3]] and not is_type(word):
                if i == 0 or tokens[i - 1] not in (".", "->", "::"):
                    note(i, "unknown-index", word)
    return sorted(found, key=lambda f: (f.line, f.rule, f.name))

def language_version(raw):
    """MTLLanguageVersion encodes major:minor in 16-bit halves; the preprocessor uses 410 for Metal 4.1."""
    language = int(raw)
    major, minor = divmod(language, 1 << 16)
    if major < 1 or minor > 9:
        raise ValueError("invalid manifest Metal language version")
    return major * 100 + minor * 10


def sources(path):
    if path.is_file():
        yield path.name, path, 400; return
    manifest = path / "manifest.tsv"
    if not manifest.is_file():
        raise ValueError(f"missing assembled-source manifest: {path.name}")
    fallback = None
    for row in manifest.read_text().splitlines():
        fields = row.split("\t")
        if len(fields) not in (5, 6) or Path(fields[0]).name != fields[0]:
            raise ValueError("invalid assembled-source manifest")
        if len(fields) == 6:
            version = language_version(fields[5])
        else:
            if fallback is None:
                version_file = path / "metal-version.txt"
                fallback = int(version_file.read_text()) if version_file.is_file() else 400
            version = fallback
        yield "/".join(fields[1:3]), path / fields[0], version

def _lint_batch(batch):
    return [(key, lint(path.read_bytes().decode("utf-8"), key[1])) for key, path in batch]

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args(argv)
    items, unique = [], {}
    for directory in args.sources:
        for label, path, version in sources(directory):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            key = (digest, version)
            items.append((label, digest, version, key))
            if key not in unique:
                unique[key] = path
    cache = {}
    unique_items = list(unique.items())
    workers = min(os.cpu_count() or 1, 8)
    if workers > 1 and len(unique_items) >= 32:
        chunk = max(16, (len(unique_items) + workers * 4 - 1) // (workers * 4))
        batches = [unique_items[i:i + chunk] for i in range(0, len(unique_items), chunk)]
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for result in pool.map(_lint_batch, batches):
                    cache.update(result)
        except (OSError, PermissionError):
            cache.clear()
    if len(cache) != len(unique_items):
        for key, path in unique_items:
            if key not in cache:
                cache[key] = lint(path.read_bytes().decode("utf-8"), key[1])
    entries = []
    for label, digest, version, key in items:
        findings = cache[key]
        entries.append({"library": label, "sha256": digest, "metal_version": version,
                        "findings": [f.__dict__ for f in findings]})
        for f in findings:
            print(f"{label}:program_source:{f.line}: {f.rule}: {f.name}")
    total = sum(len(e["findings"]) for e in entries)
    report = {"libraries": len(entries), "unique_sources": len({key[0] for key in cache}), "findings": total, "entries": entries}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Metal lint: {len(entries)} assembled libraries, {total} findings")
    return int(total != 0)

if __name__ == "__main__":
    raise SystemExit(main())
