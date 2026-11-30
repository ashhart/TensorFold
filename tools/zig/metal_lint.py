"""Lint assembled runtime Metal text; diagnostics retain the compiler's program_source line numbers."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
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
memcpy memset mem_flags access::read access::write
""".split())
STANDARD |= set("divide signbit ldexp atomic_thread_fence __metal_exp __metal_fabs get_destination_cooperative_tensor get_left_input_cooperative_tensor get_right_input_cooperative_tensor".split())
STANDARD |= set("load store run slice get_extents get_rank get_dim_size get_shape thread_elements get_multidimensional_index read write sample get_width get_height ilogb".split())
STANDARD_TYPES = set("tensor tensor_view simdgroup_matrix simdgroup_float8x8 simdgroup_half8x8 simdgroup_bfloat8x8 vec array matmul2d_descriptor dextents extents atomic_uint atomic_int atomic_ulong atomic_long atomic_float atomic_bool vote_t".split())
KEYWORDS = set("if for while switch return sizeof alignof decltype static_assert static_cast reinterpret_cast const_cast dynamic_cast constexpr else _Pragma __attribute__ coherent alignas".split())
QUALIFIERS = set("const constexpr static inline volatile device constant thread threadgroup packed signed unsigned typename class struct".split())
DIMENSIONS = set("""thread_position_in_grid thread_position_in_threadgroup threadgroup_position_in_grid
threads_per_grid threads_per_threadgroup threadgroups_per_grid grid_origin grid_size dispatch_threads_per_threadgroup""".split())
SCALARS = set("void bool char uchar short ushort int uint long ulong half bfloat float double size_t ptrdiff_t auto".split())
IDENT = re.compile(r"[A-Za-z_]\w*\Z")
TYPE = re.compile(r"(?:packed_)?(?:bool|u?char|u?short|u?int|u?long|half|bfloat|float|double)(?:[234](?:x[234])?)?\Z|u?int(?:8|16|32|64)_t\Z")
TOKEN = re.compile(r"[A-Za-z_]\w*|(?:\d[\w.]*)|::|->|<<|>>|<=|>=|\S")
COMMENTS = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)


@dataclass(frozen=True)
class Finding:
    line: int
    rule: str
    name: str


def mask(text):
    """Blank comments, strings and directives without moving any source character or newline."""
    masked = COMMENTS.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)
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


def declarations(tokens, types):
    """Names introduced by typed declarations, including pointers, templates and comma-separated arrays."""
    out = set()
    for i, word in enumerate(tokens[:-1]):
        if not (word in types or TYPE.fullmatch(word)):
            continue
        j = i + 1
        if tokens[j] == "<":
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


def lint(text):
    clean, macro_values, macro_parameters = preprocess.scan(COMMENTS.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text))
    matches = list(TOKEN.finditer(clean))
    tokens = [m[0] for m in matches]
    parens, braces = pairs(tokens, "(", ")"), pairs(tokens, "{", "}")
    attributes = set()
    for i in range(len(tokens) - 1):
        if tokens[i:i + 2] == ["[", "["]:
            end = next((j + 2 for j in range(i + 2, len(tokens) - 1) if tokens[j:j + 2] == ["]", "]"]), i)
            attributes.update(range(i, end))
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
    types = SCALARS | STANDARD_TYPES | set(re.findall(r"\b(?:struct|class|typename)\s+(\w+)", clean))
    types |= set(re.findall(r"\busing\s+(\w+)\s*=", clean))
    types |= set(re.findall(r"\btypedef\b[^;{}]*\b(\w+)\s*;", clean))
    macros = set(macro_values)
    types |= {name for name, body in macro_values.items() if body.strip() in types or TYPE.fullmatch(body.strip())}
    definitions = {f[0] for f in functions} | set(re.findall(r"\bauto\s+(\w+)\s*=\s*\[[^]]*\]\s*\(", clean))
    owners = [None] * len(tokens)
    hidden = set()
    for f in functions:
        hidden.update(range(f[1], f[4] + 1))
        owners[f[3] + 1:f[4]] = [f] * (f[4] - f[3] - 1)
    expanded = preprocess.expansions(tokens, [m.start() for m in matches], parens, macro_values)
    for body in expanded.values():
        definitions.update(re.findall(r"\b(\w+)\s*\([^;{}]*\)\s*\{", body))
    global_tokens = [word for i, word in enumerate(tokens) if i not in hidden]
    globals_ = declarations(global_tokens, types)
    symbols = {}
    for f in functions:
        extras = " ".join(body for i, body in expanded.items() if f[1] < i < f[4])
        extra_tokens = [m[0] for m in TOKEN.finditer(extras)]
        symbols[f[3]] = declarations(tokens[f[3]:f[4]] + extra_tokens, types) | set(tokens[f[1] + 1:f[2]]) | globals_
    newlines = [m.start() for m in re.finditer("\n", text)]
    found = set()
    def note(i, rule, name):
        found.add(Finding(bisect_right(newlines, matches[i].start()) + 1, rule, name))
    structures = {tokens[i + 1]: tokens[i + 3:braces[i + 2]] for i, v in enumerate(tokens[:-2])
                  if v == "struct" and i + 2 in braces}
    aliases = dict(re.findall(r"\busing\s+(\w+)\s*=\s*(\w+)\s*;", clean))
    aliases.update((name, kind) for kind, name in re.findall(r"\btypedef\s+(\w+)\s+(\w+)\s*;", clean))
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
    for i, word in enumerate(tokens):
        if i in attributes:
            continue
        owner = owners[i]
        if word == "threadgroup":
            end = next((j for j in range(i + 1, len(tokens)) if tokens[j] in (";", "=")), len(tokens))
            declaration = tokens[i + 1:end]
            if (owner is None or not owner[5]) and not any(v in declaration for v in ("*", "&")):
                # Address-space parameters and aliases do not allocate threadgroup storage.
                if owner is not None or not any(f[1] < i < f[2] for f in functions):
                    note(i, "threadgroup-scope", "threadgroup")
        if not IDENT.fullmatch(word) or i + 1 >= len(tokens):
            continue
        call_at = i + 1
        if tokens[call_at] == "<" and not (owner and word in symbols[owner[3]]):
            closing = angle(tokens, call_at)
            if closing > call_at:
                call_at = closing + 1
        active_macro = macro_values.active(word, matches[i].start()) is not None
        if call_at < len(tokens) and tokens[call_at] == "(" and i not in declared_functions:
            if not active_macro and word not in definitions | STANDARD | KEYWORDS | QUALIFIERS | types and not TYPE.fullmatch(word):
                declaration = i > 0 and (tokens[i - 1] in types or TYPE.fullmatch(tokens[i - 1]))
                constructor = owner and word in symbols[owner[3]] and i > 0 and tokens[i - 1] in (">", ">>", ",")
                if not declaration and not constructor:
                    note(i, "unknown-call", word)
        if owner and tokens[i + 1] == "[" and i + 1 not in attributes:
            if not active_macro and word not in symbols[owner[3]] | types and not TYPE.fullmatch(word):
                if i == 0 or tokens[i - 1] not in (".", "->", "::"):
                    note(i, "unknown-index", word)
    return sorted(found, key=lambda f: (f.line, f.rule, f.name))


def sources(path):
    if path.is_file():
        yield path.name, path
        return
    manifest = path / "manifest.tsv"
    if not manifest.is_file():
        raise ValueError(f"missing assembled-source manifest: {path.name}")
    for row in manifest.read_text().splitlines():
        fields = row.split("\t")
        if len(fields) != 5 or Path(fields[0]).name != fields[0]:
            raise ValueError("invalid assembled-source manifest")
        yield "/".join(fields[1:3]), path / fields[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args(argv)
    entries, cache = [], {}
    for directory in args.sources:
        for label, path in sources(directory):
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest not in cache:
                cache[digest] = lint(data.decode("utf-8"))
            findings = cache[digest]
            entries.append({"library": label, "sha256": digest,
                            "findings": [f.__dict__ for f in findings]})
            for f in findings:
                print(f"{label}:program_source:{f.line}: {f.rule}: {f.name}")
    total = sum(len(e["findings"]) for e in entries)
    report = {"libraries": len(entries), "unique_sources": len(cache), "findings": total, "entries": entries}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Metal lint: {len(entries)} assembled libraries, {total} findings")
    return int(total != 0)


if __name__ == "__main__":
    raise SystemExit(main())
