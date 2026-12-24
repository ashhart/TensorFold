"""Find kernel functions written twice: equal means equal after renaming, down through every function they call."""
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("deepseek_v41", "glm_loop", "qwen4", "muse_glimmer", "nemochonk")
SUFFIXES = {"metal": (".metal", ".h"), "cuda": (".cu", ".cuh", ".h")}
TOKEN = re.compile(r"""[ \t\r\f\v]*(?:(?P<id>[A-Za-z_]\w*)|(?P<nl>\n)|(?P<skip>\\\r?\n|//[^\n]*|/\*[\s\S]*?\*/|\Z)
|(?P<str>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])+')|(?P<num>0[xX][0-9a-fA-F]+\w*|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?\w*)
|(?P<op><<=|>>=|\.\.\.|->|::|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|\#\#|[\s\S]))""", re.X)
SPACES = set("device constant threadgroup threadgroup_imageblock thread ray_data coherent const constexpr static inline extern "
             "volatile register mutable restrict __restrict __restrict__ __device__ __host__ __global__ __forceinline__ "
             "__noinline__ __shared__ __constant__ METAL_FUNC friend typename struct enum union class".split())
BASIC = set("void bool char short int long float double half bfloat signed unsigned uchar ushort uint ulong size_t auto "
            "ptrdiff_t int8_t uint8_t int16_t uint16_t int32_t uint32_t int64_t uint64_t".split())
WORDS = set("if else for while do switch case default break continue return goto sizeof alignas alignof typedef using "
            "namespace template operator new delete public private protected this true false nullptr NULL kernel visible "
            "decltype static_assert reinterpret_cast static_cast const_cast as_type asm __asm__ __volatile__ bit_cast "
            "__attribute__ __align__ defined include define undef ifdef ifndef elif endif pragma unroll error".split())
KEY = SPACES | BASIC | WORDS
SCALAR = re.compile(r"(?:packed_)?(?:bool|u?char|u?short|u?int|u?long|half|float|bfloat|double)(?:[1-4](?:x[1-4])?)?\Z|size_t\Z|u?int\d+_t\Z")
CONTROL = {"if", "for", "while", "switch"}
BUILTIN = re.compile(
    r"(?:metal|mpp|std|clang|loop|full|vectorize|interleave|enable|disable|contract|fp|_Pragma|host_name|buffer|threadgroup|"
    r"max_total_threads_per_threadgroup|function_constant|(?:packed_)?(?:bool|u?char|u?short|u?int|u?long|half|b?float)[1-4]"
    r"(?:x[2-4])?|simd_\w+|quad_\w+|simdgroup_\w+|simdgroups_per_threadgroup|threads?_\w+|threadgroups?_\w+|atomic_\w+|"
    r"memory_order_\w+|mem_flags|mem_\w+|INFINITY|NAN|tensor|tensor_inline|tensor_handle|tensor_ops|dextents|extents|"
    r"dynamic_extent|dynamic_length_v|matmul2d\w*|execution_\w+|get_\w+_cooperative_tensor|active|fmax|fmin|fmod|fma|min|max|"
    r"clamp|saturate|mix|step|sign|abs|fabs|dot|rint|round|floor|ceil|trunc|exp|exp2|exp10|log|log2|log10|sqrt|rsqrt|sin|cos|"
    r"tan|tanh|sinh|cosh|asin|acos|atan|atan2|pow|powr|ldexp|ilogb|frexp|modf|sincos|copysign|signbit|isfinite|isnan|isinf|"
    r"select|any|all|popcount|clz|ctz|extract_bits|insert_bits|reverse_bits|rotate|mulhi|is_same_v|vec|array|make_filled\w+|"
    r"metal_fp4_e2m1_format|__[a-z]\w*|threadIdx|blockIdx|blockDim|gridDim|warpSize|dim3|make_\w+|cuda[A-Z]\w*|atomic[A-Z]\w*|"
    r"(?:f?abs|fma|fmax|fmin|sqrt|rsqrt|exp|exp2|expm1|log|log2|log1p|tanh|sin|cos|sincos|pow|floor|ceil|rint|round|trunc|"
    r"ldexp|copysign|erf|erfc|nan)f|CUDART_\w+|uintptr_t|memcpy|memset|offsetof|clock64|cooperative_groups|__CUDA_ARCH__)\Z")
SHARED = ("core", "common")
QWEN4 = re.compile(r"q4_(?:attn_prep|attn_parts|attn_merge_gate|idx_pool|idx_scores|idx_select|gdn_step|hc_norm_none|"
                   r"ple_gate|ple_conv)_[0-9a-f]{16}\.metal\Z")
OPEN, CLOSE = {"(": ")", "[": "]", "{": "}"}, {")", "]", "}"}


@dataclass(eq=False)
class Def:
    """One top-level definition: a function, type, constant, macro, or a prototype that only names one."""
    kind: str
    name: str
    file: str
    toks: list
    cond: tuple = ()
    call: bool = False
    shape: list = field(default_factory=list)
    refs: list = field(default_factory=list)
    cls: str = ""

    def lines(self):
        """Every physical line the definition spans."""
        return range(self.toks[0][2], self.toks[-1][2] + 1)


def lex(text):
    """Tokens (kind, text, line, start, end); a preprocessor line becomes one ("dir", tokens, line, start, end)."""
    out, line, fresh, hashed = [], 1, True, None
    for m in TOKEN.finditer(text):
        kind = m.lastgroup
        if kind == "nl":
            if hashed is not None:
                out.append(("dir", hashed, hashed[0][2] if hashed else line, m.end(), m.end()))
            line, fresh, hashed = line + 1, True, None
        elif kind == "skip":
            line += m[kind].count("\n")
        elif fresh and m[kind] == "#":
            fresh, hashed = False, []
        else:
            (out if hashed is None else hashed).append((kind, m[kind], line, m.start(kind), m.end()))
            fresh = False
    if hashed is not None:
        out.append(("dir", hashed, line, len(text), len(text)))
    return out


def word(t):
    """A token's text, or the directive's name for a preprocessor line."""
    return "#" + (t[1][0][1] if t[1] else "") if t[0] == "dir" else t[1]


def close(ts, i):
    """The index closing the bracket at i; the branches of an #if count once, so split braces still balance."""
    depth, saved = 0, []
    for j in range(i, len(ts)):
        w = word(ts[j])
        if ts[j][0] == "dir":
            if w.startswith("#if"):
                saved.append(depth)
            elif w in ("#else", "#elif") and saved:
                depth = saved[-1]
            elif w == "#endif" and saved:
                saved.pop()
        elif ts[j][0] != "str":
            depth += (w in OPEN) - (w in CLOSE)
            if depth == 0:
                return j
    raise ValueError(f"line {ts[i][2]}: unclosed {ts[i][1]}")


def angle(ts, i):
    """The index closing the template list opened at i, or None when it is a comparison."""
    depth, j = 0, i
    while j < len(ts):
        w = word(ts[j])
        if w == "<":
            depth += 1
        elif w in (">", ">>"):
            depth -= len(w)
            if depth <= 0:
                return j
        elif w in ("(", "["):
            j = close(ts, j)
        elif w in (";", "{", "}", "&&", "||", ")", "]"):
            return None
        j += 1
    return None


def conditional(stack, t):
    """Track which #if branch a definition sits in; an include guard is no condition."""
    w, rest = word(t), tuple(x[1] for x in t[1][1:])
    if w.startswith("#if"):
        stack.append((w,) + rest)
    elif w in ("#else", "#elif") and stack:
        stack[-1] = ("else",) + stack[-1] + rest
    elif w == "#endif" and stack:
        stack.pop()


def guard(ts):
    """The include guard's name when a file opens with #ifndef X, #define X."""
    first = [t for t in ts[:2] if t[0] == "dir"]
    if len(first) == 2 and word(first[0]) == "#ifndef" and word(first[1]) == "#define" and len(first[1][1]) == 2:
        return first[0][1][1][1]
    return None


def definitions(path, text):
    """The file's top-level definitions and quoted includes."""
    ts, out, includes, stack, i = lex(text), [], [], [], 0
    own = guard(ts)
    while i < len(ts):
        t = ts[i]
        if t[0] == "dir":
            conditional(stack, t)
            if word(t) == "#include" and len(t[1]) > 1 and t[1][1][0] == "str":
                includes.append(t[1][1][1][1:-1])
            if word(t) == "#define" and len(t[1]) > 1:
                body = t[1][2:]
                call = bool(body) and body[0][1] == "(" and body[0][3] == t[1][1][4]
                out.append(Def("macro", t[1][1][1], path, t[1], context(stack, own), call))
            i += 1
        elif t[1] in (";", "}"):
            i += 1
        elif t[1] == "namespace" or (t[1] == "extern" and ts[i + 1][0] == "str" and word(ts[i + 2]) == "{"):
            while word(ts[i]) not in ("{", ";"):
                i += 1
            i += 1
        elif t[0] == "id" and t[1] not in KEY and word(ts[i + 1]) == "(" and invoked(ts, i):
            i = close(ts, i + 1) + 1
        else:
            i = item(ts, i, path, context(stack, own), out)
    return out, includes, ts


def context(stack, own):
    """The #if branches around a definition, without the file's include guard."""
    return tuple(s for s in stack if s != ("#ifndef", own))


def invoked(ts, i):
    """Whether the item at i is a macro call standing alone, so the next definition is its own item."""
    j = close(ts, i + 1) + 1
    return j >= len(ts) or word(ts[j]) not in ("{", ":", "->", "const")


def item(ts, i, path, cond, out):
    """Add the definition starting at i to out; returns the index after it."""
    j, args, valued, body = i, None, False, None
    while j < len(ts):
        w = word(ts[j])
        if w == "template" and word(ts[j + 1]) == "<":
            j = angle(ts, j + 1)
        elif w == "(":
            args, j = j, close(ts, j)
        elif w == "[":
            j = close(ts, j)
        elif w == "=":
            valued = True
        elif w == "{":
            body, j = j, close(ts, j)
            if not valued:
                break
        elif w == ";":
            break
        j += 1
    j = min(j, len(ts) - 1)
    head = [t for t in ts[i:body if body is not None and not valued else j] if t[0] != "dir"]
    words = [t[1] for t in head]
    kinds = [k for k, w in enumerate(words) if w in ("struct", "union", "enum", "class") and "<" not in words[:k][-1:]]
    if body is not None and not valued:
        if kinds and (args is None or word(ts[args - 1]) in ("alignas", "__align__")):
            named = [t[1] for t in head[kinds[-1] + 1:] if t[0] == "id" and t[1] not in KEY]
            if word(ts[min(j + 1, len(ts) - 1)]) == ";":
                j += 1
            out.append(Def("type", named[0] if named else "?", path, ts[i:j + 1], cond))
        elif args is not None:
            out.append(Def("fn", word(ts[args - 1]), path, ts[i:j + 1], cond))
    elif words and (words[0] == "typedef" or (words[0] == "using" and valued)):
        out.append(Def("type", words[1] if words[0] == "using" else words[-1], path, ts[i:j + 1], cond))
    elif valued or "function_constant" in words or "__constant__" in words or "__shared__" in words:
        stop = next((k for k, w in enumerate(words) if k and w in ("=", "[")), len(words))
        out.append(Def("const", words[stop - 1], path, ts[i:j + 1], cond))
    elif args is not None and words[-1:] == [")"]:
        out.append(Def("decl", word(ts[args - 1]), path, ts[i:j + 1], cond))
    return j + 1


def flat(d):
    """The definition's tokens as (kind, text), each preprocessor line inlined between # and #end."""
    for t in d.toks:
        if t[0] != "dir":
            yield t[0], t[1]
            continue
        yield "op", "#"
        yield from ((x[0], x[1]) for x in t[1])
        yield "op", "#end"


def declared(d):
    """Names the definition itself declares: parameters, locals and template parameters."""
    ts = [(k, w, 0, 0, 0) for k, w in flat(d)]
    if d.kind == "macro":
        stop = next((k for k, t in enumerate(ts) if t[1] == ")"), 0) if d.call else 0
        return {t[1] for t in ts[2:stop] if t[0] == "id"}
    names, first_args = set(), d.kind != "fn"
    for i, t in enumerate(ts):
        w = t[1]
        if w == "template" and ts[i + 1][1] == "<":
            names |= listed(ts, i + 1, angle(ts, i + 1))
        elif d.kind != "fn":
            continue
        elif w == "(":
            end, before = close(ts, i), ts[i - 1][1]
            if (not first_args and before == d.name) or (before == "]" and ts[min(end + 1, len(ts) - 1)][1] == "{"):
                names |= listed(ts, i, end)
                first_args = True
            elif before in CONTROL:
                names |= declaration(ts, i + 1, False) if before == "for" else set()
                names |= declaration(ts, end + 1, False)
        elif w in (";", "{", "}", "#end", "else", "do") and i + 2 < len(ts):
            names |= declaration(ts, i + 1, False)
    return names


def listed(ts, i, end):
    """Names of a parameter list or template list between i and end."""
    names, start, j = set(), i + 1, i + 1
    while end is not None and j <= end:
        w = ts[j][1]
        if j == end or w == ",":
            part = [t for t in ts[start:j]]
            stop = next((k for k, t in enumerate(part) if t[1] in ("=", "[")), len(part))
            if stop > 1 and part[stop - 1][0] == "id" and part[stop - 1][1] not in KEY:
                names.add(part[stop - 1][1])
            else:
                names |= declaration(part + [ts[end]], 0, True)
            start = j + 1
        elif w in ("(", "["):
            j = close(ts, j)
        elif w == "<" and j != i:
            j = angle(ts, j) or j
        j += 1
    return names


def declaration(ts, i, single):
    """Names the statement or parameter at i declares; an expression declares none."""
    def at(k):
        return ts[k] if k < len(ts) else ("op", "", 0, 0, 0)
    typed = False
    while at(i)[1] in SPACES or at(i)[1] in BASIC:
        typed, i = typed or at(i)[1] in BASIC, i + 1
    if not typed:
        if at(i)[0] != "id" or at(i)[1] in KEY:
            return set()
        i += 1
        while at(i)[1] == "::":
            i += 2
        if at(i)[1] == "<":
            i = (angle(ts, i) or len(ts)) + 1
    names = set()
    while i < len(ts):
        while at(i)[1] in SPACES or at(i)[1] in ("*", "&", "&&"):
            i += 1
        if at(i)[1] == "(" and at(i + 1)[1] in ("*", "&") and at(i + 2)[0] == "id" and at(i + 4)[1] in ("[", "("):
            name, i = at(i + 2)[1], i + 4
        elif at(i)[0] == "id" and at(i)[1] not in KEY:
            name, i = at(i)[1], i + 1
        else:
            return names
        if at(i)[1] not in ("=", ";", ",", ")", "[", "{", "(", ":"):
            return names
        names.add(name)
        while i < len(ts) and at(i)[1] not in (",", ";", ")"):
            if at(i)[1] in OPEN:
                i = close(ts, i)
            elif at(i)[1] == "<" and at(i - 1)[0] == "id":
                i = angle(ts, i) or i
            i += 1
        if single or at(i)[1] != ",":
            return names
        i += 1
    return names


class Tree:
    """The kernel files the families can reach on one backend: definitions, includes, what each name refers to."""

    def __init__(self, root, backend, extra=()):
        self.root, self.base = Path(root), f"zig/kernels/{backend}"
        self.defs, self.includes, self.tokens, self.skipped, self.closures, self.known = {}, {}, {}, {}, {}, {}
        paths = [p for top in [self.base] + [f"zig/src/families/{f}" for f in FAMILIES] for p in (self.root / top).rglob("*")]
        paths = [p.relative_to(self.root).as_posix() for p in paths if p.suffix in SUFFIXES[backend]]
        todo = [p for p in paths if owner(p) or p.split("/")[3] in SHARED] + list(extra)
        while todo:
            path = todo.pop()
            if path in self.defs or not (self.root / path).is_file():
                continue
            try:
                self.defs[path], quoted, self.tokens[path] = definitions(path, (self.root / path).read_text())
            except (ValueError, IndexError) as e:
                self.defs[path], quoted, self.skipped[path] = [], [], str(e)
            self.includes[path] = [self.near(path, q) for q in quoted]
            todo += [q for near in self.includes[path] for q in near]
        self.defs = dict(sorted(self.defs.items()))
        self.named = defaultdict(list)
        for d in self.all():
            for name in [d.name] + enumerators(d):
                if d.kind != "decl":
                    self.named[name].append(d)
        for d in self.all():
            spell(self, d)

    def near(self, path, quoted):
        """Where a quoted include can point: beside the file, or under the backend's kernels."""
        return [normal(Path(path).parent / quoted), normal(Path(self.base) / quoted)]

    def all(self):
        """Every definition, in file order."""
        return (d for path in self.defs for d in self.defs[path])

    def closure(self, path):
        """The file and everything it includes."""
        if path not in self.closures:
            seen, todo = [], [path]
            while todo:
                here = todo.pop()
                if here in seen or here not in self.defs:
                    continue
                seen.append(here)
                todo += [q for near in self.includes[here] for q in [n for n in near if n in self.defs][:1]]
            self.closures[path] = set(seen)
        return self.closures[path]

    def lookup(self, path, name):
        """(definitions a name can mean, whether the file includes them); Zig glues the others in front."""
        if name not in self.named:
            return [], False
        if (path, name) not in self.known:
            found = self.named[name]
            near = [d for d in found if d.file in self.closure(path)]
            far = [d for d in found if home(d.file) in SHARED + (home(path),)]
            self.known[path, name] = (near, True) if near else (far, False)
        return self.known[path, name]


def home(path):
    """The folder a file's glued-on neighbours come from: its family's, or its own."""
    return owner(path) or path.split("/")[-2]


def normal(path):
    """The path with its .. steps resolved, without touching the disk."""
    out = []
    for part in Path(path).parts:
        if part == ".." and out:
            out.pop()
        elif part != ".":
            out.append(part)
    return "/".join(out)


def enumerators(d):
    """The constants an enum definition also names."""
    words = [w for _, w in flat(d)] if d.kind == "type" else []
    if "enum" not in words[:3] or "{" not in words:
        return []
    body = words[words.index("{"):-1]
    return [w for k, w in enumerate(body) if k and body[k - 1] in ("{", ",") and re.match(r"[A-Za-z_]", w)]


def spell(tree, d):
    """Fill the definition's shape: declared names numbered, other names pulled out as references."""
    ts, own, order = list(flat(d)), declared(d), {}
    start = 2 if d.kind == "macro" else 0
    pasted = d.kind == "macro" and any(w == "##" for _, w in ts)
    d.shape.append(("op", f"{d.kind} {d.cond}" + (d.file if pasted else "")))
    for i in range(start, len(ts)):
        kind, w = ts[i]
        before = ts[i - 1][1] if i else ""
        after = ts[i + 1][1] if i + 1 < len(ts) else ""
        if kind != "id" or w in KEY or before in (".", "->"):
            d.shape.append((kind, w))
            continue
        found, near = tree.lookup(d.file, w)
        found = [x for x in found if x is not d]
        if w == d.name and d.kind != "macro":
            d.shape.append(("op", "$self"))
            if near and found:
                d.refs.append((w, found, True))
        elif d.kind == "type" and not found:
            d.shape.append((kind, w))
        elif w in own and not (near and any(x.kind != "fn" or after == "(" for x in found)):
            d.shape.append(("op", f"${order.setdefault(w, len(order))}"))
        elif not found and (after == "::" or before == "::" or BUILTIN.match(w)):
            d.shape.append((kind, w))
        else:
            d.shape.append(("op", "$ref"))
            d.refs.append((w, [] if not near and BUILTIN.match(w) else found, near))


def digest(*parts):
    """A short stable name for a value."""
    return hashlib.sha1(repr(parts).encode()).hexdigest()


def classes(tree, loose):
    """Split definitions until equal ones only refer to equal ones; loose ignores numbers and scalar types."""
    def masked(kind, w):
        return "$number" if kind == "num" else "$scalar" if SCALAR.match(w) else w

    def meaning(d, ref):
        name, found, near = ref
        ids = sorted({cls[x] for x in found})
        return ids if ids and (near or len(ids) == 1) else ("open", name) if loose else ("open", name, d.file)
    defs = list(tree.all())
    cls = {d: digest([masked(*s) if loose else s[1] for s in d.shape]) for d in defs}
    count = len(set(cls.values()))
    while True:
        cls = {d: digest(cls[d], [meaning(d, r) for r in d.refs]) for d in defs}
        if len(set(cls.values())) == count:
            return cls
        count = len(set(cls.values()))


@lru_cache(maxsize=None)
def owner(path):
    """The ArchDesc family a kernel file belongs to, or "" when it is anyone else's."""
    parts = path.split("/")
    for f in FAMILIES:
        if f in parts[:-1] or parts[-1].startswith(f + "_"):
            return f
    if parts[-1].startswith("flashnext_") or QWEN4.match(parts[-1]):
        return "qwen4"
    return ""


def twins(tree, cls, gone=frozenset()):
    """Groups of equal functions or types, as (kept, removable family copies); one in gone is kept last."""
    groups, out = defaultdict(list), []
    for d in tree.all():
        if d.kind in ("fn", "type"):
            groups[cls[d]].append(d)
    for group in groups.values():
        ours, others = [d for d in group if owner(d.file)], [d for d in group if not owner(d.file)]
        keep = min(others, key=lambda d: ("/common/" not in d.file and "/core/" not in d.file, d.file), default=None)
        keep = keep or max(ours, key=lambda d: (d not in gone, len(d.lines())), default=None)
        drop = [d for d in ours if d is not keep]
        if drop:
            out.append((keep, drop))
    return out


def lines(tree, drops):
    """The physical lines holding nothing but removable definitions, as (file, line) pairs."""
    gone, held = defaultdict(int), defaultdict(int)
    for path in {d.file for d in drops}:
        for t in tree.tokens[path]:
            held[path, t[2]] += 1
    for d in drops:
        for t in d.toks:
            gone[d.file, t[2]] += 1
    return {(d.file, n) for d in drops for n in d.lines() if gone[d.file, n] == held[d.file, n]}


def includes(tree, found):
    """The include lines the change adds: one per file and header it cannot reach yet; family keepers share one."""
    need = set()
    for keep, drop in found:
        for d in drop + ([keep] if owner(keep.file) else []):
            header = "new shared header" if owner(keep.file) else keep.file
            if header not in tree.closure(d.file):
                need.add((d.file, header))
    return need
