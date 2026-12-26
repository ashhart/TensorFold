"""Zig text helpers for zig_test_graph: lexing, build-file bodies, exact string values and repo confinement."""
import bisect
from collections import defaultdict
import functools
import os
import posixpath
import re

STEP = re.compile(r'"(test-[A-Za-z0-9_.-]+-host)"')
STEP_CALL = re.compile(r'(?<![\w.])b\s*\.\s*step\(\s*|top_level_steps\s*\.\s*get\(\s*')
LIT = re.compile(r'"((?:[^"\\\n]|\\.)*)"')
CHUNK = re.compile(r'"(?:[^"\\\n]|\\[\s\S])*"?|\'(?:[^\'\\\n]|\\[\s\S])*\'?|[\s\S]')
LEX = re.compile(r'(//[^\n]*)|(\\\\[^\n]*(?:\n[ \t]*\\\\[^\n]*)*)|("(?:[^"\\\n]|\\.)*")|\'(?:[^\'\\\n]|\\.)*\'')
IMPORTS = re.compile(r'\.imports\s*=\s*&\s*(?=\.\{)|\badd(?:Anonymous)?Import\s*\(')
PATH = re.compile(r'[\w./+-]+')
FMT = re.compile(r'(?:\w+\s*\.\s*)*(?:fmt|comptimePrint)\s*\(')
IMPORT = re.compile(r'@import\(\s*"([^"]+)"\s*,?\s*\)')
WORD = re.compile(r'\b[A-Za-z_]\w*\b')
ALIAS = re.compile(r'=\s*(?:@import\(\s*"([^"]+\.zig)"\s*\)|(\w+))\s*(?:\.\s*(\w+)\s*)?;$')
DEFN = re.compile(r'\b(?:const|var)\s+(\w+)\s*(?::[^=;]*)?=(?!=)')
RECV = re.compile(r'\s*(?:(?:if|for|while)\s*\((?:[^()]|\([^()]*\))*\)\s*(?:\|[^|]*\|)?\s*)*'
                  r'(?:_\s*=\s*|try\s+)?(\w+)\s*\.')
UPSTREAM = re.compile(r'(?:(?<![\w.])(\w+)(?:\s*\.\s*\w+)*|top_level_steps\.get\([^)]*\)[\w.?\s]*?)'
                      r'\s*\.\s*dependOn\s*\(')
INERT = re.compile(r'\*(?:const\s+)?(?:std\.)?Build|(?:std\.)?(?:Build\.|builtin\.)?(?:ResolvedTarget|OptimizeMode)'
                   r'|bool|usize|\??\*(?:std\.)?(?:Build\.)?Step(?:\.Options)?')
FOR = re.compile(r'\bfor\s*\(')
REF = re.compile(r'&?(\w+)((?:\s*(?:\.\s*\w+|\[\s*\d+\s*\]))*)')


def code(text, decode=False):
    """Lex left to right: drop comments, blank char literals; each \\\\ literal is opaque, or decoded if decode."""
    return LEX.sub(lambda m: "" if m[1] else (multiline(m[2]) if decode else '"\\\\"') if m[2] else m[3] or "' '", text)


def multiline(raw):
    """A \\\\ literal as one ordinary string literal holding its value, its lines joined by newlines."""
    value = "\n".join(line.lstrip()[2:] for line in raw.split("\n"))
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def unescape(lit):
    """A Zig string literal's value: \\n, \\r, \\t, \\xNN, \\u{N} and a backslash before any other byte."""
    def one(m):
        number = len(m[1]) > 1 and chr(min(int(m[1].strip("xu{}"), 16), 0x10FFFF))
        return number or {"n": "\n", "r": "\r", "t": "\t"}.get(m[1], m[1])
    return re.sub(r'\\(x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]{1,6}\}|.)', one, lit)


def norm(*parts):
    return posixpath.normpath(posixpath.join(*parts))


@functools.lru_cache(maxsize=256)
def blank(text):
    """String literal contents blanked with offsets kept: scope and structure are read only from this text."""
    return LIT.sub(lambda m: '"' + " " * (len(m[0]) - 2) + '"', text)


def walk(text, start=0, braces=True):
    depth = 0
    for m in CHUNK.finditer(text, start):
        ch = m[0][0]
        depth += (ch in "([" or braces and ch == "{") - (ch in ")]" or braces and ch == "}")
        yield m.start(), ch, depth


def until(text, i, stops=";"):
    """The first stop outside brackets from i, or the bracket closing around i when stops is empty."""
    return next((j for j, ch, d in walk(text, i) if d < 0 or ch in stops and d == 0), len(text))


@functools.lru_cache(maxsize=64)
def pairs(text):
    """(sorted open offsets, close offsets, parent indexes, open -> close) for every bracket pair in text."""
    opens, closes, parents, stack = [], [], [], []
    for j, ch, _ in walk(text):
        if ch in "([{":
            parents.append(stack[-1] if stack else -1)
            stack.append(len(opens))
            opens.append(j)
            closes.append(len(text))
        elif ch in ")]}" and stack:
            closes[stack.pop()] = j
    return opens, closes, parents, dict(zip(opens, closes))


def scope_end(text, at):
    """The offset closing the innermost bracket pair around text[at], or len(text) at the top level."""
    opens, closes, parents, _ = pairs(text)
    k = bisect.bisect_left(opens, at) - 1
    while k >= 0 and closes[k] < at:
        k = parents[k]
    return closes[k] if k >= 0 else len(text)


def enclosing_fn(text, pos):
    """The header of the innermost fn whose body holds text[pos]; None in a test block or at the top level."""
    close, flat = pairs(text)[3], blank(text)
    for head in reversed(list(re.finditer(r'\bfn\s+(\w+)\s*\(', flat[:pos]))):
        j = close.get(head.end() - 1, len(text)) + 1
        while j < len(text) and flat[j] != ";":
            if flat[j] == "{" and not re.search(r'(?:error|struct|enum|union)\s*$', flat[j - 8:j]):
                if j < pos <= close.get(j, len(text)):
                    return head
                break
            j = close.get(j, j) + 1
    return None


def tail(plain):
    return plain[max([i + 1 for i, ch, d in walk(plain, braces=False) if ch in "{}" and d == 0], default=0):]


def bare(text):
    """Blank import lists and addImport calls in place: named imports resolve from every binding site instead."""
    out, at = [], 0
    for m in IMPORTS.finditer(blank(text)):
        if m.start() >= at:
            out.append(text[at:m.start()])
            at = until(text, m.end() + 2 if m[0][0] == "." else m.end(), "") + 1
            out.append(" " * (min(at, len(text)) - m.start()))
    return "".join(out) + text[at:]


def call_args(text, i):
    end = until(text, i + 1, "")
    cuts = [i] + [j for j, ch, d in walk(text[:end], i) if ch == "," and d == 1] + [end]
    return [text[a + 1:z] for a, z in zip(cuts, cuts[1:])]


def split_top(text, sep):
    """Split text at every sep that sits outside brackets and string literals."""
    out, at = [], 0
    for j, _, d in walk(text):
        if d == 0 and j >= at and text.startswith(sep, j):
            out.append(text[at:j])
            at = j + len(sep)
    return [part.strip() for part in out + [text[at:]]]


def elements(literal):
    """The top-level elements of the last top-level brace group in literal (its initializer), or None."""
    i = max([j for j, ch, d in walk(literal or "") if ch == "{" and d == 1], default=-1)
    return None if i < 0 else [e for e in split_top(literal[i + 1:until(literal, i + 1, "")], ",") if e]


def access(row, chain):
    """Apply [n] and .field accessors to a tuple or struct literal; None when a step is not literal."""
    for field, index in chain:
        items = elements(row) if row.lstrip().startswith(".") else None
        if items is None:
            return None
        found = [e.split("=", 1)[1] for e in items if re.match(r'\.%s\s*=' % field, e)] if field else None
        row = (items[int(index)] if int(index) < len(items) else None) if index else (found or [None])[0]
        if row is None:
            return None
    return row


def local_calls(name, public, text):
    """Call sites in one Zig source only: a pub function may have callers elsewhere, so it has none."""
    return None if public else call_sites([text], name)


def call_sites(texts, name, qualified=False):
    """(text, open paren) of each bare or .name call, or None when name is also used other than by a call."""
    sites = []
    ref = re.compile((r'\.\s*(%s)\b' if qualified else r'(?<![\w@])(%s)\b') % re.escape(name))
    for text in texts:
        for m in ref.finditer(blank(text)):
            if re.search(r'\bfn\s+$', text[max(0, m.start(1) - 12):m.start(1)]):
                continue
            paren = re.match(r'\w+\s*\(', text[m.start(1):])
            if not paren:
                return None
            sites.append((text, m.start(1) + paren.end() - 1))
    return sites


def values(text, pos, expr, calls=None, depth=0):
    """Every string expr can hold at text[pos], or None when one of its values is not statically known."""
    expr = (expr or "").strip()
    if depth > 8 or not expr:
        return None
    if re.fullmatch(r'"(?:[^"\\\n]|\\.)*"', expr):
        return None if "\\" in expr else [expr[1:-1]]
    if re.fullmatch(r'\d+', expr):
        return [expr]
    enum = re.fullmatch(r'\.(?:(\w+)|@"([^"\\]+)")', expr)
    if enum:
        return [enum[1] or enum[2]]
    if re.match(r'if\s*\(', expr):
        rest = expr[until(expr, expr.index("(") + 1, "") + 1:]
        flat = blank(rest)
        cut = next((m for m in re.finditer(r'\belse\b', flat) if sum(map(flat[:m.start()].count, "([{"))
                    == sum(map(flat[:m.start()].count, ")]}"))), None)
        branches = [values(text, pos, b, calls, depth + 1) for b in (rest[:cut.start()], rest[cut.end():])] if cut else [None]
        return None if None in branches else [v for b in branches for v in b]
    parts = split_top(expr, "++")
    if len(parts) > 1:
        out = [""]
        for part in parts:
            got = values(text, pos, part, calls, depth + 1)
            if got is None:
                return None
            out = [a + b for a in out for b in got]
        return out
    tag = re.fullmatch(r'@tagName\(\s*([^()]+)\)', expr)
    if tag:
        return values(text, pos, tag[1], calls, depth + 1)
    fmt = FMT.match(expr)
    if fmt and until(expr, fmt.end(), "") == len(expr) - 1:
        args = call_args(expr, fmt.end() - 1)
        shapes, fill = values(text, pos, args[0], calls, depth + 1), elements(args[1]) if len(args) == 2 else None
        if shapes is None or fill is None:
            return None
        out = []
        for shape in shapes:
            parts = re.split(r'(\{[^{}]*\}|[{}])', shape)
            specs = parts[1::2]
            if len(specs) != len(fill) or any(spec not in ("{s}", "{d}") for spec in specs):
                return None
            partial = [parts[0]]
            for spec, arg, literal in zip(specs, fill, parts[2::2]):
                got = formatted(text, pos, spec, arg, calls, depth)
                if got is None:
                    return None
                partial = [p + v + literal for p in partial for v in got]
            out += partial
        return out
    ref = REF.fullmatch(expr)
    return reference(text, pos, ref[1], re.findall(r'\.\s*(\w+)|\[\s*(\d+)\s*\]', ref[2]), calls, depth) if ref else None


def formatted(text, pos, spec, arg, calls, depth):
    """Values of one fmt argument: {d} takes only an integer literal, printed in base 10; {s} takes a string."""
    arg = arg.strip()
    if spec == "{d}":
        number = re.fullmatch(r'0x[0-9a-fA-F_]+|0o[0-7_]+|0b[01_]+|0|[1-9][0-9_]*', arg)
        return [str(int(arg.replace("_", ""), 0))] if number else None
    return None if re.match(r'[\d.\-]', arg) else values(text, pos, arg, calls, depth + 1)


def binding(text, pos, name):
    """('const' or 'var', at, rhs) for the nearest visible binding, ('param', fn header, index), or None."""
    head = enclosing_fn(text, pos)
    start = head.start() if head else 0
    defs = list(re.finditer(r'\b(?:const|var)\s+%s\b\s*(?::[^=;]*)?=(?!=)' % name, blank(text)))
    tops = [d for d in defs if re.search(r'(?:^|\n)(?:pub\s+)?$', text[max(0, d.start() - 5):d.start()])
            and scope_end(text, d.start()) == len(text)]
    params = split_top(text[head.end():until(text, head.end(), "")], ",") if head else []
    index = next((i for i, p in enumerate(params) if re.match(r'(?:comptime\s+)?%s\s*:' % name, p)), None)
    seen = [d for d in defs if start < d.start() < pos <= scope_end(text, d.start())]
    best = seen or ([] if index is not None else tops)
    if best:
        kind = "var" if re.match(r'var\b', best[-1][0]) else "const"
        return kind, best[-1].start(), text[best[-1].end():until(text, best[-1].end())]
    return ("param", head, index) if index is not None else None


def callers(text, head, index, calls):
    """(text, open paren, argument) at every call of the function whose header is head, or None."""
    public = bool(re.search(r'\bpub\s+(?:inline\s+)?$', text[max(0, head.start() - 12):head.start()]))
    out = []
    for site_text, paren in (calls(head[1], public, text) if calls else None) or [(None, None)]:
        args = call_args(site_text, paren) if site_text else []
        if index >= len(args):
            return None
        out.append((site_text, paren, args[index].strip()))
    return out


def rows(text, pos, source, calls, depth):
    """(text, pos, element) for each element of the table that source names at text[pos], or None."""
    source = source.strip().lstrip("&")
    if depth > 8 or not source:
        return None
    if not re.fullmatch(r'\w+', source):
        items = elements(source)
        return None if items is None else [(text, pos, item) for item in items]
    found = binding(text, pos, source)
    if found is None or found[0] != "param":
        return found and found[0] == "const" and rows(text, found[1], found[2], calls, depth + 1) or None
    out = []
    for site in callers(text, found[1], found[2], calls) or [None]:
        got = site and rows(site[0], site[1], site[2], calls, depth + 1)
        if got is None:
            return None
        out += got
    return out


def body_end(text, j):
    """The end of the loop body at text[j]: its block's close, else its statement's ; or top-level else."""
    if text[j:j + 1] == "{":
        return until(text, j + 1, "") + 1
    flat = blank(text[j:until(text, j)])
    top = {i for i, _, d in walk(flat) if d == 0}
    return j + next((m.start() for m in re.finditer(r'(?<!\w)else\b', flat) if m.start() in top), len(flat))


def reference(text, pos, name, chain, calls, depth):
    """Values of a loop capture, a local const, a function parameter or a top-level const, after its accessors."""
    if depth > 8:
        return None
    head = enclosing_fn(text, pos)
    for loop in reversed(list(FOR.finditer(blank(text), head.start() if head else 0, pos))):
        close = until(text, loop.end(), "")
        capture = re.match(r'\s*\|([^|]*)\|\s*(?:\w+\s*:\s*)?', text[close + 1:])
        names = [c.strip().lstrip("*").strip() for c in capture[1].split(",")] if capture else []
        if name in names and pos <= body_end(text, close + 1 + capture.end()):
            if names.index(name) or len([s for s in split_top(text[loop.end():close], ",") if s]) > 1:
                return None
            table, out = rows(text, loop.start(), text[loop.end():close], calls, depth + 1), []
            for row_text, row_pos, row in table if table is not None else [(text, pos, None)]:
                got = values(row_text, row_pos, access(row, chain), calls, depth + 1) if row else None
                if got is None:
                    return None
                out += got
            return out
    found = binding(text, pos, name)
    if found is None or found[0] == "var":
        return None
    if found[0] == "const":
        return values(text, found[1], access(found[2], chain) if chain else found[2], calls, depth + 1)
    out = []
    for site in callers(text, found[1], found[2], calls) or [None]:
        ref = REF.fullmatch(site[2]) if site else None
        if site and chain and ref:
            chained = re.findall(r'\.\s*(\w+)|\[\s*(\d+)\s*\]', ref[2]) + chain
            got = reference(site[0], site[1], ref[1], chained, calls, depth + 1)
        else:
            got = site and values(site[0], site[1], access(site[2], chain) if chain else site[2], calls, depth + 1)
        if got is None:
            return None
        out += got
    return out


def host_possible(expr):
    """False only when every value of expr provably differs from test-*-host by its unescaped prefix or suffix."""
    shape = re.match(r'(?:\w+\s*\.\s*)*(?:fmt|comptimePrint)\s*\(\s*"([^"]*)"', expr)
    if "\\" in expr or re.match(r'if\s*\(', expr.strip()):
        return True
    parts = split_top(expr, "++")
    lits = [re.fullmatch(r'"([^"]*)"', p) for p in (parts[0], parts[-1])]
    pre = shape[1].split("{")[0] if shape else lits[0][1] if lits[0] else ""
    post = shape[1].split("}")[-1] if shape else lits[1][1] if lits[1] else ""
    return ("test-".startswith(pre) or pre.startswith("test-")) and ("-host".endswith(post) or post.endswith("-host"))


def safe_repo_path(root_real, rel):
    """The real path of repo-relative rel; None for an absolute path, a .. part or a symlink out of the repo."""
    rel = str(rel).replace("\\", "/")
    if not rel or rel.startswith("/") or re.match(r'[A-Za-z]:', rel) or ".." in rel.split("/"):
        return None
    real = os.path.realpath(os.path.join(root_real, rel))
    return real if os.path.commonpath([root_real, real]) == root_real else None


def files_under(root_real, rel):
    """(sorted repo-relative files below folder rel, True when it or anything in it leaves the repository)."""
    top = safe_repo_path(root_real, rel)
    if top is None or not os.path.isdir(top):
        # Absolute paths leave the repo on every host; never probe them via os.path.join(root_real, rel).
        outside = rel.startswith("/") or re.match(r'[A-Za-z]:', rel) or ".." in rel.split("/")
        return [], top is None and bool(outside or (rel and os.path.lexists(os.path.join(root_real, rel))))
    found, escaped = [], False
    for folder, dirs, files in os.walk(os.path.join(root_real, rel)):
        escaped = escaped or any(os.path.islink(os.path.join(folder, d)) for d in dirs)
        for name in files:
            path = posixpath.relpath(os.path.join(folder, name), root_real).replace(os.sep, "/")
            if safe_repo_path(root_real, path):
                found.append(path)
            else:
                escaped = True
    return sorted(found), escaped


def downstream(plain, var):
    for m in reversed(list(UPSTREAM.finditer(plain))):
        if m[1] != var:
            plain = plain[:m.start()] + plain[until(plain, m.end(), "") + 1:]
    return re.search(r'\b%s\b' % re.escape(var), plain) is not None


class Body:
    def __init__(self, text, name="", params="", start=0):
        self.text, self.name, params = bare(text), name, re.findall(r'(\w+)\s*:\s*([^,]+)', params)
        self.start, self.end = start, start + len(text)
        self.params = [None if INERT.fullmatch(t.strip()) else p for p, t in params]
        self.step_params = [p for p, t in params if re.fullmatch(r'\??\*(?:std\.)?(?:Build\.)?Step', t.strip())]
        self.builders = [p for p, t in params if re.fullmatch(r'\*(?:const\s+)?(?:std\.)?Build', t.strip())]
        cuts = [i + 1 for i, ch, d in walk(self.text, braces=False) if ch == ";" and d <= 0]
        self.stmts = [self.text[a:z] for a, z in zip([0] + cuts, cuts + [len(self.text)])]
        self.plain, self.flats = [LIT.sub('""', s) for s in self.stmts], [blank.__wrapped__(s) for s in self.stmts]
        self.defs, self.recv = defaultdict(list), defaultdict(list)
        self.returns = [k for k, plain in enumerate(self.plain) if re.search(r'\breturn\b', plain)]
        for k, plain in enumerate(self.plain):
            for word in DEFN.findall(plain) + WORD.findall(" ".join(re.findall(r'\|([\w\s,*]+)\|', plain))):
                self.defs[word].append(k)
            for m in filter(None, [RECV.match(tail(plain))]):
                self.recv[m[1]].append(k)


class BuildFile:
    def __init__(self, rel, text):
        self.rel, self.text, here, self.spans, self.fns = rel, text, posixpath.dirname(rel), [], defaultdict(list)
        self.flat, self.bare = blank(text), bare(text)
        for m in re.finditer(r'\bfn\s+(\w+)\s*\(', self.flat):
            params = self.text[m.end():(j := until(self.text, m.end(), "") + 1) - 1]
            while j < len(self.text) and self.flat[j] != ";":
                if self.flat[j] == "{" and not re.search(r'(?:error|struct|enum|union)\s*$', self.flat[j - 8:j]):
                    self.spans.append((j, until(self.text, j + 1, "") + 1, m[1]))
                    self.fns[m[1]].append(Body(self.text[j:self.spans[-1][1]], m[1], params, j))
                    break
                j = until(self.text, j + 1, "") + 1 if self.text[j] == "{" else j + 1
        self.builders = {p for bodies in self.fns.values() for body in bodies for p in body.builders} - {"b"}
        kinds = [t.strip() for m in re.finditer(r'\bfn\s+\w+\s*\(', self.flat)
                 for p, t in re.findall(r'(\w+)\s*:\s*([^,]+)', self.text[m.end():until(self.text, m.end(), "")]) if p == "b"]
        builds = [v.strip() for v in re.findall(r'\b(?:const|var)\s+Build\s*=([^;]*);', self.text)]
        self.odd_build = any(not re.fullmatch(r'(?:std|@import\(\s*"std"\s*\))\s*\.\s*Build', v) for v in builds)
        self.odd_b = (any(not re.fullmatch(r'\*(?:const\s+)?(?:std\.)?Build', t) for t in kinds)
                      or re.search(r'\b(?:const|var)\s+b\b', self.flat) is not None
                      or any(re.search(r'\bb\b', c) for c in re.findall(r'\)\s*\|([\w\s,*]+)\|', self.flat)))
        self.b_spans = sorted((x.start, x.end, "b" in x.builders) for bodies in self.fns.values() for x in bodies)
        tops = re.finditer(r'(?m)^(?:pub\s+)?(?:const|var)\s+(\w+)\b[^=\n]*=(?!=)', self.flat)
        self.tops = {m[1]: bare(self.text[m.start():until(self.text, m.end()) + 1]) for m in tops}
        self.imports = {norm(here, t) for t in IMPORT.findall(self.text)}
        found = [(k, ALIAS.search(v.strip())) for k, v in self.tops.items()]
        self.aliases = {k: norm(here, m[1]) for k, m in found if m and m[1] and not m[3]}
        self.fn_alias = {k: (norm(here, m[1]) if m[1] else self.aliases[m[2]], m[3]) for k, m in found
                         if m and m[3] and (m[1] or m[2] in self.aliases)}
        self.local_aliases = defaultdict(set)
        for m in re.finditer(r'\b(?:const|var)\s+(\w+)\s*(?::[^=;]*)?=\s*@import\(\s*"([^"\n]+\.zig)"\s*\)\s*;', text):
            self.local_aliases[m[1]].add(norm(here, m[2])) if self.flat[m.start()] != '"' else None
        opens, closes, parents, _ = pairs(self.flat)
        self.homes, self.top_fns = defaultdict(list), set()
        for m in re.finditer(r'\bfn\s+(\w+)\s*\(', self.flat):
            k = bisect.bisect_left(opens, m.start()) - 1
            while k >= 0 and closes[k] < m.start():
                k = parents[k]
            (self.homes[m[1]].append((opens[k], closes[k])) if k >= 0 else self.top_fns.add(m[1]))


UNREACHED = re.compile(r'\.\s*(cwd_relative|src_path)\s*=(?!=)|@call\s*\(|\.\s*(dirname|getPath\d?)\s*\(')
FN_VALUE = re.compile(r'\b(?:const|var)\s+(\w+)\s*(?::[^=;]*)?=\s*(?:(@This\(\)|\w+)\s*\.\s*)?(\w+)\s*;')
ROOTS = re.compile(r'(?<![\w.])b\.(path)\(|\bLazyPath\s*\.\s*zig_lib\s*\.\s*(path)\(\s*b\s*,\s*"[^"\n]*"\s*\)')
VALUE = r'\b(?!\s*(?:[(:]|=(?!=)))'
PATHS = re.compile(r'(?<![\w@])(path)\s*\(|\.\s*(path)' + VALUE)
CHAIN = re.compile(r'(@This\(\)|@import\(\s*"[^"\n]*"\s*\)|\b\w+)(?:\s*\.\s*\w+)*\s*\.\s*$')


def fns_of(build, bf, qualifier):
    """Build functions qualifier.name can name; a bare name is one of this file's own (Zig bars shadowing)."""
    if qualifier is None:
        return set(bf.fns) | set(bf.fn_alias)
    local = qualifier == "@This()" or re.search(r'=\s*(?:@This\(\)|struct\b)', bf.tops.get(qualifier, ""))
    return bf.fns if local else getattr(build.get(bf.aliases.get(qualifier, "")), "fns", ())


def unreached(build, bf, text, flat, copies):
    """Build code whose roots the slicer cannot follow: it fails closed, so the step is never reused."""
    out = [f"builds a LazyPath through .{m[1]}" if m[1] else f"takes a LazyPath's .{m[2]}()" if m[2]
           else "calls a helper through @call" for m in UNREACHED.finditer(flat)]
    out += [f"uses a *std.Build named {r}" for r in sorted(bf.builders | copies) if re.search(r'(?<![\w.])%s\s*\.' % r, flat)]
    aliased = [m for m in FN_VALUE.finditer(flat) if m[1] not in bf.fn_alias and m[3] in fns_of(build, bf, m[2])]
    out += [f"reaches {m[3]} through the function value {m[1]}" for m in aliased]
    known = {m.start(1) if m[1] else m.start(2) for m in ROOTS.finditer(flat)}
    roots = [m.start(1) for m in ROOTS.finditer(flat) if m[1]]
    if roots and (bf.odd_build or bf.odd_b and not all(builder_at(bf, p + r) for p in located(bf, flat) or [-1] for r in roots)):
        out.append("reads b.path where b may not be the *std.Build parameter")
    if any((m.start(1) if m[1] else m.start(2)) not in known for m in PATHS.finditer(flat)):
        out.append("reaches path( or a .path value other than a recognised b.path")
    if re.search(r'@(?:field|unionInit)\s*\(|@"', flat):
        out.append("uses @field, @unionInit or a quoted identifier")
    return out + [f"uses the build function {n} as a value" for n in sorted(fn_values(build, bf, text, flat))]


def located(bf, flat):
    """Offsets in bf where the build text flat sits; empty when it is not found verbatim."""
    return [p.start() for p in re.finditer(re.escape(flat), blank(bf.bare))]


def builder_at(bf, at):
    """Whether the innermost fn holding offset at takes b as a *std.Build parameter (Zig bars shadowing it)."""
    k = bisect.bisect_right(bf.b_spans, (at, len(bf.text), True)) - 1
    while k >= 0 and bf.b_spans[k][1] <= at:
        k -= 1
    return at >= 0 and k >= 0 and bf.b_spans[k][2]


def fn_values(build, bf, text, flat):
    """Build functions flat names other than by a direct call: values the slicer cannot follow to their callers."""
    if (decl := re.match(r'\s*(?:pub\s+)?const\s+(\w+)', flat)) and decl[1] in bf.fn_alias:
        return set()
    tops = bf.top_fns | {k for k, (rel, n) in bf.fn_alias.items() if rel not in build or n in build[rel].fns}
    names, at, out = tops | set(bf.homes), None, set()
    for m in re.finditer(r'(?<![\w.@:])(\w+)' + VALUE, flat):
        if m[1] in names and not re.search(r'\b(?:fn|const|var)\s+$', flat[max(0, m.start() - 8):m.start()]):
            at = located(bf, flat) if at is None else at
            if m[1] in tops or not at or any(a < p + m.start() < z for p in at for a, z in bf.homes[m[1]]):
                out.add(m[1])
    for m in re.finditer(r'\.\s*(\w+)' + VALUE, flat):
        chain, w0 = CHAIN.search(flat[max(0, m.start() - 160):m.start() + 1]), max(0, m.start() - 160)
        q = chain and text[w0 + chain.start(1):w0 + chain.end(1)]
        if q and q.startswith("@import"):
            fns = getattr(build.get(norm(posixpath.dirname(bf.rel), IMPORT.match(q)[1])), "fns", ())
        else:
            fns = fns_of(build, bf, q) if q else ()
        out |= {f"{q}.{m[1]}"} if m[1] in fns else set()
    return out
