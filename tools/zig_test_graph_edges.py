"""Fail-closed edges for zig_test_graph. Not seen: a path named only by data read at run time, as in a manifest."""
import bisect
import functools
import os
import posixpath
import re

from zig_test_graph_parse import (LEX, LIT, PATH, blank, call_args, code, elements, norm, pairs, safe_repo_path,
                                  split_top, unescape, until, values, walk)

NAMED_CALL = re.compile(r'(?<![\w@])(\w+)\s*\(')
COMPUTED_CALL = re.compile(r'[)\]]\s*\(')
STD_HEAD = re.compile(r'=\s*(?:std|builtin|@import\(\s*"(?:std|builtin)"\s*\))\s*[.;]')
OPTIONS_STEP = re.compile(r'b\s*\.\s*addOptions\(|\*\s*(?:const\s+)?(?:std\s*\.\s*)?(?:Build\s*\.\s*)?Step\s*\.\s*Options\s*$')
LOCAL_HEAD = re.compile(r'=\s*(?:@This\(\)|(?:extern\s+|packed\s+)?(?:struct|enum|union|opaque)\b)')
COPY = re.compile(r'\b(?:const|var)\s+(\w+)\s*(?::[^=;]*)?=\s*&?\s*b\s*(?:\.\s*\*\s*)?;')
BUILTIN = frozenset({"std", "builtin", "root"})
KEYWORDS = frozenset("if while for switch return catch orelse and or try fn comptime inline test align callconv".split())
C_SOURCE = re.compile(r'\.(?:c|h|cc|cpp|cxx|c\+\+|hpp|hh|hxx|h\+\+|inl|inc|ipp|tpp|m|mm|cu|cuh|hip|cl|metal|S|s)$')
INCLUDE = re.compile(r'(?m)^[ \t]*(?:#|%:)[ \t]*(?:include|include_next|import|embed)\b[ \t]*([^\n]*)')
C_COMMENT = re.compile(r'(?:u8|[uUL])?R"([^()\\\s"]{0,16})\([\s\S]*?\)\1"|"(?:[^"\\\n]|\\.)*"|(?<![\w.])\.?\d(?:[\w.]|\'(?=\w))*'
                       r'|\'(?:[^\'\\\n]|\\.)*\'|/\*[\s\S]*?\*/|//[^\n]*')
TRIGRAPH = dict(zip("=/'()!<>-", "#\\^[]|{}~"))
FIELD = re.compile(r'\{[^{}]*\}')
HOLE = re.compile(r'[\0-\2]')
PRINTS = frozenset("fmt comptimePrint bufPrint bufPrintZ allocPrint allocPrintZ allocPrintSentinel print".split())
FMT_CALL = re.compile(r'(?:\w+\s*\.\s*)*(?:fmt|comptimePrint)\s*$')
SPLIT = re.compile(r'[=:,;]+')
JOIN = re.compile(r'\b(?:join\w*|resolve\w*|pathJoin)\s*\([^;]*$')
INCLUDE_FLAG = re.compile(r'-(?:I|iquote|isystem|idirafter|include|imacros)')


@functools.lru_cache(maxsize=None)
def builder_names(bf):
    """Names a file's build code may hold its *std.Build under: b, builder parameters and plain copies of b."""
    return {"b"} | set(bf.builders) | set(COPY.findall(bf.flat))


def passes_builder(args, names):
    """Whether call arguments hand a *std.Build over directly: a builder name, a .b field or an .owner."""
    direct = "".join(ch for _, ch, depth in walk_parens(args) if depth == 0)
    alt = "|".join(sorted(map(re.escape, names)))
    own = r'(?<![\w@])(?:(?:\.\s*)?(?:%s)|\.\s*owner)\b(?!\s*\.\s*[A-Za-z_@])' % alt
    return re.search(own, direct) is not None


def walk_parens(text):
    """(offset, char, depth) over text, where depth counts only the parentheses opened before the char."""
    depth = 0
    for j, ch, _ in walk(text):
        depth -= ch == ")"
        yield j, ch if len(ch) == 1 else " ", max(depth, 0)
        depth += ch == "("


def receiver(flat, at):
    """(head, chain, offset) of the receiver ending before flat[at]: head None for a bare call, "" if computed."""
    j, chain = at - 1, []
    while j >= 0 and flat[j].isspace():
        j -= 1
    if j < 0 or flat[j] != ".":
        return None, [], at
    close_to_open = closers(flat)
    while True:
        j -= 1
        while j >= 0 and (flat[j].isspace() or flat[j] == "*"):
            j -= 1
        if j >= 0 and flat[j] in ")]":
            j = close_to_open.get(j, 0) - 1
            while j >= 0 and flat[j].isspace():
                j -= 1
        k = j
        while k >= 0 and (flat[k].isalnum() or flat[k] == "_"):
            k -= 1
        word, j = flat[k + 1:j + 1], k
        if not word:
            return "", chain, j
        if k >= 0 and flat[k] == "@":
            return "@" + word, chain, k
        chain.insert(0, word)
        while j >= 0 and flat[j].isspace():
            j -= 1
        if j < 0 or flat[j] != ".":
            return word, chain, k + 1


@functools.lru_cache(maxsize=64)
def closers(flat):
    """Close offset -> open offset for every bracket pair in flat."""
    return {z: a for a, z in pairs(flat)[3].items()}


def callees(build, bf, text, fn_keys, callables, outside=frozenset()):
    """((file, fn name) for each call in text, labels of calls that may reach build code yet find no body)."""
    flat, here, found, lost = blank(text), posixpath.dirname(bf.rel), [], set()
    names, tops = builder_names(bf), bf.tops
    for m in NAMED_CALL.finditer(flat):
        head, chain, at = receiver(flat, m.start())
        name, label, strict = m[1], ".".join(chain + [m[1]]) if head != "" else "(...)." + m[1], False
        if head is None and (name in KEYWORDS or re.search(r'\bfn\s+$', flat[max(0, m.start() - 8):m.start()])):
            continue
        if head is None:
            target = bf.fn_alias.get(name)
            others, name, strict = ([build.get(target[0])], target[1], True) if target else ([bf], name, False)
        elif head in names or head in BUILTIN or STD_HEAD.search(tops.get(head, "")):
            continue
        elif head == "@import":
            imported = (re.match(r'@import\(\s*"([^"\n]*)"', text[at:]) or [None, ""])[1]
            if imported in BUILTIN:
                continue
            others, strict, label = [build.get(norm(here, imported))], True, f'@import("{imported}").' + label
        elif head.startswith("@") or head == "" or head in tops and not LOCAL_HEAD.search(tops[head]):
            others, strict = [bf if head == "@This" else None], head in bf.aliases
            others = [build.get(bf.aliases[head])] if strict else others
        elif head in tops:
            others = [bf]
        else:
            local = bf.local_aliases.get(head)
            others = [build.get(rel) for rel in local] if local else [bf] + [build[r] for r, _ in fn_keys.get(name, ())]
            strict = bool(local)
            others += [None] if name in outside and not local else []
        found += [(other, name) for other in others]
        known = None not in others and any(other is not None and name in other.fns for other in others)
        if not known and (strict or name in callables or passes_builder(" ".join(call_args(flat, m.end() - 1)), names)):
            lost.add(label)
    for m in COMPUTED_CALL.finditer(flat):
        if passes_builder(" ".join(call_args(flat, m.end() - 1)), names):
            lost.add("a computed callee")
    return found, lost


def outside_builders(root_real, rels):
    """Functions of Zig sources outside zig/build that take a Build: build helpers the slicer never reads."""
    names = set()
    for real in filter(None, (safe_repo_path(root_real, rel) for rel in rels if rel.endswith(".zig"))):
        with open(real, encoding="utf-8", errors="replace") as handle:
            source = code(handle.read())
        names |= {m[1] for m in re.finditer(r'\bfn\s+(\w+)\s*\(([^)]*)\)', source) if re.search(r'\bBuild\b', m[2])}
    return names


REEXPORT = re.compile(r'\b(?:const|var)\s+(\w+)\s*(?::[^=;]*)?=\s*&?\s*(?:@This\(\)|\w+)(?:\s*\.\s*\w+)*\s*;')


def glued(flat, m):
    """Whether the literal matched by m is one operand of a ++ concatenation."""
    return flat[max(0, m.start() - 64):m.start()].rstrip().endswith("++") or flat[m.end():m.end() + 64].lstrip()[:2] == "++"


def repo_paths(value, tops):
    """Repo paths each stripped line of a string starts with, or holds after = : , ; if the line has no space."""
    out = []
    for line in value.splitlines() or [value]:
        tokens = [line.strip()] if re.search(r'\s', line.strip()) else SPLIT.split(line.strip())
        out += [t for t in (t[2:] if t.startswith("./") else t for t in tokens) if "/" in t and t.partition("/")[0] in tops]
    return out


def open_pieces(value, tops):
    """Pieces of a value with unknown parts that may name a repo path: a slash, or a top folder glued on."""
    pieces = (p[2:] if p.startswith("./") else p for line in value.splitlines() for p in re.split(r'[\s=:,;]+', line))
    return [p for p in pieces if HOLE.search(p) and not p.startswith("/") and ("/" in p or HOLE.split(p)[0] in tops)]


def opened(shape):
    """A format shape with each field as the hole it may print: NUL any text, \\1 a number, \\2 one character."""
    kind = lambda f: "" if re.search(r'[<^>]', f) else re.match(r'\{(?:\[[^\]]*\])?([A-Za-z*]*)', f)[1]
    return FIELD.sub(lambda f: "\1" if kind(f[0]) in tuple("dxXboe") else "\2" if kind(f[0]) in ("c", "u") else "\0", shape)


def print_values(text, flat, m, lit, solve):
    """Values, holes for unknown fields, of a print call (bufPrint, allocPrint ...) whose shape is the literal."""
    opens, closes, parents, _ = pairs(flat)
    k = bisect.bisect_left(opens, m.start()) - 1
    while k >= 0 and closes[k] < m.start():
        k = parents[k]
    head = re.search(r'(\w+)\s*$', flat[max(0, opens[k] - 80):opens[k]]) if k >= 0 and flat[opens[k]] == "(" else None
    args = call_args(text, opens[k]) if head and head[1] in PRINTS else []
    at = next((i for i, arg in enumerate(args) if arg.strip() == m[0]), None)
    items = elements(args[at + 1]) if at is not None and at + 1 < len(args) else None
    if items is None or re.search(r'\{[\d\[]', lit.replace("{{", "")):
        return None
    out, parts = [""], re.split(r'(\{[^{}]*\})', lit)
    for j, part in enumerate(parts):
        got = [part] if j % 2 == 0 else solve(m.start(), items[j // 2]) if j // 2 < len(items) else None
        out = [a + (opened(b) if j % 2 == 0 else b) for a in out for b in (got or [opened(part)])][:64]
    return out


def join_values(text, flat, m, solve):
    """Values, NUL for unknown items, of a join or concat call whose &.{ } list holds the literal; else None."""
    opens, closes, parents, _ = pairs(flat)
    k = bisect.bisect_left(opens, m.start()) - 1
    while k >= 0 and closes[k] < m.start():
        k = parents[k]
    if k < 0 or flat[opens[k]] != "{" or not re.search(r'&\s*\.\s*$', flat[max(0, opens[k] - 8):opens[k]]) or parents[k] < 0:
        return None
    head = re.search(r'([\w.\s]*?)(\w+)\s*$', flat[max(0, opens[parents[k]] - 80):opens[parents[k]]])
    if not head or flat[opens[parents[k]]] != "(" or not re.fullmatch(r'(?:join|concat|resolve)\w*', head[2]):
        return None
    args = call_args(text, opens[parents[k]])
    lit = re.fullmatch(r'\s*"((?:[^"\\\n]|\\.)*)"\s*', args[1]) if len(args) > 2 else None
    path = re.search(r'\bpath\s*\.\s*$', head[1]) and not head[2].startswith("concat")
    sep = "/" if path else "" if head[2].startswith("concat") else opened(unescape(lit[1])) if lit else "\0"
    out = [""]
    items = [e for e in split_top(text[opens[k] + 1:closes[k]], ",") if e]
    if any(re.match(r'\.\s*\w+\s*=', e) for e in items):
        return None
    for j, item in enumerate(items):
        lit = re.fullmatch(r'"((?:[^"\\\n]|\\.)*)"', item)
        got = solve(m.start(), item) or ([opened(unescape(lit[1]))] if lit else ["\0"])
        out = [a + sep * bool(j) + b for a in out for b in got][:64]
    return out


def glue_values(text, at, expr, solve):
    """Values of a ++ expression with each unknown operand as NUL, at most 64."""
    out = [""]
    for part in split_top(expr, "++"):
        lit = re.fullmatch(r'"((?:[^"\\\n]|\\.)*)"', part)
        got = solve(at, part) or ([opened(unescape(lit[1]))] if lit else ["\0"])
        out = [a + b for a in out for b in got][:64]
    return out


def pattern_reads(graph, pieces, limit=64):
    """Existing repo files the pieces may name, holes matching what they may print; past limit, the whole repo."""
    files, folders = set(), set()
    for piece in pieces:
        rx = "".join({"\0": ".*", "\1": "[-+.0-9a-fA-FinxXo_]*", "\2": "."}.get(ch, re.escape(ch)) for ch in piece)
        hits = re.findall("(?m)^" + rx.replace(".*/", "(?:.*/)?") + "$", entries(graph))
        files, folders = (files, folders | {"."}) if len(hits) > limit or "/" not in piece else (files | set(hits), folders)
    return files, folders


def entries(graph):
    """Every file of the repository as newline-joined relative paths, skipping .git and Zig caches."""
    if getattr(graph, "_entries", None) is None:
        files = []
        for here, subdirs, names in os.walk(graph._real):
            rel = os.path.relpath(here, graph._real).replace(os.sep, "/")
            subdirs[:] = sorted(d for d in subdirs if rel != "." or d not in (".git", ".zig-cache", "zig-out"))
            files += [("" if rel == "." else rel + "/") + n for n in names]
        graph._entries = "\n".join(files)
    return graph._entries


def whole(path):
    """Whether a path names one file outright: only path characters and a final name with an extension."""
    return PATH.fullmatch(path) is not None and re.search(r'[^/.]\.\w+$', path) is not None


def folder_above(path, isdir):
    """The longest existing folder above repo path."""
    folder = posixpath.dirname(path.rstrip("/"))
    while folder and not isdir(folder):
        folder = posixpath.dirname(folder)
    return folder or path.partition("/")[0]


def rewritten(flat, at):
    """Whether offset at is an argument of a replace call, whose result the literal alone cannot name."""
    opens, closes, parents, _ = pairs(flat)
    k = bisect.bisect_left(opens, at) - 1
    while k >= 0 and closes[k] < at:
        k = parents[k]
    return k >= 0 and flat[opens[k]] == "(" and re.search(r'\breplace\w*\s*$', flat[max(0, opens[k] - 40):opens[k]]) is not None


def literal_reads(graph, text, m, solve):
    """(files, folders) the literal at m may name: its values' files, else the folders above them."""
    lit, flat = unescape(m[1]) if "\\" in m[1] else m[1], blank(text)
    joins = lit in graph._tops and JOIN.search(flat[max(0, m.start() - 160):m.start()])
    tokens, shaped = [lit + "/"] if joins else repo_paths(lit, graph._tops), "{" in lit or glued(flat, m)
    listed = join_values(text, flat, m, solve)
    if not tokens and not shaped and listed is None:
        return [], []
    if tokens and rewritten(flat, m.start()):
        return [], [folder_above(norm(t), graph._isdir) for t in tokens]
    printed = "{" in lit and print_values(text, flat, m, lit, solve)
    got = listed or printed or (solve(*operand(text, m.start())) if shaped else [lit])
    got = got if got is not None else glue_values(text, *operand(text, m.start()), solve)
    got = got + [lit] if "{" in lit and not (listed or printed) and lit not in got else got
    holed = [opened(v) if "{" in v and not HOLE.search(v) else v for v in got]
    pieces = [p for v in holed for p in open_pieces(v, graph._tops) if not repo_paths(HOLE.split(p)[0], graph._tops)]
    files, folders = map(list, pattern_reads(graph, pieces))
    found = [t for value in got if not HOLE.search(value) for t in repo_paths(value, graph._tops)]
    heads = {norm(t) for v in holed if HOLE.search(v) for t in repo_paths(HOLE.split(v)[0], graph._tops)}
    folders += [] if found or heads else [folder_above(norm(t), graph._isdir) for t in tokens]
    for rel in sorted(set(map(norm, found)) | heads):
        if graph._escapes(rel):
            folders.append(rel.partition("/")[0] if rel.partition("/")[0] in graph._tops else ".")
        elif graph.isfile(rel) or whole(rel) and not graph._isdir(rel) and rel not in heads:
            files.append(rel)
        else:
            folders.append(rel if graph._isdir(rel) else folder_above(rel, graph._isdir))
    return files, folders


def multiline_reads(graph, raw):
    """Folders the \\\\ literals of Zig code may name, each line alone and all lines glued: never evaluated."""
    out = set()
    for m in (m for m in LEX.finditer(raw) if m[2]):
        lines = [line.strip()[2:] for line in m[2].split("\n")]
        lines += ["".join(line.strip() for line in lines)]
        hits = pattern_reads(graph, [p for line in lines for p in open_pieces(opened(line), graph._tops)])
        out |= {"."} if hits[0] or hits[1] else set()
        for rel in map(norm, (t for line in lines for t in repo_paths(line, graph._tops))):
            out.add(rel if graph._isdir(rel) else folder_above(rel, graph._isdir))
    return {f"reads the directory {folder} at run time" for folder in out}


def operand(text, at):
    """(offset, expression) of the value holding the literal at text[at]: its item, or the fmt call it shapes."""
    flat = blank(text)
    while True:
        opens, closes, parents, _ = pairs(flat)
        k = bisect.bisect_left(opens, at) - 1
        while k >= 0 and closes[k] < at:
            k = parents[k]
        lo, hi = (opens[k] + 1, closes[k]) if k >= 0 else (0, len(flat))
        cuts = [lo] + [lo + j + 1 for j, ch, d in walk(flat[lo:hi]) if ch in ",;{}" and d <= 0] + [hi + 1]
        a, z = max(c for c in cuts if c <= at), min(c for c in cuts if c > at) - 1
        window = flat[max(0, opens[k] - 80):opens[k]] if k >= 0 else ""
        fmt = k >= 0 and a == lo and flat[opens[k]] == "(" and FMT_CALL.search(window)
        if not fmt:
            break
        at = opens[k] - len(window) + fmt.start()
    eq = [j for j, ch, d in walk(flat[a:z]) if ch == "=" and d <= 0 and flat[a + j - 1] not in "=!<>"
          and flat[a + j + 1] not in "=>"]
    start = a + (eq[-1] + 1 if eq else 0)
    expr = re.sub(r'^\s*(?:return|try)\b', "", text[start:z])
    return start + len(text[start:z]) - len(expr), expr


def c_includes(root_real, rel):
    """(repo files that quoted #include lines of rel name beside it, why the other includes cannot be followed)."""
    real = safe_repo_path(root_real, rel)
    if real is None or not os.path.isfile(real):
        return set(), set()
    with open(real, encoding="utf-8", errors="replace") as handle:
        text = c_directives(handle.read())
    found, why = set(), set()
    for arg in (a.strip() for a in INCLUDE.findall(text)):
        quoted = re.match(r'"([^"\n]+)"', arg)
        path = quoted and norm(posixpath.dirname(rel), quoted[1])
        if arg.startswith("<"):
            continue
        if not quoted:
            why.add(f"{rel}: #include {arg} is computed")
        elif quoted[1].startswith("/") or path.startswith("..") or safe_repo_path(root_real, path) is None:
            why.add(f'{rel}: #include "{quoted[1]}" leaves the repository')
        elif os.path.isfile(safe_repo_path(root_real, path)):
            found.add(path)
        else:
            why.add(f'{rel}: #include "{quoted[1]}" is not beside it and may come from an include path')
    return found, why


def c_directives(raw):
    """C text as directives see it: trigraphs, splices, then comments and char literals (not in 1'000) blank."""
    text = re.sub(r"\?\?([=/'()!<>-])", lambda m: TRIGRAPH[m[1]], raw) if "??" in raw else raw
    text = re.sub(r'\\[ \t]*\r?\n', "", text)
    return C_COMMENT.sub(lambda m: m[0] if m[0][0] == '"' or m[0][0] in ".0123456789" else " ", text)


def follow_includes(root_real, assets):
    """(C-family files the C-family assets include, transitively, why some includes cannot be followed)."""
    todo, found, why = sorted(a for a in assets if C_SOURCE.search(a)), set(), set()
    for rel in todo:
        files, bad = c_includes(root_real, rel)
        todo += sorted(files - found - set(todo))
        found, why = found | files, why | bad
    return found, why


class Unproven(set):
    """Files a named module binding is known to reach, where one binding site reaches files no one can prove."""


WRITE_ADD = re.compile(r'(?:\b(\w+)|\baddWriteFiles\(\s*\))\s*\.\s*add\s*\(')
WRITE_USE = re.compile(r'\s*\.\s*(?:(?:add|addCopyFile|getDirectory)\s*\(|step\b)')
WRITE_TARGET = re.compile(r'@(embedFile|import)\(\s*"((?:[^"\\\n]|\\.)*)"\s*\)')


def exact(text, at, expr, calls):
    """Every value of a ++ chain at text[at], escaped literals decoded; None when one part is not known."""
    out = [""]
    for part in split_top(expr.strip(), "++"):
        lit = LIT.fullmatch(part.strip())
        got = [unescape(lit[1])] if lit else values(text, at, part, calls)
        if not got:
            return None
        out = [a + b for a in out for b in got][:64]
    return out


def written(graph, bf, raw):
    """Repo files every WriteFiles .add in raw makes a module read; None unless each is a known copy beside it."""
    made = [write_add(graph, bf, raw, m) for m in WRITE_ADD.finditer(blank(raw))]
    return None if None in made else set().union(set(), *made)


def options_step(text, name):
    """Whether every definition of name in its build file is b.addOptions() or a *std.Build.Step.Options."""
    flat = blank(text)
    kinds = [t or v for t, v in re.findall(r'\b(?:const|var)\s+%s\s*(?::([^=;]*))?=\s*([^;]*)' % name, flat)]
    kinds += re.findall(r'[(,]\s*%s\s*:\s*([^,)=]*)' % name, flat)
    return bool(kinds) and all(OPTIONS_STEP.match(k.strip()) for k in kinds)


def foreign_module(text, expr, lookups=True):
    """Whether expr takes a module whose files no build path names: translate-c, a lookup, a non-Options step's."""
    flat = blank(expr)
    if "addTranslateC" in flat or lookups and re.search(r'\bmodules\s*\.\s*get\w*\(', flat):
        return True
    if re.search(r'\bdependency\(|(?<![\w.])(?!b\b)\w+\s*\.\s*addModule\(|\.\s*getOutput\w*\(', flat):
        return True
    for m in re.finditer(r'\.\s*createModule\(\s*\)', flat):
        head = flat[:m.start()].rstrip()
        own = re.search(r'(?<![\w.])(\w+)$', head)
        paths = own and re.search(r'\b%s\s*\.\s*addOptionPath' % own[1], blank(text))
        if paths or not (re.search(r'(?<![\w.])b\s*\.\s*addOptions\(\s*\)$', head) or own and options_step(text, own[1])):
            return True
    return False


def made_by(graph, keys):
    """Roots of build functions keys and files their WriteFiles adds read; Unproven when one add is not proven."""
    bodies = [(graph.build[rel], body.text) for rel, name in keys for body in graph.build[rel].fns.get(name, [])]
    made = [written(graph, bf, text) for bf, text in bodies]
    foreign = any(foreign_module(bf.text, text, False) for bf, text in bodies)
    roots = set().union(*(graph._fn_roots[k][0] for k in keys), *filter(None, made))
    return (Unproven if None in made or foreign else set)(roots)


def write_add(graph, bf, raw, m):
    call = raw[m.start():until(raw, m.end(), "") + 1]
    found = [(i.start(), s) for i in re.finditer(re.escape(call), bf.text) for s in bf.spans if s[0] <= i.start() < s[1]]
    root = call_args(raw, m.end() - 1)
    if len(root) != 2 or len({s for _, s in found}) != 1:
        return None
    at, (start, end, _) = found[0]
    contents = exact(bf.text, at, root[1], graph._calls)
    if not contents:
        return None
    flat, var, sources = blank(bf.text[start:end]), m[1], {}
    uses = [u.end() for u in re.finditer(r'(?<![\w.@])%s\b' % var, flat)] if var else []
    decls = [u for u in uses if re.match(r'\s*(?::[^=;]*)?=\s*b\s*\.\s*addWriteFiles\(\s*\)\s*;', flat[u:])
             and re.search(r'\b(?:const|var)\s+\w+$', flat[:u])]
    if var and (len(decls) != 1 or any(u not in decls and not WRITE_USE.match(flat, u) for u in uses)):
        return None
    unknown = False
    for c in re.finditer(r'(?<![\w.])%s\s*\.\s*(add|addCopyFile)\s*\(' % var, flat) if var else ():
        args = [a.strip() for a in call_args(bf.text, start + c.end() - 1)]
        src = re.fullmatch(r'b\s*\.\s*path\(([\s\S]*)\)', args[0]) if c[1] == "addCopyFile" and len(args) == 2 else None
        names = exact(bf.text, start + c.start(), args[-1 if src else 0], graph._calls) if len(args) == 2 else None
        got = exact(bf.text, start + c.start(), src[1] if src else args[-1], graph._calls) if len(args) == 2 else None
        unknown = unknown or not names
        for n in names or ():
            sources[n] = (c[1], got) if n not in sources and got and (src or c[1] == "add") else (None, None)
    files, todo, seen = set(), list(contents), set()
    while todo:
        src = code(todo.pop())
        if "@cImport" in src or len(re.findall(r'@(?:embedFile|import)\s*\(', src)) != len(WRITE_TARGET.findall(src)):
            return None
        for kind, target in WRITE_TARGET.findall(src):
            target = unescape(target)
            if kind == "import" and target in ("std", "builtin", "root") or target in seen:
                continue
            seen.add(target)
            if kind == "import" and re.fullmatch(r'\w+', target):
                bound = graph._bound(target)
                if bound is None or isinstance(bound, Unproven) or target in graph._unproven:
                    return None
                files |= bound
                continue
            how, got = sources.get(target, (None, None))
            if unknown or not how:
                return None
            rels = [graph._path(bf, v) for v in got] if how == "addCopyFile" else []
            if how == "add":
                todo += got
            elif not rels or None in rels or kind == "import" and any(r.endswith(".zig") for r in rels):
                return None
            files.update(rels)
    return files
