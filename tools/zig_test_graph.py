#!/usr/bin/env python3
"""Pick the Zig host test steps a change can reach and fingerprint each step's transitive files for cache reuse."""
import argparse
from collections import defaultdict
import functools
import json
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys

import ci_scope
from zig_test_graph_edges import (INCLUDE_FLAG, REEXPORT, WRITE_ADD, Unproven, callees, follow_includes, foreign_module,
                                  literal_reads, made_by, multiline_reads, outside_builders, written)
from zig_test_graph_ledger import fingerprint_step, plan_cached, record_pass
from zig_test_graph_parse import (DEFN, IMPORT, LIT, PATH, STEP, STEP_CALL, WORD, BuildFile, bare, blank, call_args,
                                  call_sites, code, downstream, files_under, host_possible, local_calls, norm,
                                  safe_repo_path, tail, unescape, unreached, until, values)

EMBED = re.compile(r'@embedFile\(\s*(?:"([^"\\\n]*)"\s*,?\s*\))?')
CALL = re.compile(r'(?<![\w.@])((?:\w+\s*\.\s*)*)(\w+)\s*\(')
NAME = re.compile(r'(?<![.\w@])[A-Za-z_]\w*')
QUALIFIER = re.compile(r'(@import\(\s*"[^"]*"\s*\)|\b\w+)\s*\.\s*$')
GENERATED = re.compile(r'addOptions|dependency\(|addWriteFiles|addCopyFile|\.add\(|createModule\(\)'
                       r'|root_source_file\s*=\s*(?:\w+\.)+\w+\([^)]*"[\w.-]+/[\w./-]+"')
SITE = r'(\.name\s*=\s*|add(?:Anonymous)?Import\(\s*|addOptions\(\s*|\.\{\s*)'
COMPUTED = re.compile(r'(\.name\s*=\s*|add(?:Anonymous)?Import\(\s*)'
                      r'(?:(?:\w+\.)*fmt\(\s*"([^"{]*)\{s?\}([^"{]*)"[^,]*|(?!")[\w.\[\]]+)\s*,')
ROOT_LIT = re.compile(r'root_source_file\s*=\s*[\w.]*path\(\s*"([^"]+)"')
COMPILES = re.compile(r'\b(?:addTest|addExecutable|addObject|addLibrary)\(|root_module')
SHARED = re.compile(r'\bfn\s+\w+\s*\([^)]*\*(?:const\s+)?(?:std\.Build\.)?(?:Module|Step\.Compile|Compile)\b')
READS = re.compile(r'Dir\.cwd\(\)|build_root\.handle')
DIR_API = re.compile(r'\.\s*(?:openDir|openDirAbsolute|openIterableDir|walk|iterate)\s*\(')
WALKS = re.compile(r'top_level_steps(?!\.get\(\s*")')
BUILTIN = frozenset({"std", "builtin", "root"})
ALWAYS_OPEN = ("build.zig", "build.zig.zon", ".zig-version", "zig/build/host_tests.zig")


def live(bf, m):
    """True when match m starts in bf's code, not inside a string literal."""
    return bf.flat[m.start()] == bf.text[m.start()]


class Step:
    """A host test step: its build slice's files, roots, non-Zig inputs, reached steps and conservative reasons."""
    def __init__(self, name, problems=()):
        self.name, self.homes, self.build_files, self.roots, self.assets = name, set(), set(), set(), set()
        self.deps, self.problems, self.generated, self.mask, self.compilers = set(), set(problems), {}, None, set()

    def merge(self, other):
        for field in ("homes", "build_files", "roots", "assets", "deps", "problems", "generated", "compilers"):
            getattr(self, field).update(getattr(other, field))


class TestGraph:
    """Host test steps discovered from build files, with transitive file closures and content fingerprints."""
    def __init__(self, root):
        self.root, self._real, self._build, self._inputs, self._reads = Path(root), os.path.realpath(str(root)), None, None, set()
        self._binds, self._idents, self._digests, self._bits, self._edges, self._issues = {}, {}, {}, {}, {}, {}
        self._masks, self._fn_roots, self._vias, self._fn_keys, self._defs = {}, {}, {}, defaultdict(list), defaultdict(list)
        self.unnamed, self._texts, self._sites, self._bad, self._outside, self._lost = [], {}, {}, 0, set(), {}
        self._tops = {p.name for p in self.root.iterdir() if p.is_dir()} if self.root.is_dir() else set()
        for rel in ["build.zig"] + sorted("zig/build/" + p.name for p in (self.root / "zig/build").glob("*.zig")):
            if self.isfile(rel):
                self._texts[rel] = code(Path(safe_repo_path(self._real, rel)).read_text("utf-8", "replace"), True)
            elif os.path.lexists(self.root / rel):
                self.unnamed.append(f"{rel} leaves the repository")
        version = safe_repo_path(self._real, ".zig-version") if self.isfile(".zig-version") else None
        self.zig_version = Path(version).read_text().strip() if version else ""
        names = {n for text in self._texts.values() for n in STEP.findall(text)}
        for rel, text in self._texts.items():
            for m in STEP_CALL.finditer(blank(text)):
                arg = text[m.end():until(text, m.end(), ",")].strip()
                if re.fullmatch(r'"[^"\\]*"', arg):
                    continue
                found, get = values(text, m.start(), arg, self._calls), m[0].startswith("top")
                if get and not self._attaches(text, m):
                    found = []
                call = f"top_level_steps.get({arg})" if get else f"b.step({arg}, ...)"
                self.unnamed += [f"{rel}: {call}"] if found is None and host_possible(arg) else []
                self._sites[rel, m.start()] = [n for n in found or [] if STEP.fullmatch(f'"{n}"')]
                names.update([] if get else self._sites[rel, m.start()])
        self.steps = {name: Step(name) for name in sorted(names)}

    @staticmethod
    def _attaches(text, m):
        close, flat = until(text, m.end(), ""), blank(text)
        if re.match(r'\s*\)\s*\.\?\s*\.\s*step\s*\.\s*dependOn\(', flat[close:]):
            return True
        bound = re.search(r'(?:\bconst\s+(\w+)\s*=\s*b\s*\.\s*)$', flat[:m.start()])
        capture = re.match(r'\s*\)\s*\)\s*\|\s*(\w+)\s*\|', flat[close:])
        var = bound[1] if bound else capture[1] if capture else None
        return bool(var) and re.search(r'\b%s\s*\.\s*(?:step\s*\.\s*)?dependOn\(' % var, flat[close:]) is not None

    def _calls(self, name, public, text):
        own = call_sites([text], name)
        others = call_sites([t for t in self._texts.values() if t is not text], name, True) if public else []
        return None if own is None or others is None else own + others

    @property
    def build(self):
        """Parsed build files; the first use slices every step's build code, which discovery alone never needs."""
        if self._build is None:
            self._build, self._unproven = {rel: BuildFile(rel, text) for rel, text in self._texts.items()}, set()
            self._computed = [(bf, m) for bf in self.build.values() for m in COMPUTED.finditer(bf.text) if live(bf, m)]
            for bf in self.build.values():
                for name, bodies in bf.fns.items():
                    roots = {r for b in bodies for lit in ROOT_LIT.findall(b.text) for r in [self._path(bf, lit)] if r}
                    self._fn_roots[bf.rel, name] = roots, bool(roots) or any(GENERATED.search(b.text) for b in bodies)
                    self._fn_keys[name].append((bf.rel, name))
                for m in re.finditer(r'(?<!\w)\.?(\w+)\s*=(?![=>])\s*', bf.flat):
                    rhs = bf.text[m.end():until(bf.text, m.end(), ",;")]
                    if re.search(r'createModule|addModule|addOptions|\bmodule\(|import_table|Module', rhs):
                        self._defs[bf.rel, m[1]].append((bf, rhs))
                        self._defs[".", m[1]] += [(bf, rhs)] if m[0][0] == "." else []
            self._callables = set(self._fn_keys) | {n for bf in self._build.values() for n in REEXPORT.findall(bf.flat)}
            self._outside_fns = outside_builders(self._real, (r for r in self.build_inputs() if r not in self._build))
            self._discover()
            self._recognized = {rel for st in self.steps.values() for rel in st.homes if rel not in ALWAYS_OPEN
                                and {o.rel for o in self.build.values() if rel in o.imports} <= {"build.zig"}
                                and not WALKS.search(self.build[rel].text) and not SHARED.search(self.build[rel].text)}
        return self._build

    @property
    def recognized(self):
        return self._recognized if self.build is not None else set()

    @functools.lru_cache(maxsize=None)
    def isfile(self, rel):
        real = safe_repo_path(self._real, rel)
        return bool(real) and os.path.isfile(real)

    @functools.lru_cache(maxsize=None)
    def _isdir(self, rel):
        real = safe_repo_path(self._real, rel)
        return bool(real) and os.path.isdir(real)

    def _escapes(self, rel):
        lexical = rel == ".." or rel.startswith(("../", "/"))
        return lexical or os.path.lexists(os.path.join(self._real, rel)) and safe_repo_path(self._real, rel) is None

    def _discover(self):
        found = defaultdict(list)
        for bf in self.build.values():
            for body in (b for bodies in bf.fns.values() for b in bodies):
                sites = iter(sorted(p for r, p in self._sites if r == bf.rel and body.start <= p < body.end))
                for k, stmt in enumerate(body.stmts):
                    for m in STEP.finditer(stmt):
                        found[m[1]].append((bf, body, k, self._declares(bf, body, k, m.start())))
                    for m in STEP_CALL.finditer(body.flats[k]):
                        if re.fullmatch(r'"[^"\\]*"', stmt[m.end():until(stmt, m.end(), ",")].strip()):
                            continue
                        for name in self._sites.get((bf.rel, next(sites, None)), []):
                            found[name].append((bf, body, k, self._declares(bf, body, k, m.end())))
        for name, st in self.steps.items():
            decls = [d for d in found[name] if d[3]]
            if not any(d[3][0] != "attach" for d in decls):
                st.problems.add("declared only through a table, a loop or a computed name")
            for bf, body, k, (kind, var) in decls:
                st.homes.update([bf.rel] if kind == "direct" else [])
                self._absorb(st, acc := self._slice(bf, body, k, var))
                st.merge(self._outer(bf, body, acc))

    def _outer(self, bf, body, acc):
        words = {w for f, t in acc if f is bf for w in NAME.findall(LIT.sub('""', t))}
        used = tuple(i for i, p in enumerate(body.params) if p in words)
        key, own = (bf.rel, body.name, used), "".join(blank(t) for f, t in acc if f is bf)
        if any(re.search(r'dependOn\(\s*&?\s*%s\b' % p, own) for p in body.step_params):
            return Step("", {f"{bf.rel}: {body.name} makes a step depend on a step passed in"})
        if used and key not in self._vias:
            lost = set() if self._callers(bf, body.name) else {f"{bf.rel}: no call site of {body.name} found"}
            out, skip = self._vias.setdefault(key, Step("", lost)), {(bf.rel, b.text) for b in bf.fns[body.name]}
            for other, outer, k, at in self._callers(bf, body.name):
                args = call_args(outer.stmts[k], at)
                text = ", ".join(args[i] if i < len(args) else outer.stmts[k] for i in used)
                fns = set(other.fns) | set(other.fn_alias) | {f"{a}.{f}" for a, rel in other.aliases.items()
                                                              for f in getattr(self.build.get(rel), "fns", ())}
                text = re.sub(r'[\w.]+', lambda m: m[0] + "()" if m[0] in fns else m[0], text)
                self._absorb(out, part := self._slice(other, outer, None, None, skip, text))
                out.merge(self._outer(other, outer, part))
            out.deps.clear()
        return self._vias.get(key, Step(""))

    @functools.lru_cache(maxsize=None)
    def _callers(self, bf, name):
        found = []
        for other in (o for o in self.build.values() if name in o.text):
            aliases = "|".join(a for a, rel in other.aliases.items() if rel == bf.rel) or "(?!)"
            via = re.compile(r'(?:\b(?:%s)\s*|@import\(\s*"([^"]+)"\s*\)\s*)\.\s*%s\s*\(' % (aliases, name))
            local = [a for a, t in other.fn_alias.items() if t == (bf.rel, name)] + [name] * (other is bf)
            dot = "" if other is bf else "."
            here = re.compile(r'(?<![\w@%s])()(?:%s)\s*\(' % (dot, "|".join(local or ["(?!)"])))
            found += [(other, body, k, m.end() - 1) for bodies in other.fns.values() for body in bodies
                      for k, (text, flat) in enumerate(zip(body.stmts, body.flats))
                      for m in [*via.finditer(flat), *here.finditer(flat)]
                      if not m[1] and not (m.re is here and (q := QUALIFIER.search(text, 0, m.start()))
                                           and (q[1][0] == "@" or q[1] in other.aliases))
                      or m[1] and norm(posixpath.dirname(other.rel), text[m.start(1):m.end(1)]) == bf.rel]
        return found

    def _declares(self, bf, body, k, pos):
        if re.search(r'top_level_steps\.get\(\s*$', (plain := body.plain[k])[:pos]):
            return "attach", None
        defined = DEFN.match(tail(plain).lstrip())
        direct = any(m.end() <= pos < until(plain, m.end(), ",") for m in re.finditer(r'\.step\(', plain))
        if direct or defined and all(c[2] in ("if", "switch") for c in CALL.finditer(plain[defined.end():])):
            return "direct", defined and defined[1]

    def _slice(self, bf, body, k, var, seen=None, args=""):
        picked, seeds = set() if k is None else {k}, [var] if var else []
        for seed in seeds:
            for j, plain in enumerate(body.plain):
                if j not in picked and downstream(plain, seed):
                    picked.add(j)
                    seeds += [d[1] for d in [DEFN.match(tail(plain).lstrip())] if d and ".step(" in plain]
        taken, names, queue, acc, seen = set(), set(), [-1] + sorted(picked), [], set() if seen is None else seen
        while queue:
            j = queue.pop()
            for word in set(NAME.findall(body.plain[j] if j >= 0 else LIT.sub('""', args))) - names:
                names.add(word)
                stepvar = any(".step(" in body.plain[d] for d in body.defs.get(word, []))
                queue += body.defs.get(word, []) + (body.recv.get(word, []) if word in body.defs else [])
                queue += [i for i, plain in enumerate(body.plain) if stepvar and downstream(plain, word)]
            taken.add(j)
        for text in [args] + [body.stmts[j] for j in sorted(taken - {-1})]:
            self._expand(bf, text, acc, seen)
        return acc

    def _expand(self, bf, text, acc, seen):
        if (bf.rel, text) in seen or not text:
            return
        seen.add((bf.rel, text))
        acc.append((bf, text))
        plain = LIT.sub('""', text)
        calls, self._lost[bf.rel, text] = callees(self.build, bf, text, self._fn_keys, self._callables, self._outside_fns)
        valued = DEFN.match(tail(plain).lstrip()) is not None
        for other, name in calls:
            for body in other.fns.get(name, []) if other else []:
                if valued and body.returns:
                    acc += [part for k in body.returns for part in self._slice(other, body, k, None, seen)]
                else:
                    self._expand(other, body.text, acc, seen)
        for word in set(WORD.findall(plain)) & set(bf.tops) - set(bf.aliases):
            self._expand(bf, bf.tops[word], acc, seen)

    def _absorb(self, st, acc):
        lits = [(bf, lit) for bf, text in acc for lit in LIT.findall(text)]
        copy = re.compile(r'\b(?:const|var)\s+(\w+)\s*(?::[^=;]*)?=\s*b\s*;')
        copies = {m[1] for _, text in acc for m in copy.finditer(blank(text))}
        for bf, text, flat in ((bf, text, blank(text)) for bf, text in acc):
            st.build_files.add(bf.rel)
            st.compilers.update([bf.rel] if COMPILES.search(flat) else [])
            st.deps.update(m[1] for m in re.finditer(r'top_level_steps\.get\(\s*"([^"]+)"', text) if flat[m.start()] == "t")
            st.problems.update([f"{bf.rel} walks the top-level steps"] if WALKS.search(flat) else [])
            st.problems.update(["runs a system command, which can read any file"] if "addSystemCommand" in flat else [])
            lost = [f"calls {c}, which the slicer cannot resolve" for c in sorted(self._lost.get((bf.rel, text), ()))]
            st.problems.update(f"{bf.rel}: {why}" for why in unreached(self.build, bf, text, flat, copies) + lost)
            rest = text
            for m in re.finditer(r'\bb\.path\(\s*', flat):
                arg, end = text[m.end():until(text, m.end(), "")].strip(), until(text, m.end(), "")
                found = self._build_path(bf, text, m.end(), arg, acc)
                rest = rest[:m.end()] + " " * (end - m.end()) + rest[end:] if found else rest
                for rel in found or ():
                    (st.build_files if rel in self.build else st.roots if rel.endswith(".zig") else st.assets).add(rel)
                st.problems.update([] if found else [f"computed build path {arg}"])
            for m in LIT.finditer(rest):
                st.problems.update([f"passes the include folder flag {m[1]}"] if INCLUDE_FLAG.match(m[1]) else [])
                files, folders = literal_reads(self, text, m, lambda at, e, bf=bf, text=text: self._values(bf, text, at, e, acc))
                st.problems.update(f"reads the directory {folder} at run time" for folder in folders)
                for rel in files:
                    (st.build_files if rel in self.build else st.roots if rel.endswith(".zig") else st.assets).add(rel)
        for bf, lit in lits:
            if "@import(" in lit or "@embedFile(" in lit:
                st.generated[unescape(lit)] = None
            dirs = [d for d in (norm(posixpath.dirname(bf.rel), lit), lit) if not d.startswith(("/", ".."))]
            if (lit == "." or "/" in lit) and PATH.fullmatch(lit) and any(self._isdir(d) for d in dirs):
                st.problems.add(f"reads the directory {posixpath.normpath(lit)} at run time")
            for rel in filter(None, {self._path(bf, lit), "\\" in lit and self._path(bf, unescape(lit))}):
                (st.build_files if rel in self.build else st.roots if rel.endswith(".zig") else st.assets).add(rel)

    def _build_path(self, bf, text, at, arg, acc):
        """Repo files a b.path argument holds wherever text sits; None if one is unknown or not a repo file."""
        got = self._values(bf, text, at, arg, acc)
        files = [self._path(bf, v) for v in got] if got is not None else [None]
        return None if None in files else files

    def _values(self, bf, text, at, arg, acc):
        literal = re.fullmatch(r'"(?:[^"\\\n]|\\.)*"', arg)
        places = [at] if literal else [p + at for p in self._places(bf, text)]
        got = [values(bf.text, place, arg, self._slice_calls(acc)) for place in places]
        return [v for vs in got for v in vs] if places and None not in got else None

    @staticmethod
    @functools.lru_cache(maxsize=4096)
    def _places(bf, text):
        return [m.start() for m in re.finditer(re.escape(text), bf.bare)]

    def _slice_calls(self, acc):
        """Call sites for values() at a b.path: the slice's own when it places them all, else every one."""
        def calls(name, public, text):
            sites = []
            for bf, t in acc:
                found = call_sites([t], name) if re.search(r'\b%s\b' % name, t) else []
                if found is None or found and not self._places(bf, t):
                    return self._calls(name, public, text)
                sites += [(bf.text, place + paren) for place in self._places(bf, t) for _, paren in found]
            return sites or self._calls(name, public, text)
        return calls

    def _bound(self, name):
        if name not in self._binds:
            self._binds[name], pre, needle, bad = Unproven(), name.rstrip("*"), f'"{name}"', False
            holders = [bf for bf in self.build.values() if needle in bf.text]
            computed = [(bf, m) for bf, m in self._computed if (bf in holders if m[2] is None else pre.startswith(m[2])
                        and name.endswith(m[3]) if pre == name else m[2].startswith(pre) or pre.startswith(m[2]))]
            direct = [(bf, m) for bf in holders for m in re.finditer(SITE + needle + r'\s*,', bf.text) if live(bf, m)]
            for sites in (direct, computed):
                files, ok = set(), False
                for bf, m in sites:
                    named = m[1].startswith(".name")
                    start = bf.text.rfind("{", 0, m.start()) if named else m.start() + m[1].index(m[1].strip()[-1])
                    text = bf.text[start + 1 if named else m.end():until(bf.text, start + 1, "")].replace(m[0], " ")
                    found, good = self._resolve(bf, text.split(".module", 1)[-1].lstrip(" ="), m[1][:4] == "addO", name)
                    self._unproven |= {name} if isinstance(found, Unproven) else set()
                    files, ok, bad = files | (found if good else set()), ok or good, bad or not good
                if ok:
                    break
            self._binds[name] = files if ok and not bad else None
        return self._binds[name]

    def _resolve(self, bf, text, generated=False, name=None):
        if not generated and WRITE_ADD.search(blank(text)):
            return (Unproven() if (found := written(self, bf, text)) is None else found), True
        plain = LIT.sub('""', text := bare(text))
        files = {r for lit in LIT.findall(text) for r in [self._path(bf, lit, "zig/src/")] if r}
        if (foreign := foreign_module(bf.text, text)) or files or generated or GENERATED.search(text):
            return (Unproven() if foreign else files), True
        if forward := re.search(r'import_table\.get\(\s*"(\w+)"', text):
            bound = set() if forward[1] == name else self._bound(forward[1])
            return (Unproven if isinstance(bound, Unproven) or forward[1] in self._unproven else set)(bound or ()), bound is not None
        if calls := [k for c in CALL.finditer(plain) if not c[1].strip().endswith("b.") and (k := self._fn_key(bf, c))]:
            return made_by(self, calls), any(self._fn_roots[k][1] for k in calls)
        words = WORD.findall(plain) if re.fullmatch(r'[\w.\s]*(?:\.\?)?\s*', plain) else []
        key = (bf.rel if len(words) == 1 else ".", words[-1]) if words else None
        if key and key not in self._idents:
            self._idents[key] = Unproven(), False
            found = [self._resolve(f, rhs) for f, rhs in self._defs.get(key, [])]
            kind = Unproven if any(isinstance(f, Unproven) for f, _ in found) else set
            self._idents[key] = kind(set().union(set(), *(f for f, _ in found))), any(g for _, g in found)
        return self._idents[key] if key else (set(), False)

    def _fn_key(self, bf, call):
        chain = [part.strip() for part in call[1].split(".") if part.strip()]
        rel = bf.aliases.get(chain[0], "") if len(chain) == 1 else ""
        keys = [bf.fn_alias[call[2]]] if not chain and call[2] in bf.fn_alias else []
        keys += [(rel or bf.rel, call[2])] + ([] if rel else self._fn_keys.get(call[2], []))
        return next((k for k in keys if k in self._fn_roots), None)

    @functools.lru_cache(maxsize=None)
    def _path(self, bf, lit, extra=None):
        found = (self._inside(base, lit) for base in ("", posixpath.dirname(bf.rel), extra) if base is not None)
        return next((r for r in found if r and self.isfile(r)), None) if "/" in lit or "." in lit else None

    def _parse(self, text, here, known=()):
        deps, named, problems = [], set(), set()
        flat = blank(text)
        targets = [m[1] for pat in (IMPORT, EMBED) for m in pat.finditer(text) if m[1] is not None and flat[m.start()] == "@"]
        for m in EMBED.finditer(text):
            if m[1] is None and flat[m.start()] == "@":
                arg = call_args(text, text.index("(", m.start()))[0].strip()
                found, stem = values(text, m.start(), arg, local_calls), re.match(r'"(\w+)"\s*\+\+', arg)
                found = [stem[1] + "*"] if found is None and stem and self._bound(stem[1] + "*") is not None else found
                problems.update([] if found is not None else [f"@embedFile({arg}) has no exact set of targets"])
                targets += found or []
        for lit in sorted({lit for lit in LIT.findall(text) if "/" in lit and PATH.fullmatch(lit)}):
            rel = norm(lit)
            if rel.startswith(("/", "..")):
                problems.update([] if lit.startswith((".", "/")) else [f"{lit} leaves the repository"])
            elif self._escapes(rel):
                problems.add(f"{lit} leaves the repository")
            elif self.isfile(rel):
                deps.append(rel)
            elif self._isdir(rel):
                problems.add(f"reads the directory {rel} at run time")
        for m in LIT.finditer(text):
            files, folders = literal_reads(self, text, m, lambda at, e: values(text, at, e, local_calls))
            deps += files
            problems.update(f"reads the directory {folder} at run time" for folder in folders)
        problems.update(["opens or walks a directory at run time"] if DIR_API.search(flat) else [])
        for target in targets:
            path = self._inside(here, target) if here is not None else None
            if path and (target.endswith("/") and path != "." and self._isdir(path) or self.isfile(path)):
                files, escaped = ([path], False) if self.isfile(path) else files_under(self._real, path)
                deps += files
                problems.update([f"{target} holds a path that leaves the repository"] if escaped else [])
            elif re.fullmatch(r'\w+\*?', target):
                named.update([] if target in BUILTIN else [target])
            elif here is not None and self._escapes(norm(here, target)):
                problems.add(f"{target} leaves the repository")
            elif here is not None or not any(k.endswith("/" + target) for k in known):
                problems.add(f"missing target {target}")
        return deps, named, problems | ({"@cInclude through include paths"} if "@cInclude" in flat else set())

    def _inside(self, here, lit):
        rel = norm(here, lit)
        real = safe_repo_path(self._real, rel) if PATH.fullmatch(lit) else None
        return rel if real and os.path.exists(real) else None

    @functools.lru_cache(maxsize=None)
    def _source(self, rel):
        real = safe_repo_path(self._real, rel)
        if real is None:
            return [], set(), {f"{rel} leaves the repository"}
        if not os.path.isfile(real):
            return [], set(), set()
        raw = Path(real).read_text("utf-8", "replace")
        deps, named, problems = self._parse(code(raw), posixpath.dirname(rel))
        return deps, named, problems | multiline_reads(self, raw)

    def _bit(self, rel):
        return 1 << self._bits.setdefault(rel, len(self._bits))

    def _deps(self, rel):
        if rel not in self._edges:
            deps, named, bad = self._source(rel) if rel.endswith(".zig") and rel not in self.build else ([], (), set())
            bound = {n: self._bound(n) for n in sorted(named)}
            self._issues[rel] = bad | {f'@import("{n}") is unbound' for n, b in bound.items() if b is None or n in self._unproven}
            self._edges[rel] = deps + [f for b in bound.values() for f in sorted(b or ())]
            self._bad |= self._bit(rel) if self._issues[rel] else 0
        return self._edges[rel]

    def _mask(self, start):
        order, seen, old = [] if start in self._masks else [start], {start}, None
        for rel in order:
            order += [d for d in self._deps(rel) if d not in seen and d not in self._masks and not seen.add(d)]
        new = {rel: self._bit(rel) for rel in order}
        while new != old:
            old = dict(new)
            for rel in reversed(order):
                new[rel] = functools.reduce(int.__or__, [new.get(d) or self._masks[d] for d in self._edges[rel]], new[rel])
        self._masks.update(new)
        return self._masks[start]

    def _step_mask(self, name, stack=()):
        st = self.steps[name]
        if st.mask is None and self.build is not None:
            for text in st.generated:
                _, named, problems = self._parse(code(text), None, st.roots | st.assets)
                st.roots |= {f for n in named for f in self._bound(n) or ()}
                problems |= {f'@import("{n}") is unbound' for n in named if self._binds[n] is None or n in self._unproven}
                st.problems |= {f"generated source: {p}" for p in problems}
            found, why = follow_includes(self._real, st.assets)
            st.assets, st.problems = st.assets | found, st.problems | why
            m = functools.reduce(int.__or__, map(self._mask, st.roots), sum(map(self._bit, st.build_files | st.assets)))
            st.problems |= {f"reaches the undiscovered step {dep}" for dep in st.deps if dep not in self.steps}
            for dep in sorted(st.deps - {name} - set(stack) & set(self.steps)):
                m |= self._step_mask(dep, stack + (name,))
                st.problems |= {f"reaches the conservative step {dep}"} if self.problems(dep) else set()
            st.mask, lost = m, st.compilers and not (st.roots or st.generated or st.deps)
            st.problems |= {"compiles Zig, but no source root was resolved"} if lost else set()
        return st.mask

    def problems(self, name):
        """Why a step is conservative: its own build slice, then every problem file in its closure."""
        bad, outside = self._decode(self._step_mask(name) & self._bad), sorted(self._outside_inputs())
        return sorted(self.steps[name].problems) + outside + [f"{r}: {p}" for r in bad for p in sorted(self._issues[r])]

    def _decode(self, m):
        return sorted(f for f, bit in zip(self._bits, bin(m)[:1:-1]) if bit == "1")

    def closure(self, name):
        return frozenset(self._decode(self._step_mask(name)))

    def reaching(self, rel):
        return sorted(n for n in self.steps if self._step_mask(n) & self._bit(rel))

    def fingerprint(self, name):
        """The step's content fingerprint over its closure and every build input; None for a conservative step."""
        files = None if self.problems(name) else self.closure(name) | self.build_inputs() | self._reads
        return files and fingerprint_step(self.root, name, files, self.zig_version, self._digests)

    def _outside_inputs(self):
        self.build_inputs()
        return self._outside

    def build_inputs(self):
        """Files the build runner compiles: zig/build, build.zig and all they import or embed, transitively."""
        if self._inputs is None:
            files, escaped = files_under(self._real, "zig/build")
            found = set(files) | set(self.build) | {p for p in ALWAYS_OPEN if self.isfile(p)}
            self._outside |= {"zig/build holds a path that leaves the repository"} if escaped else set()
            todo = [p for rel, bf in self.build.items() for t in IMPORT.findall(bf.text) + EMBED.findall(bf.text)
                    for p in [t and self._inside(posixpath.dirname(rel), t)] if p and self.isfile(p)]
            for rel, bf in self.build.items():
                for m in re.finditer(r'@embedFile\(\s*("[^"]*"\s*\+\+[^;]*?)\s*\)', bf.text):
                    names, here = values(bf.text, m.start(), m[1], self._calls), posixpath.dirname(rel)
                    prefix = self._inside(here, LIT.match(m[1])[1].rpartition("/")[0] or ".")
                    walked = files_under(self._real, prefix or ".") if names is None else ([], False)
                    todo += [p for n in names or [] for p in [self._inside(here, n)] if p] + walked[0]
                    self._outside |= {f"{rel} embeds a folder that leaves the repository"} if walked[1] else set()
            for rel in todo:
                todo += [] if rel in found or not rel.endswith(".zig") else self._source(rel)[0]
                found.add(rel)
            lits = {lit for bf in self.build.values() if READS.search(bf.text) for lit in LIT.findall(bf.text)}
            # Only repo-relative literals can be cwd reads; ignore host toolchain fallbacks like /opt/rocm/bin.
            for lit in {lit.rstrip("/") for lit in lits if "/" in lit and not lit.startswith("/") and PATH.fullmatch(lit) and ".." not in lit}:
                files, escaped = files_under(self._real, lit)
                self._reads |= set(files) | ({lit} if self.isfile(lit) else set())
                self._outside |= {f"the build reads {lit}, which leaves the repository"} if escaped else set()
            direct = {t for bf in self.build.values() for m in re.finditer(r'(?:Dir\.cwd\(\)|build_root\.handle)\s*\.\s*\w+\s*\(', bf.flat)
                      for a in call_args(bf.text, m.end() - 1) for t in LIT.findall(a) if t.startswith("/") or re.match(r'[A-Za-z]:', t) or ".." in t.split("/")}
            self._outside |= {f"the build reads {lit}, which leaves the repository" for lit in direct}
            self._inputs = frozenset(found)
        return self._inputs

    def select(self, changed):
        """Steps a change can reach; fail open to every step for build, unknown, unmapped or deleted paths."""
        names = sorted(self.steps)
        paths = sorted({p.strip().replace("\\", "/").removeprefix("./") for p in changed if p and p.strip()})
        reason = None if paths else "no changed paths"
        reason = reason or (f"step discovery is incomplete: {self.unnamed[0]}" if self.unnamed else None)
        reason = reason or next((f"{p} changed" for p in paths if p in ALWAYS_OPEN), None)
        reason = reason or next((f"{p} is deleted or missing" for p in paths
                                 if not self.isfile(p) and not ci_scope._is_non_zig_path(p)), None)
        owners = {} if reason else {p: set(self.reaching(p)) for p in paths}
        hits, ignored = set().union(set(), *owners.values()), [p for p in paths if p in owners and not owners[p]]
        reason = reason or next((f"{p} {why}" for p in paths for hit, why in (
            (p.startswith("zig/build/") and p.endswith(".zig") and p not in self.recognized,
             "is a shared build helper or declares no discovered step"),
            (p in self.build_inputs() and p not in self.build, "is compiled or read by the build runner"),
            (any(p in st.assets for st in self.steps.values()), "is a non-Zig input read by a build step"),
            (not owners[p] and not ci_scope._is_non_zig_path(p),
             "is in no discovered host step closure")) if hit), None)
        fail_open = reason is not None
        conservative = None if fail_open else {n for n in names if self.problems(n)}
        selected = names if fail_open else sorted(hits | (conservative if hits else set()))
        reason = reason or (f"{len(hits)} step(s) reach the change" if hits else "only non-Zig paths changed")
        action = "run the selected steps; skipped_cached steps passed with identical inputs"
        action = "run every discovered step; the ledger is not consulted" if fail_open else action
        action = "run the full host suite (zig build test-host) and every host step" if self.unnamed else action
        return {"fail_open": fail_open, "reason": reason, "discovered_count": len(names), "changed": paths,
                "ignored": ignored, "selected": selected, "skipped_unaffected": sorted(set(names) - set(selected)),
                "conservative": None if fail_open else sorted(conservative & set(selected)),
                "unexpanded_step_names": self.unnamed, "discovery_incomplete": bool(self.unnamed),
                "use_full_suite": bool(self.unnamed), "fallback_action": action}

    def plan(self, changed, ledger=None):
        """select() plus fingerprints and the run/skipped_cached ledger split; a fail-open plan hashes nothing."""
        result = self.select(changed)
        if result["fail_open"]:
            result.update(fingerprints={}, run=list(result["selected"]), skipped_cached=[])
            return result
        result["fingerprints"] = {n: self.fingerprint(n) for n in result["selected"]}
        result["run"], result["skipped_cached"] = plan_cached(result["fingerprints"], ledger)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add = parser.add_argument
    add("--root", default=str(Path(__file__).resolve().parents[1]), help="repository root")
    add("--changed", nargs="*", metavar="PATH", help="changed paths instead of a git diff")
    add("--base", help="diff against the merge base with this ref (default origin/main, then main)")
    add("--json", action="store_true", help="print the plan as JSON")
    add("--explain", metavar="STEP", help="print one step's closure and fingerprint")
    add("--ledger", metavar="PATH", help="JSON ledger of passing fingerprints")
    add("--record-pass", nargs="+", metavar="STEP", help="record these steps as passing")
    args = parser.parse_args(argv)
    if args.record_pass and not args.ledger:
        parser.error("--record-pass needs --ledger")
    graph = TestGraph(args.root)
    errors = [f"unknown host step {n}" for n in [args.explain] + (args.record_pass or []) if n and n not in graph.steps]
    errors = errors or [f"{n} is conservative: no fingerprint" for n in args.record_pass or [] if not graph.fingerprint(n)]
    if errors:
        print(f"ERROR: {errors[0]}", file=sys.stderr)
        return 2
    if args.explain:
        lines = [f"step {args.explain}", f"fingerprint {graph.fingerprint(args.explain) or 'none (conservative)'}"]
        lines += [f"conservative: {p}" for p in graph.problems(args.explain)]
        print("\n".join(lines + [f"  {rel}" for rel in sorted(graph.closure(args.explain))]))
    elif args.record_pass:
        record_pass(args.ledger, {n: graph.fingerprint(n) for n in args.record_pass})
        print(f"recorded {len(args.record_pass)} passing step(s) in {args.ledger}")
    else:
        try:
            changed = args.changed if args.changed is not None else ci_scope.changed_paths(Path(args.root), args.base)
        except (OSError, subprocess.CalledProcessError):
            changed = []
        out = graph.plan(changed, args.ledger)
        counts = "; ".join(f"{k.replace('_', ' ')} {len(out[k])}" for k in ("selected", "skipped_unaffected", "skipped_cached"))
        text = [f"fail_open {str(out['fail_open']).lower()}: {out['reason']}", f"discovered {out['discovered_count']}; {counts}"]
        text += [f"discovery incomplete: {out['fallback_action']}"] if out["discovery_incomplete"] else []
        print(json.dumps(out, indent=1, sort_keys=True) if args.json else "\n".join(text + [f"run {n}" for n in out["run"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
