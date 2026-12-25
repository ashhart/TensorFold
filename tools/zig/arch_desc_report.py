"""Check the ArchDesc kernel table against the tree, and count the kernel lines its five families could delete."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

from kernel_twins import KEY, ROOT, SUFFIXES, Tree, classes, definitions, flat, includes, lines, owner, twins

HERE = "zig/src/core/arch_desc/"
WORD = re.compile(r"[A-Za-z_]\w*")
SPACED = bytes(b if chr(b).isalnum() and b < 128 or b == 95 else 32 for b in range(256))
ENTRY = {"kernel", "__global__", "host_name", "extern", "vertex", "fragment"}
INNER = {"static", "inline", "template", "constexpr", "__device__", "__forceinline__", "METAL_FUNC"}
CONTROL = re.compile(r"(?:^|_)(?:bad|control|planted|wrong)(?:_|\Z)")
ZIG = re.compile(r'\s+|//[^\n]*|,|(?P<open>&?\.\{)|(?P<close>\})|\.(?P<key>\w+)\s*=>?|\.(?P<tag>\w+)|"(?P<str>[^"]*)"|'
                 r"(?P<num>\d+(?:\.\d+)?(?:e-?\d+)?)|(?P<name>[A-Za-z_][\w.]*)")


@dataclass(frozen=True)
class Row:
    """One kernel of the table: a family's text for a step on a backend."""
    op: str
    backend: str
    family: str
    path: str
    names: tuple
    form: str


def literal(text):
    """A Zig struct literal as dictionaries, lists, numbers and names."""
    stack, key = [([], {}, None)], None
    for m in ZIG.finditer(text):
        kind = m.lastgroup
        if kind is None:
            continue
        if kind == "key":
            key = m["key"]
            continue
        if kind == "open":
            stack.append(([], {}, key))
            key = None
            continue
        if kind == "close":
            items, fields, key = stack.pop()
            value = fields or items
        else:
            value = float(m["num"]) if kind == "num" else m[kind]
        if key:
            stack[-1][1][key] = value
        else:
            stack[-1][0].append(value)
        key = None
    return stack[0][0][0]


def table(root):
    """Every kernel the switch in table.zig names, with its form spelled out."""
    forms = (root / HERE / "forms.zig").read_text()
    sums = dict(re.findall(r"^const (\w+): Sum = (.*);$", forms, re.M))
    spelled = {"own": "own"}
    for name, value in re.findall(r"^pub const (\w+): Form = (.*);$", forms, re.M):
        spelled["forms." + name] = WORD.sub(lambda m: sums.get(m[0], m[0]), value)
    text = (root / HERE / "table.zig").read_text()
    body = text[text.index("switch (op) {") + 13:text.rindex("};")]
    out = []
    for op, sides in literal(".{" + body + "}").items():
        for backend, kernels in sides.items():
            for k in kernels:
                path = k["file"] if k["file"].startswith("zig/") else f"zig/kernels/{backend}/{k['file']}"
                out.append(Row(op, backend, k["of"], path, tuple(k["names"]), spelled[k.get("form", "own")]))
    return out


def families(root):
    """The descriptors in families.zig by name; own() gives every step its family's bits."""
    text = re.sub(r"own\(\.\w+, (&\.\{[^()]*?\})\)", r"\1", (root / HERE / "families.zig").read_text())
    return {name: literal(body) for name, body in re.findall(r"^pub const (\w+): ArchDesc = (\.\{.*?^\});$", text, re.M | re.S)}


def problems(root, rows, known):
    """What the compiler would refuse, and what it can't see: a file or function in the table but not there."""
    out, listed = [], Counter((r.backend, r.op, r.family) for r in rows)
    out += [f"{b}: {op} lists {f} {n} times" for (b, op, f), n in listed.items() if n > 1]
    there = {}
    for path in sorted({r.path for r in rows}):
        found = definitions(path, (root / path).read_text())[0] if (root / path).is_file() else ()
        there[path] = {d.name for d in found if d.kind in ("fn", "macro")}
    for r in rows:
        out += [f"{r.path}: no function {n}" for n in r.names if n not in there[r.path]]
        if r.backend not in known[r.family]["backends"] or r.op not in known[r.family]["needs"]:
            out.append(f"{r.family}: a {r.backend} kernel for {r.op}, which it doesn't ask for")
    for family, d in known.items():
        gaps = {(g["on"], g["op"]) for g in d.get("gaps", ())}
        for backend in d["backends"]:
            for op in d["needs"]:
                if ((backend, op, family) in listed) == ((backend, op) in gaps):
                    out.append(f"{family}: {op} on {backend} needs a kernel or a gap, and only one of them")
    return out


def mentions(root, tree, names):
    """The names another file says without defining them: another family's kernels, or host code that cuts text."""
    names, said = {n.encode() for n in names}, set()
    for top, suffixes in (("zig/kernels", tuple(SUFFIXES["metal"] + SUFFIXES["cuda"])), ("zig", (".zig",)), ("tools", (".py",))):
        for p in (root / top).rglob("*"):
            path = p.relative_to(root).as_posix()
            if p.suffix not in suffixes or path in tree.defs:
                continue
            raw = p.read_bytes()
            here = names.intersection(raw.translate(SPACED).split()) - said
            if here and p.suffix in SUFFIXES["metal"] + SUFFIXES["cuda"]:
                here -= {d.name.encode() for d in definitions(path, raw.decode())[0] if d.kind == "fn"}
            said |= here
    return {n.decode() for n in said}


def unused(tree, said):
    """Helpers no kernel reaches: nothing live in sight of them uses the name, and no other file says it."""
    live, todo, helpers, seen = set(), [], [], set()
    for path, defs in tree.defs.items():
        inside = {n for d in defs for n in d.lines()}
        for t in tree.tokens.get(path, ()):
            if t[2] not in inside:
                todo += [(path, w) for w in ([x[1] for x in t[1]] if t[0] == "dir" else [t[1]])]
    for d in tree.all():
        words = {w for _, w in flat(d)}
        if d.kind == "fn" and owner(d.file) and words & INNER and not words & ENTRY and d.name not in said:
            helpers.append(d)
        else:
            live.add(d)
            todo += [(d.file, w) for w in words]
    while todo:
        path, name = todo.pop()
        if name in KEY or (path, name) in seen:
            continue
        seen.add((path, name))
        for d in tree.lookup(path, name)[0]:
            if d not in live:
                live.add(d)
                todo += [(d.file, w) for _, w in flat(d)]
    return [d for d in helpers if d not in live]


def alike(tree, rows, gone):
    """Kernels whose table form is the same: (form, the definitions to keep, the family copies to drop)."""
    groups, out = defaultdict(dict), []
    for r in rows:
        if r.form != "own":
            found = [d for d in tree.defs[r.path] if d.kind == "fn" and d.name in r.names]
            groups[r.form][r.path, r.names] = found
    for form, texts in sorted(groups.items()):
        order = sorted(texts.values(), reverse=True, key=lambda ds: (
            not owner(ds[0].file), not gone.intersection(ds), sum(len(d.lines()) for d in ds)))
        drop = [d for ds in order[1:] for d in ds if owner(d.file)]
        if drop:
            out.append((form, order[0], drop))
    return out


def count(root, backend, rows):
    """The deletable lines of one backend by reason, and the union of those that keep every bit."""
    tree = Tree(root, backend, sorted({r.path for r in rows if r.backend == backend}))
    dead = set(unused(tree, mentions(root, tree, {d.name for d in unused(tree, set())})))
    same = twins(tree, classes(tree, False), dead)
    copies = {d for _, drop in same for d in drop}
    used = [(keep, [d for d in drop if d not in dead]) for keep, drop in same]
    near = {d for _, drop in twins(tree, classes(tree, True), dead) for d in drop if not CONTROL.search(d.name)} - copies - dead
    forms = alike(tree, [r for r in rows if r.backend == backend], copies)
    held = [d for _, _, drop in forms for d in drop]
    exact = lines(tree, dead) | lines(tree, copies)
    whole = exact | lines(tree, held)
    return {
        "lines": sum(len((root / p).read_text().splitlines()) for p in tree.defs if owner(p)),
        "unread": sorted(tree.skipped),
        "unused": {"functions": len(dead), "lines": len(lines(tree, dead))},
        "equal": {"copies": len(copies), "lines": len(lines(tree, copies)), "includes": len(includes(tree, [u for u in used if u[1]]))},
        "exact": {"lines": len(exact), "families": dict(Counter(owner(p) for p, _ in exact))},
        "forms": [{"form": f, "keep": [f"{d.file}:{d.name}" for d in keep], "drop": [f"{d.file}:{d.name}" for d in drop],
                   "lines": len(lines(tree, drop))} for f, keep, drop in forms],
        "with forms": {"lines": len(whole), "families": dict(Counter(owner(p) for p, _ in whole))},
        "with parameters": {"copies": len(near), "lines": len(lines(tree, near) - whole) - len(near)},
    }


def show(backend, c):
    """One backend's counts as text."""
    print(f"{backend}: {c['lines']} kernel lines in the five families")
    print(f"  never called     {c['unused']['lines']:5} lines in {c['unused']['functions']} functions")
    print(f"  proved equal     {c['equal']['lines']:5} lines in {c['equal']['copies']} copies, for {c['equal']['includes']} includes")
    print(f"  both             {c['exact']['lines']:5} lines: " + shares(c["exact"]["families"]))
    print(f"  with same forms  {c['with forms']['lines']:5} lines: " + shares(c["with forms"]["families"]))
    for f in c["forms"]:
        print(f"    {f['lines']:4} lines  keep {', '.join(f['keep'])}")
        print("                drop " + ", ".join(f["drop"]))
    print(f"  with parameters  {c['with parameters']['lines']:5} more lines in {c['with parameters']['copies']} copies")


def shares(split):
    """Lines per family, largest first."""
    return ", ".join(f"{f} {n}" for f, n in sorted(split.items(), key=lambda x: -x[1]))


def main(argv=None):
    """Exit 1 when the table names something the tree doesn't have, or a step has no kernel and no reason."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--backend", choices=("metal", "cuda"), action="append", help="count this backend only")
    parser.add_argument("--check", action="store_true", help="check the table without counting")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    rows, known = table(args.root), families(args.root)
    wrong = problems(args.root, rows, known)
    counts = {b: count(args.root, b, rows) for b in args.backend or ("metal", "cuda") if not (args.check or wrong)}
    if args.json:
        print(json.dumps({"problems": wrong, "backends": counts}, indent=2))
    else:
        for backend, c in counts.items():
            show(backend, c)
        print("\n".join(wrong) or f"table: {len(rows)} kernels, every file and function found")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
