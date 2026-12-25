#!/usr/bin/env python3
"""Static gate catching unqualified Metal reference types that break MSL 3.1/3.2 compilation."""
import argparse
from pathlib import Path
import re
import sys
from typing import NamedTuple

ADDR_SPACES = frozenset({
    "thread", "device", "constant", "threadgroup", "threadgroup_imageblock", "ray_data", "object_data",
})
CONTROL_KW = frozenset({
    "if", "else", "for", "while", "switch", "return", "sizeof", "alignof", "decltype",
    "static_assert", "catch", "co_return", "delete", "new",
})
FN_PREFIX_KW = frozenset({
    "inline", "static", "kernel", "vertex", "fragment", "visible", "extern", "constexpr",
    "virtual", "friend", "template", "void", "bool", "auto", "const", "volatile", "unsigned", "signed",
    "short", "long", "half", "bfloat", "float", "double", "int", "uint", "char", "uchar", "ulong",
})
POST_PARAM_KW = frozenset({"const", "volatile", "noexcept", "override", "final", "mutable", "constexpr"})
COMMENTS_STR = re.compile(r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\\n])*'", re.S)
TOKEN_RE = re.compile(r"[A-Za-z_]\w*|(?:\d[\w.']*)|&&|&=|::|->|<=|>=|==|!=|\[\[|\]\]|\S")
IDENT_RE = re.compile(r"^[A-Za-z_]\w*$")
ADDR_WORD_RE = re.compile(r"\b(?:thread|device|constant|threadgroup|threadgroup_imageblock|ray_data|object_data)\b")


class Finding(NamedTuple):
    path: str
    line: int
    kind: str
    snippet: str

    def format(self):
        return (
            f"{self.path}:{self.line}: Metal 3.1/3.2 requires explicit address space qualifier "
            f"on {self.kind} ({self.snippet})"
        )


def _blank_keep_nl(match):
    raw = match.group(0)
    return "\n".join(" " * len(part) for part in raw.split("\n")) if "\n" in raw else " " * len(raw)


def _strip_comments_and_pp(text):
    """Blank comments, string/char literals, and preprocessor lines without shifting line numbers."""
    clean = COMMENTS_STR.sub(_blank_keep_nl, text)
    if "#" not in clean:
        return clean
    out, cont = [], False
    for line in clean.splitlines(keepends=True):
        if cont or line.lstrip(" \t").startswith("#"):
            nl = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
            body = line[:-len(nl)] if nl else line
            cont = body.rstrip(" \t").endswith("\\")
            out.append(" " * len(body) + nl)
        else:
            out.append(line)
    return "".join(out)


def _skip_ws(code, idx, step=1):
    n = len(code)
    while 0 <= idx < n and code[idx] in " \t\r\n":
        idx += step
    return idx


def _needs_full_parse(code):
    """Fast sound screen: skip files where every standalone ampersand is clearly qualified or bitwise."""
    pos, n = 0, len(code)
    while (pos := code.find("&", pos)) >= 0:
        if pos + 1 < n and code[pos + 1] in "&=":
            pos += 2
            continue
        if pos > 0 and code[pos - 1] == "&":
            pos += 1
            continue
        p, q = _skip_ws(code, pos - 1, -1), _skip_ws(code, pos + 1, 1)
        if p < 0 or not (code[p].isalnum() or code[p] in "_>)*(") or q >= n or not (code[q].isalpha() or code[q] in "_,)=[{;"):
            pos += 1
            continue
        r = q
        if code[q].isalpha() or code[q] == "_":
            r = q + 1
            while r < n and (code[r].isalnum() or code[r] == "_"):
                r += 1
            r = _skip_ws(code, r, 1)
            if r < n and code[r] not in ",)=;{:[<(":
                pos += 1
                continue
        if code[p] == "(":
            s = _skip_ws(code, r + 1, 1) if r < n and code[r] == ")" else n
            if s >= n or code[s] not in "[=,{;)":
                pos += 1
                continue
        elif r < n and code[r] == ")":
            s = _skip_ws(code, r + 1, 1)
            if s < n and not (code[s].isalpha() or code[s] in "{;:[_" or code[s:s + 2] == "->"):
                pos += 1
                continue
        lim_end = p if code[p] == "(" else pos
        lim = max(code.rfind(c, 0, lim_end) for c in (",", ";", "{", "}", "(", ":") + ((")",) if code[p] != ")" else ()))
        head = code[lim + 1:lim_end].split("<", 1)[0].split("(", 1)[0]
        parts = head.split()
        if (")" not in head and ADDR_WORD_RE.search(head)) or (parts and parts[0] == "return"):
            pos += 1
            continue
        return True
    return False


def _match_delims(toks, opener, closer):
    stack, pairs = [], {}
    for idx, (tok, _) in enumerate(toks):
        if tok == opener:
            stack.append(idx)
        elif tok == closer and stack:
            pairs[stack.pop()] = idx
    return pairs


def _brace_depths(toks):
    """Compute nesting depth of non-struct/namespace braces (0 = file/struct/namespace scope)."""
    depths, scope_stack, fn_depth = [0] * len(toks), [], 0
    for idx, (tok, _) in enumerate(toks):
        depths[idx] = fn_depth
        if tok == "{":
            k, is_decl = idx - 1, False
            while k >= 0 and toks[k][0] not in (";", "{", "}", ")"):
                if toks[k][0] in ("struct", "class", "union", "namespace", "enum"):
                    is_decl = True
                    break
                k -= 1
            scope_stack.append(is_decl)
            fn_depth += not is_decl
        elif tok == "}" and scope_stack and not scope_stack.pop():
            fn_depth = max(0, fn_depth - 1)
    return depths


def _skip_post_params(toks, idx, sq_pairs, p_pairs):
    """Advance past post-parameter qualifiers, attributes, and trailing return types."""
    n, trailing = len(toks), None
    while idx < n:
        tok = toks[idx][0]
        if tok in POST_PARAM_KW:
            idx += 1
        elif tok == "[[" and idx in sq_pairs:
            idx = sq_pairs[idx] + 1
        elif tok == "__attribute__" and idx + 1 < n and (idx + 1) in p_pairs:
            idx = p_pairs[idx + 1] + 1
        elif tok == "->":
            start, idx, angle = idx + 1, idx + 1, 0
            while idx < n and not (angle == 0 and toks[idx][0] in ("{", ";")):
                angle += (toks[idx][0] == "<") - (toks[idx][0] == ">" and angle > 0)
                idx += 1
            trailing = (start, idx)
        elif tok == ":":
            idx, dp, da = idx + 1, 0, 0
            while idx < n and not (dp == 0 and da == 0 and toks[idx][0] in ("{", ";")):
                dp += (toks[idx][0] == "(") - (toks[idx][0] == ")" and dp > 0)
                da += (toks[idx][0] == "<") - (toks[idx][0] == ">" and da > 0)
                idx += 1
        else:
            break
    return idx, trailing


def _valid_type_prefix(slice_toks):
    """Validate that slice_toks is a pure C++/MSL type specifier prefix and return top-level words."""
    if not slice_toks:
        return None
    words, angle, paren = [], 0, 0
    for idx, (w, _) in enumerate(slice_toks):
        if w == "<":
            angle += 1
        elif w == ">":
            if angle == 0:
                return None
            angle -= 1
        elif w == "(":
            if (paren == 0 and idx > 0 and slice_toks[idx - 1][0] == "decltype") or paren > 0:
                paren += 1
            else:
                return None
        elif w == ")":
            if paren == 0:
                return None
            paren -= 1
        elif angle == 0 and paren == 0 and w not in ("::", "*"):
            if IDENT_RE.match(w) and w not in CONTROL_KW - {"decltype"}:
                words.append(w)
            else:
                return None
    return words if (angle == 0 and paren == 0 and words) else None


def _split_params(toks, start, end):
    """Split a parameter list token range at top-level commas."""
    parts, cur, dp, db, da = [], [], 0, 0, 0
    for idx in range(start, end):
        tok = toks[idx][0]
        dp += (tok == "(") - (tok == ")" and dp > 0)
        db += (tok in ("[", "[[")) - (tok in ("]", "]]") and db > 0)
        da += (tok == "<") - (tok == ">" and da > 0)
        if tok == "," and dp == 0 and db == 0 and da == 0:
            parts.append(cur)
            cur = []
        else:
            cur.append(toks[idx])
    return parts + ([cur] if cur else [])


def _is_arr_ref(toks, idx, limit):
    return (idx + 3 < limit and toks[idx][0] == "(" and toks[idx + 1][0] == "&"
            and IDENT_RE.match(toks[idx + 2][0]) and toks[idx + 3][0] == ")")


def _check_param(param, path, code, kind):
    """Return a Finding if param is a reference type lacking an explicit Metal address space."""
    cleaned, i, n, dp, da = [], 0, len(param), 0, 0
    while i < n:
        tok = param[i][0]
        if tok == "[[":
            while i < n and param[i][0] != "]]":
                i += 1
            i += 1
            continue
        dp += (tok == "(") - (tok == ")" and dp > 0)
        da += (tok == "<") - (tok == ">" and da > 0)
        if tok == "=" and dp == 0 and da == 0:
            break
        cleaned.append(param[i])
        i += 1
    dp = da = 0
    amp_idx, is_arr = None, False
    for idx, (tok, _) in enumerate(cleaned):
        if tok == "(":
            if dp == 0 and da == 0 and _is_arr_ref(cleaned, idx, len(cleaned)):
                amp_idx, is_arr = idx + 1, True
                break
            dp += 1
        elif tok == ")":
            dp = max(0, dp - 1)
        elif tok == "<":
            da += 1
        elif tok == ">":
            da = max(0, da - 1)
        elif tok == "&" and dp == 0 and da == 0:
            amp_idx = idx
            break
    if amp_idx is None:
        return None
    words = _valid_type_prefix(cleaned[:amp_idx - 1 if is_arr else amp_idx])
    if words is None or any(w in ADDR_SPACES for w in words):
        return None
    tail = cleaned[amp_idx + 1:]
    if not is_arr and (len(tail) > 1 or (len(tail) == 1 and not IDENT_RE.match(tail[0][0]))):
        return None
    return Finding(path, code.count("\n", 0, cleaned[amp_idx][1]) + 1, kind, " ".join(t for t, _ in cleaned))


def _is_fn_param_list(toks, depths, open_i, close_i, sq_pairs, p_pairs):
    """Identify whether toks[open_i:close_i+1] is a function, operator, or lambda parameter list."""
    if open_i == 0 or toks[open_i - 1][0] in CONTROL_KW:
        return None, None
    prev = toks[open_i - 1][0]
    after, trailing = _skip_post_params(toks, close_i + 1, sq_pairs, p_pairs)
    next_tok = toks[after][0] if after < len(toks) else ""
    if prev == "]" and next_tok == "{":
        return "lambda parameter", trailing
    is_op = (open_i >= 2 and toks[open_i - 2][0] == "operator") or (
        open_i >= 3 and toks[open_i - 3][0] == "operator" and prev in ("]", ")", "=", "+", "-", "<", ">", "|", "&"))
    if next_tok == "{" and (IDENT_RE.match(prev) or prev == ">" or is_op):
        return "reference parameter", trailing
    if next_tok == ";" and depths[open_i] == 0 and open_i >= 2 and (IDENT_RE.match(prev) or is_op):
        before = toks[open_i - 2][0]
        if before in FN_PREFIX_KW or before in ADDR_SPACES or before in (">", "*", "&") or IDENT_RE.match(before):
            return "reference parameter", trailing
    return None, None


def _check_return_ref(toks, open_i, path, code):
    """Check whether a function return type right before its name is an unqualified reference."""
    name_i = open_i - 1
    if name_i >= 1 and toks[name_i - 1][0] == "operator":
        name_i -= 1
    elif name_i >= 2 and toks[name_i - 2][0] == "operator" and toks[name_i][0] in ("]", ")", "=", "+", "-", "<", ">", "|", "&"):
        name_i -= 2
    elif toks[name_i][0] == ">":
        angle, name_i = 1, name_i - 1
        while name_i >= 0 and angle > 0:
            angle += (toks[name_i][0] == ">") - (toks[name_i][0] == "<")
            name_i -= 1
    while name_i >= 2 and toks[name_i - 1][0] == "::":
        name_i -= 2
    amp_i = name_i - 1
    if amp_i <= 0 or toks[amp_i][0] != "&":
        return None
    start, angle, paren = amp_i - 1, 0, 0
    while start >= 0:
        w = toks[start][0]
        if w == ">":
            angle += 1
        elif w == "<":
            if angle == 0:
                break
            angle -= 1
            if angle == 0 and start > 0 and toks[start - 1][0] == "template":
                start += 1
                break
        elif w == ")":
            paren += 1
        elif w == "(":
            if paren == 0:
                break
            paren -= 1
        elif angle == 0 and paren == 0 and w in (";", "{", "}", ":", "]]"):
            start += 1
            break
        start -= 1
    start = max(0, start)
    while start < amp_i and toks[start][0] == "template":
        start += 1
        if start < amp_i and toks[start][0] == "<":
            angle, start = 1, start + 1
            while start < amp_i and angle > 0:
                angle += (toks[start][0] == "<") - (toks[start][0] == ">")
                start += 1
    words = _valid_type_prefix(toks[start:amp_i])
    if words is None or any(w in ADDR_SPACES for w in words):
        return None
    return Finding(path, code.count("\n", 0, toks[amp_i][1]) + 1, "return reference",
                   " ".join(t for t, _ in toks[start:amp_i + 1]))


def _scan_local_refs(toks, depths, p_pairs, path, code, param_ranges):
    """Detect unqualified local, range-for, structured-binding, or member reference declarations."""
    findings, in_params, n = [], [False] * len(toks), len(toks)
    close_to_open = {hi: lo for lo, hi in p_pairs.items()}
    for lo, hi in param_ranges:
        in_params[lo:hi + 1] = [True] * (hi - lo + 1)
    for i in range(n):
        tok_i = toks[i][0]
        is_for = i > 0 and tok_i == "(" and toks[i - 1][0] == "for"
        is_ctrl_close = (tok_i == ")" and i in close_to_open and close_to_open[i] > 0
                         and toks[close_to_open[i] - 1][0] in ("if", "while", "for"))
        if i > 0 and tok_i not in (";", "{", "}", "else") and not is_for and not is_ctrl_close:
            continue
        stmt = i + 1 if (i > 0 or tok_i in (";", "{", "}")) else 0
        if stmt >= n or in_params[stmt] or toks[stmt][0] in CONTROL_KW or not IDENT_RE.match(toks[stmt][0]):
            continue
        j, angle, paren, amp_idx, is_arr = stmt, 0, 0, None, False
        while j < n:
            w = toks[j][0]
            if w == "<":
                angle += 1
            elif w == ">":
                if angle == 0:
                    break
                angle -= 1
            elif w == "(":
                if paren == 0 and angle == 0 and _is_arr_ref(toks, j, n):
                    amp_idx, is_arr = j + 1, True
                    break
                if (paren == 0 and j > stmt and toks[j - 1][0] == "decltype") or paren > 0:
                    paren += 1
                else:
                    break
            elif w == ")":
                if paren == 0:
                    break
                paren -= 1
            elif angle == 0 and paren == 0 and w in ("&", ";", "{", "}", "="):
                amp_idx = j if w == "&" else None
                break
            j += 1
        if amp_idx is None:
            continue
        if is_arr:
            k = amp_idx + 3
            while k < n and toks[k][0] == "[":
                while k < n and toks[k][0] != "]":
                    k += 1
                k += 1
            if k >= n or (toks[k][0] not in ("=", "{") and not (toks[k][0] == ";" and depths[stmt] == 0)):
                continue
            type_end, snip_end = amp_idx - 1, k
        elif amp_idx + 1 < n and toks[amp_idx + 1][0] == "[":
            k = amp_idx + 2
            while k < n and toks[k][0] != "]":
                k += 1
            if k + 1 >= n or toks[k + 1][0] != "=":
                continue
            type_end, snip_end = amp_idx, k + 1
        else:
            if amp_idx + 2 >= n or not IDENT_RE.match(toks[amp_idx + 1][0]):
                continue
            nxt = toks[amp_idx + 2][0]
            if (nxt not in ("=", "{", ":") and not (nxt == ";" and depths[stmt] == 0)) or (nxt == ":" and not is_for):
                continue
            type_end, snip_end = amp_idx, amp_idx + 2
        words = _valid_type_prefix(toks[stmt:type_end])
        if words is None or any(w in ADDR_SPACES for w in words):
            continue
        findings.append(Finding(path, code.count("\n", 0, toks[amp_idx][1]) + 1, "local reference",
                                " ".join(t for t, _ in toks[stmt:snip_end])))
    return findings


def check_source(text, path="<memory>"):
    """Scan a single Metal source text for unqualified reference parameters, returns, and locals."""
    if "&" not in text:
        return []
    code = _strip_comments_and_pp(text)
    if not _needs_full_parse(code):
        return []
    toks = [(m.group(0), m.start()) for m in TOKEN_RE.finditer(code)]
    p_pairs, sq_pairs, depths = _match_delims(toks, "(", ")"), _match_delims(toks, "[[", "]]"), _brace_depths(toks)
    findings, param_ranges = [], []
    for open_i, close_i in sorted(p_pairs.items()):
        kind, trailing = _is_fn_param_list(toks, depths, open_i, close_i, sq_pairs, p_pairs)
        if kind is None:
            continue
        param_ranges.append((open_i, close_i))
        for param in _split_params(toks, open_i + 1, close_i):
            hit = _check_param(param, path, code, kind)
            if hit is not None:
                findings.append(hit)
        if kind == "reference parameter":
            ret_hit = _check_return_ref(toks, open_i, path, code)
            if ret_hit is not None:
                findings.append(ret_hit)
        if trailing is not None:
            tr_hit = _check_param(toks[trailing[0]:trailing[1]], path, code, "return reference")
            if tr_hit is not None:
                findings.append(tr_hit)
    findings.extend(_scan_local_refs(toks, depths, p_pairs, path, code, param_ranges))
    findings.sort(key=lambda f: (f.line, f.snippet))
    return findings


def check_changes(current, changes):
    """Check all touched or added .metal files in a PR and return pr_check ERROR tuples."""
    found = []
    for name in sorted(changes):
        if Path(name).suffix != ".metal" or name not in current:
            continue
        for hit in check_source(current[name], name):
            found.append(("ERROR", hit.format()))
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Files or directories to scan (defaults to repo .metal files)")
    args = parser.parse_args(argv)
    targets = [Path(p) for p in args.paths] if args.paths else [Path(".")]
    files = [p for t in targets for p in ([t] if t.is_file() else sorted(t.rglob("*.metal")))]
    hits = [h for p in files for h in check_source(p.read_text(encoding="utf-8", errors="replace"), p.as_posix())]
    for hit in hits:
        print("ERROR: " + hit.format())
    print(f"metal_msl3_check: {len(hits)} finding(s) in {len(files)} .metal file(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
