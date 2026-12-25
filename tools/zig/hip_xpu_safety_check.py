#!/usr/bin/env python3
"""Static guard for HIP and XPU kernels against device-0 hardcodes, static caches, int32 wraps, and lossy math."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
ALLOW = Path(__file__).with_name("hip_xpu_safety_allowlist.json")
COMMENTS_STR = re.compile(r"/\*[\s\S]*?\*/|//[^\n]*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\\n])*'")
DEV0_HINTS = ("hipDevice", "hipGetDevice", "hipSetDevice")
DEV0_HIP_RE = re.compile(
    r"\b(?:hipDeviceGetAttribute|hipGetDeviceProperties(?:R\d+)?|hipDeviceGetPCIBusId|hipDeviceGet)\s*\([^;)]*,\s*0\s*\)"
    r"|\bhipSetDevice\s*\(\s*0\s*\)"
)
ZIG_DEV0_BYTES = (b"hipDeviceGet", b"hipGetDeviceProperties", b"hipSetDevice")
ZIG_FASTMATH_BYTES = (b"-cl-", b"-ffast", b"fast_math")
FASTMATH_FLAG_RE = re.compile(
    r"(?<![\w-])(?:-cl-(?:fast-relaxed-mat[h]|unsafe-math-optimization[s]|finite-math-onl[y]"
    r"|denorms-are-zer[o]|no-signed-zero[s])|-ffast[-]math|--?use[_-]fast[_-]math)(?![\w-])"
)
SETUP_HINTS = ("hipFuncSetAttribute", "hipDeviceGetAttribute", "hipGetDeviceProperties")
STATIC_BOOL_RE = re.compile(r"\bstatic\s+(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*(?:=|\{)")
STATIC_SCALAR_RE = re.compile(
    r"\bstatic\s+(?:const\s+)?(?:unsigned\s+int|unsigned|size_t|uint32_t|int32_t|hipDeviceProp_t|int)\s+"
    r"([A-Za-z_]\w*)\s*(?:=|;|\{)"
)
HIP_DEV_SETUP_RE = re.compile(r"\b(?:hipFuncSetAttribute|hipDeviceGetAttribute|hipGetDeviceProperties(?:R\d+)?)\s*\(")
CL_LOSSY_RE = re.compile(
    r"\b(?:native_(?:exp|exp2|exp10|divide|recip|rsqrt|sqrt|log|log2|log10|powr|sin|cos|tan)"
    r"|half_(?:divide|exp|exp2|rsqrt|sqrt|recip|log|sin|cos))\s*\("
)
HIP_LOSSY_RE = re.compile(
    r"\b(?:__(?:expf|fdividef|logf|powf)"
    r"|__builtin_amdgcn_(?:rcp|rsq|exp2|log|sqrt|sin|cos|fdiv_fast)\w*|__ocml_native_\w+)\s*\("
)
TYPE64_RE = re.compile(r"\b(?:size_t|ptrdiff_t|int64_t|uint64_t|intptr_t|uintptr_t|long|ulong|int64|uint64|TF_INDEX)\b")
LIT64_RE = re.compile(r"\d+(?:LL|ULL|ll|ull|L|UL)\b")
FN_START_RE = re.compile(
    r"(?:__global__|__device__|__kernel|\bkernel\s+(?:void|__attribute__)|\bKERNEL(?:_WG)?\s*\([^)]*\)|\bK(?:16|32|8)\s+void)[^{;]*\{",
    re.S,
)
PTR_PARAM_RE = re.compile(r"\*\s*(?:__restrict__|restrict\s*)?([A-Za-z_]\w*)")
CL_GLOBAL_PTR_RE = re.compile(r"\b(?:__global|global)\b[^,)]*\*\s*(?:restrict\s+|__restrict__\s+)?([A-Za-z_]\w*)")
SMALL_LOOP_RE = re.compile(
    r"\bfor\s*\(\s*(?:unsigned\s+int\s+|unsigned\s+|uint32_t\s+|uint\s+|int\s+)?([A-Za-z_]\w*)\s*=\s*\d+\w*\s*;\s*"
    r"\1\s*<=?\s*(\d+|[A-Za-z_]\w*)"
)
SMALL_BOUNDS = frozenset({
    "BM", "BN", "BK", "R8", "RM", "RB", "S", "TAPS", "TOPK", "M", "D", "NW", "NR", "NH", "NK", "NV",
    "G", "C", "H", "P", "E", "W", "Q", "KT", "K", "HEADS", "WARPS", "SLOTS", "NS", "Bc", "Br", "NB",
})
DEFINE_NUM_RE = re.compile(r"^\s*#define\s+([A-Za-z_]\w*)\s+(\d+)[uU]?\b", re.M)
MUL_RE = re.compile(r"\b([A-Za-z_]\w*(?:\.[xyz])?)\s*\*\s*([A-Za-z_]\w*|\d+)\b")
PAREN_MUL_RE = re.compile(r"\(([^()]+)\)\s*\*\s*([A-Za-z_]\w*|\d+)\b")
IDENT_RE = re.compile(r"[A-Za-z_]\w*")
SEQ_VARS = frozenset({
    "pos", "tok", "token", "tokens", "row", "rows", "r", "item", "slot", "page", "seq", "kv_pos", "k_pos", "q_pos",
    "t", "m", "begin", "idx", "p", "key", "blockIdx.x", "blockIdx.y", "blockIdx.z", "gid", "group", "wg",
    "row0", "r0", "t0", "pos0", "k0", "b", "batch", "at", "base", "qrow", "krow", "srow", "dst_row", "src_row",
})
STRIDE_EXACT = frozenset({
    "kv_len", "seq_len", "cols", "width", "out_stride", "in_stride", "k_stride", "v_stride", "q_stride",
    "row_stride", "tok_stride", "kv_stride", "ld", "ldi", "ldq", "ldo", "ldk", "ldv", "ks", "vs", "qs",
    "D", "K", "N", "H", "HD", "DK", "DV", "DQ", "QH", "KH", "KVH", "NQ", "NK", "NV", "NH", "NKV", "nkv", "nq", "nh",
})
STRIDE_PREFIXES = ("stride", "dim", "hidden", "vocab", "max_seq", "cap", "ld_", "row_", "kv_", "seq_", "n_kv", "n_head")
TYPE_WORDS = (
    "unsigned long long", "long long", "unsigned long", "unsigned int",
    "size_t", "ptrdiff_t", "int64_t", "uint64_t", "int32_t", "uint32_t",
    "ulong", "uint", "unsigned", "long", "int", "short",
)
TYPE_HEAD_RE = re.compile(
    r"^\s*(?:const\s+|constexpr\s+|__global\s+|global\s+|__local\s+|local\s+|__constant\s+|constant\s+)*"
    r"(" + "|".join(re.escape(t) for t in TYPE_WORDS) + r")\b(.*)$"
)
SKIP_ZIG_PARTS = ("_test.zig", "_tests.zig", "mock", "inkling2_xpu")
SKIP_XPU_DIRS = ("inkling2",)


class Finding(NamedTuple):
    path: str
    line: int
    kind: str
    fingerprint: str
    snippet: str

    def key(self):
        return self.path, self.kind, self.fingerprint


def _blank_keep_nl(match):
    return "\n" * match.group(0).count("\n")


def _strip(text):
    return COMMENTS_STR.sub(_blank_keep_nl, text)


def _fp(kind, text):
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(f"{kind}:{norm}".encode("utf-8")).hexdigest()


def _line_of(text, offset):
    return text.count("\n", 0, offset) + 1


BRACE_RE = re.compile(r"[{}]")


def _find_fn_end(code, open_brace):
    depth = 0
    for m in BRACE_RE.finditer(code, open_brace):
        depth += 1 if m.group(0) == "{" else -1
        if depth == 0:
            return m.end()
    return len(code)


def _split_top_commas(text):
    parts, cur, dp, db = [], [], 0, 0
    for ch in text:
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "," and dp == 0 and db == 0:
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return parts


def _is_big_stride(tok, big_defs):
    if tok.isdigit():
        return int(tok) >= 256
    return tok in big_defs or tok in STRIDE_EXACT or tok.lower().startswith(STRIDE_PREFIXES)


def _scan_dev0(rel, clean, raw_lines):
    if not any(h in clean for h in DEV0_HINTS):
        return []
    out = []
    for m in DEV0_HIP_RE.finditer(clean):
        ln = _line_of(clean, m.start())
        out.append(Finding(rel, ln, "device0_hardcode", _fp("device0_hardcode", m.group(0)), raw_lines[ln - 1].strip()))
    return out


def _scan_static_caches(rel, clean, clean_lines, raw_lines):
    if "static" not in clean or not any(h in clean for h in SETUP_HINTS):
        return []
    out, seen = [], set()
    for m in STATIC_BOOL_RE.finditer(clean):
        name = m.group(1)
        if clean[m.end() - 1:m.end() + 1].startswith("["):
            continue
        ln = _line_of(clean, m.start())
        window = "\n".join(clean_lines[ln - 1:min(len(clean_lines), ln + 14)])
        if HIP_DEV_SETUP_RE.search(window) and "hipGetDevice(" not in window and ln not in seen:
            seen.add(ln)
            out.append(Finding(rel, ln, "static_single_device_cache",
                               _fp("static_bool", name + ":" + clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
    for m in STATIC_SCALAR_RE.finditer(clean):
        name = m.group(1)
        ln = _line_of(clean, m.start())
        window = "\n".join(clean_lines[ln - 1:min(len(clean_lines), ln + 20)])
        if re.search(r"\b(?:hipDeviceGetAttribute|hipGetDeviceProperties(?:R\d+)?)\s*\(\s*&\s*"
                     + re.escape(name) + r"\b", window) and ln not in seen:
            seen.add(ln)
            out.append(Finding(rel, ln, "static_single_device_cache",
                               _fp("static_attr", name + ":" + clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
    return out


def _scan_lossy_math(rel, clean, clean_lines, raw_lines, suffix):
    if Path(rel).name.startswith("contract_"):
        return []
    rx = CL_LOSSY_RE if suffix == ".cl" else HIP_LOSSY_RE
    hint = "native_" if suffix == ".cl" else "__"
    if hint not in clean and (suffix != ".cl" or "half_" not in clean):
        return []
    out, seen = [], set()
    for m in rx.finditer(clean):
        ln = _line_of(clean, m.start())
        if ln not in seen:
            seen.add(ln)
            out.append(Finding(rel, ln, "lossy_fast_math", _fp("lossy_math", clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
    return out


def _parse_vtypes(sig, body):
    vtype = {
        "blockIdx.x": "u32", "blockIdx.y": "u32", "blockIdx.z": "u32",
        "threadIdx.x": "u32", "threadIdx.y": "u32", "threadIdx.z": "u32",
    }
    small = set()
    p_close = sig.rfind(")")
    if p_close > 0:
        depth, i, p_open = 0, p_close, -1
        while i >= 0:
            if sig[i] == ")":
                depth += 1
            elif sig[i] == "(":
                depth -= 1
                if depth == 0:
                    p_open = i
                    break
            i -= 1
        if 0 <= p_open < p_close:
            for param in _split_top_commas(sig[p_open + 1:p_close]):
                if "*" in param:
                    continue
                m = TYPE_HEAD_RE.match(param.strip())
                if m:
                    vn = m.group(2).strip().split("=")[0].strip()
                    if vn.isidentifier():
                        vtype[vn] = "64" if TYPE64_RE.search(m.group(1)) else "32"
    for stmt in re.split(r"[;\{\}]", body):
        s = stmt.strip()
        if not s or "*" in s.split("=")[0]:
            continue
        is_constexpr = s.startswith("constexpr ")
        m = TYPE_HEAD_RE.match(s)
        if not m:
            continue
        tag = "64" if TYPE64_RE.search(m.group(1)) else "32"
        for part in _split_top_commas(m.group(2)):
            lhs, _, init = part.partition("=")
            vn = lhs.strip()
            if vn.isidentifier():
                vtype[vn] = tag
                if is_constexpr:
                    small.add(vn)
                if (("threadIdx" in init or "get_local_id" in init or "get_sub_group" in init)
                        and "blockIdx" not in init and "get_group_id" not in init and "get_global_id" not in init):
                    small.add(vn)
    for lm in SMALL_LOOP_RE.finditer(body):
        b = lm.group(2)
        if (b.isdigit() and int(b) <= 64) or b in SMALL_BOUNDS:
            small.add(lm.group(1))
    return vtype, small


def _expr_has_overflow(expr, vtype, small, big_defs):
    for mm in MUL_RE.finditer(expr):
        a, b = mm.group(1), mm.group(2)
        if a in small or b in small:
            continue
        if (a in SEQ_VARS and _is_big_stride(b, big_defs)) or (b in SEQ_VARS and _is_big_stride(a, big_defs)):
            ta = "lit" if (a.isdigit() or a in big_defs) else vtype.get(a, "unk")
            tb = "lit" if (b.isdigit() or b in big_defs) else vtype.get(b, "unk")
            if "64" not in (ta, tb) and ta in ("32", "u32") and tb in ("32", "u32", "lit"):
                return True
    for pm in PAREN_MUL_RE.finditer(expr):
        if _is_big_stride(pm.group(2), big_defs):
            ids = IDENT_RE.findall(pm.group(1))
            if any(vtype.get(x) == "64" for x in ids):
                continue
            if any(x in SEQ_VARS and x not in small and vtype.get(x) in ("32", "u32") for x in ids):
                return True
    return False


def _has_cand_mul(code, big_defs):
    pos, n = 0, len(code)
    while (pos := code.find("*", pos)) >= 0:
        if pos + 1 < n and code[pos + 1] == "=":
            pos += 2
            continue
        p = pos - 1
        while p >= 0 and code[p] in " \t":
            p -= 1
        q = pos + 1
        while q < n and code[q] in " \t":
            q += 1
        b_start = q
        while q < n and (code[q].isalnum() or code[q] == "_"):
            q += 1
        b = code[b_start:q]
        if p >= 0 and code[p] == ")" and b and _is_big_stride(b, big_defs):
            return True
        a_end = p + 1
        while p >= 0 and (code[p].isalnum() or code[p] in "_."):
            p -= 1
        a = code[p + 1:a_end]
        if a and b and ((a in SEQ_VARS and _is_big_stride(b, big_defs)) or (b in SEQ_VARS and _is_big_stride(a, big_defs))):
            return True
        pos += 1
    return False


def _scan_int32_overflows(rel, raw, clean, clean_lines, raw_lines, suffix):
    if "*" not in clean:
        return []
    big_defs = {dm.group(1) for dm in DEFINE_NUM_RE.finditer(raw) if int(dm.group(2)) >= 256}
    if not _has_cand_mul(clean, big_defs):
        return []
    out, seen = [], set()
    for fm in FN_START_RE.finditer(clean):
        fs, fe = fm.start(), _find_fn_end(clean, fm.end() - 1)
        sig, body = clean[fs:fm.end()], clean[fs:fe]
        if suffix == ".cl" and "global" in sig:
            gptrs = set(CL_GLOBAL_PTR_RE.findall(sig))
        else:
            gptrs = set(PTR_PARAM_RE.findall(sig))
        if not gptrs or not _has_cand_mul(body, big_defs):
            continue
        base_ln = clean.count("\n", 0, fs)
        cand_lines = [
            (base_ln + rel_ln + 1, cl)
            for rel_ln, cl in enumerate(body.splitlines())
            if "*" in cl and not TYPE64_RE.search(cl) and not LIT64_RE.search(cl)
            and not any(k in cl for k in ("__shared__", "__local", "local ", "smem", "constexpr", "static_assert", "sizeof"))
            and _has_cand_mul(cl, big_defs)
        ]
        if not cand_lines:
            continue
        vtype, small = _parse_vtypes(sig, body)
        gp_alt = "|".join(re.escape(g) for g in sorted(gptrs, key=len, reverse=True))
        gp_rx = re.compile(r"\b(?:" + gp_alt + r")\s*(?:\[([^\]]+)\]|(\+(?!=|\+)[^;,)\n]+))")
        gptr_blob = None
        for ln, cl in cand_lines:
            if ln in seen:
                continue
            m_decl = TYPE_HEAD_RE.match(cl.strip())
            if m_decl and not TYPE64_RE.search(m_decl.group(1)) and "*" not in m_decl.group(2).split("=")[0]:
                for part in _split_top_commas(m_decl.group(2).rstrip(";")):
                    lhs, eq, rhs = part.partition("=")
                    var = lhs.strip()
                    if not eq or not var.isidentifier() or "*" not in rhs:
                        continue
                    if ("get_local_id" in rhs or "threadIdx" in rhs) and ("blockIdx" in rhs or "get_group_id" in rhs):
                        continue
                    if gptr_blob is None:
                        gptr_blob = "\n".join(gm.group(1) or gm.group(2) or "" for gm in gp_rx.finditer(body))
                    if not re.search(r"\b" + re.escape(var) + r"\b", gptr_blob):
                        continue
                    if _expr_has_overflow(rhs, vtype, small, big_defs):
                        seen.add(ln)
                        out.append(Finding(rel, ln, "int32_index_overflow",
                                           _fp("int32_decl", clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
                        break
            if ln in seen:
                continue
            for gm in gp_rx.finditer(cl):
                expr = gm.group(1) or gm.group(2) or ""
                if "*" in expr and _expr_has_overflow(expr, vtype, small, big_defs):
                    seen.add(ln)
                    out.append(Finding(rel, ln, "int32_index_overflow",
                                       _fp("int32_ptr", clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
                    break
    return out


def scan_source(rel, text, suffix=None):
    """Scan one HIP (.hip/.hpp/.h), OpenCL (.cl), or HIP/XPU Zig (.zig) file and return all findings."""
    suf = suffix or Path(rel).suffix
    if suf == ".zig":
        out = []
        raw_lines = text.splitlines()
        clean = _strip(text)
        out.extend(_scan_dev0(rel, clean, raw_lines))
        for m in FASTMATH_FLAG_RE.finditer(text):
            ln = _line_of(text, m.start())
            if not raw_lines[ln - 1].lstrip().startswith("//"):
                out.append(Finding(rel, ln, "lossy_fast_math", _fp("fastmath_flag", m.group(0)), raw_lines[ln - 1].strip()))
        out.sort(key=lambda f: (f.line, f.kind, f.fingerprint))
        return out
    clean = _strip(text)
    clean_lines, raw_lines = clean.splitlines(), text.splitlines()
    out = _scan_dev0(rel, clean, raw_lines)
    out.extend(_scan_static_caches(rel, clean, clean_lines, raw_lines))
    out.extend(_scan_lossy_math(rel, clean, clean_lines, raw_lines, suf))
    out.extend(_scan_int32_overflows(rel, text, clean, clean_lines, raw_lines, suf))
    out.sort(key=lambda f: (f.line, f.kind, f.fingerprint))
    return out


def scan(root):
    """Scan all HIP/XPU kernels and production HIP/XPU Zig launchers under root (skipping inkling2 XPU)."""
    root_abs = Path(root).resolve()
    prefix_len = len(str(root_abs)) + 1
    out = []
    hip_dir = root_abs / "zig/kernels/hip"
    if hip_dir.is_dir():
        for dp, dirs, fns in os.walk(hip_dir):
            dirs.sort()
            for fn in sorted(fns):
                if not fn.endswith((".hip", ".hpp", ".h")):
                    continue
                fp = os.path.join(dp, fn)
                rel = fp[prefix_len:].replace(os.sep, "/")
                with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                    out.extend(scan_source(rel, fh.read(), os.path.splitext(fn)[1]))
    xpu_dir = root_abs / "zig/kernels/xpu"
    if xpu_dir.is_dir():
        for dp, dirs, fns in os.walk(xpu_dir):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_XPU_DIRS)
            for fn in sorted(fns):
                if not fn.endswith(".cl"):
                    continue
                fp = os.path.join(dp, fn)
                rel = fp[prefix_len:].replace(os.sep, "/")
                with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                    out.extend(scan_source(rel, fh.read(), ".cl"))
    for zsub in ("zig/src/hip", "zig/src/hip_serve", "zig/src/xpu", "zig/src/families", "zig/build"):
        base = root_abs / zsub
        if not base.is_dir():
            continue
        need_tag = zsub in ("zig/src/families", "zig/build")
        for dp, dirs, fns in os.walk(base):
            dirs.sort()
            dp_low = dp[prefix_len:].lower()
            dir_match = (not need_tag) or ("hip" in dp_low or "xpu" in dp_low)
            for fn in sorted(fns):
                if not fn.endswith(".zig") or any(k in fn for k in SKIP_ZIG_PARTS):
                    continue
                if not dir_match and ("hip" not in fn.lower() and "xpu" not in fn.lower()):
                    continue
                fp = os.path.join(dp, fn)
                with open(fp, "rb") as fh:
                    raw = fh.read()
                if not any(h in raw for h in ZIG_DEV0_BYTES) and not any(h in raw for h in ZIG_FASTMATH_BYTES):
                    continue
                rel = fp[prefix_len:].replace(os.sep, "/")
                out.extend(scan_source(rel, raw.decode("utf-8", errors="replace"), ".zig"))
    return out


def read_allow(path):
    """Load the explicit GPU-re-seal allowlist; missing reasons or malformed entries fail closed."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"schema", "entries"} or data["schema"] != 1 or not isinstance(data["entries"], list):
        raise ValueError("bad allowlist schema")
    out = {}
    for row in data["entries"]:
        if set(row) != {"path", "kind", "fingerprint", "count", "reason"}:
            raise ValueError("bad allowlist entry")
        key = row["path"], row["kind"], row["fingerprint"]
        if key in out or type(row["count"]) is not int or row["count"] < 1:
            raise ValueError("duplicate entry or bad count")
        if not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError("missing reason")
        if not re.fullmatch(r"[0-9a-f]{64}", row["fingerprint"]):
            raise ValueError("bad fingerprint")
        if ".." in Path(row["path"]).parts:
            raise ValueError("bad allowlist path")
        out[key] = row
    return out


def check(root, allow=ALLOW):
    """Any new, edited, multiplied, or stale HIP/XPU safety finding fails closed against the allowlist."""
    found = scan(root)
    counts = Counter(f.key() for f in found)
    rows = read_allow(allow)
    errors = []
    for key in sorted(set(counts) | set(rows)):
        want = rows[key]["count"] if key in rows else 0
        if counts[key] != want:
            line = next((f.line for f in found if f.key() == key), 0)
            errors.append(f"{key[0]}:{line}: {key[1]} count {counts[key]}, allowed {want}")
    return found, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--allowlist", type=Path, default=ALLOW)
    parser.add_argument("--list", action="store_true", help="list all HIP/XPU findings across the repo")
    parser.add_argument("paths", nargs="*", help="optional explicit files to scan strictly (0 allowed)")
    args = parser.parse_args(argv)
    try:
        if args.paths:
            hits = []
            for raw_p in args.paths:
                p = Path(raw_p)
                hits.extend(scan_source(p.as_posix(), p.read_text(encoding="utf-8", errors="replace"), p.suffix))
            for f in hits:
                print(f"ERROR: {f.path}:{f.line}: {f.kind}: {f.snippet}")
            print(f"hip/xpu safety: {len(hits)} finding(s) in {len(args.paths)} file(s)")
            return int(bool(hits))
        if args.list:
            found = scan(args.root)
            rows = read_allow(args.allowlist) if args.allowlist.is_file() else {}
            for f in found:
                reason = rows.get(f.key(), {}).get("reason", "UNLISTED")
                print(f"{f.path}:{f.line}: {f.kind} [{f.fingerprint[:12]}]: {f.snippet}  // {reason}")
            print(f"hip/xpu safety: {len(found)} finding(s)")
            return 0
        found, errors = check(args.root, args.allowlist)
        for err in errors:
            print(err)
        print(f"hip/xpu safety: {len(found)} tracked finding(s), {len(errors)} violation(s)")
        return int(bool(errors))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"hip/xpu safety: invalid input: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
