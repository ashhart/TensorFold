#!/usr/bin/env python3
"""Static guard against hardcoded CUDA device-0 queries, single-device static caches, and 32-bit index wraps."""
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
ALLOW = Path(__file__).with_name("cuda_safety_allowlist.json")
COMMENTS_STR = re.compile(r"/\*[\s\S]*?\*/|//[^\n]*|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\\n])*'")
DEV0_HINTS = ("cudaDevice", "cudaGetDevice", "cuDevice", "cudaSetDevice")
DEV0_CUDA_RE = re.compile(
    r"\b(?:cudaDeviceGetAttribute|cudaGetDeviceProperties|cudaDeviceGetPCIBusId|"
    r"cuDeviceGetAttribute|cuDeviceGet|cuDevicePrimaryCtxRetain)\s*\([^;)]*,\s*0\s*\)"
    r"|\bcudaSetDevice\s*\(\s*0\s*\)"
)
ZIG_DEV0_BYTES = (b"cuDeviceGet", b"cudaDeviceGet", b"cudaGetDeviceProperties", b"cudaSetDevice", b"cuDevicePrimaryCtxRetain")
SETUP_HINTS = ("cudaFuncSetAttribute", "cudaDeviceGetAttribute", "cudaGetDeviceProperties", "cuDeviceGetAttribute")
STATIC_BOOL_RE = re.compile(r"\bstatic\s+(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*(?:=|\{)")
STATIC_SCALAR_RE = re.compile(
    r"\bstatic\s+(?:const\s+)?(?:unsigned\s+int|unsigned|size_t|uint32_t|int32_t|cudaDeviceProp|int)\s+"
    r"([A-Za-z_]\w*)\s*(?:=|;|\{)"
)
CUDA_DEV_SETUP_RE = re.compile(
    r"\b(?:cudaFuncSetAttribute|cudaDeviceGetAttribute|cudaGetDeviceProperties|cuDeviceGetAttribute)\s*\("
)
TYPE64_RE = re.compile(r"\b(?:size_t|ptrdiff_t|int64_t|uint64_t|intptr_t|uintptr_t|long|TF_INDEX|i64|u64)\b")
FN_START_RE = re.compile(r"(?:__global__|__device__|FQ_DEV)[^{;]*\{", re.S)
PTR_PARAM_RE = re.compile(r"\*\s*(?:__restrict__\s*)?([A-Za-z_]\w*)")
DECL_RE = re.compile(
    r"\b(unsigned\s+long\s+long|long\s+long|unsigned\s+long|unsigned\s+int|unsigned|"
    r"size_t|ptrdiff_t|int64_t|uint64_t|int32_t|uint32_t|TF_INDEX|int|short|long)\s+([^;)\n{]+)"
)
STRUCT64_RE = re.compile(r"\b(?:size_t|int64_t|uint64_t|long\s+long)\s+([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*;")
TMPL_RE = re.compile(r"template\s*<([^>]+)>")
TMPL_PARAM_RE = re.compile(r"\b(int|size_t|int64_t|unsigned)\s+([A-Za-z_]\w*)")
SMALL_LOOP_RE = re.compile(
    r"\bfor\s*\(\s*(?:unsigned\s+int\s+|unsigned\s+|uint32_t\s+|int\s+)?([A-Za-z_]\w*)\s*=\s*\d+\w*\s*;\s*"
    r"\1\s*<=?\s*(\d+|[A-Za-z_]\w*)"
)
SMALL_BOUNDS = frozenset({
    "BM", "BN", "BK", "R8", "RM", "RB", "OSR", "STG", "TAPS", "S", "kStreams", "TOPK", "M",
    "D", "PT", "NW", "NR", "NH", "NK", "NV", "G", "C", "H", "P", "E", "W", "Q", "KT",
})
INT_ASSIGN_RE = re.compile(
    r"\b(?:const\s+)?(?:unsigned\s+)?(?:int|int32_t|uint32_t)\s+([A-Za-z_]\w*)\s*=\s*([^;,=\n]*\*[^;,=\n]*)[;,]"
)
MUL_RE = re.compile(r"\b([A-Za-z_]\w*(?:\.[xyz])?)\s*\*\s*([A-Za-z_]\w*|\d+)\b")
LIT64_RE = re.compile(r"\d+(?:LL|ULL|ll|ull)\b")
SEQ_VARS = frozenset({
    "pos", "tok", "token", "tokens", "row", "rows", "item", "slot", "page", "seq",
    "kv_pos", "k_pos", "q_pos", "t", "m", "begin", "blockIdx.x", "blockIdx.y", "blockIdx.z",
})
STRIDE_EXACT = frozenset({
    "kv_len", "seq_len", "cols", "width", "out_stride", "in_stride", "k_stride", "v_stride", "q_stride",
    "row_stride", "tok_stride", "kv_stride", "ld", "ldi", "ldq", "ldo", "ldk", "ldv",
    "D", "K", "N", "HD", "DK", "DV", "DQ", "QH", "KVH",
})
STRIDE_PREFIXES = ("stride", "dim", "hidden", "vocab", "max_seq", "cap")


def _is_big_stride(tok):
    if tok.isdigit():
        return int(tok) >= 512
    return tok in STRIDE_EXACT or tok.startswith(STRIDE_PREFIXES)


def _has_candidate_mul(code):
    pos, n = 0, len(code)
    while (pos := code.find("*", pos)) >= 0:
        if pos + 1 < n and code[pos + 1] == "=":
            pos += 2
            continue
        p = pos - 1
        while p >= 0 and code[p] in " \t":
            p -= 1
        a_end = p + 1
        while p >= 0 and (code[p].isalnum() or code[p] in "_."):
            p -= 1
        a = code[p + 1:a_end]
        q = pos + 1
        while q < n and code[q] in " \t":
            q += 1
        b_start = q
        while q < n and (code[q].isalnum() or code[q] == "_"):
            q += 1
        b = code[b_start:q]
        if a and b and ((a in SEQ_VARS and _is_big_stride(b)) or (b in SEQ_VARS and _is_big_stride(a))):
            return True
        pos += 1
    return False
FLAT_TID_RE = re.compile(
    r"^\s*(?:\(\s*)?blockIdx\.[xyz]\s*\*\s*(?:blockDim\.[xyz]|32|64|128|256|512|1024)\s*\+\s*threadIdx\.[xyz]\s*\)?\s*$"
)
SKIP_ZIG_PARTS = ("_test.zig", "fake_driver.zig", "mock")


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


def _find_fn_end(code, open_brace):
    depth, n, i = 0, len(code), open_brace
    while i < n:
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _scan_dev0(rel, clean, raw_lines):
    if not any(h in clean for h in DEV0_HINTS):
        return []
    out = []
    for m in DEV0_CUDA_RE.finditer(clean):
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
        if CUDA_DEV_SETUP_RE.search(window) and "cudaGetDevice(" not in window and ln not in seen:
            seen.add(ln)
            out.append(Finding(rel, ln, "static_single_device_cache",
                               _fp("static_bool", name + ":" + clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
    for m in STATIC_SCALAR_RE.finditer(clean):
        name = m.group(1)
        ln = _line_of(clean, m.start())
        window = "\n".join(clean_lines[ln - 1:min(len(clean_lines), ln + 20)])
        if re.search(r"\b(?:cudaDeviceGetAttribute|cudaGetDeviceProperties|cuDeviceGetAttribute)\s*\(\s*&\s*"
                     + re.escape(name) + r"\b", window) and ln not in seen:
            seen.add(ln)
            out.append(Finding(rel, ln, "static_single_device_cache",
                               _fp("static_attr", name + ":" + clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
    return out


def _is_overflow_pair(a, b, vtype, small_vars):
    if not ((a in SEQ_VARS and _is_big_stride(b)) or (b in SEQ_VARS and _is_big_stride(a))):
        return False
    if a in small_vars or b in small_vars:
        return False
    ta = "lit" if a.isdigit() else vtype.get(a, "unk")
    tb = "lit" if b.isdigit() else vtype.get(b, "unk")
    if "64" in (ta, tb):
        return False
    return ta in ("32", "u32") and tb in ("32", "u32", "lit")


def _scan_int32_overflows(rel, clean, clean_lines, raw_lines):
    if "*" not in clean or not _has_candidate_mul(clean):
        return []
    out, seen = [], set()
    struct64 = {part.strip(): "64" for sm in STRUCT64_RE.finditer(clean) for part in sm.group(1).split(",")}
    for fm in FN_START_RE.finditer(clean):
        f_start, f_end = fm.start(), _find_fn_end(clean, fm.end() - 1)
        sig, body = clean[f_start:fm.end()], clean[f_start:f_end]
        gptrs = set(PTR_PARAM_RE.findall(sig))
        if not gptrs or not _has_candidate_mul(body):
            continue
        vtype = {
            **struct64,
            "blockIdx.x": "u32", "blockIdx.y": "u32", "blockIdx.z": "u32",
            "threadIdx.x": "u32", "threadIdx.y": "u32", "threadIdx.z": "u32",
        }
        small_vars = set()
        for dm in DECL_RE.finditer(body):
            tag = "64" if TYPE64_RE.search(dm.group(1)) else "32"
            rhs_decl = dm.group(2)
            if rhs_decl.startswith(("*", "(")):
                continue
            for part in rhs_decl.split(","):
                lhs, _, init = part.partition("=")
                words = lhs.strip().split()
                if not words:
                    continue
                vn = words[-1]
                if not vn.isidentifier() or "*" in lhs or vn in ("const", "unsigned", "signed", "long", "short", "int"):
                    continue
                p_tag = ("64" if TYPE64_RE.search(lhs) else "32") if len(words) > 1 else tag
                if len(words) == 1 or all(w in ("const", "unsigned", "signed", "long", "short", "int", "size_t", "int64_t", "uint64_t", "int32_t", "uint32_t", "ptrdiff_t", "TF_INDEX") for w in words[:-1]):
                    vtype[vn] = p_tag
                    if "threadIdx" in init and "blockIdx" not in init:
                        small_vars.add(vn)
        for tm in TMPL_RE.finditer(clean[max(0, f_start - 200):f_start]):
            for m2 in TMPL_PARAM_RE.finditer(tm.group(1)):
                vtype[m2.group(2)] = "64" if TYPE64_RE.search(m2.group(1)) else "32"
        for lm in SMALL_LOOP_RE.finditer(body):
            bound = lm.group(2)
            if (bound.isdigit() and int(bound) <= 64) or bound in SMALL_BOUNDS:
                small_vars.add(lm.group(1))
        base_ln = clean.count("\n", 0, f_start)
        gp_alt = "|".join(re.escape(g) for g in sorted(gptrs, key=len, reverse=True))
        gp_rx = re.compile(r"\b(?:" + gp_alt + r")\s*(?:\[([^\]]+)\]|(\+(?!=|\+)[^;,)\n]+))")
        gptr_blob = "\n".join(gm.group(1) or gm.group(2) or "" for gm in gp_rx.finditer(body))
        for m in INT_ASSIGN_RE.finditer(body):
            var, rhs = m.group(1), m.group(2)
            if TYPE64_RE.search(rhs) or LIT64_RE.search(rhs) or FLAT_TID_RE.match(rhs):
                continue
            if var in ("c", "d", "col", "k", "j", "d0", "k0", "c0", "c4", "kcol", "kcol8", "ch", "g", "vidx", "kidx"):
                if "blockIdx" in rhs and "threadIdx" in rhs:
                    continue
            if not any(_is_overflow_pair(mm.group(1), mm.group(2), vtype, small_vars) for mm in MUL_RE.finditer(rhs)):
                continue
            if not re.search(r"\b" + re.escape(var) + r"\b", gptr_blob):
                continue
            ln = base_ln + body.count("\n", 0, m.start()) + 1
            if ln not in seen:
                seen.add(ln)
                out.append(Finding(rel, ln, "int32_index_overflow",
                                   _fp("int32_decl", clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
        for rel_ln, cl in enumerate(body.splitlines()):
            ln = base_ln + rel_ln + 1
            if ln in seen or "*" not in cl or TYPE64_RE.search(cl) or LIT64_RE.search(cl):
                continue
            if any(k in cl for k in ("__shared__", "smem", "constexpr", "static_assert", "dim3", "<<<", "sizeof")):
                continue
            for gm in gp_rx.finditer(cl):
                expr = gm.group(1) or gm.group(2) or ""
                if "*" not in expr:
                    continue
                for mm in MUL_RE.finditer(expr):
                    if TYPE64_RE.search(expr[max(0, mm.start() - 24):mm.start()]):
                        continue
                    if _is_overflow_pair(mm.group(1), mm.group(2), vtype, small_vars):
                        seen.add(ln)
                        out.append(Finding(rel, ln, "int32_index_overflow",
                                           _fp("int32_ptr", clean_lines[ln - 1]), raw_lines[ln - 1].strip()))
                        break
                if ln in seen:
                    break
    return out


def scan_source(rel, text, is_zig=False):
    """Scan one CUDA (.cu/.cuh) or Zig (.zig) source text and return all safety findings."""
    if is_zig:
        if not any(h in text for h in DEV0_HINTS):
            return []
        clean = _strip(text)
        return _scan_dev0(rel, clean, text.splitlines())
    if not any(k in text for k in ("cuda", "cuDevice", "static", "*")):
        return []
    clean = _strip(text)
    clean_lines, raw_lines = clean.splitlines(), text.splitlines()
    out = _scan_dev0(rel, clean, raw_lines)
    out.extend(_scan_static_caches(rel, clean, clean_lines, raw_lines))
    out.extend(_scan_int32_overflows(rel, clean, clean_lines, raw_lines))
    out.sort(key=lambda f: (f.line, f.kind, f.fingerprint))
    return out


def scan(root):
    """Scan all .cu/.cuh files and production .zig files under root."""
    root = Path(root)
    out = []
    for sub in ("zig/kernels/cuda", "tools"):
        base = root / sub
        if not base.is_dir():
            continue
        for dp, dirs, fns in os.walk(base):
            dirs.sort()
            for fn in sorted(fns):
                if not fn.endswith((".cu", ".cuh")):
                    continue
                fp = os.path.join(dp, fn)
                rel = os.path.relpath(fp, root).replace(os.sep, "/")
                with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                    out.extend(scan_source(rel, fh.read(), is_zig=False))
    zig_src = root / "zig/src"
    if zig_src.is_dir():
        for dp, dirs, fns in os.walk(zig_src):
            dirs[:] = sorted(d for d in dirs if d not in ("metal", "hip", "xpu", "vulkan", "formats", "cli", "server", "accel"))
            for fn in sorted(fns):
                if not fn.endswith(".zig") or any(part in fn for part in SKIP_ZIG_PARTS) or fn.startswith(("metal_", "hip_", "xpu_")):
                    continue
                fp = os.path.join(dp, fn)
                with open(fp, "rb") as fh:
                    raw = fh.read()
                if b"Device" not in raw or not any(h in raw for h in ZIG_DEV0_BYTES):
                    continue
                rel = os.path.relpath(fp, root).replace(os.sep, "/")
                out.extend(scan_source(rel, raw.decode("utf-8", errors="replace"), is_zig=True))
    return out


def read_allow(path):
    """Load the explicit fatbin-pinned allowlist; missing reasons or malformed entries fail closed."""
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
    """Any new, edited, multiplied, or stale safety finding fails closed against the allowlist."""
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
    parser.add_argument("--list", action="store_true", help="list all findings across the repo")
    parser.add_argument("paths", nargs="*", help="optional explicit files to scan strictly (0 allowed)")
    args = parser.parse_args(argv)
    try:
        if args.paths:
            hits = []
            for raw_p in args.paths:
                p = Path(raw_p)
                hits.extend(scan_source(p.as_posix(), p.read_text(encoding="utf-8", errors="replace"), is_zig=p.suffix == ".zig"))
            for f in hits:
                print(f"ERROR: {f.path}:{f.line}: {f.kind}: {f.snippet}")
            print(f"cuda safety: {len(hits)} finding(s) in {len(args.paths)} file(s)")
            return int(bool(hits))
        if args.list:
            found = scan(args.root)
            rows = read_allow(args.allowlist) if args.allowlist.is_file() else {}
            for f in found:
                reason = rows.get(f.key(), {}).get("reason", "UNLISTED")
                print(f"{f.path}:{f.line}: {f.kind} [{f.fingerprint[:12]}]: {f.snippet}  // {reason}")
            print(f"cuda safety: {len(found)} finding(s)")
            return 0
        found, errors = check(args.root, args.allowlist)
        for err in errors:
            print(err)
        print(f"cuda safety: {len(found)} tracked finding(s), {len(errors)} violation(s)")
        return int(bool(errors))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"cuda safety: invalid input: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
