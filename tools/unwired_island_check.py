#!/usr/bin/env python3
"""Ratchet CI gate: block new unwired zig/src/core/ and zig/src/formats/ modules without production callers."""
import argparse
from collections import defaultdict, deque
from pathlib import Path
import posixpath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = "zig/src/"
BARRELS = frozenset({"zig/src/core/root.zig", "zig/src/tensorfold.zig"})
SKIP_BUILD_IMPORTS = frozenset({"std", "builtin", "build_options", "cli_build_options"})
TEST_BASENAMES = frozenset({"tests.zig", "test.zig", "bench.zig", "benchmarks.zig"})
TEST_SEGMENTS = ("/tests/", "/test/", "/bench/", "/benches/")

IMPORT_RE = re.compile(r'@import\(\s*"([^"]+)"\s*,?\s*\)')
RSF_RE = re.compile(r'\.root_source_file\s*=\s*\w+(?:\.\w+)*\.path\(\s*"(zig/src/[^"]+\.zig)"\s*\)')
ADD_IMPORT_RE = re.compile(r'addImport\(\s*"(\w+)"\s*,\s*([^;]+)\)\s*;')
STRUCT_IMP_RE = re.compile(r'\.\{\s*\.name\s*=\s*"(\w+)"\s*,\s*\.module\s*=\s*([^,}]+)')
WIRE_ONE_RE = re.compile(r'\.\{\s*\.name\s*=\s*"(\w+)"\s*,\s*\.path\s*=\s*"([^"]+\.zig)"')
FIELD_MOD_RE = re.compile(
    r'\.(\w+)\s*=\s*\w+(?:\.\w+)*\.createModule\(\s*\.\{\s*\.root_source_file\s*=\s*\w+(?:\.\w+)*\.path\(\s*"(zig/src/[^"]+\.zig)"\s*\)'
)
FN_DEF_RE = re.compile(r'\bfn\s+(\w+)\s*\(')
BRACE_TOK_RE = re.compile(r'[{}]|//[^\n]*|\\\\[^\n]*|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'')
OTHER_CALL_RE = re.compile(r'@import\(\s*"([^"]+\.zig)"\s*\)\.(\w+)\s*\(')
LOCAL_CALL_RE = re.compile(r'(?:\w+\.)?(\w+)\s*\(')
IDENT_RE = re.compile(r'^(\w+)')
LHS_CONST_RE = re.compile(r'(?:^|[;{\n])\s*(?:pub\s+)?const\s+(\w+)\s*=\s*$')
RHS_MEMBER_RE = re.compile(r'^\s*\.(\w+)(?:\.(\w+))?')
PUB_CONST_RE = re.compile(r'\bpub\s+const\s+(\w+)\s*=\s*([^;]+);')
VAR_DECL_RE = re.compile(r'(?:(?:const|var)\s+)?(\w+)(?:\.value_ptr\.\*)?\s*(?::[^=\n]+)?=\s*(?:[^=]|$)')
TEST_BLOCK_RE = re.compile(r'test(?:\s+"(?:\\.|[^"\\\n])*"|\s+\w+)?\s*\{')
TEST_NAME_RE = re.compile(
    r'(?:^|/)(?:test_[^/]*|[^/]*_(?:test|tests|bench|benchmark|fuzz|probe|fixture|fixtures|checks|compile))\.zig$',
    re.I,
)

# Baseline unwired core/ and formats/ modules on origin/main; this ratchet only shrinks.
BASELINE_UNWIRED_ISLANDS = frozenset({
    "core/agent_hibernate_host_entry.zig", "core/batch_invariance", "core/bos_sink_guard",
    "core/chunked_write.zig", "core/chunked_write_test_file.zig", "core/cold_start",
    "core/cpu_weights.zig", "core/csa2_prune", "core/cta_raster",
    "core/cuda_vmm_sleep_cuda.zig", "core/cuda_vmm_sleep_fake.zig", "core/day0_loader.zig",
    "core/decode_graph", "core/decode_os", "core/dense_ref.zig",
    "core/deployment_fit.zig", "core/derive", "core/digest_throughput.zig",
    "core/draft_tree_budget", "core/eaq_container.zig", "core/embed_ref.zig",
    "core/engram_io", "core/entropy_weight.zig", "core/entropy_weight_metal.zig",
    "core/env_seam", "core/exl3_core_exports.zig", "core/exl3_fast_baseline.zig",
    "core/exl3_fast_prompt_pairs.zig", "core/exl3_fast_test_support.zig", "core/exl3_nax_int8.zig",
    "core/exl3_ngram_k4_golden.zig", "core/exlr8_contract_exports.zig", "core/exlr8_dump.zig",
    "core/exlr8_metal.zig", "core/exlr8_native_vectors.zig", "core/exlr8_v4_vectors.zig",
    "core/expert_strip.zig", "core/expert_strip_accounting.zig", "core/expert_strip_plan.zig",
    "core/expert_strip_queue.zig", "core/expert_strip_reader.zig", "core/expert_strip_types.zig",
    "core/fluid", "core/fused_epilogue.zig", "core/gdn_prep_ref.zig",
    "core/gguf_repack_ref.zig", "core/gguf_row_projection.zig", "core/graph",
    "core/graph_tp", "core/gumbel_verify", "core/hetero_tp_plan",
    "core/hybrid_offload.zig", "core/idle_residency_hold.zig", "core/imprint_ops_timing.zig",
    "core/inflight_prefix", "core/kv_read_attention.zig", "core/kv_reads.zig",
    "core/kv_transfer", "core/kv_window.zig", "core/l2_ref.zig",
    "core/lane_host_between_rig.zig", "core/learned_disk.zig", "core/low_memory_plan_admission.zig",
    "core/low_memory_plan_bridge.zig", "core/low_memory_plan_recovery.zig", "core/metal_mv_fake_metal.zig",
    "core/mode_sampling", "core/model_check", "core/moe_hetero",
    "core/moe_ref.zig", "core/multi_stream_spec", "core/prefill_sched",
    "core/prompt_cache_fake.zig", "core/prompt_cache_index_oracle.zig", "core/prop",
    "core/qk_ref.zig", "core/qtip325.zig", "core/quant_geometry_host.zig",
    "core/qwen_vl_tools.zig", "core/recurrent_forks.zig", "core/refined",
    "core/rows_fake.zig", "core/rows_startup_corpus.zig", "core/rows_startup_timing.zig",
    "core/rows_test_wait.zig", "core/scope", "core/seal_kv.zig",
    "core/seal_kv_budget.zig", "core/seal_kv_ref.zig", "core/seal_kv_table.zig",
    "core/seal_kv_tcq.zig", "core/seal_kv_trellis.zig", "core/shared_kv.zig",
    "core/shared_kv_digest.zig", "core/sioq_loader.zig", "core/sioq_v098_c12.zig",
    "core/sioq_v098_hi.zig", "core/sioq_v098_reader.zig", "core/sioq_v098_tier_sizes.zig",
    "core/sioq_v098_types.zig", "core/sioq_v098_validate.zig", "core/stall_timeout.zig",
    "core/stream_load", "core/stream_load_files.zig", "core/suffix_drafter",
    "core/tfq5_moe_group_emu.zig", "core/tier_hud", "core/tier_residency",
    "core/tp_reduce", "core/tune_runner.zig", "core/tune_select.zig",
    "core/ue8m0_codec", "core/verify_seal", "core/verify_sink.zig",
    "core/verify_sink_audit.zig", "core/verify_sink_ref.zig", "core/vision_embed_cache.zig",
    "core/w4a16_gate_up.zig", "core/w4a8_contract.zig", "core/w4a8_nax.zig",
    "core/warm_pool", "core/weight_only_cuda.zig", "core/weight_only_metal.zig",
    "core/weight_readout", "core/workspace_draft", "core/wsp_metal.zig",
    "core/wsp_metal_contract.zig", "core/wsp_readout.zig", "core/y4m.zig",
    "core/zero_trust", "formats/tfimage",
})


def is_commented(text, pos):
    """True when pos sits inside a // comment or a \\\\ multiline string literal."""
    ls = text.rfind("\n", 0, pos) + 1
    prefix = text[ls:pos]
    s = prefix.lstrip()
    if s.startswith("//") or s.startswith("\\\\"):
        return True
    if "//" not in prefix:
        return False
    quote, i, n = None, 0, len(prefix)
    while i < n:
        ch = prefix[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch == '"' or ch == "'":
            quote = ch
        elif ch == "/" and i + 1 < n and prefix[i + 1] == "/":
            return True
        i += 1
    return False


def block_end(text, open_brace):
    """Offset right after the brace matching open_brace, skipping comments and strings."""
    depth = 1
    for m in BRACE_TOK_RE.finditer(text, open_brace + 1):
        tok = m[0]
        if tok == "{":
            depth += 1
        elif tok == "}":
            depth -= 1
            if depth == 0:
                return m.end()
    return len(text)


def first_test_pos(text):
    """Offset of the first test block in text (top-level or indented), or -1 when none exists."""
    if "test" not in text:
        return -1
    for m in TEST_BLOCK_RE.finditer(text):
        pos = m.start()
        ls = text.rfind("\n", 0, pos) + 1
        if not text[ls:pos].strip():
            return pos
    return -1


def strip_test_blocks(text, start_at=None):
    """Drop top-level test { ... } blocks so test-only references in prod files never count."""
    if start_at is None:
        start_at = first_test_pos(text)
    if start_at < 0:
        return text
    out, last = [], 0
    for m in TEST_BLOCK_RE.finditer(text, start_at):
        pos = m.start()
        if pos < last:
            continue
        ls = text.rfind("\n", 0, pos) + 1
        if text[ls:pos].strip():
            continue
        end = block_end(text, m.end() - 1)
        out.append(text[last:pos])
        last = end
    if not out:
        return text
    out.append(text[last:])
    return "".join(out)


def is_test_or_excluded(path):
    """True for test, benchmark, fixture, harness, or experimental files."""
    if not path.endswith(".zig"):
        return True
    if path.startswith("zig/src/experimental/"):
        return True
    if posixpath.basename(path) in TEST_BASENAMES:
        return True
    if any(seg in path for seg in TEST_SEGMENTS):
        return True
    return bool(TEST_NAME_RE.search(path))


def target_module_of(path):
    """Return 'core/<dir>', 'formats/<dir>', 'core/<file>.zig', or 'formats/<file>.zig'."""
    if is_test_or_excluded(path):
        return None
    for prefix, tag in (("zig/src/core/", "core"), ("zig/src/formats/", "formats")):
        if path.startswith(prefix):
            rel = path[len(prefix):]
            if "/" in rel:
                return f"{tag}/{rel.split('/', 1)[0]}"
            if rel == "root.zig":
                return None
            return f"{tag}/{rel}"
    return None


def parse_build_file(path, txt, bcache):
    """Parse one build.zig or zig/build/*.zig file once per text identity."""
    key = (path, id(txt))
    cached = bcache.get(key)
    if cached is not None and cached[0] == txt:
        return cached[1]
    vmap = defaultdict(set)
    if "createModule" in txt and ".root_source_file" in txt:
        for stmt in txt.split(";"):
            if "createModule" not in stmt or ".root_source_file" not in stmt:
                continue
            rs = RSF_RE.findall(stmt)
            if not rs:
                continue
            m = VAR_DECL_RE.search(stmt)
            if m:
                vmap[m[1]].add(rs[0])
        for fm in FIELD_MOD_RE.finditer(txt):
            if not is_commented(txt, fm.start()):
                vmap[fm[1]].add(fm[2])
    fmap = defaultdict(set)
    if ".root_source_file" in txt:
        for m in FN_DEF_RE.finditer(txt):
            if is_commented(txt, m.start()):
                continue
            brace = txt.find("{", m.end())
            if brace == -1:
                continue
            rs = RSF_RE.findall(txt[brace:block_end(txt, brace)])
            if rs:
                fmap[m[1]].update(rs)
    wires = []
    if "wireOne" in txt:
        for m in WIRE_ONE_RE.finditer(txt):
            if not is_commented(txt, m.start()):
                wires.append((m[1], posixpath.normpath(SRC + m[2])))
    bindings = []
    for marker, rx in (("addImport", ADD_IMPORT_RE), (".module", STRUCT_IMP_RE)):
        if marker not in txt:
            continue
        for m in rx.finditer(txt):
            if not is_commented(txt, m.start()) and m[1] not in SKIP_BUILD_IMPORTS:
                bindings.append((m[1], m[2].strip()))
    parsed = (dict(vmap), dict(fmap), tuple(wires), tuple(bindings))
    bcache[key] = (txt, parsed)
    return parsed


def build_named_modules(files, bcache):
    """Map build-wired named module identifiers to their zig/src/*.zig roots."""
    parsed_files = {}
    for path, txt in files.items():
        if path == "build.zig" or (path.startswith("zig/build/") and path.endswith(".zig")):
            parsed_files[path] = parse_build_file(path, txt, bcache)
    named = defaultdict(set)
    for path, (vmap, fmap, wires, bindings) in parsed_files.items():
        for name, full in wires:
            if full in files:
                named[name].add(full)
        dname = posixpath.dirname(path)
        for name, expr in bindings:
            rs = RSF_RE.findall(expr)
            if rs:
                if rs[0] in files:
                    named[name].add(rs[0])
                continue
            om = OTHER_CALL_RE.match(expr)
            if om:
                other = posixpath.normpath(posixpath.join(dname, om[1]))
                other_entry = parsed_files.get(other)
                if other_entry:
                    for r in other_entry[1].get(om[2], ()):
                        if r in files:
                            named[name].add(r)
                continue
            lm = LOCAL_CALL_RE.match(expr)
            if lm:
                for r in fmap.get(lm[1], ()):
                    if r in files:
                        named[name].add(r)
                continue
            im = IDENT_RE.match(expr)
            if im:
                for r in vmap.get(im[1], ()):
                    if r in files:
                        named[name].add(r)
                if "." in expr:
                    for r in vmap.get(expr.split(".")[-1], ()):
                        if r in files:
                            named[name].add(r)
    named["core"] = BARRELS & set(files)
    named["tensorfold"] = {"zig/src/tensorfold.zig"} & set(files)
    return named


def parse_barrels(files, named):
    """Resolve member exports and barrel-to-barrel aliases for pure re-export barrels."""
    exports, aliases, local_imports, sub_barrels = {}, {}, {}, defaultdict(dict)
    for bp in BARRELS:
        if bp not in files:
            continue
        c = strip_test_blocks(files[bp])
        e, a, loc = {}, {}, {}
        for m in IMPORT_RE.finditer(c):
            if is_commented(c, m.start()):
                continue
            lm = LHS_CONST_RE.search(c[max(0, m.start() - 64):m.start()])
            if lm and c[m.end():m.end() + 4].lstrip().startswith(";"):
                loc[lm[1]] = m[1]
        for m in PUB_CONST_RE.finditer(c):
            if is_commented(c, m.start()):
                continue
            sym, rhs = m[1], m[2].strip()
            im = IMPORT_RE.search(rhs)
            if im:
                tgt = im[1]
                if tgt.endswith(".zig") or "/" in tgt:
                    p = posixpath.normpath(posixpath.join(posixpath.dirname(bp), tgt))
                    if p in BARRELS:
                        sub_barrels[bp][sym] = p
                    elif p in files:
                        e[sym] = {p}
                elif tgt in named:
                    rs = named[tgt] - BARRELS
                    if rs:
                        e[sym] = rs
            else:
                a[sym] = [part.strip() for part in rhs.split(".")]
        exports[bp], aliases[bp], local_imports[bp] = e, a, loc
    for _ in range(4):
        for bp in BARRELS:
            if bp not in exports:
                continue
            e, loc = exports[bp], local_imports[bp]
            for sym, parts in aliases[bp].items():
                if sym in e or not parts:
                    continue
                head = parts[0]
                if head in e:
                    e[sym] = set(e[head])
                elif head in loc:
                    tgt = loc[head]
                    is_rel = tgt.endswith(".zig") or "/" in tgt
                    p = posixpath.normpath(posixpath.join(posixpath.dirname(bp), tgt)) if is_rel else None
                    if p in exports and len(parts) >= 2 and parts[1] in exports[p]:
                        e[sym] = set(exports[p][parts[1]])
                    elif p and p in files and p not in BARRELS:
                        e[sym] = {p}
    return exports, sub_barrels


def parse_file_refs(path, raw, fcache):
    """Extract production @import targets and barrel member accesses, cached by (path, text)."""
    key = (path, id(raw))
    cached = fcache.get(key)
    if cached is not None and cached[0] == raw:
        return cached[1]
    if "@import" not in raw:
        res = ((), (), ())
        fcache[key] = (raw, res)
        return res
    tpos = first_test_pos(raw)
    if tpos >= 0:
        has_barrel_hint = ('"core"' in raw or '"tensorfold"' in raw
                           or "root.zig" in raw or "tensorfold.zig" in raw)
        txt = strip_test_blocks(raw, tpos) if (has_barrel_hint or "@import" in raw[tpos:]) else raw
    else:
        txt = raw
    dname = posixpath.dirname(path)
    imports, direct_members = [], []
    barrel_vars = defaultdict(list)
    for m in IMPORT_RE.finditer(txt):
        if is_commented(txt, m.start()):
            continue
        tgt = m[1]
        if tgt in ("std", "builtin"):
            continue
        imports.append(tgt)
        after = txt[m.end():m.end() + 80]
        rm = RHS_MEMBER_RE.match(after)
        if rm:
            direct_members.append((tgt, rm[1], rm[2]))
        is_barrel = tgt in ("core", "tensorfold") or (
            (tgt.endswith(".zig") or "/" in tgt)
            and posixpath.normpath(posixpath.join(dname, tgt)) in BARRELS
        )
        if is_barrel:
            lm = LHS_CONST_RE.search(txt[max(0, m.start() - 64):m.start()])
            if lm:
                submem = rm[1] if (rm and after[rm.end():rm.end() + 2].lstrip().startswith(";")) else None
                if not rm or submem:
                    barrel_vars[lm[1]].append((tgt, submem))
    var_members = []
    if barrel_vars:
        pat = re.compile(r'\b(' + '|'.join(re.escape(v) for v in barrel_vars) + r')\.(\w+)(?:\.(\w+))?')
        for mm in pat.finditer(txt):
            if is_commented(txt, mm.start()):
                continue
            for tgt, submem in barrel_vars[mm[1]]:
                var_members.append((tgt, submem, mm[2]) if submem else (tgt, mm[2], mm[3]))
    res = (tuple(imports), tuple(direct_members), tuple(var_members))
    fcache[key] = (raw, res)
    return res


def find_unwired(files, cache=None):
    """Return frozenset of core/ and formats/ modules unreachable from non-test production entrypoints."""
    bcache, fcache, icache = (cache if cache is not None else ({}, {}, {}))
    named = build_named_modules(files, bcache)
    barrel_exports, sub_barrels = parse_barrels(files, named)
    interesting_named = {"core", "tensorfold"}
    for name, roots in named.items():
        if any(r.startswith(("zig/src/core/", "zig/src/formats/")) or r in BARRELS for r in roots):
            interesting_named.add(name)

    def outgoing(path, filter_domain=False):
        raw = files[path]
        if "@import" not in raw:
            return ()
        dname = posixpath.dirname(path)
        if filter_domain:
            ikey = (path, id(raw))
            icached = icache.get(ikey)
            if icached is not None and icached[0] == raw:
                raw_tgts = icached[1]
            else:
                raw_tgts = tuple(IMPORT_RE.findall(raw))
                icache[ikey] = (raw, raw_tgts)
            hit = False
            for tgt in raw_tgts:
                if tgt in interesting_named:
                    hit = True
                    break
                if tgt.endswith(".zig") or "/" in tgt:
                    p = posixpath.normpath(posixpath.join(dname, tgt))
                    if p.startswith(("zig/src/core/", "zig/src/formats/")) or p in BARRELS:
                        hit = True
                        break
            if not hit:
                return ()
        imports, direct_members, var_members = parse_file_refs(path, raw, fcache)
        out = set()
        for tgt in imports:
            if tgt in ("core", "tensorfold"):
                continue
            if tgt.endswith(".zig") or "/" in tgt:
                p = posixpath.normpath(posixpath.join(dname, tgt))
                if p in files and p not in BARRELS:
                    out.add(p)
            else:
                for r in named.get(tgt, ()):
                    if r not in BARRELS:
                        out.add(r)
        for tgt, mem1, mem2 in (*direct_members, *var_members):
            bpaths = set()
            if tgt in ("core", "tensorfold"):
                bpaths.update(named.get(tgt, ()))
            elif tgt.endswith(".zig") or "/" in tgt:
                p = posixpath.normpath(posixpath.join(dname, tgt))
                if p in BARRELS:
                    bpaths.add(p)
            for bp in bpaths:
                out.update(barrel_exports.get(bp, {}).get(mem1, ()))
                if mem2 and mem1 in sub_barrels.get(bp, {}):
                    out.update(barrel_exports.get(sub_barrels[bp][mem1], {}).get(mem2, ()))
        return out

    prod_roots = [
        p for p in files
        if p.startswith(SRC) and p not in BARRELS and not is_test_or_excluded(p)
        and not p.startswith(("zig/src/core/", "zig/src/formats/"))
    ]
    engine_roots = [
        p for p in files
        if p.startswith("engines/") and not p.endswith("/build.zig") and not is_test_or_excluded(p)
    ]
    visited = set(prod_roots) | set(engine_roots)
    queue = deque()
    for root_file in (*prod_roots, *engine_roots):
        for nxt in outgoing(root_file, filter_domain=True):
            if nxt not in visited and nxt not in BARRELS and not is_test_or_excluded(nxt):
                visited.add(nxt)
                queue.append(nxt)
    while queue:
        cur = queue.popleft()
        for nxt in outgoing(cur, filter_domain=False):
            if nxt not in visited and nxt not in BARRELS and not is_test_or_excluded(nxt):
                visited.add(nxt)
                queue.append(nxt)

    modules = defaultdict(list)
    for path in files:
        mod = target_module_of(path)
        if mod is not None:
            modules[mod].append(path)
    return frozenset(mod for mod, mod_files in modules.items() if not any(f in visited for f in mod_files))


def compare(base_files, head_files, baseline=BASELINE_UNWIRED_ISLANDS):
    """ERROR on any new unwired core/ or formats/ module; ratchet only goes down."""
    cache = ({}, {}, {})
    base_unwired = find_unwired(base_files, cache)
    head_unwired = find_unwired(head_files, cache)
    allowed = base_unwired if baseline is None else (base_unwired & baseline)
    new_unwired = sorted(head_unwired - allowed)
    removed = sorted(base_unwired - head_unwired)
    findings = [
        ("ERROR", f"zig/src/{mod}: new unwired module has zero non-test production callers "
                  f"(wire into a production caller or move under zig/src/experimental/)")
        for mod in new_unwired
    ]
    counts = dict(
        island_base=len(base_unwired),
        island_head=len(head_unwired),
        new_island=len(new_unwired),
        removed_island=len(removed),
    )
    return findings, counts


def check_tree(files, baseline=BASELINE_UNWIRED_ISLANDS):
    """Standalone ratchet check against BASELINE_UNWIRED_ISLANDS (zero base checkout needed)."""
    unwired = find_unwired(files)
    new_unwired = sorted(unwired - baseline)
    findings = [
        ("ERROR", f"zig/src/{mod}: unwired module not in baseline ratchet has zero non-test production callers "
                  f"(wire into a production caller or move under zig/src/experimental/)")
        for mod in new_unwired
    ]
    return findings, unwired


def load_repo_zig(root):
    """Load tracked and untracked non-ignored .zig files from root."""
    raw = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.zig"]
    )
    files = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        rel = entry.decode("utf-8", "surrogateescape")
        p = root / rel
        if p.is_file() and not p.is_symlink():
            files[rel] = p.read_text(encoding="utf-8", errors="replace")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="print all currently unwired modules")
    args = parser.parse_args(argv)
    files = load_repo_zig(ROOT)
    findings, unwired = check_tree(files)
    if args.list:
        for mod in sorted(unwired):
            print(mod)
    for level, msg in findings:
        print(f"{level}: {msg}")
    removed = len(BASELINE_UNWIRED_ISLANDS - unwired)
    print(f"unwired islands: {len(unwired)} (baseline {len(BASELINE_UNWIRED_ISLANDS)}, "
          f"{len(findings)} new, {removed} removed)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
