#!/usr/bin/env python3
"""Static GPU kernel, receipt, spec-cliff, and profiler CI regression guard with zero external dependencies."""
import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys

LOWER_IS_BETTER = ("mean_ms", "median_ms", "p50_ms", "p95_ms", "latency_ms", "verify_ms", "step_ms",
                   "duration_us", "mean_us", "time_ms", "us", "ms")
HIGHER_IS_BETTER = ("tok_s", "tokens_per_s", "decode_tok_s", "prefill_tok_s", "gb_s", "bandwidth_gb_s")
PTX_SUFFIXES = {".ptx", ".cu", ".cuh"}
METAL_SUFFIXES = {".metal", ".h"}
VULKAN_SUFFIXES = {".zig", ".comp", ".glsl", ".c", ".cpp", ".h", ".json"}
RECEIPT_SUFFIXES = {".json", ".csv", ".tsv"}
GB10_MARKERS = re.compile(r"\b(?:sm_121a?|compute_121|gb10|blackwell[-_ ]gb10|dgx[-_ ]spark)\b", re.I)

PTX_MUL32 = re.compile(r"\b(?:mul|mad)\.lo\.(s32|u32)\s+(%[A-Za-z_]\w*)\s*,")
PTX_ADDR_OP = re.compile(
    r"\b(?:cvt\.(?:s64|u64)\.(?:s32|u32)|mul\.wide\.(?:s32|u32)|add\.(?:s64|u64)|"
    r"cvta\.to\.global|ld\.global|st\.global|cp\.async)\b"
)
PTX_REG = re.compile(r"%[A-Za-z_]\w*")
PTX_TCGEN05_OP = re.compile(r"\btcgen05\.(?:mma|cp)\b")
PTX_TCGEN05_COMMIT = re.compile(r"\btcgen05\.commit\b")
PTX_BULK = re.compile(r"\bcp\.async\.bulk\b(?!\.prefetch\.L2\b)")
PTX_BULK_MBAR = re.compile(r"\bmbarrier::complete_tx::bytes\b")
PTX_BULK_COMMIT = re.compile(r"\bcp\.async\.bulk\.commit_group\b")
PTX_BULK_WAIT = re.compile(r"\bcp\.async\.bulk\.wait_group\b")
PTX_EXPECT_TX = re.compile(r"\bmbarrier\.arrive\.expect_tx\b")
PTX_ST_SHARED = re.compile(r"\bst\.shared\b")
PTX_ASYNC_SHARED_READ = re.compile(
    r"\b(?:cp\.async\.bulk(?:\.tensor)?\.global\.shared|tcgen05\.cp|wgmma\.mma_async)\b"
)
PTX_FENCE_PROXY = re.compile(r"\bfence\.proxy\.async\b")
PTX_ELECT_SYNC = re.compile(r"\belect\.sync\b")
PTX_LANEID = re.compile(r"%laneid\b")
PTX_ENTRY = re.compile(r"^\s*(?:\.visible\s+)?(?:\.entry|\.func)\s+([A-Za-z0-9_.$]+)|__global__\s+[^\n{]*\b(\w+)\s*\(")
CUDA_ASM_LINE = re.compile(r'"([^"]+)"')

METAL_FUNC = re.compile(r"^\s*(?:kernel|static|inline|template\b[^{]*)\s+[^\n{]*\b(\w+)\s*\(")
METAL_HALF_SCALE = re.compile(
    r"\b(?:const\s+)?(?:device\s+|threadgroup\s+|constant\s+)?half[24]?\s*\*?\s*"
    r"([A-Za-z0-9_]*(?:scale|scales|inv_scale|group_scale|row_scale|block_scale)\w*)\b"
)
METAL_FLOAT_ACC = re.compile(r"\bfloat[24]?\s+([A-Za-z0-9_]*(?:acc|sum|out|dot|tot|val)\w*)\b")
METAL_BFLOAT_AFFINE = re.compile(r"\bbfloat[24]?\s*\*?\s*(scales|biases|zeros|weights|wq|w)\b")
METAL_HALF_AFFINE = re.compile(r"\bhalf[24]?\s*\*?\s*(scales|biases|zeros|weights|wq|w)\b")

VK_TS_COUNT = re.compile(r"\b(?:max_timestamp_queries|timestamp_queries|queryCount|query_count)\s*(?:=|:)\s*(\d+)\b")
VK_CMD_TS = re.compile(r"\b(?:vkCmdWriteTimestamp2?|cmdWriteTimestamp)\s*\([^)]*,\s*(\d+)\s*\)")
VK_SHARED_DECL = re.compile(r"^\s*shared\s+\w+\s+([A-Za-z_]\w*)\s*\[")
VK_BARRIER = re.compile(r"\b(?:barrier|memoryBarrierShared|groupMemoryBarrier)\s*\(")
VK_PIPE_BARRIER = re.compile(r"\b(?:vkCmdPipelineBarrier2?|cmdPipelineBarrier|memoryBarrier)\b")
VK_DISPATCH = re.compile(r"\b(?:vkCmdDispatch|cmdDispatch)\b")


@dataclass(frozen=True)
class Finding:
    """One deterministic static guard or receipt check finding."""
    rule: str
    severity: str
    path: str
    line: int
    message: str


def iter_files(paths: list[str], suffixes: set[str]) -> list[Path]:
    """Expand file and directory paths deterministically in sorted order."""
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out.extend(c for c in sorted(p.rglob("*")) if c.is_file() and c.suffix.lower() in suffixes)
    return out


def strip_c_comments(line: str) -> str:
    """Strip single-line C/PTX/Metal comments for instruction matching."""
    idx = line.find("//")
    return line[:idx] if idx >= 0 else line


def split_blocks(lines: list[str], header_rx: re.Pattern[str]) -> list[tuple[str, int, list[tuple[int, str]]]]:
    """Group file lines into per-kernel/function blocks while tracking 1-based line numbers."""
    blocks: list[tuple[str, int, list[tuple[int, str]]]] = []
    name, start, current = "<module>", 1, []
    for idx, raw in enumerate(lines, 1):
        if m := header_rx.search(raw):
            if current:
                blocks.append((name, start, current))
            name = next((g for g in m.groups() if g), "<fn>")
            start, current = idx, [(idx, raw)]
        else:
            current.append((idx, raw))
    if current:
        blocks.append((name, start, current))
    return blocks


def extract_ptx_lines(block: list[tuple[int, str]], is_raw_ptx: bool) -> list[tuple[int, str]]:
    """Extract PTX instructions from raw PTX or inline CUDA asm string literals."""
    if is_raw_ptx:
        return [(ln, strip_c_comments(txt)) for ln, txt in block]
    out: list[tuple[int, str]] = []
    in_asm = False
    for ln, raw in block:
        txt = strip_c_comments(raw)
        if re.search(r"\basm\s*(?:volatile)?\s*\(", txt):
            in_asm = True
        if in_asm:
            for m in CUDA_ASM_LINE.finditer(txt):
                for stmt in m.group(1).replace("\\n", ";").replace("\\t", " ").split(";"):
                    if stmt.strip():
                        out.append((ln, stmt.strip()))
            if ");" in txt:
                in_asm = False
    return out


def scan_ptx_text(path: str, text: str, is_raw_ptx: bool) -> list[Finding]:
    """Scan PTX or inline-PTX CUDA source for sm_120/sm_121 addressing and async-proxy hazards."""
    findings: list[Finding] = []
    for fn_name, _, block in split_blocks(text.splitlines(), PTX_ENTRY):
        insts = extract_ptx_lines(block, is_raw_ptx)
        if not insts:
            continue
        mul32_regs: dict[str, tuple[int, str]] = {}
        flagged_regs: set[str] = set()
        tcgen_line = first_expect_tx = first_complete_tx = shared_store = elect_ln = laneid_ln = None
        has_tcgen_commit = has_bulk_commit = has_bulk_wait = False
        bulk_no_mbar: list[int] = []

        for ln, inst in insts:
            if m := PTX_MUL32.search(inst):
                mul32_regs[m.group(2)] = (ln, m.group(1))
            if PTX_ADDR_OP.search(inst):
                regs = PTX_REG.findall(inst)
                for reg in regs[1:] if len(regs) > 1 else regs:
                    if reg in mul32_regs and reg not in flagged_regs:
                        def_ln, ty = mul32_regs[reg]
                        flagged_regs.add(reg)
                        findings.append(Finding(
                            "ptx-s32-addr-wrap", "error", path, ln,
                            f"{fn_name}: 32-bit mul/mad.lo.{ty} {reg} (line {def_ln}) feeds 64-bit address; "
                            f"use mul.wide to prevent 2^31 wrap",
                        ))
            if PTX_TCGEN05_OP.search(inst) and tcgen_line is None:
                tcgen_line = ln
            if PTX_TCGEN05_COMMIT.search(inst):
                has_tcgen_commit = True
            if PTX_BULK_COMMIT.search(inst):
                has_bulk_commit = True
            elif PTX_BULK_WAIT.search(inst):
                has_bulk_wait = True
            elif PTX_BULK.search(inst):
                if PTX_BULK_MBAR.search(inst):
                    first_complete_tx = first_complete_tx or ln
                else:
                    bulk_no_mbar.append(ln)
            elif PTX_BULK_MBAR.search(inst):
                first_complete_tx = first_complete_tx or ln
            if PTX_EXPECT_TX.search(inst):
                first_expect_tx = first_expect_tx or ln
            if PTX_ST_SHARED.search(inst):
                shared_store = ln
            if PTX_FENCE_PROXY.search(inst):
                shared_store = None
            if shared_store is not None and PTX_ASYNC_SHARED_READ.search(inst):
                findings.append(Finding(
                    "ptx-proxy-fence", "error", path, ln,
                    f"{fn_name}: generic st.shared (line {shared_store}) feeds async proxy without fence.proxy.async",
                ))
                shared_store = None
            if PTX_ELECT_SYNC.search(inst):
                elect_ln = elect_ln or ln
            if PTX_LANEID.search(inst):
                laneid_ln = laneid_ln or ln

        if tcgen_line is not None and not has_tcgen_commit:
            findings.append(Finding("ptx-tcgen05-commit", "error", path, tcgen_line,
                                    f"{fn_name}: tcgen05.mma/cp without matching tcgen05.commit"))
        if bulk_no_mbar and not (has_bulk_commit and has_bulk_wait):
            findings.append(Finding("ptx-bulk-commit-wait", "error", path, bulk_no_mbar[0],
                                    f"{fn_name}: cp.async.bulk without complete_tx or commit_group/wait_group"))
        if first_complete_tx is not None and (first_expect_tx is None or first_complete_tx < first_expect_tx):
            findings.append(Finding("ptx-mbarrier-order", "error", path, first_complete_tx,
                                    f"{fn_name}: mbarrier::complete_tx::bytes before mbarrier.arrive.expect_tx"))
        if elect_ln is not None and laneid_ln is not None:
            findings.append(Finding(
                "ptx-elect-laneid", "error", path, max(elect_ln, laneid_ln),
                f"{fn_name}: elect.sync (line {elect_ln}) combined with %laneid (line {laneid_ln})",
            ))
    return findings


def scan_metal_text(path: str, text: str) -> list[Finding]:
    """Lint Metal shaders for unpromoted fp16 scales in fp32 accumulators and mixed bf16/fp16 affine scales."""
    findings: list[Finding] = []
    for fn_name, _, block in split_blocks(text.splitlines(), METAL_FUNC):
        half_scales: set[str] = set()
        float_accs: set[str] = set()
        bfloat_roles: dict[str, int] = {}
        half_roles: dict[str, int] = {}
        for ln, raw in block:
            line = strip_c_comments(raw)
            half_scales.update(m.group(1) for m in METAL_HALF_SCALE.finditer(line))
            float_accs.update(m.group(1) for m in METAL_FLOAT_ACC.finditer(line))
            for m in METAL_BFLOAT_AFFINE.finditer(line):
                bfloat_roles.setdefault(m.group(1), ln)
            for m in METAL_HALF_AFFINE.finditer(line):
                half_roles.setdefault(m.group(1), ln)
            if half_scales and float_accs and ("*" in line or "fma(" in line):
                for acc in float_accs:
                    if not re.search(rf"\b{re.escape(acc)}\s*(?:\+=|=)|\bfma\s*\([^;]*\b{re.escape(acc)}\b", line):
                        continue
                    for sc in half_scales:
                        if not re.search(rf"\b{re.escape(sc)}\b", line):
                            continue
                        if not re.search(rf"\bfloat[24]?\s*\(\s*{re.escape(sc)}\b", line):
                            findings.append(Finding(
                                "metal-fp16-scale-in-fp32-acc", "error", path, ln,
                                f"{fn_name}: half scale '{sc}' multiplies into fp32 '{acc}' without float({sc})",
                            ))
                            break
        if bfloat_roles and half_roles:
            other = ("biases", "zeros", "weights", "wq", "w")
            if ("scales" in bfloat_roles and any(k in half_roles for k in other)) or (
                "scales" in half_roles and any(k in bfloat_roles for k in other)
            ):
                ln0 = min(min(bfloat_roles.values()), min(half_roles.values()))
                findings.append(Finding(
                    "metal-mixed-affine-scale", "error", path, ln0,
                    f"{fn_name}: mixed bfloat ({','.join(sorted(bfloat_roles))}) and "
                    f"half ({','.join(sorted(half_roles))}) affine scale/weight types",
                ))
    return findings


def scan_vulkan_text(path: str, text: str, max_ts: int = 4096) -> list[Finding]:
    """Check Vulkan sources for >=4096 timestamp-pool wraps and MoE write-after-read barrier hazards."""
    findings: list[Finding] = []
    lines = text.splitlines()
    suffix = Path(path).suffix.lower()
    for ln, raw in enumerate(lines, 1):
        line = strip_c_comments(raw)
        if m := VK_TS_COUNT.search(line):
            val = int(m.group(1))
            if val >= max_ts:
                findings.append(Finding("vulkan-ts-pool-limit", "error", path, ln,
                                        f"timestamp query pool count {val} >= {max_ts} wraps to zero"))
        if m := VK_CMD_TS.search(line):
            idx = int(m.group(1))
            if idx >= max_ts:
                findings.append(Finding("vulkan-ts-pool-limit", "error", path, ln,
                                        f"timestamp query index {idx} >= {max_ts} exceeds safe pool limit"))
    if suffix in {".comp", ".glsl"}:
        shared_arrays: set[str] = set()
        read_seen: dict[str, int] = {}
        for ln, raw in enumerate(lines, 1):
            line = strip_c_comments(raw)
            if m := VK_SHARED_DECL.match(line):
                shared_arrays.add(m.group(1))
                continue
            if VK_BARRIER.search(line):
                read_seen.clear()
                continue
            for arr in shared_arrays:
                if f"{arr}[" not in line:
                    continue
                if re.search(rf"\b{re.escape(arr)}\s*\[[^\]]+\]\s*(?:[+\-*/]?=(?!=))", line):
                    if arr in read_seen:
                        findings.append(Finding(
                            "vulkan-moe-war", "error", path, ln,
                            f"shared '{arr}' written after read (line {read_seen.pop(arr)}) without barrier()",
                        ))
                else:
                    read_seen.setdefault(arr, ln)
    elif suffix in {".zig", ".c", ".cpp"} and re.search(r"(?:moe|expert)", path + "\n" + text, re.I):
        last_dispatch: int | None = None
        for ln, raw in enumerate(lines, 1):
            line = strip_c_comments(raw)
            if VK_PIPE_BARRIER.search(line):
                last_dispatch = None
            elif VK_DISPATCH.search(line):
                if last_dispatch is not None:
                    findings.append(Finding(
                        "vulkan-moe-war", "error", path, ln,
                        f"consecutive MoE/expert dispatch (prev line {last_dispatch}) without pipeline barrier",
                    ))
                last_dispatch = ln
    return findings


def scan_spark_sync_json(path: str, data: object) -> list[Finding]:
    """Validate GB10 sm_121 receipts for CU_CTX_SCHED_BLOCKING_SYNC and benchmark-card hygiene."""
    findings: list[Finding] = []
    if not isinstance(data, dict):
        return findings
    if GB10_MARKERS.search(json.dumps(data, sort_keys=True)):
        flags_field = str(data.get("cuda_ctx_flags", "")) + " " + str(data.get("ctx_flags", ""))
        has_flag = (data.get("cu_ctx_sched_blocking_sync") is True or data.get("blocking_sync") is True
                    or "CU_CTX_SCHED_BLOCKING_SYNC" in flags_field)
        if not has_flag:
            findings.append(Finding(
                "spark-blocking-sync", "error", path, 1,
                "GB10/sm_121 receipt missing CU_CTX_SCHED_BLOCKING_SYNC (risks async launch undercounting)",
            ))
    if (data.get("speculative_lookup") or data.get("lookup_mode")) and not data.get("lookup_corpus"):
        findings.append(Finding("bench-card-lookup-corpus", "error", path, 1,
                                "speculative lookup receipt missing required lookup_corpus disclosure"))
    if data.get("benchmark_card") is True and not (data.get("cold_fresh_prose") and data.get("reuse_edit_split")):
        findings.append(Finding("bench-card-split", "error", path, 1,
                                "benchmark card missing cold_fresh_prose and reuse_edit_split disclosure"))
    return findings


def scan_spark_sync_code(path: str, text: str) -> list[Finding]:
    """Flag GB10/sm_121 host timing code that omits CU_CTX_SCHED_BLOCKING_SYNC."""
    findings: list[Finding] = []
    if not GB10_MARKERS.search(text):
        return findings
    for ln, raw in enumerate(text.splitlines(), 1):
        line = strip_c_comments(raw)
        if re.search(r"\b(?:cuCtxCreate|cudaSetDeviceFlags)\s*\(", line):
            if "CU_CTX_SCHED_BLOCKING_SYNC" not in line and "cudaDeviceScheduleBlockingSync" not in line:
                findings.append(Finding("spark-blocking-sync", "error", path, ln,
                                        "GB10/sm_121 context init omits CU_CTX_SCHED_BLOCKING_SYNC"))
    return findings


def load_tabular_rows(path: Path) -> list[dict[str, object]]:
    """Load rows from JSON, CSV, or TSV receipt files without external packages."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        return [dict(r) for r in csv.DictReader(raw.splitlines(), delimiter="\t" if suffix == ".tsv" else ",")]
    doc = json.loads(raw)
    if isinstance(doc, list):
        return [r for r in doc if isinstance(r, dict)]
    if isinstance(doc, dict):
        for key in ("rows", "kernels", "benchmarks", "entries", "sweep", "points"):
            if isinstance(doc.get(key), list):
                return [r for r in doc[key] if isinstance(r, dict)]
        if all(isinstance(v, dict) for v in doc.values()):
            return [{"name": k, **v} for k, v in doc.items()]
        return [doc]
    return []


def first_float(row: dict[str, object], keys: tuple[str, ...]) -> tuple[str, float] | None:
    """Return the first finite numeric metric key and float value present in a row."""
    for k in keys:
        if k in row and row[k] not in (None, ""):
            try:
                val = float(row[k])
                if math.isfinite(val):
                    return k, val
            except (TypeError, ValueError):
                continue
    return None


def validate_nonneg_finite(name: str, value: float) -> None:
    """Reject NaN, Inf, and negative threshold values fail-closed."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")


def scan_spec_cliff(path: Path, threshold_pct: float = 15.0) -> list[Finding]:
    """Detect >=threshold percent verify-pass latency cliffs across B=1..16 batch sweeps."""
    validate_nonneg_finite("--threshold", threshold_pct)
    findings: list[Finding] = []
    grouped: dict[str, list[tuple[int, float, str]]] = {}
    for row in load_tabular_rows(path):
        b_raw = row.get("B", row.get("batch_size", row.get("batch")))
        if b_raw in (None, ""):
            continue
        try:
            b_val = int(b_raw)
        except (TypeError, ValueError):
            continue
        if not (1 <= b_val <= 16):
            continue
        metric = first_float(row, LOWER_IS_BETTER)
        if metric is None:
            continue
        series = str(row.get("series", row.get("model", row.get("workload", "default"))))
        grouped.setdefault(series, []).append((b_val, metric[1], metric[0]))
    for series, pts in sorted(grouped.items()):
        pts.sort(key=lambda item: item[0])
        for (b0, v0, mname), (b1, v1, _) in zip(pts, pts[1:]):
            if v0 > 0.0 and (jump := ((v1 - v0) / v0) * 100.0) >= threshold_pct:
                findings.append(Finding(
                    "spec-cliff", "error", str(path), 1,
                    f"{series}: B={b0}->{b1} {mname} jumped +{jump:.2f}% ({v0:.3f} -> {v1:.3f}, "
                    f"limit {threshold_pct:.1f}%)",
                ))
    return findings


QUALIFIER_KEYS = ("op", "shape", "geometry", "variant", "dtype", "quant",
                  "batch", "B", "batch_size", "context", "ctx", "seq_len", "backend", "device")


def row_key(row: dict[str, object]) -> str | None:
    """Build complete canonical row identity including shape/geometry/variant qualifiers."""
    base_key, base_val = None, None
    for key in ("name", "kernel", "workload", "id", "op"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            base_key, base_val = key, val.strip()
            break
    if base_val is None:
        return None
    parts = [base_val]
    for qk in QUALIFIER_KEYS:
        if qk == base_key or qk not in row or row[qk] in (None, ""):
            continue
        qv = row[qk]
        if isinstance(qv, (list, dict)):
            rendered = json.dumps(qv, sort_keys=True, separators=(",", ":"))
        else:
            rendered = str(qv).strip()
        if rendered:
            parts.append(f"{qk}={rendered}")
    return "|".join(parts)


def index_unique_rows(rows: list[dict[str, object]], label: str) -> dict[str, dict[str, object]]:
    """Index profiler rows by canonical key and fail closed on ambiguous duplicate keys."""
    indexed: dict[str, dict[str, object]] = {}
    for r in rows:
        k = row_key(r)
        if k is None:
            continue
        if k in indexed:
            raise ValueError(f"ambiguous duplicate row key {k!r} in {label}")
        indexed[k] = r
    return indexed


def diff_receipts(
    base_path: Path, cand_path: Path, ci_gate_pct: float, metric_override: str | None = None
) -> dict[str, object]:
    """Compare matched profiler rows and report regressions while ignoring renamed or new rows."""
    validate_nonneg_finite("--ci-gate", ci_gate_pct)
    base_rows = index_unique_rows(load_tabular_rows(base_path), str(base_path))
    cand_rows = index_unique_rows(load_tabular_rows(cand_path), str(cand_path))
    comparisons, regressions = [], []
    for key in sorted(set(base_rows) & set(cand_rows)):
        br, cr = base_rows[key], cand_rows[key]
        if metric_override:
            bm, cm = first_float(br, (metric_override,)), first_float(cr, (metric_override,))
            higher_better = metric_override in HIGHER_IS_BETTER
        else:
            bm = first_float(br, LOWER_IS_BETTER)
            cm = first_float(cr, (bm[0],)) if bm else None
            higher_better = False
            if bm is None or cm is None:
                bm = first_float(br, HIGHER_IS_BETTER)
                cm = first_float(cr, (bm[0],)) if bm else None
                higher_better = True
        if bm is None or cm is None or bm[1] <= 0.0:
            continue
        mname, bval, cval = bm[0], bm[1], cm[1]
        reg_pct = ((bval - cval) / bval * 100.0) if higher_better else ((cval - bval) / bval * 100.0)
        failed = reg_pct > 0.0 and reg_pct >= ci_gate_pct
        item = {"row": key, "metric": mname, "direction": "higher_is_better" if higher_better else "lower_is_better",
                "baseline": bval, "candidate": cval, "regression_pct": round(reg_pct, 4), "regressed": failed}
        comparisons.append(item)
        if failed:
            regressions.append(item)
    return {
        "baseline": str(base_path), "candidate": str(cand_path), "ci_gate_pct": ci_gate_pct,
        "matched": len(comparisons), "ignored_added": len(set(cand_rows) - set(base_rows)),
        "ignored_removed": len(set(base_rows) - set(cand_rows)), "regressions": regressions,
        "comparisons": comparisons, "passed": len(regressions) == 0,
    }


def emit_findings(findings: list[Finding], as_json: bool) -> int:
    """Emit static findings in human or JSON format; return 1 on errors, 0 otherwise."""
    errors = sum(1 for f in findings if f.severity == "error")
    if as_json:
        print(json.dumps({"passed": errors == 0, "errors": errors, "findings": [asdict(f) for f in findings]},
                         indent=2))
    else:
        for f in findings:
            print(f"{f.severity.upper()} [{f.rule}] {f.path}:{f.line}: {f.message}")
        print(f"gpu_static_guard: {'PASS' if errors == 0 else 'FAIL'} ({errors} error(s))")
    return 1 if errors else 0


def run_diff(base: str, cand: str, ci_gate: float, metric: str | None, as_json: bool) -> int:
    """Execute profiler receipt diff and exit 3 on matched-row CI gate regressions."""
    try:
        report = diff_receipts(Path(base), Path(cand), ci_gate, metric)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"diff: matched={report['matched']} ignored_added={report['ignored_added']} "
              f"ignored_removed={report['ignored_removed']} gate={ci_gate:.2f}%")
        for reg in report["regressions"]:
            print(f"REGRESSION {reg['row']} ({reg['metric']}): {reg['baseline']:.4f} -> {reg['candidate']:.4f} "
                  f"(+{reg['regression_pct']:.2f}% >= {ci_gate:.2f}%)")
        print(f"diff: {'PASS' if report['passed'] else 'FAIL (exit 3)'}")
    return 0 if report["passed"] else 3


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for static GPU kernel/receipt checks and profiler diff gating."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--diff" in raw_argv and (not raw_argv or raw_argv[0].startswith("-")):
        dp = argparse.ArgumentParser(description="Profiler receipt diff gate")
        dp.add_argument("--diff", nargs=2, metavar=("BASELINE", "CANDIDATE"), required=True)
        dp.add_argument("--ci-gate", type=float, required=True)
        dp.add_argument("--metric", default=None)
        dp.add_argument("--json", action="store_true")
        ns = dp.parse_args(raw_argv)
        if not math.isfinite(ns.ci_gate) or ns.ci_gate < 0.0:
            dp.error("--ci-gate must be finite and non-negative")
        return run_diff(ns.diff[0], ns.diff[1], ns.ci_gate, ns.metric, ns.json)

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_text in (
        ("ptx", "Scan sm_120/sm_121 PTX and CUDA sources for 32-bit wrap and async-proxy hazards"),
        ("metal", "Lint Metal shaders for fp16 scale promotion and mixed bf16/fp16 affine scales"),
        ("vulkan", "Check Vulkan timestamp query pool <4096 caps and MoE WAR barriers"),
        ("spark-sync", "Check GB10 sm_121 receipts and host launch code for CU_CTX_SCHED_BLOCKING_SYNC"),
        ("all", "Run all static source and receipt guards across paths"),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("paths", nargs="+")
        sp.add_argument("--json", action="store_true")
        if name == "vulkan":
            sp.add_argument("--max-ts", type=int, default=4096)

    sc = sub.add_parser("spec-cliff", help="Detect >=15%% B=1..16 speculative verify latency cliffs")
    sc.add_argument("paths", nargs="+")
    sc.add_argument("--threshold", type=float, default=15.0)
    sc.add_argument("--json", action="store_true")

    df = sub.add_parser("diff", help="Diff profiler receipts with --ci-gate PCT (exit 3 on regression)")
    df.add_argument("baseline")
    df.add_argument("candidate")
    df.add_argument("--ci-gate", type=float, required=True)
    df.add_argument("--metric", default=None)
    df.add_argument("--json", action="store_true")

    args = ap.parse_args(raw_argv)
    if args.cmd == "diff":
        if not math.isfinite(args.ci_gate) or args.ci_gate < 0.0:
            ap.error("--ci-gate must be finite and non-negative")
        return run_diff(args.baseline, args.candidate, args.ci_gate, args.metric, args.json)
    if args.cmd == "spec-cliff":
        if not math.isfinite(args.threshold) or args.threshold < 0.0:
            ap.error("--threshold must be finite and non-negative")

    findings: list[Finding] = []
    if args.cmd in ("ptx", "all"):
        for p in iter_files(args.paths, PTX_SUFFIXES):
            findings.extend(scan_ptx_text(str(p), p.read_text(encoding="utf-8", errors="replace"),
                                          p.suffix.lower() == ".ptx"))
    if args.cmd in ("metal", "all"):
        for p in iter_files(args.paths, METAL_SUFFIXES):
            findings.extend(scan_metal_text(str(p), p.read_text(encoding="utf-8", errors="replace")))
    if args.cmd in ("vulkan", "all"):
        max_ts = getattr(args, "max_ts", 4096)
        for p in iter_files(args.paths, VULKAN_SUFFIXES):
            findings.extend(scan_vulkan_text(str(p), p.read_text(encoding="utf-8", errors="replace"), max_ts))
    if args.cmd in ("spark-sync", "all"):
        for p in iter_files(args.paths, RECEIPT_SUFFIXES | PTX_SUFFIXES | {".zig", ".c"}):
            if p.suffix.lower() == ".json":
                try:
                    findings.extend(scan_spark_sync_json(str(p), json.loads(p.read_text(encoding="utf-8"))))
                except (OSError, json.JSONDecodeError):
                    pass
            elif p.suffix.lower() in PTX_SUFFIXES | {".zig", ".c"}:
                findings.extend(scan_spark_sync_code(str(p), p.read_text(encoding="utf-8", errors="replace")))
    if args.cmd == "spec-cliff":
        for p in iter_files(args.paths, RECEIPT_SUFFIXES):
            findings.extend(scan_spec_cliff(p, args.threshold))
    return emit_findings(findings, args.json)


if __name__ == "__main__":
    raise SystemExit(main())
