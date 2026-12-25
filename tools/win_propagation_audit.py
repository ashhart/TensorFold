#!/usr/bin/env python3
"""Scan TensorFold families and kernels to audit All-Models x All-Backends lossless win propagation."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

SCHEMA_VERSION = "v1.5.0-win-propagation-audit-v1"
BACKENDS = ("metal", "cuda", "vulkan", "xpu", "cpu")
SHARED_FAMILY_DIRS = frozenset({"dflash", "qwen_shared"})
SOURCE_EXTS = frozenset({".zig", ".metal", ".cu", ".cuh", ".comp", ".cl", ".c", ".h", ".hpp"})
NON_TRACKED_EXTS = frozenset({".hip"})
NON_TRACKED_BACKEND_TOKENS = ("hip", "rocm", "hexagon")
KERNEL_ALIASES = {
    "dsv41": "deepseek_v41",
    "flashnext_tfq3": "flashnext",
    "glm_tfq3": "glm",
    "inkling2_exl3": "inkling2",
    "kimi": "kimi_k3",
    "qwen35": "qwen3_5",
    "qwen36": "qwen3_5",
}
BACKEND_TOKENS = {
    "metal": ("metal", "metal4", "metal_exl3"),
    "cuda": ("cuda",),
    "vulkan": ("vulkan",),
    "xpu": ("xpu",),
    "cpu": ("cpu",),
}
IMPORT_RE = re.compile(r'@import\("([^"]+)"\)')
BACKEND_IMPORT_PATS = {
    "metal": re.compile(r"(?:^|/)(?:metal|mtl|metal4|metal_exl3)(?:[._/]|$)|_metal(?:4|_exl3)?\.zig$", re.I),
    "cuda": re.compile(r"(?:^|/)cuda(?:[._/]|$)|_cuda\.zig$", re.I),
    "vulkan": re.compile(r"(?:^|/)vulkan(?:[._/]|$)|_vulkan\.zig$", re.I),
    "xpu": re.compile(r"(?:^|/)xpu(?:[._/]|$)|_xpu\.zig$", re.I),
    "cpu": re.compile(r"(?:^|/)cpu(?:[._/]|$)|_cpu\.zig$", re.I),
}
NON_TRACKED_IMPORT_PAT = re.compile(
    r"(?:^|/)(?:hip|rocm|hexagon)(?:[._/]|$)|_(?:hip|rocm|hexagon)\.zig$",
    re.I,
)
COMMENT_OR_STRING_RE = re.compile(
    r'^[ \t]*\\\\[^\n]*|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/',
    re.M,
)

WINS = (
    {
        "id": "int_ordered_argmax",
        "title": "Int-Ordered BF16/FP16 Argmax",
        "summary": "Integer bit-ordered BF16/FP16 greedy argmax preserving exact subnormal ordering.",
        "match_all": (
            re.compile(r"(?<![a-z0-9])(?:argmax|argreduce|greedy_pick|greedyVerify)(?![a-z0-9])", re.I),
            re.compile(
                r"0x10000u?\s*-\s*\w|\^\s*0x8000u?|"
                r"(?<![a-z0-9])(?:argmax_order|order_bf16|bf16_ord|fp16_ord|ordered_bf16)(?![a-z0-9])",
                re.I,
            ),
        ),
    },
    {
        "id": "ozaki2_exact_crt",
        "title": "Ozaki-II Exact MoE/Dense CRT",
        "summary": "Multi-modulus Ozaki-II exact CRT dense and MoE GEMM accumulation.",
        "match_all": (re.compile(r"(?<![a-z0-9])(?:ozaki2?|exl3_ozaki)(?![a-z0-9])", re.I),),
    },
    {
        "id": "exl3_routed_moe",
        "title": "EXL3 Fast Routed MoE",
        "summary": "Native EXL3 routed MoE expert kernels and decode dispatch.",
        "match_all": (
            re.compile(r"(?<![a-z0-9])exl3(?![a-z0-9])", re.I),
            re.compile(r"(?<![a-z0-9])(?:experts?|moe|routed|exl3_fuse|exl3_dflash)(?![a-z0-9])", re.I),
        ),
    },
    {
        "id": "device_spec_verify",
        "title": "Device Speculative Draft Verify",
        "summary": "Device-side DFlash-2, MTP, or draft-tree verification kernels and hooks.",
        "match_all": (
            re.compile(
                r"(?<![a-z0-9])(?:dflash2?|mtp_pick|df2_tree|tree_walk|draft_tree|"
                r"verify_tree|spec_verify|flashnext_mtp|qwen36_mtp)(?![a-z0-9])",
                re.I,
            ),
        ),
    },
    {
        "id": "paged_radix_cache",
        "title": "Paged/Radix Prompt Cache",
        "summary": "Paged KV pool and radix prefix sharing across turns.",
        "match_all": (
            re.compile(
                r"(?<![a-z0-9])(?:TF_KV_SHARE|kv_pages|kv_pool|prompt_radix|"
                r"kv_prompts|paged_kv|paged_attn|snap_fork)(?![a-z0-9])",
                re.I,
            ),
        ),
    },
    {
        "id": "strict_tool_grammar",
        "title": "Strict Tool/Grammar Masking",
        "summary": "Family decode/verify integration with strict grammar masks or tool-call hooks.",
        "match_all": (
            re.compile(
                r"lanes\.grammar|grammar\.allows|"
                r"(?<![a-z0-9])(?:verifyMask|mask_words|grammar_mask|tool_calls|tool_schema)(?![a-z0-9])",
                re.I,
            ),
        ),
    },
    {
        "id": "tfsnap_session",
        "title": ".tfsnap Session Support",
        "summary": "Lossless .tfsnap session snapshot, exppack, or hibernation support.",
        "match_all": (
            re.compile(
                r"(?<![a-z0-9])(?:tfsnap|agent_hibernate|snapshot_exppack|saveSnapshot|restoreSnapshot)(?![a-z0-9])",
                re.I,
            ),
        ),
    },
)
WIN_BY_ID = {w["id"]: w for w in WINS}


def strip_comments(text):
    """Strip line and block comments while preserving string and character literals."""
    return COMMENT_OR_STRING_RE.sub(lambda m: " " if m.group(0).startswith("/") else m.group(0), text)


def _has_token(name, tokens):
    return any(
        name == tok or name.startswith(tok + "_") or name.endswith("_" + tok) or ("_" + tok + "_") in name
        for tok in tokens
    )


def is_test_path(rel_path):
    """Return True when a relative path is a test, selftest, fixture, or contract control file."""
    path = Path(rel_path.lower())
    name = path.name
    stem = path.stem
    if (
        name.endswith("_test.zig")
        or name.startswith("test_")
        or name.startswith("contract_")
        or stem.endswith("_selftest")
        or stem.endswith("_tests")
        or stem == "host_tests"
        or "_test_" in stem
        or stem.endswith("_fixture")
        or stem.endswith("_fixtures")
        or "_fixture_" in stem
    ):
        return True
    return bool(set(path.parts) & {"tests", "controls", "fixtures"})


def discover_families(root):
    """Discover real model family directories under zig/src/families/."""
    fam_root = root / "zig" / "src" / "families"
    if not fam_root.is_dir():
        return []
    found = []
    for entry in sorted(fam_root.iterdir()):
        if not entry.is_dir() or entry.name in SHARED_FAMILY_DIRS or entry.name.startswith("."):
            continue
        if any(
            p.suffix.lower() in SOURCE_EXTS and not is_test_path(p.relative_to(root).as_posix())
            for p in entry.rglob("*")
        ):
            found.append(entry.name)
    return found


def infer_family_backend(rel_path, text):
    """Infer tracked backend(s), non_tracked, or shared for a file under zig/src/families/<family>/."""
    path = Path(rel_path)
    parts = path.parts[4:]
    stem = path.stem.lower()
    ext = path.suffix.lower()
    if ext in NON_TRACKED_EXTS:
        return ("non_tracked",)
    if ext == ".metal":
        return ("metal",)
    if ext in (".cu", ".cuh"):
        return ("cuda",)
    if ext == ".comp":
        return ("vulkan",)
    if ext == ".cl":
        return ("xpu",)
    if any(_has_token(seg.lower(), NON_TRACKED_BACKEND_TOKENS) for seg in parts[:-1]) or _has_token(
        stem, NON_TRACKED_BACKEND_TOKENS
    ):
        return ("non_tracked",)
    for backend, tokens in BACKEND_TOKENS.items():
        if any(_has_token(seg.lower(), tokens) for seg in parts[:-1]) or _has_token(stem, tokens):
            return (backend,)
    imps = IMPORT_RE.findall(strip_comments(text))
    imported = [b for b in BACKENDS if any(BACKEND_IMPORT_PATS[b].search(im) for im in imps)]
    if imported:
        return tuple(imported)
    if any(NON_TRACKED_IMPORT_PAT.search(im) for im in imps):
        return ("non_tracked",)
    return ("shared",)


def map_kernel_family(backend, rel_under_backend, families):
    """Map a kernel file path under zig/kernels/<backend>/ to a model family or None."""
    parts = Path(rel_under_backend).parts
    if not parts:
        return None
    first = parts[0].lower()
    fam_set = set(families)
    if first in fam_set:
        return first
    if first in KERNEL_ALIASES and KERNEL_ALIASES[first] in fam_set:
        return KERNEL_ALIASES[first]
    stem = Path(parts[-1]).stem.lower()
    for alias, target in sorted(KERNEL_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if target in fam_set and (stem == alias or stem.startswith(alias + "_")):
            return target
    for fam in sorted(families, key=len, reverse=True):
        if stem == fam or stem.startswith(fam + "_"):
            return fam
    return None


def file_matches_win(text, win):
    """Return True when comment-stripped source text satisfies all code markers for `win`."""
    cleaned = strip_comments(text)
    return all(pat.search(cleaned) for pat in win["match_all"])


def scan_repository(root):
    """Scan families and kernels under `root` to build the factual win propagation matrix."""
    root = Path(root).resolve()
    families = discover_families(root)
    fam_backends = {f: set() for f in families}
    evidence = {f: {w["id"]: {b: [] for b in BACKENDS} for w in WINS} for f in families}
    shared_hits = {f: {w["id"]: [] for w in WINS} for f in families}

    fam_root = root / "zig" / "src" / "families"
    for fam in families:
        fdir = fam_root / fam
        for path in sorted(fdir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SOURCE_EXTS:
                continue
            rel = path.relative_to(root).as_posix()
            if is_test_path(rel):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            backends = infer_family_backend(rel, text)
            if backends == ("non_tracked",):
                continue
            for b in backends:
                if b in BACKENDS:
                    fam_backends[fam].add(b)
            cleaned = strip_comments(text)
            for win in WINS:
                if not all(pat.search(cleaned) for pat in win["match_all"]):
                    continue
                for b in backends:
                    if b in BACKENDS:
                        evidence[fam][win["id"]][b].append(rel)
                    elif b == "shared":
                        shared_hits[fam][win["id"]].append(rel)

    kern_root = root / "zig" / "kernels"
    if kern_root.is_dir():
        for backend in ("metal", "cuda", "vulkan", "xpu"):
            bdir = kern_root / backend
            if not bdir.is_dir():
                continue
            for path in sorted(bdir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in SOURCE_EXTS:
                    continue
                rel = path.relative_to(root).as_posix()
                if is_test_path(rel):
                    continue
                fam = map_kernel_family(backend, path.relative_to(bdir).as_posix(), families)
                if fam is None:
                    continue
                fam_backends[fam].add(backend)
                cleaned = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
                for win in WINS:
                    if all(pat.search(cleaned) for pat in win["match_all"]):
                        evidence[fam][win["id"]][backend].append(rel)

    for fam in families:
        if not fam_backends[fam]:
            fam_backends[fam].add("cpu")

    matrix, summary, gaps = {}, {}, {}
    total_impl = sum(len(fam_backends[f]) for f in families)
    for win in WINS:
        wid = win["id"]
        per_b = {b: {"present": 0, "implemented": 0} for b in BACKENDS}
        win_gaps = []
        for fam in families:
            for b in BACKENDS:
                if b not in fam_backends[fam]:
                    continue
                per_b[b]["implemented"] += 1
                if evidence[fam][wid][b]:
                    per_b[b]["present"] += 1
                else:
                    win_gaps.append({"family": fam, "backend": b})
        present_total = sum(v["present"] for v in per_b.values())
        summary[wid] = {
            "title": win["title"],
            "present": present_total,
            "implemented": total_impl,
            "ratio": round(present_total / total_impl, 4) if total_impl else 0.0,
            "by_backend": per_b,
        }
        gaps[wid] = win_gaps

    for fam in families:
        ordered_b = [b for b in BACKENDS if b in fam_backends[fam]]
        win_cells = {}
        for win in WINS:
            wid = win["id"]
            cells = {}
            for b in BACKENDS:
                if b not in fam_backends[fam]:
                    cells[b] = {"status": "N/A", "evidence": []}
                else:
                    files = sorted(set(evidence[fam][wid][b]))
                    cells[b] = {"status": "YES" if files else "NO", "evidence": files[:5]}
            win_cells[wid] = cells
        shared_wins = {w["id"]: sorted(set(shared_hits[fam][w["id"]]))[:5] for w in WINS if shared_hits[fam][w["id"]]}
        matrix[fam] = {"backends": ordered_b, "wins": win_cells, "shared_wins": shared_wins}

    return {
        "schema_version": SCHEMA_VERSION,
        "backends": list(BACKENDS),
        "wins": [{"id": w["id"], "title": w["title"], "summary": w["summary"]} for w in WINS],
        "families_scanned": len(families),
        "implemented_cells": total_impl,
        "summary": summary,
        "matrix": matrix,
        "gaps": gaps,
    }


def _git_output(root, *args):
    proc = subprocess.run(["git", "-C", str(root), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def resolve_diff_base(root, diff_base):
    """Validate and resolve a --diff-base git commit revision, failing closed on options or paths."""
    if not diff_base or diff_base.strip() != diff_base or diff_base.startswith("-"):
        raise ValueError(f"invalid --diff-base revision: {diff_base!r}")
    resolved = _git_output(root, "rev-parse", "--verify", "--end-of-options", f"{diff_base}^{{commit}}").strip()
    if not re.fullmatch(r"[0-9a-f]{40,64}", resolved):
        raise RuntimeError(f"unable to resolve --diff-base commit: {diff_base!r}")
    return resolved


def analyze_diff(root, diff_base, report):
    """Detect lossless wins added in a diff and flag single-family or single-backend propagation gaps."""
    root = Path(root).resolve()
    resolved_base = resolve_diff_base(root, diff_base)
    families = list(report["matrix"].keys())
    changed = [
        line.strip()
        for line in _git_output(root, "diff", "--name-only", resolved_base, "--").splitlines()
        if line.strip()
    ]
    touched_wins = {}
    for rel in changed:
        if is_test_path(rel) or Path(rel).suffix.lower() not in SOURCE_EXTS:
            continue
        fam, backends = None, ()
        parts = Path(rel).parts
        if len(parts) >= 4 and parts[:3] == ("zig", "src", "families") and parts[3] in report["matrix"]:
            fam = parts[3]
            full = root / rel
            text = full.read_text(encoding="utf-8", errors="replace") if full.is_file() else ""
            raw_b = infer_family_backend(rel, text)
            if raw_b == ("non_tracked",):
                continue
            backends = tuple(b for b in raw_b if b in BACKENDS) or tuple(report["matrix"][fam]["backends"])
        elif len(parts) >= 4 and parts[:2] == ("zig", "kernels") and parts[2] in BACKENDS:
            b = parts[2]
            fam = map_kernel_family(b, Path(*parts[3:]).as_posix(), families)
            backends = (b,) if fam else ()
        if not fam or not backends:
            continue
        diff_txt = _git_output(root, "diff", "-U0", resolved_base, "--", rel)
        added = "\n".join(line[1:] for line in diff_txt.splitlines() if line.startswith("+") and not line.startswith("+++"))
        full_path = root / rel
        full_txt = full_path.read_text(encoding="utf-8", errors="replace") if full_path.is_file() else added
        added_clean, full_clean = strip_comments(added), strip_comments(full_txt)
        for win in WINS:
            wid, pats = win["id"], win["match_all"]
            if all(p.search(added_clean) for p in pats) or (
                all(p.search(full_clean) for p in pats) and any(p.search(added_clean) for p in pats)
            ):
                slot = touched_wins.setdefault(wid, {"families": set(), "backends": set(), "files": set()})
                slot["families"].add(fam)
                slot["backends"].update(backends)
                slot["files"].add(rel)

    advisories = []
    for wid, info in sorted(touched_wins.items()):
        fams, bks = sorted(info["families"]), sorted(info["backends"])
        single_family, single_backend = len(fams) == 1, len(bks) == 1
        sibling_gaps = [
            g for g in report["gaps"][wid]
            if not (g["family"] in info["families"] and g["backend"] in info["backends"])
        ]
        if (single_family or single_backend) and sibling_gaps:
            advisories.append({
                "win_id": wid,
                "title": WIN_BY_ID[wid]["title"],
                "touched_families": fams,
                "touched_backends": bks,
                "touched_files": sorted(info["files"]),
                "single_family": single_family,
                "single_backend": single_backend,
                "sibling_gap_count": len(sibling_gaps),
                "sample_sibling_gaps": sibling_gaps[:12],
            })
    return {
        "diff_base": diff_base,
        "resolved_base": resolved_base,
        "changed_files_count": len(changed),
        "touched_wins": sorted(touched_wins.keys()),
        "advisories": advisories,
    }


def render_markdown(report, family_filter=None, win_filter=None):
    """Render a factual TensorFold-only Markdown All-Models x All-Backends win propagation matrix."""
    wins = [w for w in report["wins"] if not win_filter or w["id"] == win_filter]
    families = [f for f in sorted(report["matrix"]) if not family_filter or f == family_filter]
    lines = [
        "# TensorFold All-Models x All-Backends Lossless Win Propagation Matrix",
        "",
        f"- **Schema:** `{report['schema_version']}` | **Families:** `{report['families_scanned']}` "
        f"| **Implemented Family x Backend Cells:** `{report['implemented_cells']}`",
        "",
        "## Coverage Summary by Lossless Win",
        "",
        "| Win | Present / Impl | Coverage | Metal | CUDA | Vulkan | XPU | CPU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for w in wins:
        s = report["summary"][w["id"]]
        b = s["by_backend"]
        cells = " | ".join(f"{b[k]['present']}/{b[k]['implemented']}" for k in BACKENDS)
        lines.append(f"| `{w['id']}` ({w['title']}) | {s['present']}/{s['implemented']} | {s['ratio'] * 100.0:.1f}% | {cells} |")

    lines.extend([
        "",
        "## Family x Backend Matrix (`Y`=present, `-`=missing on implemented backend, `.`=backend N/A)",
        "",
        "| Family | Backends | " + " | ".join(f"`{w['id']}`" for w in wins) + " |",
        "| --- | --- | " + " | ".join("---" for _ in wins) + " |",
    ])
    sym = {"YES": "Y", "NO": "-", "N/A": "."}
    for fam in families:
        entry = report["matrix"][fam]
        b_list = ",".join(entry["backends"])
        win_cols = ["".join(sym[entry["wins"][w["id"]][k]["status"]] for k in BACKENDS) for w in wins]
        lines.append(f"| `{fam}` | `{b_list}` | " + " | ".join(f"`{col}`" for col in win_cols) + " |")
    lines.extend(["", "Column bit order in each cell: `M C V X P` (`metal`, `cuda`, `vulkan`, `xpu`, `cpu`)."])

    diff_rep = report.get("diff_report")
    if diff_rep is not None:
        lines.extend(["", f"## Diff Propagation Advisories (base `{diff_rep['diff_base']}`)", ""])
        if not diff_rep["advisories"]:
            lines.append("No single-family or single-backend lossless win propagation advisories.")
        else:
            for adv in diff_rep["advisories"]:
                scope = []
                if adv["single_family"]:
                    scope.append("single-family")
                if adv["single_backend"]:
                    scope.append("single-backend")
                sample = ", ".join(f"{g['family']}/{g['backend']}" for g in adv["sample_sibling_gaps"][:6])
                lines.append(
                    f"- **`{adv['win_id']}`** ({', '.join(scope)} touch in "
                    f"`{','.join(adv['touched_families'])}` / `{','.join(adv['touched_backends'])}`): "
                    f"{adv['sibling_gap_count']} sibling cells missing this win (e.g. {sample})."
                )
    lines.append("")
    return "\n".join(lines)


def check_coverage(report, min_specs):
    """Validate report structural integrity and enforce any --min-coverage thresholds."""
    if report["families_scanned"] < 1 or report["implemented_cells"] < 1:
        raise AssertionError("audit scanned zero model families or backend cells")
    for wid, s in report["summary"].items():
        if s["present"] < 0 or s["present"] > s["implemented"]:
            raise AssertionError(f"invalid coverage counts for {wid}: {s['present']}/{s['implemented']}")
    for spec in min_specs or ():
        if "=" not in spec:
            raise ValueError(f"--min-coverage entry must be WIN_ID=COUNT, got {spec!r}")
        wid, raw_min = spec.split("=", 1)
        if wid not in WIN_BY_ID:
            raise ValueError(f"unknown win id in --min-coverage: {wid!r}")
        if not re.fullmatch(r"[0-9]+", raw_min):
            raise ValueError(f"--min-coverage count must be a non-negative integer, got {raw_min!r}")
        want = int(raw_min)
        got = report["summary"][wid]["present"]
        if got < want:
            raise AssertionError(f"coverage gate failed for {wid}: {got} < {want}")


def parse_args(argv=None):
    """Parse CLI arguments for the win propagation audit tool."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="Repository root to scan")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of Markdown")
    p.add_argument("--diff-base", default=None, help="Git commit revision to inspect for single-scope win touches")
    p.add_argument("--fail-on-single-scope", action="store_true", help="Exit 1 when --diff-base emits advisories")
    p.add_argument("--check-coverage", action="store_true", help="Validate coverage counts and --min-coverage gates")
    p.add_argument("--min-coverage", action="append", default=[], help="Minimum present cells as WIN_ID=COUNT")
    p.add_argument("--family", default=None, help="Filter Markdown output to one family")
    p.add_argument("--win", default=None, help="Filter Markdown output to one win ID")
    return p.parse_args(argv)


def main(argv=None):
    """CLI entrypoint returning 0 on success, 1 on gate failure, or 2 on invalid arguments."""
    args = parse_args(argv)
    if args.win is not None and args.win not in WIN_BY_ID:
        print(f"FAIL: unknown win id {args.win!r}", file=sys.stderr)
        return 2
    report = scan_repository(args.root)
    if args.family is not None and args.family not in report["matrix"]:
        print(f"FAIL: unknown family {args.family!r}", file=sys.stderr)
        return 2
    if args.diff_base is not None:
        try:
            report["diff_report"] = analyze_diff(args.root, args.diff_base, report)
        except (RuntimeError, ValueError) as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 2
    if args.check_coverage or args.min_coverage:
        try:
            check_coverage(report, args.min_coverage)
        except ValueError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 2
        except AssertionError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(render_markdown(report, family_filter=args.family, win_filter=args.win))
    if args.fail_on_single_scope and report.get("diff_report", {}).get("advisories"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
