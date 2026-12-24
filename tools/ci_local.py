#!/usr/bin/env python3
"""Run TensorFold CI checks locally with parity to GitHub Actions (fast, changed, full, or GPU)."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import time

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import ci_scope  # noqa: E402

HOME_PATH = re.compile(r"(?:/(?:Users|home)/[^/\s]+|/root(?:/|$)|[A-Za-z]:[\\/]Users[\\/][^\\/\s]+)")
IPV4 = re.compile(r"(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])")


@dataclass(frozen=True)
class Step:
    name: str
    argv: tuple[str, ...]
    cwd: str = ""
    needs_zig: bool = False
    optional_reason: str = ""


@dataclass(frozen=True)
class StepResult:
    name: str
    status: str
    returncode: int
    seconds: float
    command: str
    detail: str = ""
    summaries: tuple[str, ...] = ()


def required_zig_version(root):
    """Read the pinned Zig version from .zig-version."""
    return (root / ".zig-version").read_text(encoding="utf-8").strip()


def find_zig(requested=None):
    """Locate zig executable without inspecting personal home directories unless explicitly passed."""
    if requested:
        return str(Path(requested).resolve()) if Path(requested).is_file() else shutil.which(requested)
    return shutil.which("zig")


def zig_version(zig_bin):
    """Return the version string reported by zig_bin, or empty string on error."""
    if not zig_bin:
        return ""
    try:
        proc = subprocess.run([zig_bin, "version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except OSError:
        return ""


def detect_os(override=None):
    """Normalize OS name to linux, macos, or windows."""
    raw = (override or platform.system()).lower()
    if raw.startswith("darwin") or raw == "macos":
        return "macos"
    if raw.startswith("win"):
        return "windows"
    return "linux"


def _leaks_ipv4(raw):
    """True for a non-loopback dotted quad; one with a zero-padded octet counts only in a private range."""
    o = [int(part) for part in raw.split(".")]
    private = o[0] == 10 or (o[0] == 172 and 16 <= o[1] <= 31) or o[:2] in ([192, 168], [169, 254])
    return max(o) <= 255 and o != [127, 0, 0, 1] and (private or ".".join(map(str, o)) == raw)


def redact_text(text):
    """Strip local home paths, hostnames and non-loopback IPv4 addresses before publishing a receipt."""
    out = HOME_PATH.sub("<home>", text)
    host = socket.gethostname()
    if host and len(host) >= 3 and host.lower() not in ("localhost", "runner"):
        out = out.replace(host, "<host>")
    return IPV4.sub(lambda match: "<ip>" if _leaks_ipv4(match.group(0)) else match.group(0), out)


def _merge_base(root, base):
    """Resolve local merge-base commit for diff checks, or None if unavailable."""
    ref = base
    if ref is None:
        for candidate in ("refs/remotes/origin/main", "refs/heads/main"):
            probe = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", candidate],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if probe.returncode == 0:
                ref = candidate
                break
    if ref is None:
        return None
    proc = subprocess.run(["git", "-C", str(root), "merge-base", "--", ref, "HEAD"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else None


def fast_steps(root, zig_bin, base=None, pr=None):
    """Build the fast static and hygiene gate matching .github/workflows/pr-fast.yml."""
    py = sys.executable
    pr_cmd = [py, "tools/pr_check.py"]
    if base:
        pr_cmd += ["--base", base]
    if pr:
        pr_cmd += ["--pr", str(pr)]
    steps = [Step("pr-check", tuple(pr_cmd))]
    mb = _merge_base(root, base)
    if mb:
        steps.append(Step("git-diff-check", ("git", "diff", "--check", mb)))
    steps.extend([
        Step("doc-links", (py, "tools/doc_links.py")),
        Step("doc-links-tests", (py, "-m", "unittest", "discover", "-s", "tools", "-p", "test_doc_links.py", "-v")),
        Step("cuda-common-check", (py, "tools/zig/cuda_common_check.py")),
        Step("cuda-fragment-check", (py, "tools/zig/cuda_fragment_check.py")),
        Step("cuda-common-tests", (py, "-m", "unittest", "discover", "-s", "tools/zig", "-p", "cuda_common_check_test.py", "-v")),
        Step("pdl-sass-fixtures", (py, "tools/test_pdl_early_loads.py", "-v"),
             optional_reason="" if (Path("/bin/true").exists() and Path("/bin/false").exists())
             else "requires Linux /bin/true and /bin/false"),
        Step("pr-check-tests", (py, "-m", "unittest", "discover", "-s", "tools", "-p", "test_pr_check.py", "-v")),
        Step("zero-lossy-tests", (py, "-m", "unittest", "discover", "-s", "tools", "-p", "test_zero_lossy_*.py", "-v")),
        Step("ci-tool-tests", (py, "-m", "unittest", "discover", "-s", "tools", "-p", "test_ci_*.py", "-v")),
        Step("zig-fmt", (zig_bin or "zig", "fmt", "--check", "build.zig", "zig"), needs_zig=True),
        Step("portable-names", (zig_bin or "zig", "test", "zig/tests/portable_names.zig"), needs_zig=True),
        Step("env-names", (py, "tools/zig/env_names.py"), needs_zig=True),
        Step("env-names-tests", (py, "-m", "unittest", "discover", "-s", "tools/zig", "-p", "env_names_test.py", "-v"), needs_zig=True),
    ])
    return steps


def host_zig_steps(os_name, zig_bin):
    """Build the OS-appropriate No-GPU Zig host checks matching .github/workflows/no-gpu.yml."""
    z = zig_bin or "zig"
    if os_name == "macos":
        return [
            Step("zig-test-golden", (z, "build", "test", "test-golden", "-Dcpu=apple_m1"), needs_zig=True),
            Step("zig-dev-tools", (z, "build", "dev-tools", "-Doptimize=Debug"), needs_zig=True),
            Step("zig-metal-compile", (z, "build", "test-metal-compile", "--summary", "all"), needs_zig=True),
            Step("zig-release-paths", (z, "build", "-Dfixed-cpu", "check-release-paths"), needs_zig=True),
        ]
    if os_name == "windows":
        return [
            Step("zig-test", (z, "build", "-Dfixed-cpu", "test", "--test-timeout", "10m"), needs_zig=True),
            Step("zig-golden", (z, "build", "-Dfixed-cpu", "test-golden"), needs_zig=True),
            Step("zig-fuzz-cortheon", (z, "build", "-Dfixed-cpu", "fuzz-cortheon"), needs_zig=True),
            Step("zig-pull-security", (z, "build", "-Dfixed-cpu", "test-pull-security"), needs_zig=True),
            Step("zig-cuda-windows", (z, "build", "-Dfixed-cpu", "compile-native-cuda-windows"), needs_zig=True),
        ]
    return [
        Step("zig-test-host-a", (z, "build", "-Dfixed-cpu", "test-host-a", "--test-timeout", "20m"), needs_zig=True),
        Step("zig-test-host-b", (z, "build", "-Dfixed-cpu", "test-host-b", "--test-timeout", "20m"), needs_zig=True),
        Step("zig-kernel-contract-host", (z, "build", "-Dfixed-cpu", "test-kernel-contract"), needs_zig=True),
        Step("zig-golden", (z, "build", "-Dfixed-cpu", "test-golden"), needs_zig=True),
        Step("zig-serving-pins", (z, "build", "-Dfixed-cpu", "test-gradient-serving", "test-qwen-serving-host", "test-glm-pdl-scan"), needs_zig=True),
        Step("zig-security", (z, "build", "-Dfixed-cpu", "test-server-security", "test-pull-security"), needs_zig=True),
        Step("zig-fuzz-cortheon", (z, "build", "-Dfixed-cpu", "fuzz-cortheon"), needs_zig=True),
        Step("zig-release-paths", (z, "build", "-Dfixed-cpu", "check-release-paths"), needs_zig=True),
    ]


def scoped_steps(root, scopes, os_name, zig_bin):
    """Build non-fast checks corresponding to enabled CI scopes."""
    py = sys.executable
    steps = []
    if scopes.get("zig"):
        steps.extend(host_zig_steps(os_name, zig_bin))
    if scopes.get("bench"):
        steps.append(Step("bench-clients", (py, "-m", "unittest", "discover", "-s", "tools/tests", "-p", "test_bench*.py", "-v")))
        steps.append(Step("evidence-index", (py, "-m", "unittest", "discover", "-s", "tools/tests", "-p", "test_evidence*.py", "-v")))
    if scopes.get("comfyui"):
        steps.append(Step("comfyui-tests", (py, "-m", "unittest", "discover", "-s", "tools/comfyui_runtime/tests", "-v")))
    if scopes.get("pack_compare"):
        steps.append(Step("pack-compare", (py, "-m", "unittest", "discover", "-s", "tools/zig", "-p", "pack_compare_test.py", "-v")))
    if scopes.get("runtime_release"):
        steps.append(Step("runtime-release-py", (py, "-m", "unittest", "discover", "-s", "tools/runtime_release", "-p", "test_*.py", "-v")))
        node = shutil.which("node")
        reason = "" if node else "node not installed"
        tests = sorted(str(p.relative_to(root)) for p in (root / "tools/runtime_release").glob("*.test.mjs"))
        if tests:
            steps.append(Step("runtime-release-js", (node or "node", "--test", *tests), optional_reason=reason))
    if scopes.get("app"):
        npm = shutil.which("npm")
        ready = (root / "app/node_modules").is_dir() and bool(npm)
        reason = "" if ready else "install app deps first (cd app && npm ci --ignore-scripts)"
        steps.append(Step("app-test", (npm or "npm", "test"), cwd="app", optional_reason=reason))
        steps.append(Step("app-typecheck", (npm or "npm", "run", "typecheck"), cwd="app", optional_reason=reason))
    if scopes.get("web"):
        has_pytest = subprocess.run([py, "-c", "import pytest"], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0
        reason = "" if has_pytest else "pytest not installed"
        steps.append(Step("web-pytest", (py, "-m", "pytest", "-q"), cwd="web", optional_reason=reason))
    if scopes.get("pytest"):
        has_pytest = subprocess.run([py, "-c", "import pytest"], stdout=subprocess.PIPE, stderr=subprocess.PIPE).returncode == 0
        reason = "" if has_pytest else "pytest not installed"
        steps.append(Step("root-pytest", (py, "-m", "pytest", "-q", "-p", "no:cacheprovider"), optional_reason=reason))
    return steps


def gpu_steps(backend, os_name, zig_bin, nvcc=None, sms="120,121", hipcc="/opt/rocm/bin/hipcc", hip_arch="gfx1100"):
    """Build GPU kernel-contract and compiler checks for Metal, CUDA, CUDA-compile, or HIP."""
    z = zig_bin or "zig"
    chosen = backend
    if chosen == "auto":
        if os_name == "macos":
            chosen = "metal"
        elif nvcc or shutil.which("nvcc"):
            chosen = "cuda"
        elif Path(hipcc).is_file():
            chosen = "hip"
        else:
            raise ValueError("no GPU backend detected; pass --backend metal|cuda|cuda-compile|hip")
    if chosen == "metal":
        return [
            Step("metal-compile", (z, "build", "test-metal-compile", "--summary", "all"), needs_zig=True),
            Step("metal-kernel-contract", (z, "build", "kernel-contract", "-Dcpu=apple_m1"), needs_zig=True),
        ]
    if chosen in ("cuda", "cuda-compile"):
        tool = nvcc or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        steps = [
            Step("cuda-fatbins", (z, "build", "fatbins", "kernel-contract-fatbins", "install-cuda-contract-runner",
                                  "compile-cuda-cli", f"-Dnvcc={tool}", f"-Dsm={sms}"), needs_zig=True),
            Step("cuda-pdl-loads", (z, "build", "check-pdl-loads", f"-Dnvcc={tool}", f"-Dsm={sms}"), needs_zig=True),
        ]
        if chosen == "cuda":
            steps.extend([
                Step("cuda-info", ("./zig-out/bin/tf-cuda-test", "info"), needs_zig=True),
                Step("cuda-kernel-contract", ("./zig-out/bin/tf-cuda-test", "kernel-contract"), needs_zig=True),
                Step("cuda-kernel-limits", ("./zig-out/bin/tf-cuda-test", "kernel-contract-limits", "zig-out/fatbin"), needs_zig=True),
            ])
        return steps
    if chosen == "hip":
        return [
            Step("hip-host-tests", (z, "build", "test", "-Dhip=true"), needs_zig=True),
            Step("hip-kernel-contract", (z, "build", "hip-kernel-contract", "-Dhip=true",
                                         f"-Dhip-arch={hip_arch}", f"-Dhipcc={hipcc}"), needs_zig=True),
            Step("hip-kernel-limits", (z, "build", "hip-kernel-contract-limits", "-Dhip=true",
                                       f"-Dhipcc={hipcc}"), needs_zig=True),
        ]
    raise ValueError(f"unsupported GPU backend: {chosen}")


def run_plan(root, steps, zig_bin, req_zig, dry_run=False, keep_going=False, require_zig=True,
             env_override=None, wrap_argv=None):
    """Execute or preview a list of Steps and return StepResult entries."""
    found_ver = zig_version(zig_bin) if zig_bin else ""
    zig_ok = bool(zig_bin) and found_ver == req_zig
    zig_note = ""
    if not zig_bin:
        zig_note = f"zig {req_zig} not found in PATH"
    elif found_ver != req_zig:
        zig_note = f"zig {found_ver or 'unknown'} != pinned {req_zig}"
    results = []
    for step in steps:
        cmd_str = " ".join(step.argv)
        if step.optional_reason:
            print(f"[SKIP] {step.name}: {step.optional_reason}")
            results.append(StepResult(step.name, "SKIP", 0, 0.0, cmd_str, step.optional_reason))
            continue
        if step.needs_zig and not zig_ok:
            if not require_zig:
                print(f"[SKIP] {step.name}: {zig_note}")
                results.append(StepResult(step.name, "SKIP", 0, 0.0, cmd_str, zig_note))
                continue
            if not dry_run:
                print(f"[FAIL] {step.name}: {zig_note}")
                results.append(StepResult(step.name, "FAIL", 2, 0.0, cmd_str, zig_note))
                if not keep_going:
                    break
                continue
        if dry_run:
            where = f" (cwd={step.cwd})" if step.cwd else ""
            print(f"[PLAN] {step.name}{where}: {cmd_str}")
            results.append(StepResult(step.name, "PLAN", 0, 0.0, cmd_str))
            continue
        workdir = (root / step.cwd) if step.cwd else root
        argv = wrap_argv(step.argv, workdir) if wrap_argv else step.argv
        print(f"==> {step.name}: {' '.join(argv)}", flush=True)
        t0 = time.monotonic()
        env = dict(env_override) if env_override is not None else dict(os.environ)
        if zig_bin and Path(zig_bin).is_file():
            env["PATH"] = str(Path(zig_bin).parent) + os.pathsep + env.get("PATH", "")
        proc = subprocess.run(argv, cwd=str(workdir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        dt = round(time.monotonic() - t0, 2)
        output = proc.stdout or ""
        if output:
            sys.stdout.write(output)
            if not output.endswith("\n"):
                sys.stdout.write("\n")
        summaries = tuple(redact_text(line.strip()) for line in output.splitlines()
                          if line.strip().startswith(("SUMMARY ", "RESULT ", "PASS kernel-contract", "FAIL kernel-contract")))
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"[{status}] {step.name} ({dt}s)", flush=True)
        results.append(StepResult(step.name, status, proc.returncode, dt, cmd_str, summaries=summaries))
        if proc.returncode != 0 and not keep_going:
            break
    return results


def render_markdown(root, mode, os_name, zig_ver, results):
    """Render a redacted Markdown summary suitable for pasting into the PR template."""
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout.strip() or "unknown"
    passed = sum(r.status == "PASS" for r in results)
    failed = sum(r.status == "FAIL" for r in results)
    skipped = sum(r.status == "SKIP" for r in results)
    lines = [
        f"### Local CI receipt (`{mode}` on `{os_name}/{platform.machine()}`)",
        f"- Head: `{head}` | Zig: `{zig_ver or 'unavailable'}` | Pass: {passed}, Fail: {failed}, Skip: {skipped}",
        "",
        "| Check | Status | Time |",
        "| --- | --- | --- |",
    ]
    for r in results:
        note = f" ({redact_text(r.detail)})" if r.detail else ""
        lines.append(f"| `{r.name}` | {r.status}{note} | {r.seconds:.1f}s |")
    summary_lines = [s for r in results for s in r.summaries]
    if summary_lines:
        lines.extend(["", "```text", *summary_lines, "```"])
    return redact_text("\n".join(lines)) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "changed", "full", "gpu"), default="fast",
                        help="check suite to run (default: fast)")
    parser.add_argument("--base", help="base ref for merge-base diff checks (default: origin/main)")
    parser.add_argument("--pr", type=int, help="PR number forwarded to tools/pr_check.py")
    parser.add_argument("--zig", help="explicit path to zig binary matching .zig-version")
    parser.add_argument("--os", dest="os_override", choices=("linux", "macos", "windows"), help="override OS plan")
    parser.add_argument("--backend", choices=("auto", "metal", "cuda", "cuda-compile", "hip"), default="auto",
                        help="GPU backend for --mode gpu")
    parser.add_argument("--nvcc", help="path to nvcc for CUDA GPU/compile checks")
    parser.add_argument("--sm", default="120,121", help="comma-separated CUDA SM list (default: 120,121)")
    parser.add_argument("--hipcc", default="/opt/rocm/bin/hipcc", help="path to hipcc for HIP checks")
    parser.add_argument("--hip-arch", default="gfx1100", help="HIP gfx target (default: gfx1100)")
    parser.add_argument("--dry-run", action="store_true", help="print planned commands without running them")
    parser.add_argument("--keep-going", action="store_true", help="continue running steps after a failure")
    parser.add_argument("--markdown", action="store_true", help="print a redacted PR-ready Markdown receipt")
    parser.add_argument("--json-report", help="write redacted JSON report to PATH")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    os_name = detect_os(args.os_override)
    zig_bin = find_zig(args.zig)
    req_zig = required_zig_version(root)
    require_zig = True
    try:
        if args.mode == "fast":
            changed = ci_scope.changed_paths(root, args.base, include_untracked=True)
            require_zig = ci_scope.classify(changed).get("zig", True) if changed else False
            steps = fast_steps(root, zig_bin, args.base, args.pr)
        elif args.mode == "changed":
            changed = ci_scope.changed_paths(root, args.base, include_untracked=True)
            scopes = ci_scope.classify(changed)
            require_zig = scopes.get("zig", True)
            steps = fast_steps(root, zig_bin, args.base, args.pr) + scoped_steps(root, scopes, os_name, zig_bin)
        elif args.mode == "full":
            steps = fast_steps(root, zig_bin, args.base, args.pr) + scoped_steps(root, ci_scope.all_scopes(), os_name, zig_bin)
        else:
            steps = gpu_steps(args.backend, os_name, zig_bin, args.nvcc, args.sm, args.hipcc, args.hip_arch)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    results = run_plan(root, steps, zig_bin, req_zig, dry_run=args.dry_run,
                       keep_going=args.keep_going, require_zig=require_zig)
    if args.markdown:
        print("\n" + render_markdown(root, args.mode, os_name, zig_version(zig_bin), results))
    if args.json_report:
        payload = {"mode": args.mode, "os": os_name, "zig": zig_version(zig_bin),
                   "results": [r.__dict__ for r in results]}
        Path(args.json_report).write_text(redact_text(json.dumps(payload, indent=2)) + "\n", encoding="utf-8")
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
