#!/usr/bin/env python3
"""Measuring-only fp64 reference oracle for SwiGLU, FP8, and NVFP4 BF16 accuracy gates."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

MAX_JSON_DEPTH = 128
MAX_JSON_BYTES = 16 * 1024 * 1024

E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def f32(value):
    """Round a finite Python float to IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def f64_to_bf16_u16(value):
    """Round a finite float64 directly to BF16 bits (nearest, ties to even)."""
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("nonfinite_bf16_input")
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    sign = (bits >> 63) & 1
    if x == 0.0:
        return sign << 15
    exp64 = (bits >> 52) & 0x7FF
    frac64 = bits & ((1 << 52) - 1)
    # Convert to IEEE-754 float32 exact exponent/mantissa with sticky bit before BF16 round-to-even.
    exp_unbiased = exp64 - 1023
    sig = (1 << 52) | frac64
    if exp_unbiased > 127:
        return (sign << 15) | 0x7F80
    if exp_unbiased >= -126:
        # Normal BF16 has 7 explicit fraction bits; shift right by 52 - 7 = 45.
        shift = 45
        q = sig >> shift
        rem = sig & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
            if q == (1 << 8):
                q >>= 1
                exp_unbiased += 1
        if exp_unbiased > 127:
            return (sign << 15) | 0x7F80
        return (sign << 15) | ((exp_unbiased + 127) << 7) | (q & 0x7F)
    # Subnormal BF16: effective exponent is -126, value = m * 2^-133.
    shift = -126 - exp_unbiased + 45
    if shift > 54:
        return sign << 15
    q = sig >> shift
    rem = sig & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    if q >= (1 << 7):
        return (sign << 15) | (1 << 7)
    return (sign << 15) | (q & 0x7F)


def bf16_u16_to_f64(bits):
    """Widen a BF16 bit pattern exactly to float64."""
    return float(struct.unpack("<f", struct.pack("<I", (int(bits) & 0xFFFF) << 16))[0])


def bf16(value):
    """Round float64 to BF16 and widen back to float64."""
    return bf16_u16_to_f64(f64_to_bf16_u16(value))


def bf16_ordered_key(bits):
    """Map finite BF16 bits to a monotonic signed integer where +0 and -0 share key 0."""
    b = int(bits) & 0xFFFF
    if (b & 0x7FFF) == 0:
        return 0
    return -(b & 0x7FFF) if (b & 0x8000) else (b & 0x7FFF)


def bf16_ulp_distance(a_bits, b_bits):
    """Exact ULP distance between two finite BF16 bit patterns."""
    return abs(bf16_ordered_key(a_bits) - bf16_ordered_key(b_bits))


def e4m3_to_f64(code):
    """Decode finite FP8 E4M3FN byte (0..255 except 0x7F/0xFF NaN) to exact float64."""
    b = int(code) & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 0xF and mant == 0x7:
        raise ValueError("e4m3_nan")
    if exp == 0:
        return sign * math.ldexp(float(mant), -9)
    return sign * math.ldexp(float(8 + mant), exp - 10)


def e2m1_to_f64(nibble):
    """Decode FP4 E2M1 nibble (0..15) to exact float64."""
    n = int(nibble) & 0xF
    mag = E2M1_MAGNITUDES[n & 0x7]
    return -mag if (n & 0x8) else mag


def _lcg(seed):
    state = seed & 0xFFFFFFFFFFFFFFFF
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        yield state


def _summarize(oracle_bits, cand_bits):
    n = len(oracle_bits)
    if n == 0 or len(cand_bits) != n:
        raise ValueError("empty_or_mismatched_samples")
    exact = 0
    max_ulp = 0
    abs_err_sum = 0.0
    for ob, cb in zip(oracle_bits, cand_bits):
        ulp = bf16_ulp_distance(ob, cb)
        if ulp == 0:
            exact += 1
        if ulp > max_ulp:
            max_ulp = ulp
        abs_err_sum += abs(bf16_u16_to_f64(cb) - bf16_u16_to_f64(ob))
    return {
        "samples": n,
        "correctly_rounded_pct": round((exact * 100.0) / n, 4),
        "max_ulp": max_ulp,
        "mean_abs_err": abs_err_sum / n,
    }


def _silu_f64(x):
    if x < -60.0:
        return 0.0
    if x > 60.0:
        return x
    return x / (1.0 + math.exp(-x))


def _silu_f32(x):
    xf = f32(x)
    if xf < -60.0:
        return 0.0
    if xf > 60.0:
        return xf
    return f32(xf / f32(1.0 + f32(math.exp(-xf))))


def _silu_f32_fast_approx(x):
    # Models single-precision fast-math exp/rcp 1-2 ULP drift on non-trivial gates.
    xf = f32(x)
    if xf < -60.0:
        return 0.0
    if xf > 60.0:
        return xf
    exp_bits = struct.unpack("<I", struct.pack("<f", f32(math.exp(-xf))))[0]
    exp_approx = struct.unpack("<f", struct.pack("<I", exp_bits ^ 1))[0]
    denom = f32(1.0 + exp_approx)
    rcp_bits = struct.unpack("<I", struct.pack("<f", f32(1.0 / denom)))[0]
    rcp_approx = struct.unpack("<f", struct.pack("<I", rcp_bits ^ 1))[0]
    return f32(xf * rcp_approx)


def measure_swiglu():
    """Compare SwiGLU rounding points from #6905 and #6884 against the exact fp64 oracle."""
    rng = _lcg(690501)
    pairs = []
    # Adversarial: extreme gates, near-zero, subnormal-adjacent, and BF16 midpoint stresses.
    extremes = (-24.0, -12.5, -4.25, -1.0, -0.125, -1e-4, 0.0, 1e-4, 0.125, 1.0, 4.25, 12.5, 24.0)
    for g in extremes:
        for u in (-16.0, -1.5, -0.0625, 0.0625, 1.5, 16.0):
            pairs.append((bf16(g), bf16(u)))
    for _ in range(512):
        g = bf16(((next(rng) >> 32) / float(1 << 32) - 0.5) * 16.0)
        u = bf16(((next(rng) >> 32) / float(1 << 32) - 0.5) * 8.0)
        pairs.append((g, u))
    oracle = [f64_to_bf16_u16(_silu_f64(g) * u) for g, u in pairs]
    variants = {
        "bf16_silu_node": [f64_to_bf16_u16(f32(bf16(_silu_f32(g)) * u)) for g, u in pairs],
        "fp32_exact": [f64_to_bf16_u16(f32(_silu_f32(g) * f32(u))) for g, u in pairs],
        "fp32_fast_approx": [f64_to_bf16_u16(f32(_silu_f32_fast_approx(g) * f32(u))) for g, u in pairs],
    }
    return {name: _summarize(oracle, bits) for name, bits in variants.items()}


def measure_fp8_scale_order():
    """Compare the three FP8 E4M3 scale orders from #6884 against the exact fp64 oracle."""
    rng = _lcg(690502)
    valid_codes = [c for c in range(256) if not ((c & 0x7F) == 0x7F)]
    oracle, per_weight, post_scale_128, prescaled_bf16 = [], [], [], []
    for case in range(64):
        blocks = 4 if case < 48 else 8
        k = blocks * 128
        scales = [f32(math.ldexp(1.0 + ((next(rng) >> 40) / float(1 << 24)), (int(next(rng) % 9) - 4))) for _ in range(blocks)]
        xs = [bf16(((next(rng) >> 32) / float(1 << 32) - 0.5) * 4.0) for _ in range(k)]
        codes = [valid_codes[next(rng) % len(valid_codes)] for _ in range(k)]
        # Adversarial cancellation on every 8th case.
        if case % 8 == 7:
            for i in range(k // 2):
                xs[i + k // 2] = -xs[i]
                codes[i + k // 2] = codes[i]
                scales[i // 128 + blocks // 2] = scales[i // 128]
        acc64 = 0.0
        acc_pw = 0.0
        acc_post = 0.0
        acc_pre = 0.0
        for b in range(blocks):
            sb = scales[b]
            part = 0.0
            base = b * 128
            for j in range(128):
                x = xs[base + j]
                w = e4m3_to_f64(codes[base + j])
                acc64 += x * (w * float(sb))
                acc_pw = f32(acc_pw + f32(f32(x) * f32(f32(w) * sb)))
                part = f32(part + f32(f32(x) * f32(bf16(w))))
                acc_pre = f32(acc_pre + f32(f32(x) * f32(bf16(f32(w) * sb))))
            acc_post = f32(acc_post + f32(part * sb))
        oracle.append(f64_to_bf16_u16(acc64))
        per_weight.append(f64_to_bf16_u16(acc_pw))
        post_scale_128.append(f64_to_bf16_u16(acc_post))
        prescaled_bf16.append(f64_to_bf16_u16(acc_pre))
    return {
        "fp8_global_f32": _summarize(oracle, per_weight),
        "bf16_code_post_scale_128": _summarize(oracle, post_scale_128),
        "bf16_prescaled_e4m3": _summarize(oracle, prescaled_bf16),
    }


def measure_nvfp4_scale_order():
    """Compare NVFP4 per-weight vs epilogue global scale application against exact fp64."""
    rng = _lcg(690503)
    valid_e4m3 = [c for c in range(1, 127)]
    oracle, per_weight, epilogue = [], [], []
    for _ in range(64):
        blocks = 16
        k = blocks * 16
        global_s = f32(math.ldexp(1.0 + ((next(rng) >> 40) / float(1 << 24)), -3))
        b_scales = [e4m3_to_f64(valid_e4m3[next(rng) % len(valid_e4m3)]) for _ in range(blocks)]
        xs = [bf16(((next(rng) >> 32) / float(1 << 32) - 0.5) * 4.0) for _ in range(k)]
        nibbles = [int(next(rng) & 0xF) for _ in range(k)]
        acc64 = 0.0
        acc_pw = 0.0
        acc_epi = 0.0
        for b in range(blocks):
            sb = b_scales[b]
            base = b * 16
            for j in range(16):
                x = xs[base + j]
                w = e2m1_to_f64(nibbles[base + j])
                acc64 += x * (w * sb * float(global_s))
                w_pw = f32(f32(w * sb) * global_s)
                acc_pw = f32(acc_pw + f32(f32(x) * w_pw))
                acc_epi = f32(acc_epi + f32(f32(x) * f32(bf16(w * sb))))
        acc_epi = f32(acc_epi * global_s)
        oracle.append(f64_to_bf16_u16(acc64))
        per_weight.append(f64_to_bf16_u16(acc_pw))
        epilogue.append(f64_to_bf16_u16(acc_epi))
    return {
        "nvfp4_per_weight_global": _summarize(oracle, per_weight),
        "nvfp4_epilogue_global": _summarize(oracle, epilogue),
    }


def _validate_gate_metrics(metrics, expected_samples=None):
    if not isinstance(metrics, dict):
        raise ValueError("invalid_metrics_object")
    cr = metrics.get("correctly_rounded_pct")
    if type(cr) not in (int, float) or not math.isfinite(cr) or not (0.0 <= cr <= 100.0):
        raise ValueError("invalid_correctly_rounded_pct")
    ulp = metrics.get("max_ulp")
    if type(ulp) is not int or ulp < 0:
        raise ValueError("invalid_max_ulp")
    if "samples" in metrics:
        samples = metrics["samples"]
        if type(samples) is not int or samples <= 0:
            raise ValueError("invalid_samples")
        if expected_samples is not None and samples != expected_samples:
            raise ValueError("samples_mismatch")
    if "mean_abs_err" in metrics:
        mae = metrics["mean_abs_err"]
        if type(mae) not in (int, float) or not math.isfinite(mae) or mae < 0.0:
            raise ValueError("invalid_mean_abs_err")
    return float(cr), ulp


def evaluate_gate(baseline_metrics, candidate_metrics):
    """Evaluate #6905 Point 2 gate: correctly_rounded >= baseline and max_ulp <= baseline + 1."""
    b_cr, b_ulp = _validate_gate_metrics(baseline_metrics)
    c_cr, c_ulp = _validate_gate_metrics(candidate_metrics)
    cr_ok = c_cr >= b_cr
    ulp_ok = c_ulp <= b_ulp + 1
    return {
        "passed": cr_ok and ulp_ok,
        "correctly_rounded_delta_pct": round(c_cr - b_cr, 4),
        "max_ulp_delta": c_ulp - b_ulp,
        "correctly_rounded_ok": cr_ok,
        "max_ulp_ok": ulp_ok,
    }


def compare_reports(prior, report):
    """Validate baseline schema and evaluate Point 2 gates for every selected suite and variant."""
    if not isinstance(prior, dict):
        raise ValueError("invalid_baseline_object")
    if prior.get("schema") != "tensorfold.reference_oracle.v1":
        raise ValueError("unsupported_baseline_schema")
    if prior.get("oracle_precision") != "fp64" or prior.get("output_dtype") != "bf16":
        raise ValueError("incompatible_baseline_precision")
    prior_suites = prior.get("suites")
    if not isinstance(prior_suites, dict) or not prior_suites:
        raise ValueError("missing_baseline_suites")
    cand_suites = report.get("suites")
    if not isinstance(cand_suites, dict) or not cand_suites:
        raise ValueError("missing_candidate_suites")
    cmp_gates = {}
    evaluated = 0
    all_passed = True
    for sname, sdata in cand_suites.items():
        ps = prior_suites.get(sname)
        if not isinstance(ps, dict):
            raise ValueError(f"missing_baseline_suite:{sname}")
        cmp_gates[sname] = {}
        for vname, metrics in sdata.items():
            pm = ps.get(vname)
            if not isinstance(pm, dict):
                raise ValueError(f"missing_baseline_variant:{sname}:{vname}")
            _validate_gate_metrics(pm, expected_samples=metrics.get("samples"))
            verdict = evaluate_gate(pm, metrics)
            cmp_gates[sname][vname] = verdict
            evaluated += 1
            if not verdict["passed"]:
                all_passed = False
    if evaluated == 0:
        raise ValueError("no_gates_evaluated")
    return cmp_gates, all_passed


def scan_json_depth(raw_text, max_depth=MAX_JSON_DEPTH):
    """Explicit iterative string-aware JSON nesting scan bounded at max_depth."""
    depth = 0
    in_string = False
    escaped = False
    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "\"":
                in_string = False
            continue
        if ch == "\"":
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError("json_depth_exceeded")
        elif ch in "}]" and depth > 0:
            depth -= 1


def load_json_bounded(path, max_bytes=MAX_JSON_BYTES, max_depth=MAX_JSON_DEPTH):
    """Read UTF-8 JSON within byte and nesting limits, rejecting duplicate keys and NaN/Inf."""
    with open(path, "rb") as f:
        raw = f.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("json_too_large")
    text = raw.decode("utf-8", errors="strict")
    scan_json_depth(text, max_depth=max_depth)

    def _no_dups(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError("duplicate_json_key")
            out[k] = v
        return out

    def _no_nan(_):
        raise ValueError("nonfinite_json_number")

    def _finite_float(raw):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("nonfinite_json_number")
        return val

    return json.loads(text, object_pairs_hook=_no_dups, parse_constant=_no_nan, parse_float=_finite_float)


def write_atomic(path, encoded):
    """Write UTF-8 output atomically via sibling temp file and os.replace."""
    target = Path(path)
    parent = target.parent if str(target.parent) else Path(".")
    fd, tmp_name = tempfile.mkstemp(prefix=".reference_oracle_", suffix=".tmp", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


SUITES = {
    "swiglu": measure_swiglu,
    "fp8": measure_fp8_scale_order,
    "nvfp4": measure_nvfp4_scale_order,
}


def run_suites(selected):
    names = list(SUITES) if selected == "all" else [selected]
    return {
        "schema": "tensorfold.reference_oracle.v1",
        "oracle_precision": "fp64",
        "output_dtype": "bf16",
        "suites": {name: SUITES[name]() for name in names},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("all", "swiglu", "fp8", "nvfp4"), default="all")
    p.add_argument("--pair", action="append", default=[], help="check suite:baseline_variant:candidate_variant gate")
    p.add_argument("--compare", help="compare measured suites against a prior reference_oracle JSON report")
    p.add_argument("--output", help="write JSON report atomically to this path")
    args = p.parse_args(argv)
    report = run_suites(args.suite)
    all_passed = True
    if args.pair:
        checks = {}
        for spec in args.pair:
            parts = spec.split(":")
            if len(parts) != 3:
                p.error("--pair must have format suite:baseline_variant:candidate_variant")
            suite_name, base_var, cand_var = parts
            suite = report["suites"].get(suite_name)
            if suite is None or base_var not in suite or cand_var not in suite:
                p.error(f"unknown suite or variant in --pair {spec}")
            verdict = evaluate_gate(suite[base_var], suite[cand_var])
            checks[spec] = verdict
            if not verdict["passed"]:
                all_passed = False
        report["pair_gates"] = checks
    if args.compare:
        try:
            prior = load_json_bounded(args.compare)
        except (OSError, ValueError, UnicodeError, RecursionError):
            p.error("compare baseline must be a valid bounded reference_oracle JSON file")
        try:
            cmp_gates, cmp_passed = compare_reports(prior, report)
        except ValueError as exc:
            p.error(f"invalid compare baseline: {exc}")
        report["compare_gates"] = cmp_gates
        if not cmp_passed:
            all_passed = False
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        write_atomic(args.output, encoded)
    print(encoded, end="", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
