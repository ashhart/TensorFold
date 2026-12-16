#!/usr/bin/env python3
"""Run the PR-receipt single-stream client main / MTP / main on the same GPU."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.parse

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import run_receipt as rr  # noqa: E402
OUT = rr.OUT

EXPECTED_KEYS = {(name, temp) for name in ('fibonacci-raw', 'gpu-chat-no-think') for temp in (0.0, 1.0)}
SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
PARALLEL = 1
_MAX_JSON_DEPTH = 128


def _check_json_depth(text: str, limit: int = _MAX_JSON_DEPTH) -> None:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in '[{':
            depth += 1
            if depth > limit:
                raise ValueError('JSON nesting exceeds depth limit')
        elif ch in ']}':
            if depth > 0:
                depth -= 1


def _reject_constant(token: str):
    raise ValueError(f'non-finite JSON constant: {token}')


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f'non-finite JSON number: {token}')
    return value


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'duplicate JSON key: {key}')
        out[key] = value
    return out


def _loads_json(text: str):
    _check_json_depth(text)
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
        object_pairs_hook=_unique_pairs,
    )


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} overflows float') from exc
    if not math.isfinite(out):
        raise ValueError(f'{name} must be finite')
    return out


def _valid_label(label: str) -> str:
    if type(label) is not str or not label.strip():
        raise ValueError('label must be a non-empty string')
    if any(ord(c) < 32 or ord(c) == 127 for c in label) or '/' in label or '\\' in label or '..' in label:
        raise ValueError('label contains invalid path or control characters')
    return label


def _valid_http_url(url: str) -> str:
    if type(url) is not str or not url.strip() or any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError('URL must be an http:// or https:// URL without control characters')
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname
        _ = parsed.port
    except ValueError as exc:
        raise ValueError('URL is malformed or has an invalid port') from exc
    if parsed.scheme not in ('http', 'https') or not host:
        raise ValueError('URL must use http:// or https:// with a host')
    if parsed.query or parsed.fragment:
        raise ValueError('URL must not include a query or fragment')
    return url.rstrip('/')


def _write_text_atomic(path: Path, payload: str) -> None:
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=target.resolve().parent, prefix='.bench-openai-ordered-', delete=False
        ) as handle:
            temporary = handle.name
            handle.write(payload)
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _write_json_atomic(path: Path, document: dict) -> None:
    payload = json.dumps(document, indent=2, allow_nan=False) + '\n'
    _write_text_atomic(path, payload)


def _decode_row(row: dict) -> dict:
    if not isinstance(row, dict):
        raise ValueError('decode row must be an object')
    prompt = row.get('prompt')
    if type(prompt) is not str or not prompt.strip():
        raise ValueError('decode row prompt must be a non-empty string')
    temperature = _finite_number(row.get('temperature'), 'temperature')
    median_tps = _finite_number(row.get('decode_tps_median'), 'decode_tps_median')
    ttft_median = _finite_number(row.get('ttft_s_median'), 'ttft_s_median')
    samples = row.get('decode_tps_all')
    if not isinstance(samples, list) or not samples:
        raise ValueError('decode_tps_all must be a non-empty list of finite numbers')
    finite_samples = [_finite_number(v, 'decode_tps_all') for v in samples]
    return {
        'prompt': prompt,
        'temperature': temperature,
        'decode_tps_median': median_tps,
        'decode_tps_all': finite_samples,
        'ttft_s_median': ttft_median,
        'thinking': row.get('thinking'),
        'evidence': row['evidence'],
    }


def start_variant(label, binary, mtp, tree_mode, env):
    """Use the same one-stream limit for every cell in this correctness receipt."""
    label = _valid_label(label)
    if type(mtp) is not bool or type(tree_mode) is not bool:
        raise ValueError('mtp and tree_mode must be booleans')
    if not isinstance(env, dict):
        raise ValueError('env must be a dictionary')
    run_env = env.copy()
    run_env.pop('TF_MTP_TREES', None)
    if tree_mode:
        if not mtp:
            raise ValueError('MTP tree mode requires the MTP drafter')
        run_env['TF_MTP_TREES'] = '1'
    return rr.start_server(label, binary, mtp, 1024, PARALLEL, run_env)


def run_client(label, url):
    label = _valid_label(label)
    url = _valid_http_url(url)
    output = OUT / f'{label}.openai.json'
    log = OUT / f'{label}.openai.log'
    cmd = [sys.executable, str(rr.PROJECT / 'tools/bench_openai.py'), url, rr.MODEL,
           '--tokens', '128', '--reps', '3', '--temperatures', '0,1.0',
           '--label', label, '--output', str(output)]
    with log.open('w', encoding='utf-8') as f:
        p = subprocess.Popen(cmd, cwd=rr.PROJECT, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p.stdout is not None
        for line in p.stdout:
            f.write(line)
            f.flush()
            print(line, end='', flush=True)
        rc = p.wait()
    if rc:
        raise RuntimeError(f'bench_openai exited {rc} for {label}; see {log}')
    return output


def read_hashes(path):
    data = _loads_json(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError(f'{path}: expected a JSON list of evidence rows')
    out = {}
    for row in data:
        if not isinstance(row, dict):
            raise ValueError(f'{path}: evidence row must be a JSON object')
        prompt = row.get('prompt')
        if type(prompt) is not str or not prompt.strip():
            raise ValueError(f'{path}: evidence row prompt must be a non-empty string')
        temp = _finite_number(row.get('temperature'), 'temperature')
        key = (prompt, temp)
        if key in out:
            raise ValueError(f'duplicate prompt/temperature evidence row: {key}')
        evidence = row.get('evidence')
        if not isinstance(evidence, list) or len(evidence) != 3:
            raise ValueError(f'{key}: expected exactly three output hashes, found {len(evidence) if isinstance(evidence, list) else 0}')
        if any(not isinstance(entry, dict) for entry in evidence):
            raise ValueError(f'{key}: every evidence entry must be a JSON object')
        hashes = [entry.get('output_sha256') for entry in evidence]
        if any(not isinstance(value, str) or not SHA256_RE.fullmatch(value) for value in hashes):
            raise ValueError(f'{key}: evidence contains a missing or malformed SHA-256')
        out[key] = hashes
    if set(out) != EXPECTED_KEYS:
        raise ValueError(f'{path}: prompt/temperature coverage mismatch; missing={sorted(EXPECTED_KEYS-set(out))}, unexpected={sorted(set(out)-EXPECTED_KEYS)}')
    return data, out


def main(argv=None):
    global OUT
    rr.parse_config(__doc__ or 'Ordered main/MTP/main receipt', 'bench-openai-ordered', argv)
    OUT = rr.OUT
    preflight = rr.gpu_preflight()
    env, runtime_environment = rr.benchmark_env()
    specs = [
        ('openai-main-a', rr.BASE / 'zig-out/native/bin/tensorfold-native', False, False),
        ('openai-mtp3', rr.PROJECT / 'zig-out/native/bin/tensorfold-native', True, False),
        ('openai-mtp3-tree', rr.PROJECT / 'zig-out/native/bin/tensorfold-native', True, True),
        ('openai-main-b', rr.BASE / 'zig-out/native/bin/tensorfold-native', False, False),
    ]
    results = {}
    for label, binary, mtp, tree_mode in specs:
        print(f'BEGIN {label} mtp={mtp} tree_mode={tree_mode}', flush=True)
        proc, f, mon, url, ready, log = start_variant(label, binary, mtp, tree_mode, env)
        item = {'startup_s': ready, 'server_log': str(log)}
        try:
            output = run_client(label, url)
            item['report'] = str(output)
        finally:
            item['memory'] = rr.stop_server(proc, f, mon)
        item['mtp_requested'] = mtp
        item['mtp_tree_mode'] = tree_mode
        results[label] = item
        print(f'END {label}', flush=True)
    reports = {name: read_hashes(OUT/f'{name}.openai.json') for name, _, _, _ in specs}
    a, b, m, tree = (reports[name][1] for name in ('openai-main-a','openai-main-b','openai-mtp3','openai-mtp3-tree'))
    checks = []
    for key in sorted(EXPECTED_KEYS, key=str):
        checks.append({'key': list(key), 'main_a_equals_mtp': key in a and key in m and a[key] == m[key],
                       'main_b_equals_mtp': key in b and key in m and b[key] == m[key],
                       'main_a_equals_mtp_tree': key in a and key in tree and a[key] == tree[key],
                       'main_b_equals_mtp_tree': key in b and key in tree and b[key] == tree[key],
                       'reps': len(a[key]), 'main_a_sha256': a[key], 'mtp_sha256': m[key],
                       'mtp_tree_sha256': tree[key], 'main_b_sha256': b[key]})
    summary = {'gpu': preflight,
               'baseline_commit': rr.git(rr.BASE, 'rev-parse', 'HEAD'),
               'candidate_commit': rr.git(rr.PROJECT, 'rev-parse', 'HEAD'),
               'baseline_git_state': rr.git_state(rr.BASE),
               'candidate_git_state': rr.git_state(rr.PROJECT),
               'checkpoint': str(rr.TARGET),
               'checkpoint_metadata_sha256': rr.checkpoint_metadata_hashes(),
               'binary_sha256': {label: rr.sha256(binary) for label, binary, _, _ in specs},
               'runtime_environment': runtime_environment,
               'order': [x[0] for x in specs], 'settings': {'tokens':128,'reps':3,
               'temperatures':[0,1.0], 'top_p':0.95,'top_k':20,'context':1024,'parallel':PARALLEL,'prompt_cache_gib':0},
               'results': results, 'hash_checks': checks,
               'hashes_equal': bool(checks) and all(x['main_a_equals_mtp'] and x['main_b_equals_mtp'] and
                                                    x['main_a_equals_mtp_tree'] and x['main_b_equals_mtp_tree'] for x in checks),
               'decode': {name: [_decode_row(row) for row in reports[name][0]]
                          for name, _, _, _ in specs}}
    _write_json_atomic(OUT / 'bench_openai_ordered.json', summary)
    lines=['# `bench_openai.py` main / MTP / main receipt','',
           '- 128 tokens, 3 repetitions, greedy and seeded temperature 1.0, parallel=1, context 1024, cache off.','',
           '- Runtime environment explicitly sets MTP batch=1 and solo chunk rows=4096; inherited overrides are recorded in JSON.','',
           '- Includes MTP chain mode and opt-in sampled tree mode (`TF_MTP_TREES=1`).','',
           '| Run | Prompt | Temp | Median decode tok/s | Samples |', '|---|---|---:|---:|---|']
    for name, rows in summary['decode'].items():
        for row in rows:
            lines.append(f"| {name} | {row['prompt']} | {row['temperature']} | {row['decode_tps_median']} | {row['decode_tps_all']} |")
    lines += ['', f"- Output hash comparison across all rows: `{summary['hashes_equal']}` ({len(checks)} prompt/temperature cells).", '']
    _write_text_atomic(OUT / 'bench_openai_ordered.md', '\n'.join(lines))
    print(f"OPENAI_HASHES_EQUAL={summary['hashes_equal']}", flush=True)
    return 0 if summary['hashes_equal'] else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as e:
        (OUT/'openai_repeat_failure.txt').write_text(f'{type(e).__name__}: {e}\n')
        print(f'OPENAI REPEAT FAILED: {type(e).__name__}: {e}', file=sys.stderr, flush=True)
        raise SystemExit(1)
