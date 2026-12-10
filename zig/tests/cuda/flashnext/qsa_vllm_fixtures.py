"""Deterministic input generation and paged selector captures for pinned vLLM."""
from __future__ import annotations

import hashlib
import math
import subprocess
import sys
from pathlib import Path


REFERENCE_REVISION = "94e26dd3dd7d6363b524c96521c78feb501bdc61"
REFERENCE_FILE = "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
REFERENCE_FILE_SHA256 = "2c34883a6396bac0238f6308196854b653eadab8bbebbe7dd2d558e30d065cbb"
PRODUCER_SOURCE_HASHES = {
    "vllm/models/qwen4_exp/nvidia/indexer_qsa.py": "23a39cc4ee463bd3441e4343d9a0933ab1a81ac5a3f5a5af80f5b084f70d8fef",
    "vllm/models/qwen4_exp/nvidia/ops/qsa.py": "fd147fc639074cd4062200add4f694327d029bb2b9e560ff0491c735776ae636",
    "vllm/models/qwen4_exp/nvidia/ops/qsa_pre_indexer.py": "8af0b1979e5896569d3a4c11b0708013f1f93bb4c5cb1d98dafdd7fb52c64b70",
    "vllm/models/qwen4_exp/common/qsa_cache.py": "c6651a0cf27e2ffb23b90eafe21e044df5609ce976f52ebffa7a4fbea688fc04",
    "tests/models/qwen4_exp/test_qsa_pre_indexer.py": "642bd7839214d8d9c8955f7136416834cb07970f8d19cebd6150e5ed98d869cf",
}
TOKEN_TOPK = 2048
COMPRESS_RATIO = 4
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO
PAGE_SIZE = 128
HEADS = 4
HEAD_DIM = 128
ATTENTION_HEADS = 24
ATTENTION_KV_HEADS = 2
ATTENTION_HEAD_DIM = 256
OUTPUT_WIDTH = TOKEN_TOPK + COMPRESS_RATIO - 1


def driver_version() -> str:
    versions = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(set(versions)) != 1 or not versions[0].strip():
        raise RuntimeError(f"cannot establish one NVIDIA driver version: {versions}")
    return versions[0].strip()


def topk_extension() -> dict[str, str]:
    # The pinned CUDA platform loads this binding to register both top-k operators.
    name = "vllm._C_stable_libtorch"
    module = sys.modules.get(name)
    if not getattr(module, "__file__", None):
        raise RuntimeError(f"{name} was not loaded by the pinned CUDA platform")
    path = Path(module.__file__).resolve(strict=True)
    return {"module": name, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def raw_bytes(tensor, torch) -> bytes:
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def write_i32(path: Path, values) -> None:
    import numpy as np

    np.asarray(values, dtype="<i4").tofile(path)


def capture_attention_fixture(torch, device: str, out: Path, name: str, context: int, seed: int) -> dict[str, str]:
    """Write full Qwen4 attention inputs for pinned and TensorFold production kernels."""
    if context <= 0 or context > 2055:
        raise ValueError(f"attention fixture context is outside the qualified short range: {context}")
    generator = torch.Generator(device=device).manual_seed(seed)
    pages = (context + PAGE_SIZE - 1) // PAGE_SIZE
    page_order = torch.randperm(pages, device=device, generator=generator).to(torch.int32)
    logical_shape = (pages, PAGE_SIZE, ATTENTION_KV_HEADS, ATTENTION_HEAD_DIM)
    logical_k = (torch.randn(logical_shape, dtype=torch.float32, device=device, generator=generator) * 0.25).to(torch.bfloat16)
    logical_v = (torch.randn(logical_shape, dtype=torch.float32, device=device, generator=generator) * 0.25).to(torch.bfloat16)
    key_cache = torch.empty_like(logical_k)
    value_cache = torch.empty_like(logical_v)
    key_cache[page_order.to(torch.int64)] = logical_k
    value_cache[page_order.to(torch.int64)] = logical_v
    query = torch.randn(
        (1, ATTENTION_HEADS, ATTENTION_HEAD_DIM),
        dtype=torch.float32,
        device=device,
        generator=generator,
    ).to(torch.bfloat16)
    page_table = page_order.reshape(1, -1).contiguous()
    tensors = {
        "attn_query": raw_bytes(query, torch),
        "attn_key_cache": raw_bytes(key_cache, torch),
        "attn_value_cache": raw_bytes(value_cache, torch),
        "attn_page_table": raw_bytes(page_table, torch),
    }
    for suffix, data in tensors.items():
        (out / f"{name}.{suffix}").write_bytes(data)
    return {suffix: hashlib.sha256(data).hexdigest() for suffix, data in tensors.items()}


def fixture_hashes(case_dir: Path, name: str) -> dict[str, str]:
    suffixes = (
        "query",
        "pooled",
        "scores",
        "blocks",
        "ids",
        "expanded",
        "nk",
        "sparse",
        "page_table",
        "visible",
        "position",
    )
    result = {
        suffix: hashlib.sha256((case_dir / f"{name}.{suffix}").read_bytes()).hexdigest()
        for suffix in suffixes
    }
    return result


def verify_producer_sources(root: Path) -> list[dict[str, str]]:
    hashes = []
    for rel, expected in PRODUCER_SOURCE_HASHES.items():
        actual = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"pinned producer source {rel} has SHA-256 {actual}; expected {expected}")
        hashes.append({"path": rel, "sha256": actual})
    return hashes


def make_inputs(
    torch,
    device: str,
    seed: int,
    context: int,
    mode: str,
    query_override=None,
    pooled_override=None,
    pooled_start: int = 0,
):
    generator = torch.Generator(device=device).manual_seed(seed)
    candidates = context // COMPRESS_RATIO
    logits_width = (((context + COMPRESS_RATIO - 1) // COMPRESS_RATIO + 63) // 64) * 64
    logits_width = max(64, logits_width)
    pages = (logits_width + PAGE_SIZE - 1) // PAGE_SIZE
    padded_candidates = pages * PAGE_SIZE

    q = (torch.randn((1, HEADS, HEAD_DIM), device=device, generator=generator) * 0.25).to(
        torch.float8_e4m3fn
    )
    logical_keys = (
        torch.randn((padded_candidates, HEAD_DIM), device=device, generator=generator) * 0.25
    ).to(torch.float8_e4m3fn)
    if query_override is not None:
        if query_override.shape != q.shape or query_override.dtype != torch.float8_e4m3fn:
            raise ValueError("producer query must be one E4M3FN QSA row")
        q = query_override.contiguous()
    if pooled_override is not None:
        pooled_end = pooled_start + pooled_override.shape[0]
        if (
            pooled_override.ndim != 2
            or pooled_override.shape[1] != HEAD_DIM
            or pooled_override.dtype != torch.float8_e4m3fn
            or pooled_start < 0
            or pooled_end > candidates
        ):
            raise ValueError("producer pooled keys must fit the visible E4M3FN cache rows")
        logical_keys[pooled_start:pooled_end].copy_(pooled_override)

    if mode in ("cutoff_tie", "cutoff_near_tie", "nan_key"):
        q.fill_(1.0)
        logical_keys[: BLOCK_TOPK - 1].fill_(1.0)
        logical_keys[BLOCK_TOPK - 1 : BLOCK_TOPK + 1].fill_(0.5)
        logical_keys[BLOCK_TOPK + 1 :].fill_(-0.5)
    if mode == "cutoff_near_tie":
        # Four heads give the last two candidates a 0.25 margin.
        logical_keys[BLOCK_TOPK, 0] = 0.4375
    if mode == "nan_query":
        q[0, 0, 0] = float("nan")
    elif mode == "nan_key":
        logical_keys[BLOCK_TOPK - 1, 17] = float("nan")

    page_order = torch.randperm(pages, device=device, generator=generator)
    cache = torch.zeros(
        (pages, PAGE_SIZE, 1, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    flat_cache = cache[:, :, 0, :]
    flat_cache[page_order] = logical_keys.reshape(pages, PAGE_SIZE, HEAD_DIM)

    page_table = page_order.to(torch.int32).reshape(1, pages)
    visible = torch.tensor([candidates], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
    query_positions = torch.tensor([context - 1], dtype=torch.int32, device=device)
    return q, cache, logical_keys[:candidates].contiguous(), page_table, visible, query_start_loc, query_positions, logits_width


def capture_case(
    torch,
    triton,
    qsa,
    device: str,
    case_index: int,
    context: int,
    mode: str,
    out: Path,
    topk_calls,
    *,
    producer_inputs=None,
    fixture_seed: int | None = None,
    attention_seed: int | None = None,
    producer_arm: str | None = None,
):
    import numpy as np

    seed = 6378 + case_index if fixture_seed is None else fixture_seed
    values = make_inputs(
        torch,
        device,
        seed,
        context,
        mode,
        None if producer_inputs is None else producer_inputs["query"],
        None if producer_inputs is None else producer_inputs["pooled"],
        0 if producer_inputs is None else producer_inputs["pooled_start"],
    )
    q, cache, logical_keys, page_table, visible, query_start_loc, query_positions, logits_width = values
    candidates = context // COMPRESS_RATIO
    block_indices = torch.empty((1, BLOCK_TOPK), dtype=torch.int32, device=device)

    # Call the pinned public selector for the exact score + top-k path used by vLLM.
    first_topk_call = len(topk_calls)
    qsa.qsa_select_paged_prefill(
        q,
        cache,
        page_table,
        query_start_loc,
        visible,
        TOKEN_TOPK,
        COMPRESS_RATIO,
        1,
        block_indices,
        context,
    )
    torch.cuda.synchronize()
    case_topk_calls = topk_calls[first_topk_call:]
    if len(case_topk_calls) != 1:
        raise RuntimeError(f"expected one pinned top-k dispatch for case{case_index}, got {len(case_topk_calls)}")
    case_topk_calls[0]["call_index"] = 0

    # Use the very logits consumed by the selector. Triton leaves padding uninitialized.
    scores = case_topk_calls[0].pop("scores")
    if scores.shape != (1, logits_width):
        raise RuntimeError(f"unexpected top-k logits shape {scores.shape}")
    scores[:, candidates:] = -float("inf")

    expanded = torch.full((1, OUTPUT_WIDTH + 1), -1, dtype=torch.int32, device=device)
    qsa.expand_qsa_block_indices(
        block_indices,
        query_positions,
        visible,
        COMPRESS_RATIO,
        TOKEN_TOPK,
        expanded,
    )
    torch.cuda.synchronize()

    name = f"case{case_index}"
    case_dir = out
    (case_dir / f"{name}.query").write_bytes(raw_bytes(q, torch))
    (case_dir / f"{name}.pooled").write_bytes(raw_bytes(logical_keys, torch))
    (case_dir / f"{name}.scores").write_bytes(raw_bytes(scores, torch))
    (case_dir / f"{name}.blocks").write_bytes(raw_bytes(block_indices, torch))
    expanded_values = expanded[0, :OUTPUT_WIDTH].cpu().tolist()
    expanded_bytes = np.asarray(expanded_values, dtype="<i4").tobytes()
    padded_ids = expanded_values + [-1] * (TOKEN_TOPK + COMPRESS_RATIO - len(expanded_values))
    write_i32(case_dir / f"{name}.ids", padded_ids)
    write_i32(case_dir / f"{name}.expanded", expanded_values)
    valid_count = int(expanded[0, OUTPUT_WIDTH].item())
    write_i32(case_dir / f"{name}.nk", [valid_count])
    write_i32(case_dir / f"{name}.sparse", [int(candidates > BLOCK_TOPK)])
    write_i32(case_dir / f"{name}.page_table", page_table[0].cpu().tolist())
    (case_dir / f"{name}.visible").write_bytes(raw_bytes(visible, torch))
    (case_dir / f"{name}.position").write_bytes(raw_bytes(query_positions, torch))

    chosen = block_indices[0].to(torch.int64)
    chosen_scores = scores[0].index_select(0, chosen)
    candidate_scores = scores[0, :candidates]
    finite_scores = candidate_scores[torch.isfinite(candidate_scores)]
    finite_chosen = chosen_scores[torch.isfinite(chosen_scores)]
    finite_cutoff = float(finite_chosen.min().item()) if finite_chosen.numel() else float("nan")
    finite_margin = float("inf")
    if finite_scores.numel() > BLOCK_TOPK:
        finite_ordered = torch.sort(finite_scores, descending=True).values
        finite_margin = float((finite_ordered[BLOCK_TOPK - 1] - finite_ordered[BLOCK_TOPK]).item())
    if torch.isnan(chosen_scores).any():
        cutoff = float("nan")
        cutoff_ties = int(torch.isnan(candidate_scores).sum().item())
        selected_cutoff_ties = int(torch.isnan(chosen_scores).sum().item())
        margin = float("nan")
    else:
        cutoff = float(chosen_scores.min().item())
        cutoff_ties = int((candidate_scores == cutoff).sum().item())
        selected_cutoff_ties = int((chosen_scores == cutoff).sum().item())
        ordered = torch.sort(candidate_scores, descending=True).values
        margin = float((ordered[BLOCK_TOPK - 1] - ordered[BLOCK_TOPK]).item()) if candidates > BLOCK_TOPK else float("inf")
    if mode == "cutoff_near_tie" and not (0.0 < margin <= 0.5):
        raise RuntimeError(f"near-tie fixture has unexpected cutoff margin {margin}")

    q_bytes = raw_bytes(q, torch)
    pooled_bytes = raw_bytes(logical_keys, torch)
    score_bytes = raw_bytes(scores, torch)
    for suffix, data in (("query", q_bytes), ("pooled", pooled_bytes), ("scores", score_bytes)):
        (case_dir / f"{name}.{suffix}.sha256").write_text(hashlib.sha256(data).hexdigest() + "\n")

    result = {
        "name": name,
        "rows": 1,
        "pos0": context - 1,
        "nb": logits_width,
        "idw": TOKEN_TOPK + COMPRESS_RATIO,
        "qsa": True,
        "context_tokens": context,
        "valid_candidates": candidates,
        "cutoff_is_nan": bool(torch.isnan(chosen_scores).any().item()),
        "page_size": PAGE_SIZE,
        "token_topk": TOKEN_TOPK,
        "compress_ratio": COMPRESS_RATIO,
        "cutoff_score": cutoff if math.isfinite(cutoff) else None,
        "cutoff_ties": cutoff_ties,
        "selected_cutoff_ties": selected_cutoff_ties,
        "cutoff_margin": margin if math.isfinite(margin) else None,
        "finite_cutoff_score": finite_cutoff if math.isfinite(finite_cutoff) else None,
        "finite_cutoff_margin": finite_margin if math.isfinite(finite_margin) else None,
        "nonfinite_candidate_count": int((~torch.isfinite(candidate_scores)).sum().item()),
        "nan_query": mode == "nan_query",
        "nan_pooled_key": mode == "nan_key",
        "valid_expanded_tokens": valid_count,
        "selected_block_sha256": hashlib.sha256(raw_bytes(block_indices, torch)).hexdigest(),
        "expanded_token_ids_sha256": hashlib.sha256(expanded_bytes).hexdigest(),
        "topk_dispatch": case_topk_calls[0],
        "case_kind": "single_prefill",
        "batch_id": f"single-prefill-{case_index}",
        "batch_request_count": 1,
        "batch_rows": 1,
        "request_id": 0,
        "row_in_request": 0,
        "decode_query_len": 0,
        "fixture_sha256": fixture_hashes(case_dir, name),
    }
    if context <= 2055:
        attention_seed = 7000 + case_index if attention_seed is None else attention_seed
        result["attention_fixture_sha256"] = capture_attention_fixture(
            torch, device, out, name, context, attention_seed
        )
    if producer_arm is not None:
        result["producer_arm"] = producer_arm
    return result


def capture_request_batch(
    torch,
    triton,
    qsa,
    device: str,
    out: Path,
    first_case: int,
    batch_id: str,
    path: str,
    seq_lens: list[int],
    query_lens: list[int],
    topk_calls,
) -> list[dict[str, object]]:
    """Capture actual pinned prefill/decode batching, then split per-row fixtures."""
    import numpy as np

    if len(seq_lens) != len(query_lens) or not seq_lens:
        raise ValueError("request sequence and query lengths must be nonempty and paired")
    if path == "decode" and len(set(query_lens)) != 1:
        raise ValueError("pinned decode batching requires one uniform query length")
    generator = torch.Generator(device=device).manual_seed(6391 + first_case)
    max_seq_len = max(seq_lens)
    max_candidates = (max_seq_len + COMPRESS_RATIO - 1) // COMPRESS_RATIO
    page_count = (max_candidates + PAGE_SIZE - 1) // PAGE_SIZE
    padded_candidates = page_count * PAGE_SIZE
    total_pages = len(seq_lens) * page_count
    cache = torch.zeros(
        (total_pages, PAGE_SIZE, 1, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    page_table = torch.zeros((len(seq_lens), page_count), dtype=torch.int32, device=device)
    keys_by_request = []
    for request, seq_len in enumerate(seq_lens):
        logical_keys = (
            torch.randn((padded_candidates, HEAD_DIM), device=device, generator=generator) * 0.25
        ).to(torch.float8_e4m3fn)
        page_order = torch.randperm(page_count, device=device, generator=generator)
        physical_pages = page_order + request * page_count
        page_table[request] = physical_pages.to(torch.int32)
        cache[physical_pages, :, 0, :] = logical_keys.reshape(page_count, PAGE_SIZE, HEAD_DIM)
        keys_by_request.append(logical_keys[: seq_len // COMPRESS_RATIO].contiguous())
    request_history_sha256 = [
        hashlib.sha256(raw_bytes(keys, torch)).hexdigest() for keys in keys_by_request
    ]
    if len(set(request_history_sha256)) != len(request_history_sha256):
        raise RuntimeError(f"{batch_id}: request histories are not distinct")

    positions = []
    row_to_request = []
    query_starts = [0]
    for request, (seq_len, query_len) in enumerate(zip(seq_lens, query_lens, strict=True)):
        row_positions = list(range(seq_len - query_len, seq_len))
        positions.extend(row_positions)
        row_to_request.extend([request] * query_len)
        query_starts.append(query_starts[-1] + query_len)
    rows = len(positions)
    q = (
        torch.randn((rows, HEADS, HEAD_DIM), device=device, generator=generator) * 0.25
    ).to(torch.float8_e4m3fn)
    query_positions = torch.tensor(positions, dtype=torch.int32, device=device)
    visible_blocks = torch.tensor(
        [min((pos + 1) // COMPRESS_RATIO, seq_lens[req] // COMPRESS_RATIO) for pos, req in zip(positions, row_to_request, strict=True)],
        dtype=torch.int32,
        device=device,
    )
    block_indices = torch.empty((rows, BLOCK_TOPK), dtype=torch.int32, device=device)
    first_topk_call = len(topk_calls)
    if path == "prefill":
        query_start_loc = torch.tensor(query_starts, dtype=torch.int32, device=device)
        qsa.qsa_select_paged_prefill(
            q,
            cache,
            page_table,
            query_start_loc,
            visible_blocks,
            TOKEN_TOPK,
            COMPRESS_RATIO,
            max(query_lens),
            block_indices,
            max_seq_len,
        )
    elif path == "decode":
        qsa.qsa_select_paged_decode(
            q,
            cache,
            page_table,
            visible_blocks,
            TOKEN_TOPK,
            COMPRESS_RATIO,
            query_lens[0],
            block_indices,
        )
    else:
        raise ValueError(f"unsupported pinned QSA path {path}")
    torch.cuda.synchronize()
    calls = topk_calls[first_topk_call:]
    if sum(call["rows"] for call in calls) != rows:
        raise RuntimeError(f"{batch_id}: observed top-k dispatch rows do not cover the batch")
    call_for_row = []
    call_offset = 0
    for call_index, call in enumerate(calls):
        call_for_row.extend((call, row, call_offset + row, call_index) for row in range(call["rows"]))
        call_offset += call["rows"]
    expanded = torch.full(
        (rows, OUTPUT_WIDTH + 1), -1, dtype=torch.int32, device=device
    )
    qsa.expand_qsa_block_indices(
        block_indices,
        query_positions,
        visible_blocks,
        COMPRESS_RATIO,
        TOKEN_TOPK,
        expanded,
    )
    torch.cuda.synchronize()

    cases = []
    row_in_request = [0] * len(seq_lens)
    for row, (pos, request) in enumerate(zip(positions, row_to_request, strict=True)):
        call, call_row, batch_row, call_index = call_for_row[row]
        score_row = call["scores"][call_row].clone()
        candidates = int(visible_blocks[row].item())
        score_row[candidates:] = -float("inf")
        selected = block_indices[row]
        selected_scores = score_row.index_select(0, selected.to(torch.int64))
        candidate_scores = score_row[:candidates]
        finite_scores = candidate_scores[torch.isfinite(candidate_scores)]
        finite_selected = selected_scores[torch.isfinite(selected_scores)]
        finite_cutoff = float(finite_selected.min().item()) if finite_selected.numel() else float("nan")
        finite_margin = float("inf")
        if finite_scores.numel() > BLOCK_TOPK:
            ordered_finite = torch.sort(finite_scores, descending=True).values
            finite_margin = float((ordered_finite[BLOCK_TOPK - 1] - ordered_finite[BLOCK_TOPK]).item())
        cutoff_is_nan = bool(torch.isnan(selected_scores).any().item())
        if cutoff_is_nan:
            cutoff = float("nan")
            cutoff_ties = int(torch.isnan(candidate_scores).sum().item())
            selected_ties = int(torch.isnan(selected_scores).sum().item())
            margin = float("nan")
        else:
            cutoff = float(selected_scores.min().item())
            cutoff_ties = int((candidate_scores == cutoff).sum().item())
            selected_ties = int((selected_scores == cutoff).sum().item())
            ordered = torch.sort(candidate_scores, descending=True).values
            margin = float((ordered[BLOCK_TOPK - 1] - ordered[BLOCK_TOPK]).item()) if candidates > BLOCK_TOPK else float("inf")

        name = f"case{first_case + row}"
        query_bytes = raw_bytes(q[row], torch)
        pooled_bytes = raw_bytes(keys_by_request[request][:candidates], torch)
        score_bytes = raw_bytes(score_row, torch)
        block_bytes = raw_bytes(selected, torch)
        expanded_values = expanded[row, :OUTPUT_WIDTH].to(torch.int32).cpu().tolist()
        expanded_bytes = np.asarray(expanded_values, dtype="<i4").tobytes()
        valid_count = int(expanded[row, OUTPUT_WIDTH].item())
        file_values = {
            "query": query_bytes,
            "pooled": pooled_bytes,
            "scores": score_bytes,
            "blocks": block_bytes,
            "ids": np.asarray(expanded_values + [-1], dtype="<i4").tobytes(),
            "expanded": expanded_bytes,
            "nk": np.asarray([valid_count], dtype="<i4").tobytes(),
            "sparse": np.asarray([int(candidates > BLOCK_TOPK)], dtype="<i4").tobytes(),
            "page_table": np.asarray(page_table[request].cpu().tolist(), dtype="<i4").tobytes(),
            "visible": np.asarray([candidates], dtype="<i4").tobytes(),
            "position": np.asarray([pos], dtype="<i4").tobytes(),
        }
        for suffix, data in file_values.items():
            (out / f"{name}.{suffix}").write_bytes(data)
        for suffix in ("query", "pooled", "scores"):
            data = file_values[suffix]
            (out / f"{name}.{suffix}.sha256").write_text(hashlib.sha256(data).hexdigest() + "\n")
        dispatch = {k: v for k, v in call.items() if k != "scores"}
        dispatch["row_offset"] = call_row
        dispatch["batch_row_offset"] = batch_row
        dispatch["call_index"] = call_index
        case = {
            "name": name,
            "rows": 1,
            "pos0": pos,
            "nb": int(score_row.numel()),
            "idw": TOKEN_TOPK + COMPRESS_RATIO,
            "qsa": True,
            "context_tokens": pos + 1,
            "valid_candidates": candidates,
            "page_size": PAGE_SIZE,
            "token_topk": TOKEN_TOPK,
            "compress_ratio": COMPRESS_RATIO,
            "cutoff_score": cutoff if math.isfinite(cutoff) else None,
            "cutoff_is_nan": cutoff_is_nan,
            "cutoff_ties": cutoff_ties,
            "selected_cutoff_ties": selected_ties,
            "cutoff_margin": margin if math.isfinite(margin) else None,
            "finite_cutoff_score": finite_cutoff if math.isfinite(finite_cutoff) else None,
            "finite_cutoff_margin": finite_margin if math.isfinite(finite_margin) else None,
            "nonfinite_candidate_count": int((~torch.isfinite(candidate_scores)).sum().item()),
            "nan_query": False,
            "nan_pooled_key": False,
            "selected_block_sha256": hashlib.sha256(block_bytes).hexdigest(),
            "expanded_token_ids_sha256": hashlib.sha256(expanded_bytes).hexdigest(),
            "topk_dispatch": dispatch,
            "case_kind": path,
            "batch_id": batch_id,
            "batch_request_count": len(seq_lens),
            "batch_rows": rows,
            "request_id": request,
            "row_in_request": row_in_request[request],
            "decode_query_len": query_lens[0] if path == "decode" else 0,
            "batch_request_history_sha256": request_history_sha256,
            "fixture_sha256": fixture_hashes(out, name),
        }
        row_in_request[request] += 1
        if pos + 1 <= 2055:
            case["attention_fixture_sha256"] = capture_attention_fixture(
                torch, device, out, name, pos + 1, 7000 + first_case + row
            )
        cases.append(case)
    return cases
