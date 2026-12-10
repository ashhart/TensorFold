#!/usr/bin/env python3
"""Capture pinned vLLM Qwen4 QSA score and selection fixtures for TensorFold's CUDA comparator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path


from qsa_vllm_fixtures import (
    driver_version,
    topk_extension,
    REFERENCE_REVISION,
    REFERENCE_FILE,
    REFERENCE_FILE_SHA256,
    TOKEN_TOPK,
    COMPRESS_RATIO,
    PAGE_SIZE,
    ATTENTION_HEADS,
    ATTENTION_KV_HEADS,
    ATTENTION_HEAD_DIM,
    raw_bytes,
    verify_producer_sources,
    capture_case,
    capture_request_batch,
)


def capture_producer_case(torch, device: str, out: Path) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """Run pinned vLLM's fused and unfused QSA producers on identical BF16 inputs."""
    from flashinfer.norm import gemma_rmsnorm

    from vllm.models.qwen4_exp.common.qsa_cache import (
        canonical_qsa_rope_positions,
        circular_qsa_slot_mapping,
        compressed_qsa_slot_mapping,
    )
    from vllm.models.qwen4_exp.nvidia.indexer_qsa import apply_qsa_rope
    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        qsa_compress_groups_with_ratio,
        qsa_store_cache_rows,
    )
    from vllm.models.qwen4_exp.nvidia.ops.qsa_pre_indexer import qsa_pre_indexer
    from vllm.model_executor.layers.rotary_embedding import get_rope

    generator = torch.Generator(device=device).manual_seed(6378)
    query_heads, dim, ratio = 4, 128, COMPRESS_RATIO
    page_size, state_size, compressed_page = 16, 4, 4
    seq_len, query_len, history_len = 2055, 37, 12
    history_end = seq_len - query_len
    logical_positions = torch.arange(
        history_end, seq_len, dtype=torch.int64, device=device
    )
    positions = torch.stack(
        [logical_positions, logical_positions // 7 + 3, logical_positions // 13 + 11]
    )
    position_rows = canonical_qsa_rope_positions(positions)
    query_start_loc = torch.tensor([0, query_len], dtype=torch.int32, device=device)
    token_to_req = torch.zeros(query_len, dtype=torch.int32, device=device)
    with torch.device(device):
        rope = get_rope(
            head_size=256,
            max_position=32768,
            rope_parameters={
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000,
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
            dtype=torch.bfloat16,
        )

    def reverse_table(block_count: int) -> torch.Tensor:
        return torch.arange(block_count - 1, -1, -1, dtype=torch.int32, device=device).reshape(1, -1)

    raw_block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    compressed_blocks = ((seq_len // ratio + compressed_page - 1) // compressed_page)
    compressed_block_table = reverse_table(compressed_blocks)
    raw_slots = circular_qsa_slot_mapping(
        raw_block_table, token_to_req, logical_positions, state_size, query_start_loc
    )
    compressed_slots = compressed_qsa_slot_mapping(
        compressed_block_table,
        token_to_req,
        logical_positions,
        compressed_page,
        ratio,
    )

    raw_width = dim + 12
    raw_page_elements = state_size * raw_width
    raw_storage = torch.zeros(
        (1, raw_page_elements + 16), dtype=torch.bfloat16, device=device
    )
    fused_raw = torch.as_strided(
        raw_storage, (1, state_size, 1, raw_width),
        (raw_page_elements + 16, raw_width, raw_width, 1),
    )
    for position in range(history_end - history_len, history_end):
        row = fused_raw[0, position % state_size, 0]
        row[:dim] = torch.randn(dim, dtype=torch.bfloat16, device=device, generator=generator)
        row[dim:].view(torch.int64).copy_(
            torch.tensor([position, position // 7 + 3, position // 13 + 11], dtype=torch.int64, device=device)
        )
    initial_history = raw_bytes(fused_raw, torch)
    unfused_raw = fused_raw.clone()
    initial_unfused_history = raw_bytes(unfused_raw, torch)
    if initial_history != initial_unfused_history:
        raise RuntimeError("fused and unfused producers did not receive identical raw BF16 history bytes")

    compressed_page_elements = compressed_page * dim
    compressed_storage = torch.zeros(
        (compressed_blocks, compressed_page_elements + 16), dtype=torch.float8_e4m3fn, device=device
    )
    fused_compressed = torch.as_strided(
        compressed_storage,
        (compressed_blocks, compressed_page, 1, dim),
        (compressed_page_elements + 16, dim, dim, 1),
    )
    unfused_compressed = fused_compressed.clone()

    projected_qk = torch.randn(
        (query_len, (query_heads + 1) * dim), dtype=torch.bfloat16, device=device, generator=generator
    )
    projected_q = projected_qk[:, : query_heads * dim]
    raw_keys = projected_qk[:, query_heads * dim :]
    q_weight = torch.randn(dim, dtype=torch.bfloat16, device=device, generator=generator) * 0.2
    k_weight = torch.randn(dim, dtype=torch.bfloat16, device=device, generator=generator) * 0.2
    eps = 1e-6
    fused_query = torch.empty(
        (query_len, query_heads, dim), dtype=torch.float8_e4m3fn, device=device
    )
    group_count = seq_len // ratio - history_end // ratio
    k_work_metadata = torch.stack(
        (
            torch.zeros(group_count, dtype=torch.int32, device=device),
            torch.arange(group_count, dtype=torch.int32, device=device),
        ),
        dim=1,
    )
    qsa_pre_indexer(
        projected_q,
        raw_keys,
        positions,
        rope.cos_sin_cache,
        q_weight,
        k_weight,
        eps,
        fused_query,
        fused_raw,
        raw_slots,
        raw_block_table,
        query_start_loc,
        logical_positions,
        fused_compressed,
        compressed_slots,
        k_work_metadata,
        compress_ratio=ratio,
        mrope_section=(11, 11, 10),
        rope_pos_offset=dim,
    )

    unfused_query = projected_q.reshape(-1, query_heads, dim)
    unfused_query = gemma_rmsnorm(
        unfused_query.reshape(-1, dim), q_weight, eps
    ).reshape_as(unfused_query)
    unfused_query = apply_qsa_rope(rope, positions, unfused_query).to(torch.float8_e4m3fn)
    raw_key_cache = unfused_raw[..., :dim]
    rope_position_cache = unfused_raw[..., dim:].view(torch.int64)
    pooled, first_positions = qsa_compress_groups_with_ratio(
        raw_keys.reshape(-1, 1, dim),
        position_rows,
        raw_key_cache,
        raw_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        ratio,
        rope_position_cache,
    )
    compressed_rows = gemma_rmsnorm(
        pooled.reshape(-1, dim), k_weight, eps
    ).reshape(-1, 1, dim)
    compressed_rows = apply_qsa_rope(rope, first_positions.transpose(0, 1), compressed_rows)
    qsa_store_cache_rows(unfused_compressed, compressed_slots, compressed_rows)
    qsa_store_cache_rows(raw_key_cache, raw_slots, raw_keys)
    qsa_store_cache_rows(rope_position_cache, raw_slots, position_rows)
    torch.cuda.synchronize()

    def compare_fp8(a: torch.Tensor, b: torch.Tensor) -> dict[str, object]:
        byte_a = a.contiguous().view(torch.uint8).to(torch.int16)
        byte_b = b.contiguous().view(torch.uint8).to(torch.int16)
        code_diff = (byte_a - byte_b).abs()
        value_diff = (a.float() - b.float()).abs()
        within_reference_bound = (code_diff <= 1) | (value_diff <= 2**-8)
        return {
            "elements": int(a.numel()),
            "exact_byte_matches": int((code_diff == 0).sum().item()),
            "max_code_distance": int(code_diff.max().item()),
            "max_abs_value_error": float(value_diff.max().item()),
            "within_pinned_test_bound": bool(within_reference_bound.all().item()),
        }

    raw_fused = raw_bytes(fused_raw, torch)
    raw_unfused = raw_bytes(unfused_raw, torch)
    if raw_fused != raw_unfused:
        raise RuntimeError("fused and unfused producers changed raw BF16 history/cache bytes")
    query_comparison = compare_fp8(fused_query, unfused_query)
    pooled_comparison = compare_fp8(fused_compressed, unfused_compressed)
    if not query_comparison["within_pinned_test_bound"]:
        raise RuntimeError(f"fused/unfused query bytes exceed the pinned vLLM test tolerance: {query_comparison}")
    if not pooled_comparison["within_pinned_test_bound"]:
        raise RuntimeError(f"fused/unfused pooled-key bytes exceed the pinned vLLM test tolerance: {pooled_comparison}")

    tensors = {
        "producer.projected_qk": projected_qk,
        "producer.q_weight": q_weight,
        "producer.k_weight": k_weight,
        "producer.positions": positions,
        "producer.raw_history_input_fused": initial_history,
        "producer.raw_history_input_unfused": initial_unfused_history,
        "producer.raw_history_fused": raw_fused,
        "producer.raw_history_unfused": raw_unfused,
        "producer.query_fused": raw_bytes(fused_query, torch),
        "producer.query_unfused": raw_bytes(unfused_query, torch),
        "producer.pooled_fused": raw_bytes(fused_compressed, torch),
        "producer.pooled_unfused": raw_bytes(unfused_compressed, torch),
    }
    hashes = []
    for stem, value in tensors.items():
        data = value if isinstance(value, bytes) else raw_bytes(value, torch)
        (out / f"{stem}.bin").write_bytes(data)
        hashes.append({"name": stem, "sha256": hashlib.sha256(data).hexdigest()})

    candidates = seq_len // ratio
    pooled_start = history_end // ratio

    def logical_pooled(cache):
        return torch.stack(
            [
                cache[int(compressed_block_table[0, row // compressed_page].item()), row % compressed_page, 0]
                for row in range(pooled_start, candidates)
            ]
        ).contiguous()

    producer_inputs = {
        "fused": {
            "query": fused_query[-1:].contiguous(),
            "pooled": logical_pooled(fused_compressed),
            "pooled_start": pooled_start,
        },
        "unfused": {
            "query": unfused_query[-1:].contiguous(),
            "pooled": logical_pooled(unfused_compressed),
            "pooled_start": pooled_start,
        },
    }
    return {
        "path": "pinned_qwen4_qsa_fused_and_unfused_pre_indexer",
        "seq_len": seq_len,
        "query_len": query_len,
        "history_len": history_len,
        "compress_ratio": ratio,
        "compressed_page": compressed_page,
        "head_dim": dim,
        "index_heads": query_heads,
        "same_projection_input": True,
        "same_norm_weights": True,
        "same_positions": True,
        "same_raw_history": True,
        "raw_bf16_cache_exact": True,
        "query_bytes": query_comparison,
        "pooled_key_bytes": pooled_comparison,
        "files": hashes,
    }, producer_inputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", required=True, type=Path, help="checkout at the pinned vLLM revision")
    parser.add_argument("--out", required=True, type=Path, help="fixture directory")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    revision = subprocess.check_output(
        ["git", "-C", str(args.vllm_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REFERENCE_REVISION:
        raise SystemExit(f"vLLM checkout is {revision}; expected {REFERENCE_REVISION}")
    dirty = subprocess.check_output(
        ["git", "-C", str(args.vllm_root), "status", "--porcelain=v1", "--untracked-files=all"],
        text=True,
    )
    if dirty:
        raise SystemExit("vLLM checkout must be clean before reference capture")
    qsa_source = args.vllm_root / REFERENCE_FILE
    source_sha256 = hashlib.sha256(qsa_source.read_bytes()).hexdigest()
    if source_sha256 != REFERENCE_FILE_SHA256:
        raise SystemExit(
            f"pinned QSA source SHA-256 is {source_sha256}; expected {REFERENCE_FILE_SHA256}"
        )
    sys.path.insert(0, str(args.vllm_root.resolve()))

    import torch
    import triton
    import vllm
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa

    if Path(qsa.__file__).resolve() != qsa_source.resolve():
        raise SystemExit(f"imported QSA module from {qsa.__file__}; expected {qsa_source}")

    if not torch.cuda.is_available():
        raise SystemExit("the pinned vLLM reference requires a CUDA device")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    producer_sources = verify_producer_sources(args.vllm_root)
    producer, producer_inputs = capture_producer_case(torch, args.device, args.out)

    capability = torch.cuda.get_device_capability(device)
    name = torch.cuda.get_device_name(device)
    topk_calls = []
    from torch.utils._python_dispatch import TorchDispatchMode

    class TopkDispatchTrace(TorchDispatchMode):
        def __init__(self):
            self.backends = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            opname = str(func)
            if "cooperative_topk" in opname:
                self.backends.append("cooperative_topk")
            elif "persistent_topk" in opname:
                self.backends.append("persistent_topk")
            return func(*args, **(kwargs or {}))

    dispatch_trace = TopkDispatchTrace()
    pinned_topk = qsa._topk

    def record_topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, workspace):
        record = {
            "backend": "unobserved",
            "scores": logits.clone(),
            "rows": logits.shape[0],
            "logits_width": logits.shape[1],
        }
        topk_calls.append(record)
        before = len(dispatch_trace.backends)
        result = pinned_topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, workspace)
        observed = dispatch_trace.backends[before:]
        if len(observed) != 1:
            raise RuntimeError(f"expected one observed vLLM top-k extension dispatch, got {observed}")
        record["backend"] = observed[0]
        return result

    qsa._topk = record_topk
    try:
        # Export all BF16 bit patterns and the pinned PyTorch GPU's actual E4M3FN cast.
        bf16_words = torch.arange(65_536, dtype=torch.int32, device=device).to(torch.uint16)
        bf16_values = bf16_words.view(torch.bfloat16)
        fp8_values = bf16_values.to(torch.float8_e4m3fn)
        bf16_all = raw_bytes(bf16_values, torch)
        fp8_all = raw_bytes(fp8_values, torch)
        (args.out / "bf16_exhaustive.bin").write_bytes(bf16_all)
        (args.out / "fp8_exhaustive.bin").write_bytes(fp8_all)

        cases = []
        with dispatch_trace:
            for i, (context, mode) in enumerate(
                (
                (2053, "cutoff_tie"),
                (2053, "cutoff_near_tie"),
                (16_384, "random"),
                (65_536, "random"),
                (131_072, "random"),
                (262_144, "random"),
                (1_048_576, "random"),
                (2053, "nan_query"),
                (2053, "nan_key"),
                (2052, "random"),
                (2054, "random"),
                )
            ):
                cases.append(capture_case(torch, triton, qsa, args.device, i, context, mode, args.out, topk_calls))
            for producer_arm in ("fused", "unfused"):
                cases.append(
                    capture_case(
                        torch,
                        triton,
                        qsa,
                        args.device,
                        len(cases),
                        2055,
                        "random",
                        args.out,
                        topk_calls,
                        producer_inputs=producer_inputs[producer_arm],
                        fixture_seed=6389,
                        attention_seed=7011,
                        producer_arm=producer_arm,
                    )
                )
        batch_coverage = [
            {"id": "multi-prefill-boundary", "path": "prefill", "seq_lens": [2052, 2055], "query_lens": [3, 2]},
            {"id": "multi-request-decode-boundary", "path": "decode", "seq_lens": [2050, 2051, 2052], "query_lens": [1, 1, 1]},
            {"id": "uniform-speculative-mixed", "path": "decode", "seq_lens": [2052, 2055], "query_lens": [4, 4]},
        ]
        with dispatch_trace:
            for batch in batch_coverage:
                captured = capture_request_batch(
                        torch,
                        triton,
                        qsa,
                        args.device,
                        args.out,
                        len(cases),
                        batch["id"],
                        batch["path"],
                        batch["seq_lens"],
                        batch["query_lens"],
                        topk_calls,
                    )
                cases.extend(captured)
                batch["request_history_sha256"] = captured[0]["batch_request_history_sha256"]
    finally:
        qsa._topk = pinned_topk

    manifest = {
        "reference_repository": "https://github.com/vllm-project/vllm",
        "reference_revision": REFERENCE_REVISION,
        "reference_file": REFERENCE_FILE,
        "reference_file_sha256": REFERENCE_FILE_SHA256,
        "torch_version": torch.__version__,
        "vllm_version": vllm.__version__,
        "triton_version": triton.__version__,
        "torch_cuda_version": torch.version.cuda,
        "nvidia_driver_version": driver_version(),
        "compiled_extension": topk_extension(),
        "producer_source_sha256": producer_sources,
        "batch_coverage": batch_coverage,
        "gpu": name,
        "compute_capability": f"{capability[0]}.{capability[1]}",
        "topk_backends_observed": sorted({case["topk_dispatch"]["backend"] for case in cases}),
        "qsa_dtype": "float8_e4m3fn",
        "scaling": "unit",
        "token_topk": TOKEN_TOPK,
        "compress_ratio": COMPRESS_RATIO,
        "page_size": PAGE_SIZE,
        "attention_geometry": {
            "query_heads": ATTENTION_HEADS,
            "kv_heads": ATTENTION_KV_HEADS,
            "head_dim": ATTENTION_HEAD_DIM,
        },
        "bf16_exhaustive_encodings": 65_536,
        "bf16_exhaustive_sha256": hashlib.sha256(bf16_all).hexdigest(),
        "fp8_exhaustive_sha256": hashlib.sha256(fp8_all).hexdigest(),
        "producer_comparison": producer,
        "cases": cases,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"manifest": str(args.out / "manifest.json"), "cases": len(cases), "gpu": name}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
