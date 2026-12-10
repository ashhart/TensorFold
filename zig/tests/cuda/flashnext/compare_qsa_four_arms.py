#!/usr/bin/env python3
"""Run the pinned selector and sparse-attention arms over TensorFold score fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from qsa_vllm_fixtures import driver_version, topk_extension


REFERENCE_REVISION = "94e26dd3dd7d6363b524c96521c78feb501bdc61"
REFERENCE_FILE = "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
REFERENCE_FILE_SHA256 = "2c34883a6396bac0238f6308196854b653eadab8bbebbe7dd2d558e30d065cbb"
OUTPUT_WIDTH = 2051
ATTENTION_HEADS = 24
ATTENTION_KV_HEADS = 2
ATTENTION_HEAD_DIM = 256


def bf16_ulp_distance(a, b, torch):
    def ordered(tensor):
        bits = tensor.detach().contiguous().view(torch.uint16).to(torch.int32)
        negative = (bits & 0x8000) != 0
        return torch.where(negative, 0xFFFF - bits, bits + 0x8000)

    return (ordered(a) - ordered(b)).abs()


def read_i32(path: Path):
    import numpy as np

    return np.fromfile(path, dtype="<i4")


def read_f32(path: Path):
    import numpy as np

    return np.fromfile(path, dtype="<f4")


def raw_bytes(tensor, torch) -> bytes:
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def load_packed(path: Path, count: int, torch, device: str):
    import numpy as np

    values = np.fromfile(path, dtype="<i4")
    if values.size != OUTPUT_WIDTH + 1:
        raise RuntimeError(f"{path} has {values.size} entries, expected {OUTPUT_WIDTH + 1}")
    values[-1] = count
    return torch.from_numpy(values.copy()).to(device=device, dtype=torch.int32).reshape(1, -1)


def selection_stats(a, b) -> dict[str, object]:
    import torch

    count_a = int(a[OUTPUT_WIDTH].item())
    count_b = int(b[OUTPUT_WIDTH].item())
    if not (0 < count_a <= OUTPUT_WIDTH and 0 < count_b <= OUTPUT_WIDTH):
        raise ValueError(f"invalid selection counts {count_a}, {count_b}")
    aa = a[:count_a]
    bb = b[:count_b]
    width = max(count_a, count_b)
    aa_pad = torch.full((width,), -1, dtype=torch.int32, device=a.device)
    bb_pad = torch.full((width,), -1, dtype=torch.int32, device=b.device)
    aa_pad[:count_a] = aa
    bb_pad[:count_b] = bb
    aa_sorted = torch.sort(aa).values
    bb_sorted = torch.sort(bb).values
    membership_width = max(count_a, count_b)
    aa_membership = torch.full((membership_width,), -1, dtype=torch.int32, device=a.device)
    bb_membership = torch.full((membership_width,), -1, dtype=torch.int32, device=b.device)
    aa_membership[:count_a] = aa_sorted
    bb_membership[:count_b] = bb_sorted
    return {
        "count_a": count_a,
        "count_b": count_b,
        "exact_order": count_a == count_b and bool((aa == bb).all().item()),
        "exact_membership": count_a == count_b and bool((aa_sorted == bb_sorted).all().item()),
        "order_differences": int((aa_pad != bb_pad).sum().item()),
        "membership_only_differences": int((aa_membership != bb_membership).sum().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--prepare-tensorfold-attention-replay",
        action="store_true",
        help="write native replay IDs for TensorFold scores with the pinned vLLM selector, then exit",
    )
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
        raise SystemExit("vLLM checkout must be clean before the four-arm run")
    source = args.vllm_root / REFERENCE_FILE
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != REFERENCE_FILE_SHA256:
        raise SystemExit(f"pinned selector hash is {source_sha}; expected {REFERENCE_FILE_SHA256}")

    sys.path.insert(0, str(args.vllm_root.resolve()))
    import numpy as np
    import torch
    import triton
    import vllm
    from torch.utils._python_dispatch import TorchDispatchMode
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    if not torch.cuda.is_available():
        raise SystemExit("the pinned four-arm reference requires CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    manifest = json.loads((args.fixtures / "manifest.json").read_text())
    cases = manifest["cases"]

    extension = topk_extension()
    if extension != manifest.get("compiled_extension"):
        raise RuntimeError("loaded vLLM extension differs from the reference capture provenance")
    runtime_provenance = {
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "torch_cuda_version": torch.version.cuda,
        "nvidia_driver_version": driver_version(),
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(device))),
    }
    for name, actual in runtime_provenance.items():
        if manifest.get(name) != actual:
            raise RuntimeError(
                f"{name} changed between reference capture and four-arm run: "
                f"{manifest.get(name)!r} != {actual!r}"
            )

    class TopkDispatchTrace(TorchDispatchMode):
        def __init__(self):
            self.backends = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            if "cooperative_topk" in name:
                self.backends.append("cooperative_topk")
            elif "persistent_topk" in name:
                self.backends.append("persistent_topk")
            return func(*args, **(kwargs or {}))

    trace = TopkDispatchTrace()
    groups: dict[tuple[str, int], list[dict]] = {}
    for case in cases:
        if case.get("qsa"):
            key = (case["batch_id"], case["topk_dispatch"].get("call_index", 0))
            groups.setdefault(key, []).append(case)

    d_packed_by_case: dict[str, object] = {}
    d_backend_by_group: dict[tuple[str, int], str] = {}
    for group_key, group in groups.items():
        batch_id, call_index = group_key
        group.sort(key=lambda case: case["topk_dispatch"].get("row_offset", case["row_in_request"]))
        expected_rows = group[0]["topk_dispatch"]["rows"]
        if len(group) != expected_rows:
            raise RuntimeError(f"{batch_id} call {call_index}: {len(group)} fixtures do not cover {expected_rows} rows")
        widths = {case["nb"] for case in group}
        if len(widths) != 1:
            raise RuntimeError(f"{batch_id} call {call_index}: inconsistent score widths")
        width = widths.pop()
        score_rows = []
        visible_rows = []
        positions = []
        for case in group:
            name = case["name"]
            tf = read_f32(args.fixtures / f"{name}.tf_scores.bin")
            if tf.size != width:
                raise RuntimeError(f"{name}: TensorFold score count does not match manifest width")
            score_rows.append(tf)
            visible_rows.append(case["valid_candidates"])
            positions.append(case["pos0"])

        logits = torch.from_numpy(np.stack(score_rows).copy()).to(device=device)
        visible = torch.tensor(visible_rows, dtype=torch.int32, device=device)
        block_indices = torch.empty((expected_rows, 512), dtype=torch.int32, device=device)
        workspace = torch.empty((qsa._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=device)
        before = len(trace.backends)
        with trace:
            qsa._topk(logits, visible, 2048, 4, block_indices, workspace)
        observed = trace.backends[before:]
        if len(observed) != 1:
            raise RuntimeError(f"{batch_id} call {call_index}: expected one pinned selector dispatch, got {observed}")
        d_backend_by_group[group_key] = observed[0]

        pos_tensor = torch.tensor(positions, dtype=torch.int32, device=device)
        packed = torch.full((expected_rows, OUTPUT_WIDTH + 1), -1, dtype=torch.int32, device=device)
        qsa.expand_qsa_block_indices(block_indices, pos_tensor, visible, 4, 2048, packed)
        torch.cuda.synchronize()
        for row, case in enumerate(group):
            packed_row = packed[row : row + 1].clone()
            d_packed_by_case[case["name"]] = packed_row
            if args.prepare_tensorfold_attention_replay:
                (args.fixtures / f"{case['name']}.tf_scores_ref_selector_ids.bin").write_bytes(
                    raw_bytes(packed_row, torch)
                )
                count = int(packed_row[0, OUTPUT_WIDTH].item())
                native_ids = torch.full((OUTPUT_WIDTH + 1,), -1, dtype=torch.int32, device=device)
                native_ids[:count] = packed_row[0, :count]
                (args.fixtures / f"{case['name']}.tf_scores_ref_selector_native_ids.bin").write_bytes(
                    raw_bytes(native_ids, torch)
                )
                (args.fixtures / f"{case['name']}.tf_scores_ref_selector_nk.bin").write_bytes(
                    np.asarray([count], dtype="<i4").tobytes()
                )

    if args.prepare_tensorfold_attention_replay:
        replay_cases = [case for case in cases if case.get("qsa") and case.get("attention_fixture_sha256")]
        if len(replay_cases) != 24:
            raise RuntimeError(f"expected 24 attention replay cases, found {len(replay_cases)}")
        print(json.dumps({
            "prepared_tensorfold_attention_replay_cases": len(replay_cases),
            "selector": "pinned vLLM selector on TensorFold scores",
            "files": "*.tf_scores_ref_selector_native_ids.bin and *.tf_scores_ref_selector_nk.bin",
        }))
        return 0

    missing_replay = [
        case["name"]
        for case in cases
        if case.get("qsa")
        and case.get("attention_fixture_sha256")
        and not (args.fixtures / f"{case['name']}.tf_scores_ref_selector_native_ids.bin").is_file()
    ]
    if missing_replay:
        raise RuntimeError(
            "TensorFold production attention for TensorFold scores with the vLLM selector is missing; "
            "run --prepare-tensorfold-attention-replay, then flashnext-select-replay"
        )

    report_cases = []
    all_ids_equal = True
    all_attention_equal = True
    all_tensorfold_attention_within_one_ulp = True
    attention_cases = 0
    producer_arm_results: dict[str, dict[str, dict[str, bytes]]] = {}
    pinned_attention_outputs: dict[str, dict[str, bytes]] = {}
    for case in cases:
        if not case.get("qsa"):
            continue
        name = case["name"]
        base_values = read_i32(args.fixtures / f"{name}.expanded")
        base_count = int(read_i32(args.fixtures / f"{name}.nk")[0])
        if base_values.size != OUTPUT_WIDTH:
            raise RuntimeError(f"{name}: pinned expanded fixture has the wrong width")
        arms = {
            "vllm_scores_vllm_selector": torch.from_numpy(base_values.copy()).to(device=device, dtype=torch.int32).reshape(1, -1),
            "tensorfold_scores_tensorfold_selector": load_packed(
                args.fixtures / f"{name}.tf_ids.bin", int(read_i32(args.fixtures / f"{name}.tf_nk.bin")[0]), torch, device
            ),
            "vllm_scores_tensorfold_selector": load_packed(
                args.fixtures / f"{name}.ref_score_tf_selector_ids.bin",
                int(read_i32(args.fixtures / f"{name}.ref_score_tf_selector_nk.bin")[0]), torch, device,
            ),
            "tensorfold_scores_vllm_selector": d_packed_by_case[name],
        }
        # Baseline packed selection includes the valid-count column.
        base_packed = torch.full((1, OUTPUT_WIDTH + 1), -1, dtype=torch.int32, device=device)
        base_packed[0, :OUTPUT_WIDTH] = arms["vllm_scores_vllm_selector"][0]
        base_packed[0, OUTPUT_WIDTH] = base_count
        arms["vllm_scores_vllm_selector"] = base_packed

        comparisons = {}
        selection_bytes = {}
        for arm_name, packed in arms.items():
            count = int(packed[0, OUTPUT_WIDTH].item())
            comparisons[arm_name] = selection_stats(base_packed[0], packed[0])
            selection_bytes[arm_name] = raw_bytes(packed, torch)
            if not comparisons[arm_name]["exact_order"]:
                all_ids_equal = False

        attention = None
        if case.get("attention_fixture_sha256"):
            hashes = case["attention_fixture_sha256"]
            attention_files = {
                "attn_query": f"{name}.attn_query",
                "attn_key_cache": f"{name}.attn_key_cache",
                "attn_value_cache": f"{name}.attn_value_cache",
                "attn_page_table": f"{name}.attn_page_table",
            }
            for suffix, filename in attention_files.items():
                digest = hashlib.sha256((args.fixtures / filename).read_bytes()).hexdigest()
                if digest != hashes[suffix]:
                    raise RuntimeError(f"{filename}: attention fixture hash mismatch")
            q = torch.from_numpy(np.fromfile(args.fixtures / f"{name}.attn_query", dtype="<u2").copy()).view(torch.bfloat16).to(device).reshape(1, ATTENTION_HEADS, ATTENTION_HEAD_DIM)
            pages = (case["context_tokens"] + 127) // 128
            key = torch.from_numpy(np.fromfile(args.fixtures / f"{name}.attn_key_cache", dtype="<u2").copy()).view(torch.bfloat16).to(device).reshape(pages, 128, ATTENTION_KV_HEADS, ATTENTION_HEAD_DIM)
            value = torch.from_numpy(np.fromfile(args.fixtures / f"{name}.attn_value_cache", dtype="<u2").copy()).view(torch.bfloat16).to(device).reshape(pages, 128, ATTENTION_KV_HEADS, ATTENTION_HEAD_DIM)
            page_table = torch.from_numpy(read_i32(args.fixtures / f"{name}.attn_page_table").copy()).to(device=device, dtype=torch.int32).reshape(1, -1)
            token_to_req = torch.zeros((1,), dtype=torch.int32, device=device)
            outputs = {}
            for arm_name, packed in arms.items():
                outputs[arm_name] = qsa_sparse_paged_attention(
                    q,
                    key,
                    value,
                    packed,
                    page_table,
                    token_to_req,
                    case["case_kind"] == "prefill" or case["case_kind"] == "single_prefill",
                )
            reference_output = outputs["vllm_scores_vllm_selector"]
            pinned_attention_outputs[name] = {
                arm_name: raw_bytes(output, torch) for arm_name, output in outputs.items()
            }
            arm_metrics = {}
            for arm_name, output in outputs.items():
                difference = (output.float() - reference_output.float()).abs()
                exact = torch.equal(output, reference_output)
                if not exact:
                    all_attention_equal = False
                arm_metrics[arm_name] = {
                    "bitwise_equal_to_reference": exact,
                    "max_abs_bf16_output_error": float(difference.max().item()),
                    "mean_abs_bf16_output_error": float(difference.mean().item()),
                }
            if case.get("producer_arm"):
                producer_arm_results[case["producer_arm"]] = {
                    "selection": selection_bytes,
                    "attention": {arm_name: raw_bytes(output, torch) for arm_name, output in outputs.items()},
                }
            attention = arm_metrics
            attention_cases += 1

        reference_scores = read_f32(args.fixtures / f"{name}.scores")[: case["valid_candidates"]]
        tensorfold_scores = read_f32(args.fixtures / f"{name}.tf_scores.bin")[: case["valid_candidates"]]
        score_difference = np.abs(tensorfold_scores.astype(np.float64) - reference_scores.astype(np.float64))
        finite = np.isfinite(reference_scores) & np.isfinite(tensorfold_scores)
        reference_cutoff = np.partition(reference_scores, -512)[-512]
        tensorfold_cutoff = np.partition(tensorfold_scores, -512)[-512]
        score_metrics = {
            "candidate_count": case["valid_candidates"],
            "different_finite_scores": int(np.count_nonzero((score_difference != 0) & finite)),
            "max_abs_error": float(score_difference[finite].max()) if np.any(finite) else 0.0,
            "mean_abs_error": float(score_difference[finite].mean()) if np.any(finite) else 0.0,
            "reference_cutoff": float(reference_cutoff) if np.isfinite(reference_cutoff) else None,
            "tensorfold_cutoff": float(tensorfold_cutoff) if np.isfinite(tensorfold_cutoff) else None,
        }
        report_cases.append({
            "name": name,
            "batch_id": case["batch_id"],
            "case_kind": case["case_kind"],
            "producer_arm": case.get("producer_arm"),
            "batch_rows": case["batch_rows"],
            "topk_backend_reference_capture": case["topk_dispatch"]["backend"],
            "topk_backend_tensorfold_scores_reference_selector": d_backend_by_group[(
                case["batch_id"], case["topk_dispatch"].get("call_index", 0)
            )],
            "score_comparison": score_metrics,
            "selection_comparisons": comparisons,
            "attention_outputs": attention,
        })

    tensorfold_attention_cases = 0
    tensorfold_attention_arms = (
        "tensorfold_scores_tensorfold_selector",
        "tensorfold_scores_vllm_selector",
        "vllm_scores_tensorfold_selector",
        "vllm_scores_vllm_selector",
    )
    for case_report in report_cases:
        name = case_report["name"]
        if case_report["attention_outputs"] is None:
            continue
        production_metrics = {}
        pinned_ids = d_packed_by_case[name][0]
        pinned_count = int(pinned_ids[OUTPUT_WIDTH].item())
        replay_ids = read_i32(args.fixtures / f"{name}.tf_scores_ref_selector_native_ids.bin")
        replay_nk = read_i32(args.fixtures / f"{name}.tf_scores_ref_selector_nk.bin")
        if (
            replay_ids.size != OUTPUT_WIDTH + 1
            or replay_nk.size != 1
            or int(replay_nk[0]) != pinned_count
            or not np.array_equal(replay_ids[:pinned_count], pinned_ids[:pinned_count].cpu().numpy())
            or np.any(replay_ids[pinned_count:] != -1)
        ):
            raise RuntimeError(f"{name}: TensorFold native replay IDs differ from the pinned selector arm")
        for arm_name in tensorfold_attention_arms:
            path = args.fixtures / f"{name}.tf_attn_{arm_name}.bf16"
            raw = path.read_bytes()
            if len(raw) != ATTENTION_HEADS * ATTENTION_HEAD_DIM * 2:
                raise RuntimeError(f"{path}: TensorFold attention output has the wrong byte count")
            actual = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy()).view(torch.bfloat16).to(device).reshape(1, ATTENTION_HEADS, ATTENTION_HEAD_DIM)
            expected = torch.from_numpy(
                np.frombuffer(pinned_attention_outputs[name][arm_name], dtype="<u2").copy()
            ).view(torch.bfloat16).to(device).reshape_as(actual)
            distance = bf16_ulp_distance(actual, expected, torch)
            within_one_ulp = bool((distance <= 1).all().item())
            all_tensorfold_attention_within_one_ulp = (
                all_tensorfold_attention_within_one_ulp and within_one_ulp
            )
            difference = (actual.float() - expected.float()).abs()
            production_metrics[arm_name] = {
                "bitwise_equal_to_pinned_vllm": torch.equal(actual, expected),
                "within_one_bf16_ulp": within_one_ulp,
                "elements_over_one_bf16_ulp": int((distance > 1).sum().item()),
                "max_bf16_ulp_distance": int(distance.max().item()),
                "max_abs_bf16_output_error": float(difference.max().item()),
                "mean_abs_bf16_output_error": float(difference.mean().item()),
            }
        if case_report.get("producer_arm"):
            producer_arm_results[case_report["producer_arm"]][
                "tensorfold_production_attention"
            ] = {
                arm_name: (args.fixtures / f"{name}.tf_attn_{arm_name}.bf16").read_bytes()
                for arm_name in tensorfold_attention_arms
            }
        case_report["tensorfold_production_attention"] = production_metrics
        tensorfold_attention_cases += 1

    if attention_cases != 24 or tensorfold_attention_cases != 24:
        raise RuntimeError(
            "the short-context boundary set must produce 24 pinned and TensorFold attention comparisons"
        )

    phase_receipts = {}
    for phase in ("prefill", "decode"):
        phase_cases = [
            case
            for case in report_cases
            if case["case_kind"] == phase
            or (phase == "prefill" and case["case_kind"] == "single_prefill")
        ]
        phase_receipts[phase] = {
            "case_count": len(phase_cases),
            "case_names": [case["name"] for case in phase_cases],
            "batch_rows": {
                batch_id: group[0]["batch_rows"]
                for batch_id, group in (
                    (batch_id, [case for case in phase_cases if case["batch_id"] == batch_id])
                    for batch_id in dict.fromkeys(case["batch_id"] for case in phase_cases)
                )
            },
            "reference_topk_backends": sorted({case["topk_backend_reference_capture"] for case in phase_cases}),
            "reference_selector_backends": sorted({case["topk_backend_tensorfold_scores_reference_selector"] for case in phase_cases}),
        }

    producer_scoring_equivalent = True
    if set(producer_arm_results) != {"fused", "unfused"}:
        raise RuntimeError("producer-derived scoring requires both fused and unfused fixtures")
    producer_path_differential = {}
    for phase in ("selection", "attention", "tensorfold_production_attention"):
        producer_path_differential[phase] = {}
        for arm_name in producer_arm_results["fused"][phase]:
            exact = (
                producer_arm_results["fused"][phase][arm_name]
                == producer_arm_results["unfused"][phase][arm_name]
            )
            producer_path_differential[phase][arm_name] = {"exact_fused_unfused": exact}
            producer_scoring_equivalent = producer_scoring_equivalent and exact

    report = {
        "reference_revision": revision,
        "reference_file_sha256": source_sha,
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "torch_cuda_version": torch.version.cuda,
        "nvidia_driver_version": driver_version(),
        "gpu": torch.cuda.get_device_name(device),
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(device))),
        "compiled_extension": extension,
        "prefill_decode_receipts": phase_receipts,
        "four_arms": [
            "vLLM scores + vLLM selector",
            "TensorFold scores + TensorFold selector",
            "vLLM scores + TensorFold selector",
            "TensorFold scores + vLLM selector",
        ],
        "case_count": len(report_cases),
        "attention_case_count": attention_cases,
        "tensorfold_production_attention_case_count": tensorfold_attention_cases,
        "all_tensorfold_production_attention_within_one_bf16_ulp": all_tensorfold_attention_within_one_ulp,
        "all_selector_outputs_match_reference_exactly": all_ids_equal,
        "all_attention_outputs_match_reference_bitwise": all_attention_equal,
        "producer_byte_comparison": manifest.get("producer_comparison"),
        "producer_path_differential": producer_path_differential,
        "producer_scoring_equivalent": producer_scoring_equivalent,
        "cases": report_cases,
    }
    out_path = args.fixtures / "four_arm_report.json"
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "report": str(out_path),
        "cases": len(report_cases),
        "attention_cases": attention_cases,
        "tensorfold_production_attention_cases": tensorfold_attention_cases,
        "all_selector_outputs_match_reference_exactly": all_ids_equal,
        "all_attention_outputs_match_reference_bitwise": all_attention_equal,
        "all_tensorfold_production_attention_within_one_bf16_ulp": all_tensorfold_attention_within_one_ulp,
        "producer_scoring_equivalent": producer_scoring_equivalent,
    }))
    return 0 if (
        all_ids_equal
        and all_attention_equal
        and all_tensorfold_attention_within_one_ulp
        and producer_scoring_equivalent
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
