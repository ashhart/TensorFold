"""Compare tf-cuda-test nanbeige43-oracle output with the pinned CPU fixtures."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from qwen27_margins import verdict


def load_bf16(path):
    raw = np.load(path, allow_pickle=False)
    if raw.ndim != 2 or raw.dtype != np.dtype("<u2"):
        raise ValueError(f"{path}: expected two-dimensional BF16 words")
    result = (raw.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{path}: nonfinite output")
    return result


def normalized_logits(logits):
    row = logits.astype(np.float64)
    shifted = row - row.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def top_two(row):
    first = int(np.argmax(row))
    without_top = row.copy()
    without_top[first] = -np.inf
    second = int(np.argmax(without_top))
    return {"ids": [first, second], "logits": [float(row[first]), float(row[second])]}


def stage_stats(stage, actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"{stage}: got {actual.shape}, expected {expected.shape}")
    err = actual.astype(np.float64) - expected
    return {
        "stage": stage,
        "max_abs": float(np.max(np.abs(err))),
        "relative_l2": float(np.linalg.norm(err) / max(np.linalg.norm(expected), 1e-30)),
    }


def head_layout(array):
    # The author uses [batch, head, token, dim]. CUDA's taps store rows of flattened heads.
    return array[0].transpose(1, 0, 2).reshape(array.shape[2], -1)


def inspect_stages(out, reference):
    stages = []
    for path in sorted(out.glob("*.npy")):
        name = path.stem
        if name == "logits":
            continue
        actual = load_bf16(path)
        if name.endswith(".q"):
            expected = head_layout(reference[name[:-2] + ".rope.q_after"])
        elif name.endswith(".kv"):
            base = name[:-3]
            expected = np.concatenate(
                (head_layout(reference[base + ".rope.k_after"]), reference[base + ".v"][0]),
                axis=1,
            )
        elif name.endswith(".final_norm"):
            expected = reference[name + ".output"][0]
        else:
            expected = reference[name][0]
        stages.append(stage_stats(name, actual, expected))
    if len(stages) != 31:
        raise ValueError(f"expected 31 CUDA stage taps, found {len(stages)}")
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("cuda_dump", type=Path)
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    reference = load_file(args.case.with_suffix(".safetensors"))
    logits = load_bf16(args.cuda_dump / "logits.npy")
    expected_shape = (len(case["ids"]), reference["head.logits"].shape[-1])
    if logits.shape != expected_shape:
        raise ValueError(f"logits: got {logits.shape}, expected {expected_shape}")

    rows = []
    for i, row in enumerate(logits):
        native = top_two(row)
        oracle = {"ids": case["top_ids"][i], "logits": case["top_logits"][i]}
        wanted, actual = oracle["ids"][0], native["ids"][0]
        if wanted != actual:
            rows.append({"row": i, **verdict(native, oracle, wanted, actual)})

    log_probs = normalized_logits(logits)
    nll = -log_probs[np.arange(len(case["ids"]) - 1), case["ids"][1:]]
    tapped = case["tap_rows"]
    oracle_head = reference["head.logits"][0]
    oracle_log_probs = normalized_logits(oracle_head)
    kl = np.sum(np.exp(oracle_log_probs) * (oracle_log_probs - log_probs[tapped]), axis=1)
    report = {
        "case": args.case.stem,
        "rows": len(logits),
        "strict_top1_equal": len(logits) - len(rows),
        "near_ties": sum(row["verdict"] == "near-tie" for row in rows),
        "clear_misses": sum(row["verdict"] == "bug" for row in rows),
        "mismatches": rows,
        "cuda_mean_nll": float(nll.mean()),
        "cpu_mean_nll": float(np.mean(case["next_id_nll"])),
        "kl_cpu_to_cuda_at_taps": dict(zip(tapped, kl.tolist())),
        "stages": inspect_stages(args.cuda_dump, reference)
        + [stage_stats("head.logits", logits[tapped], oracle_head)],
    }
    if "prompt_tokens" in case:
        prefix = case["prompt_tokens"]
        if not 0 < prefix < len(case["ids"]):
            raise ValueError(f"{args.case}: invalid prompt token count {prefix}")
        report["cuda_assistant_nll"] = float(nll[prefix - 1:].mean())
        report["cpu_assistant_nll"] = float(np.mean(case["next_id_nll"][prefix - 1:]))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["clear_misses"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
