"""Replay the same greedy prompts and teacher-forced prefixes on the two CUDA engines."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


PROMPTS = {
    "arithmetic": "What is 19 + 23? Reply with only the number.",
    "geography": "What is the capital of France? Reply with only the city name.",
    "retrieval": "The archival key for record KESTREL is AMBER-3759. Repeat only the key.",
    "code": "Complete this Python expression with one integer: len([2, 3, 5, 7]) ==",
}
CAPACITY = 1_048_576
ABS_BOUND = 0.5
MARGIN = 2 * ABS_BOUND


def reference(snapshot, folder, prefill_chunk=None):
    import torch
    from exllamav3 import Cache, Config, Model, Tokenizer

    config = Config.from_directory(str(snapshot))
    model = Model.from_config(config)
    cache = Cache(model, max_num_tokens=CAPACITY)
    tokenizer = Tokenizer.from_config(config)
    model.load(progressbar=False)
    folder.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for name, prompt in PROMPTS.items():
            text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ids = tokenizer.encode(text, encode_special_tokens=True)
            prompt_ids = ids[0].tolist()
            common = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, CAPACITY)}
            params = {**common, "past_len": 0}
            prefill_length = len(prompt_ids) - 1
            chunk = prefill_chunk or prefill_length
            for start in range(0, prefill_length, chunk):
                if start:
                    params = {**common, "past_len": start, "recurrent_states": params["recurrent_states"]}
                end = min(start + chunk, prefill_length)
                model.prefill(input_ids=ids[:, start:end], params=params)
            generated, rows = [], []
            for index in range(12):
                step = {**common, "past_len": len(prompt_ids) - 1 + index,
                        "recurrent_states": params.get("recurrent_states")}
                result = model.forward(input_ids=ids[:, -1:], params=step)
                row = result[0, -1].float().cpu().numpy()
                rows.append(row)
                token = int(row.argmax())
                generated.append(token)
                if token in (tokenizer.eos_token_id, tokenizer.single_id("<|im_end|>")):
                    break
                ids = torch.cat([ids, ids.new_tensor([[token]])], dim=1)
            for recurrent in params.get("recurrent_states") or []:
                recurrent.free()
            np.save(folder / f"{name}.npy", np.stack(rows), allow_pickle=False)
            (folder / f"{name}.json").write_text(json.dumps({
                "prompt": prompt, "prompt_ids": prompt_ids, "generated": generated,
            }))


def served(folder, base_url, model):
    outputs = {}
    for name in PROMPTS:
        ref = json.loads((folder / f"{name}.json").read_text())
        body = {"model": model, "prompt": ref["prompt_ids"], "temperature": 0,
                "max_tokens": len(ref["generated"]), "ignore_eos": True, "return_token_ids": True}
        req = Request(base_url.rstrip("/") + "/v1/completions", json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=180) as response:
            ids = json.load(response)["tensorfold"]["token_ids"]
        if len(ids) != len(ref["generated"]):
            raise ValueError(f"{name} returned {len(ids)} tokens, expected {len(ref['generated'])}")
        outputs[name] = ids
    (folder / "served-greedy.json").write_text(json.dumps(outputs))


def compare(folder):
    free = json.loads((folder / "served-greedy.json").read_text())
    cases = {}
    for name in PROMPTS:
        reference_row = np.load(folder / f"{name}.npy", allow_pickle=False)
        expected = json.loads((folder / f"{name}.json").read_text())["generated"]
        if reference_row.shape != (len(expected), 248_320) or reference_row.argmax(axis=1).tolist() != expected:
            raise ValueError(f"Invalid reference shape or token IDs for {name}")
        bits = np.fromfile(folder / f"{name}.bf16", dtype="<u2")
        native = (bits.astype(np.uint32) << 16).view(np.float32).reshape(reference_row.shape)
        if not (np.isfinite(native).all() and np.isfinite(reference_row).all()):
            raise ValueError(f"Nonfinite logits for {name}")
        error = native - reference_row
        top_two = np.sort(np.partition(reference_row, -2, axis=1)[:, -2:], axis=1)
        margins = top_two[:, 1] - top_two[:, 0]
        native_ids = native.argmax(axis=1)
        equal = native_ids == expected
        cases[name] = {
            "positions": len(expected), "vocabulary": native.shape[1],
            "reference_tokens": expected, "native_served_tokens": free[name],
            "greedy_equal": free[name] == expected, "native_teacher_forced_tokens": native_ids.tolist(),
            "reference_margins": margins.tolist(), "top1_equal": int(equal.sum()),
            "large_margin_positions": int((margins > MARGIN).sum()),
            "large_margin_mismatches": int(((margins > MARGIN) & ~equal).sum()),
            "max_abs_error": float(np.abs(error).max()),
            "rmse": float(np.sqrt(np.mean(error.astype(np.float64) ** 2))),
        }
    passed = all(r["greedy_equal"] and r["top1_equal"] == r["positions"] and
                 r["max_abs_error"] <= ABS_BOUND and r["large_margin_mismatches"] == 0 for r in cases.values())
    print(json.dumps({"max_absolute_logit_bound": ABS_BOUND, "large_margin_threshold": MARGIN,
                      "passed": passed, "cases": cases}, indent=2))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("reference", help="write the ExLlamaV3 prefix fixtures and full logits")
    ref.add_argument("snapshot", type=Path)
    ref.add_argument("folder", type=Path)
    ref.add_argument("--prefill-chunk", type=int, metavar="TOKENS",
                     help="split reference prefill into chunks for repeatability checks (default: one call)")
    run = commands.add_parser("served", help="record free-running TensorFold token IDs from a live server")
    run.add_argument("folder", type=Path)
    run.add_argument("base_url")
    run.add_argument("model")
    commands.add_parser("compare", help="check all saved arrays and greedy continuations").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "reference":
        if args.prefill_chunk is not None and args.prefill_chunk < 1:
            ref.error("--prefill-chunk must be positive")
        reference(args.snapshot, args.folder, args.prefill_chunk)
    elif args.command == "served":
        served(args.folder, args.base_url, args.model)
    else:
        raise SystemExit(0 if compare(args.folder) else 1)
