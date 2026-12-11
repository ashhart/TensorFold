"""Compare two `tf-qwen35-cuda ... looped` outputs (engine vs serial reference): token ids and logit bits, per prompt.

    python3 serial_compare.py engine.jsonl serial.jsonl [--expect-mismatch]

A step is the prefill's last row (step 0) or a decode row (steps 1..). Logit bits are compared as a SHA-256 of the whole
BF16 row, so one bit anywhere in the vocabulary differs. Exit 0 when every prompt matches on tokens and every step's
bits (with --expect-mismatch: when at least one differs, for a planted fault); 1 otherwise.
"""
import json
import sys


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    expect_mismatch = "--expect-mismatch" in sys.argv
    a, b = load(args[0]), load(args[1])
    if len(a) != len(b):
        print(f"prompt counts differ: {len(a)} vs {len(b)}")
        return 1
    bad_prompts = 0
    steps = prefill_ok = decode_ok = decode_n = 0
    for x, y in zip(a, b):
        n = len(x["tokens"])
        same_tokens = x["tokens"] == y["tokens"]
        same_bits = [p == q for p, q in zip(x["logit_sha256"], y["logit_sha256"])]
        first_bad = next((i for i, ok in enumerate(same_bits) if not ok), None)
        steps += n
        prefill_ok += same_bits[0]
        decode_ok += sum(same_bits[1:])
        decode_n += n - 1
        ok = same_tokens and first_bad is None and x["prompt_tokens"] == y["prompt_tokens"]
        bad_prompts += not ok
        print(f"prompt {x['prompt']:2d} ({x['prompt_tokens']:3d} prompt tokens, {n} new): "
              f"tokens {'equal' if same_tokens else 'DIFFER'}, logit rows equal {sum(same_bits)}/{n}"
              + ("" if first_bad is None else f", first difference at step {first_bad}"))
    print(f"{len(a)} prompts, {steps} steps: prefill rows equal {prefill_ok}/{len(a)}, decode rows equal {decode_ok}/{decode_n}, "
          f"prompts with any difference {bad_prompts}")
    if expect_mismatch:
        print("planted fault " + ("CAUGHT" if bad_prompts else "MISSED"))
        return 0 if bad_prompts else 1
    return 0 if bad_prompts == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
