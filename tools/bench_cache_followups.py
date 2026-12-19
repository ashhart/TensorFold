"""Compare fresh and shared cache salts on identical, growing chat histories."""
import argparse
import json
import secrets
import sys

import bench_cache_agents as agents
from bench_agent_trace import digest
from bench_auth import read_api_key, redact
from bench_evidence import token_equal


def label(number):
    value = 1379 * number + 550
    return "".join(chr(65 + value // 26**i % 26) for i in range(4))


def questions(rows):
    numbers = (127, 289, 15, 175, 69, 320) if rows == 900 else (127, 3289, 15, 2175, 869, 1320)
    width = len(str(rows))
    table = "\n".join(f"bin {i:0{width}} = {label(i)}" for i in range(rows))
    system = "You are checking storage bin labels. Look up the bin in the table and give only its four-letter label."
    history = [{"role": "system", "content": system + "\n" + table}]
    for number in numbers:
        text = f"Which label is on bin {number:0{width}}? Reply only with the four uppercase letters."
        messages = history + [{"role": "user", "content": text}]
        yield messages, label(number)
        history = messages + [{"role": "assistant", "content": label(number)}]


def qualified(pair):
    cold, shared = pair["cold"], pair["shared"]
    if cold["cache_state"] != "cold" or shared["cache_state"] != ("reused" if pair["turn"] else "cold"):
        return False
    if not pair["equal_tokens"] or not pair["equal_output"]:
        return False
    if not cold["prompt_tokens"] or cold["prompt_tokens"] != shared["prompt_tokens"]:
        return False
    if not cold["tokens"] or cold["tokens"] != shared["tokens"]:
        return False
    return all(r["correct"] and r["stopped"] and r["first_content_s"] is not None for r in (cold, shared))


def run(args, api_key):
    order = ["cold", "shared"] if args.cold_first else ["shared", "cold"]
    pairs = []
    report = {"schema_version": 1, "benchmark": "cache_followups", "order": order, "rows": args.rows,
              "pairs": pairs, "qualified": False}
    shared = secrets.token_hex(16)
    script = []
    for turn, (messages, expected) in enumerate(questions(args.rows)):
        body = {"messages": messages, "temperature": 0, "seed": 1234, "max_tokens": 1024, "stream": True,
                "stream_options": {"include_usage": True}, "draft": True, "reasoning_effort": "low",
                "chat_template_kwargs": {"enable_thinking": True}, "return_token_ids": True,
                "stop": ["\nUser:", "\nAssistant:", "\n<end-of-answer>", "\n</tool_call>"]}
        script.append((body, expected))
        pairs.append({"turn": turn, "request_sha256": digest(body)})
    for arm in order:
        for pair, (body, expected) in zip(pairs, script):
            salt = shared if arm == "shared" else secrets.token_hex(16)
            request = dict(body, model=args.model, cache_salt=salt)
            row, reply = agents.stream(args.base, request, args.timeout, api_key, details=True)
            if api_key and any(api_key in value for name, value in reply.items() if name != "role"):
                row["error"] = "credential_in_reply"
            row["correct"] = not row["error"] and row["stopped"] and reply["content"].strip() == expected
            pair[arm] = row
            if row["error"]:
                return report
            if arm == order[1]:
                cold, warm = pair["cold"], pair["shared"]
                pair["equal_tokens"] = token_equal(cold, warm)
                pair["equal_output"] = bool(cold["output_sha256"] and cold["output_sha256"] == warm["output_sha256"])
                pair["qualified"] = qualified(pair)
    report["qualified"] = len(pairs) == 6 and all(p["qualified"] for p in pairs)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("model")
    parser.add_argument("--rows", type=int, choices=(900, 4000), default=900, help="number of bins in the table")
    parser.add_argument("--cold-first", action="store_true", help="run the independent salts before the shared salt")
    parser.add_argument("--timeout", type=float, default=600, help="socket timeout in seconds")
    parser.add_argument("--api-key-env", metavar="NAME")
    args = parser.parse_args(argv)
    try:
        agents._validate_base(args.base)
        agents._validate_model(args.model)
        agents._validate_timeout(args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    key = read_api_key(parser, args.api_key_env)
    report = run(args, key)
    if redact(report, key) != report:
        report["qualified"] = False
        for pair in report["pairs"]:
            if redact(pair, key) != pair:
                pair["qualified"] = False
    print(json.dumps(redact(report, key), allow_nan=False, indent=2))
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    sys.exit(main())
