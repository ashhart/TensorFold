#!/usr/bin/env python3
"""Byte-by-byte streamed tool-call and parallel call-ID conformance harness."""

from __future__ import annotations

import argparse
import codecs
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_MAX_JSON_DEPTH = 64
MAX_JSON_DEPTH = 128
VALID_LINE_ENDINGS = ("\n", "\r\n", "\r")


class ConformanceError(ValueError):
    """Base error for streamed tool-call conformance failures."""


class JsonDepthError(ConformanceError):
    """Raised when JSON container nesting exceeds the configured iterative depth ceiling."""


class JsonSyntaxError(ConformanceError):
    """Raised when JSON text violates strict syntax or container matching."""


class NonFiniteJsonError(ConformanceError):
    """Raised when JSON contains NaN, Infinity, -Infinity, or overflowing floats."""


class IncompleteStreamError(ConformanceError):
    """Raised when an SSE stream ends without a terminating [DONE] sentinel."""


class CallIdMappingError(ConformanceError):
    """Raised when parallel tool results have duplicate, missing, or unknown call IDs."""


@dataclass(frozen=True)
class ToolCallSpec:
    """Canonical expected tool call for wire generation and conformance verification."""

    index: int
    call_id: str
    name: str
    arguments: dict[str, Any]
    choice_index: int = 0


@dataclass(frozen=True)
class ReassembledToolCall:
    """Validated tool call reassembled from incremental SSE delta chunks."""

    index: int
    call_id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any]
    choice_index: int = 0


@dataclass(frozen=True)
class ToolResultMessage:
    """Tool execution reply keyed explicitly by tool_call_id."""

    tool_call_id: str
    content: str


@dataclass(frozen=True)
class PairedToolResult:
    """Canonical pairing between an issued tool call and its matching tool result."""

    call: ReassembledToolCall
    result: ToolResultMessage
    result_arrival_index: int


def _reject_non_finite(token: str) -> Any:
    raise NonFiniteJsonError(f"non-finite JSON constant rejected: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise NonFiniteJsonError(f"non-finite JSON float rejected: {token}")
    return value


def _validate_max_depth(max_depth: int) -> int:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or not 0 <= max_depth <= MAX_JSON_DEPTH:
        raise ValueError(f"max_depth must be an integer between 0 and {MAX_JSON_DEPTH}")
    return max_depth


def validate_json_depth(text: str, max_depth: int = DEFAULT_MAX_JSON_DEPTH) -> int:
    """Iteratively validate string-aware JSON nesting depth without relying on RecursionError."""
    if not isinstance(text, str):
        raise JsonSyntaxError("JSON input must be a string")
    _validate_max_depth(max_depth)

    stack: list[str] = []
    max_seen = 0
    in_string = False
    escaped = False

    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            elif ord(ch) < 0x20:
                raise JsonSyntaxError("unescaped control character inside JSON string")
            continue

        if ch == '"':
            in_string = True
        elif ch in ("{", "["):
            stack.append("}" if ch == "{" else "]")
            depth = len(stack)
            if depth > max_depth:
                raise JsonDepthError(f"JSON nesting depth {depth} exceeds max_depth={max_depth}")
            max_seen = max(max_seen, depth)
        elif ch in ("}", "]"):
            if not stack or stack[-1] != ch:
                raise JsonSyntaxError(f"mismatched JSON closing delimiter {ch!r}")
            stack.pop()

    if in_string:
        raise JsonSyntaxError("unterminated JSON string literal")
    if stack:
        raise JsonSyntaxError(f"unclosed JSON container expecting {stack[-1]!r}")
    return max_seen


def parse_strict_json(text: str, max_depth: int = DEFAULT_MAX_JSON_DEPTH) -> Any:
    """Parse JSON strictly with iterative depth bounds and non-finite float rejection."""
    validate_json_depth(text, max_depth=max_depth)
    try:
        return json.loads(text, parse_constant=_reject_non_finite, parse_float=_parse_finite_float)
    except json.JSONDecodeError as exc:
        raise JsonSyntaxError(f"invalid JSON syntax: {exc}") from exc


def _strict_json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values iteratively with strict Python type equality (1 != True)."""
    work: list[tuple[Any, Any]] = [(left, right)]
    while work:
        a, b = work.pop()
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            if a.keys() != b.keys():
                return False
            work.extend((a[k], b[k]) for k in a)
        elif isinstance(a, list):
            if len(a) != len(b):
                return False
            work.extend(zip(a, b))
        elif a != b:
            return False
    return True


def _split_string_at(text: str, offsets: Sequence[int]) -> list[str]:
    if not text:
        return [""]
    cuts = sorted({offset for offset in offsets if 0 < offset < len(text)})
    parts: list[str] = []
    start = 0
    for cut in cuts:
        parts.append(text[start:cut])
        start = cut
    parts.append(text[start:])
    return parts


def _chunk_string(text: str, step: int) -> list[str]:
    if not text:
        return [""]
    return [text] if step <= 0 else [text[i : i + step] for i in range(0, len(text), step)]


def _sse_event(payload: dict[str, Any], *, ensure_ascii: bool = False, line_ending: str = "\n") -> bytes:
    raw = json.dumps(payload, ensure_ascii=ensure_ascii, allow_nan=False, separators=(",", ":"))
    eol = line_ending.encode("ascii")
    return b"data: " + raw.encode("utf-8") + eol + eol


def encode_sse_tool_call_chunks(
    calls: Sequence[ToolCallSpec],
    *,
    name_split_offsets: Sequence[int] = (),
    arg_split_offsets: Sequence[int] = (),
    interleave_delta_step: int = 0,
    ensure_ascii: bool = False,
    line_ending: str = "\n",
) -> bytes:
    """Encode tool calls into chat-completions SSE bytes with controlled delta and EOL framing."""
    if line_ending not in VALID_LINE_ENDINGS:
        raise ValueError(f"unsupported SSE line_ending: {line_ending!r}")

    per_call_deltas: list[tuple[int, list[dict[str, Any]]]] = []
    choice_indices: list[int] = []
    for spec in calls:
        if spec.choice_index not in choice_indices:
            choice_indices.append(spec.choice_index)
        raw_args = json.dumps(spec.arguments, ensure_ascii=ensure_ascii, allow_nan=False, separators=(",", ":"))
        if interleave_delta_step > 0:
            name_parts = _chunk_string(spec.name, interleave_delta_step)
            arg_parts = _chunk_string(raw_args, interleave_delta_step)
        else:
            name_parts = _split_string_at(spec.name, name_split_offsets)
            arg_parts = _split_string_at(raw_args, arg_split_offsets)

        deltas: list[dict[str, Any]] = []
        for idx, name_piece in enumerate(name_parts):
            entry: dict[str, Any] = {"index": spec.index, "function": {"name": name_piece}}
            if idx == 0:
                entry["id"] = spec.call_id
                entry["type"] = "function"
            deltas.append(entry)
        deltas.extend({"index": spec.index, "function": {"arguments": piece}} for piece in arg_parts)
        per_call_deltas.append((spec.choice_index, deltas))

    frames: list[bytes] = []
    if interleave_delta_step > 0:
        max_len = max((len(seq) for _, seq in per_call_deltas), default=0)
        for step in range(max_len):
            for choice_idx, seq in per_call_deltas:
                if step < len(seq):
                    payload = {"choices": [{"index": choice_idx, "delta": {"tool_calls": [seq[step]]}}]}
                    frames.append(_sse_event(payload, ensure_ascii=ensure_ascii, line_ending=line_ending))
    else:
        for choice_idx, seq in per_call_deltas:
            for item in seq:
                payload = {"choices": [{"index": choice_idx, "delta": {"tool_calls": [item]}}]}
                frames.append(_sse_event(payload, ensure_ascii=ensure_ascii, line_ending=line_ending))

    finish_choices = [{"index": ci, "delta": {}, "finish_reason": "tool_calls"} for ci in (choice_indices or [0])]
    frames.append(_sse_event({"choices": finish_choices}, ensure_ascii=ensure_ascii, line_ending=line_ending))
    eol = line_ending.encode("ascii")
    frames.append(b"data: [DONE]" + eol + eol)
    return b"".join(frames)


@dataclass
class _CallAccumulator:
    choice_index: int
    index: int
    call_id: str | None = None
    name_parts: list[str] = field(default_factory=list)
    arg_parts: list[str] = field(default_factory=list)


def _valid_non_neg_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConformanceError(f"invalid {label}: {value!r}")
    return value


def _consume_tool_call_delta(
    accumulators: dict[tuple[int, int], _CallAccumulator],
    choice_index: int,
    item: Any,
) -> None:
    if not isinstance(item, dict):
        raise ConformanceError("tool_calls delta entry must be a JSON object")
    idx = _valid_non_neg_int(item.get("index"), "tool_call index")
    key = (choice_index, idx)
    acc = accumulators.get(key)
    if acc is None:
        acc = _CallAccumulator(choice_index=choice_index, index=idx)
        accumulators[key] = acc

    call_type = item.get("type")
    if call_type is not None and call_type != "function":
        raise ConformanceError(f"unsupported tool_call type: {call_type!r}")

    call_id = item.get("id")
    if call_id is not None:
        if not isinstance(call_id, str) or not call_id.strip():
            raise ConformanceError("tool_call id must be a non-empty string")
        if acc.call_id is not None and acc.call_id != call_id:
            raise ConformanceError(f"conflicting tool_call id for choice {choice_index} index {idx}: {call_id!r}")
        acc.call_id = call_id

    fn = item.get("function")
    if fn is not None:
        if not isinstance(fn, dict):
            raise ConformanceError("tool_call function field must be an object")
        name = fn.get("name")
        if name is not None:
            if not isinstance(name, str):
                raise ConformanceError("tool_call function.name delta must be a string")
            acc.name_parts.append(name)
        args = fn.get("arguments")
        if args is not None:
            if not isinstance(args, str):
                raise ConformanceError("tool_call function.arguments delta must be a string")
            acc.arg_parts.append(args)


def _consume_sse_event_payload(
    payload: str,
    accumulators: dict[tuple[int, int], _CallAccumulator],
    *,
    max_depth: int,
) -> bool:
    if payload == "[DONE]":
        return True
    doc = parse_strict_json(payload, max_depth=max_depth)
    if not isinstance(doc, dict):
        raise ConformanceError("SSE event payload must be a JSON object")
    choices = doc.get("choices")
    if choices is None:
        return False
    if not isinstance(choices, list):
        raise ConformanceError("SSE event choices must be a list")
    for choice in choices:
        if not isinstance(choice, dict):
            raise ConformanceError("SSE choice entry must be an object")
        choice_idx = _valid_non_neg_int(choice.get("index"), "choice index")
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        tool_calls = delta.get("tool_calls")
        if tool_calls is None:
            continue
        if not isinstance(tool_calls, list):
            raise ConformanceError("delta.tool_calls must be a list")
        for item in tool_calls:
            _consume_tool_call_delta(accumulators, choice_idx, item)
    return False


def _finalize_accumulators(
    accumulators: dict[tuple[int, int], _CallAccumulator],
    *,
    max_depth: int,
) -> dict[int, list[ReassembledToolCall]]:
    by_choice: dict[int, list[ReassembledToolCall]] = {}
    seen_ids_by_choice: dict[int, set[str]] = {}
    for choice_idx, idx in sorted(accumulators):
        acc = accumulators[(choice_idx, idx)]
        if not acc.call_id:
            raise ConformanceError(f"tool_call at choice {choice_idx} index {idx} is missing an id")
        choice_seen = seen_ids_by_choice.setdefault(choice_idx, set())
        if acc.call_id in choice_seen:
            raise ConformanceError(f"duplicate tool_call id in choice {choice_idx}: {acc.call_id!r}")
        choice_seen.add(acc.call_id)
        name = "".join(acc.name_parts)
        if not name:
            raise ConformanceError(f"tool_call at choice {choice_idx} index {idx} has an empty function name")
        raw_args = "".join(acc.arg_parts)
        parsed = parse_strict_json(raw_args, max_depth=max_depth)
        if not isinstance(parsed, dict):
            raise ConformanceError(f"tool_call arguments for {acc.call_id!r} must decode to a JSON object")
        call = ReassembledToolCall(idx, acc.call_id, name, raw_args, parsed, choice_idx)
        by_choice.setdefault(choice_idx, []).append(call)
    return by_choice


def reassemble_sse_tool_calls_by_choice(
    byte_chunks: Sequence[bytes],
    *,
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
) -> dict[int, list[ReassembledToolCall]]:
    """Reassemble CR, LF, and CRLF SSE byte chunks into tool calls isolated per completion choice."""
    _validate_max_depth(max_depth)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    line_chars: list[str] = []
    pending_cr = False
    data_lines: list[str] = []
    seen_done = False
    accumulators: dict[tuple[int, int], _CallAccumulator] = {}

    def flush_event() -> bool:
        if not data_lines:
            return False
        payload = "\n".join(data_lines)
        data_lines.clear()
        return _consume_sse_event_payload(payload, accumulators, max_depth=max_depth)

    def handle_line(line: str) -> bool:
        if line == "":
            return flush_event()
        if line.startswith("data:"):
            data_lines.append(line[5:].removeprefix(" "))
        return False

    def feed_text(text: str) -> None:
        nonlocal pending_cr, seen_done
        for ch in text:
            if seen_done:
                return
            if pending_cr:
                pending_cr = False
                if ch == "\n":
                    continue
            if ch in ("\r", "\n"):
                if handle_line("".join(line_chars)):
                    seen_done = True
                    line_chars.clear()
                    return
                line_chars.clear()
                pending_cr = ch == "\r"
            else:
                line_chars.append(ch)

    try:
        for chunk in byte_chunks:
            if not isinstance(chunk, (bytes, bytearray)):
                raise ConformanceError("stream chunk must be bytes")
            if seen_done:
                break
            feed_text(decoder.decode(bytes(chunk), final=False))
        if not seen_done:
            feed_text(decoder.decode(b"", final=True))
            if not seen_done and line_chars:
                seen_done = handle_line("".join(line_chars))
                line_chars.clear()
            if not seen_done and flush_event():
                seen_done = True
    except UnicodeDecodeError as exc:
        raise ConformanceError(f"invalid UTF-8 in SSE byte stream: {exc}") from exc

    if not seen_done:
        raise IncompleteStreamError("SSE stream terminated without data: [DONE]")
    return _finalize_accumulators(accumulators, max_depth=max_depth)


def reassemble_sse_tool_calls(
    byte_chunks: Sequence[bytes],
    *,
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
    choice_index: int = 0,
) -> list[ReassembledToolCall]:
    """Reassemble single-choice SSE tool calls and reject fragments from other completion choices."""
    by_choice = reassemble_sse_tool_calls_by_choice(byte_chunks, max_depth=max_depth)
    other_choices = [ci for ci in by_choice if ci != choice_index]
    if other_choices:
        raise ConformanceError(f"unexpected completion choice(s) {other_choices} (expected {choice_index})")
    return by_choice.get(choice_index, [])


def _assert_matches_specs(
    got: Sequence[ReassembledToolCall],
    expected: Sequence[ToolCallSpec],
    *,
    ensure_ascii: bool = False,
) -> None:
    if len(got) != len(expected):
        raise ConformanceError(f"expected {len(expected)} tool calls, got {len(got)}")
    for actual, spec in zip(got, expected):
        expected_raw = json.dumps(spec.arguments, ensure_ascii=ensure_ascii, allow_nan=False, separators=(",", ":"))
        got_id = (actual.choice_index, actual.index, actual.call_id, actual.name)
        exp_id = (spec.choice_index, spec.index, spec.call_id, spec.name)
        if got_id != exp_id:
            raise ConformanceError(f"tool call identity mismatch at index {spec.index}: {actual!r} != {spec!r}")
        if actual.raw_arguments != expected_raw or not _strict_json_equal(actual.arguments, spec.arguments):
            raise ConformanceError(f"tool call arguments mismatch at index {spec.index}: {actual.raw_arguments!r}")


def verify_all_byte_splits(
    calls: Sequence[ToolCallSpec],
    *,
    max_depth: int = DEFAULT_MAX_JSON_DEPTH,
) -> dict[str, int]:
    """Exhaustively split LF, CRLF, and bare-CR SSE wires and field deltas at every single offset."""
    _validate_max_depth(max_depth)
    wire_offsets_checked = 0
    field_offsets_checked = 0

    for line_ending in VALID_LINE_ENDINGS:
        for ensure_ascii in (False, True):
            wire = encode_sse_tool_call_chunks(calls, ensure_ascii=ensure_ascii, line_ending=line_ending)
            for offset in range(1, len(wire)):
                got = reassemble_sse_tool_calls([wire[:offset], wire[offset:]], max_depth=max_depth)
                _assert_matches_specs(got, calls, ensure_ascii=ensure_ascii)
                wire_offsets_checked += 1
            got_single = reassemble_sse_tool_calls([wire[i : i + 1] for i in range(len(wire))], max_depth=max_depth)
            _assert_matches_specs(got_single, calls, ensure_ascii=ensure_ascii)
            wire_offsets_checked += 1

    for spec in calls:
        raw_args = json.dumps(spec.arguments, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        for offset in range(1, len(spec.name)):
            wire = encode_sse_tool_call_chunks([spec], name_split_offsets=(offset,))
            _assert_matches_specs(reassemble_sse_tool_calls([wire], max_depth=max_depth), [spec])
            field_offsets_checked += 1
        for offset in range(1, len(raw_args)):
            wire = encode_sse_tool_call_chunks([spec], arg_split_offsets=(offset,))
            _assert_matches_specs(reassemble_sse_tool_calls([wire], max_depth=max_depth), [spec])
            field_offsets_checked += 1

    return {"wire_offsets_checked": wire_offsets_checked, "field_offsets_checked": field_offsets_checked, "failures": 0}


def map_parallel_tool_results(
    calls: Sequence[ReassembledToolCall],
    results: Sequence[ToolResultMessage],
) -> list[PairedToolResult]:
    """Map out-of-order parallel tool results strictly by tool_call_id within one choice."""
    expected_ids: dict[str, ReassembledToolCall] = {}
    choice_scope: int | None = None
    for call in calls:
        if choice_scope is None:
            choice_scope = call.choice_index
        elif call.choice_index != choice_scope:
            raise CallIdMappingError("cannot map parallel tool results across multiple completion choices")
        if not isinstance(call.call_id, str) or not call.call_id.strip():
            raise CallIdMappingError("assistant tool call has an empty call_id")
        if call.call_id in expected_ids:
            raise CallIdMappingError(f"duplicate assistant call_id: {call.call_id!r}")
        expected_ids[call.call_id] = call

    arrived: dict[str, tuple[int, ToolResultMessage]] = {}
    for arrival_idx, result in enumerate(results):
        cid = result.tool_call_id
        if not isinstance(cid, str) or not cid.strip():
            raise CallIdMappingError("tool result message has an empty tool_call_id")
        if cid not in expected_ids:
            raise CallIdMappingError(f"unknown tool_call_id in tool result: {cid!r}")
        if cid in arrived:
            raise CallIdMappingError(f"duplicate tool result for tool_call_id: {cid!r}")
        arrived[cid] = (arrival_idx, result)

    missing = [cid for cid in expected_ids if cid not in arrived]
    if missing:
        raise CallIdMappingError(f"missing tool results for call_id(s): {missing!r}")

    ordered_calls = sorted(calls, key=lambda c: c.index)
    return [
        PairedToolResult(call=call, result=arrived[call.call_id][1], result_arrival_index=arrived[call.call_id][0])
        for call in ordered_calls
    ]


def run_builtin_conformance(*, max_depth: int = DEFAULT_MAX_JSON_DEPTH) -> dict[str, Any]:
    """Run the built-in streamed tool-call and parallel call-ID conformance battery."""
    _validate_max_depth(max_depth)
    specs = [
        ToolCallSpec(
            index=0,
            call_id="call_patch_utf8",
            name="apply_workspace_patch",
            arguments={
                "path": "src/café_🚀_模块.zig",
                "snippet": 'return "escaped \\"quote\\" and \\\\ slash";',
                "nested": {"levels": [1, {"ok": True, "label": "日本語✨"}]},
            },
        ),
        ToolCallSpec(
            index=1,
            call_id="call_verify_parallel",
            name="run_targeted_tests",
            arguments={"filter": "agent_loop", "env": {"tags": ["a{b}", "c[d]"]}},
        ),
    ]
    split_report = verify_all_byte_splits(specs, max_depth=max_depth)
    wire = encode_sse_tool_call_chunks(specs, interleave_delta_step=1, line_ending="\r")
    calls = reassemble_sse_tool_calls([wire[i : i + 1] for i in range(len(wire))], max_depth=max_depth)
    reverse_results = [
        ToolResultMessage(tool_call_id="call_verify_parallel", content="tests ok"),
        ToolResultMessage(tool_call_id="call_patch_utf8", content="patch ok"),
    ]
    paired = map_parallel_tool_results(calls, reverse_results)
    assert [p.call.call_id for p in paired] == ["call_patch_utf8", "call_verify_parallel"]
    assert [p.result.content for p in paired] == ["patch ok", "tests ok"]
    return {"ok": True, "max_depth": max_depth, "parallel_calls_verified": len(paired), **split_report}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning a JSON summary of streamed tool-call conformance checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_JSON_DEPTH)
    args = parser.parse_args(argv)
    try:
        summary = run_builtin_conformance(max_depth=args.max_depth)
    except (ConformanceError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, allow_nan=False))
        return 1
    print(json.dumps(summary, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
