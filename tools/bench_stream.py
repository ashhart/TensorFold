"""Read one streamed reply: content, reasoning and tool-call events per choice, timed on the client's clock.

Boundaries are seconds after the request was sent, and only for a reply that reached ``[DONE]``:
``headers_s`` (status and headers returned), ``first_payload_s`` (the first non-empty body line; the clock reads
lines, so this bounds the first byte from above), ``first_content_s``, ``first_reasoning_s``, ``first_tool_s``
(tool name or argument text), ``first_output_s`` (the earliest of those) and ``last_output_s`` (the last event that
carried output; a later usage-only chunk is not output). Every event of one line shares one clock reading, taken
when the line has been read and parsed (for the first line, before parsing).
``completion`` classifies how the reply ended: ``error``, ``cancelled``, ``incomplete`` (closed before ``[DONE]``),
``no_output`` (usage only), ``truncated`` (a choice finished with ``length``), ``finished`` (every choice has a
finish reason) or ``unfinished``. ``complete`` stays as strict as before: ``[DONE]`` seen and no error.
"""
import json
import time

from bench_evidence import Evidence

KINDS = ("content", "reasoning", "tool")
BOUNDARIES = ("headers_s", "first_payload_s", *(f"first_{k}_s" for k in KINDS), "first_output_s", "last_output_s")
EMPTY = {**dict.fromkeys(BOUNDARIES), "completion": "error", "finish_reasons": None, "choices": None}


def _reject_nonfinite(token: str):
    raise ValueError(f"nonfinite JSON constant: {token}")


def _loads_strict(raw: str):
    return json.loads(raw, parse_constant=_reject_nonfinite)


def _optional_dict(value, label: str) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"invalid_{label}_chunk")
    return value


class Collector:
    """One reply's events; ``read`` takes the response's lines and stops at ``[DONE]``, an error or a cancel."""

    def __init__(self, sent: float, *, json_decoder=_loads_strict):
        self.clock = time.perf_counter
        self.json_decoder = json_decoder
        self.sent, self.headers, self.payload = sent, None, None
        self.first = dict.fromkeys(KINDS)
        self.pieces: list[tuple[float, int]] = []    # (arrival, characters) of each text or reasoning piece
        self.outputs: list[tuple[float, int]] = []   # (arrival, choice index) of each choice delta with output
        self.text: list[str] = []
        self.evidence = Evidence()
        self.usage, self.runtime, self.speculative, self.finish = {}, {}, {}, {}
        self.end = self.error = None

    def read(self, lines, cancel=None) -> None:
        self.headers = self.clock()
        for raw in lines:
            if cancel is not None and cancel.is_set():
                self.end = "cancelled"
                return
            line = raw.decode().strip()
            if not line:
                continue
            now = None
            if self.payload is None:
                now = self.payload = self.clock()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                self.end = "done"
                return
            chunk = self.json_decoder(payload)
            if not isinstance(chunk, dict):
                raise ValueError("invalid_chunk")
            if chunk.get("error") is not None:
                self.end, self.error = "error", chunk["error"]
                return
            usage = _optional_dict(chunk.get("usage"), "usage")
            if usage:
                self.usage = usage
            runtime = chunk.get("tensorfold")
            if isinstance(runtime, dict):
                if runtime:
                    self.runtime = runtime
            elif runtime is not None:
                self.runtime = {}
            speculative = _optional_dict(chunk.get("speculative"), "speculative")
            if speculative:
                self.speculative = speculative
            choices = chunk.get("choices")
            if choices is None:
                choices = []
            elif not isinstance(choices, list):
                raise ValueError("invalid_choices_chunk")
            for choice in choices:
                if not isinstance(choice, dict):
                    raise ValueError("invalid_choice_chunk")
                delta = _optional_dict(choice.get("delta"), "delta") or {}
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None and not isinstance(finish_reason, str):
                    raise ValueError("invalid_finish_reason")
                kinds = self.evidence.add(choice)
                index = choice.get("index", 0)
                self.finish[index] = finish_reason or self.finish.get(index)
                if not kinds:
                    continue
                now = now if now is not None else self.clock()
                for kind in kinds:
                    self.first[kind] = self.first[kind] if self.first[kind] is not None else now
                self.outputs.append((now, index))
                content = choice.get("text") or delta.get("content") or ""
                piece = content or delta.get("reasoning_content") or ""
                if piece:
                    self.pieces.append((now, len(piece)))
                    self.text.append(content)

    def completion(self) -> str:
        if self.end in ("error", "cancelled"):
            return self.end
        if self.end is None:
            return "incomplete"
        if not self.outputs:
            return "no_output"
        reasons = list(self.finish.values())
        if "length" in reasons:
            return "truncated"
        return "finished" if all(reasons) else "unfinished"

    def receipt(self) -> dict:
        """Boundaries, completion class and finish reasons; ``output_times`` only for a one-choice reply."""
        done = self.end == "done"
        times = [t for t, _ in self.outputs]
        at = {"headers_s": self.headers, "first_payload_s": self.payload,
              **{f"first_{k}_s": self.first[k] for k in KINDS},
              "first_output_s": times[0] if times else None, "last_output_s": times[-1] if times else None}
        return {**{k: v - self.sent if done and v is not None else None for k, v in at.items()},
                "completion": self.completion(), "choices": len(self.finish), "speculative": self.speculative,
                "finish_reasons": [self.finish[i] for i in sorted(self.finish)],
                "output_times": times if len({i for _, i in self.outputs}) <= 1 else None}


def overhead(chunks: int = 4000, delta: dict | None = None) -> float:
    """The collector's own cost in microseconds a chunk, reading a synthetic one-delta-a-line stream from memory."""
    if type(chunks) is not int or chunks <= 0:
        raise ValueError("chunks must be a positive integer")
    if delta is not None and not isinstance(delta, dict):
        raise ValueError("delta must be a dict or None")
    body = json.dumps({"choices": [{"index": 0, "delta": delta or {"content": " token"}}]}, allow_nan=False).encode()
    lines = [b"data: " + body + b"\n", b"\n"] * chunks + [b"data: [DONE]\n"]
    start = time.perf_counter()
    reply = Collector(start)
    reply.read(lines)
    reply.evidence.finish({}, {}, True)
    return (time.perf_counter() - start) * 1e6 / chunks
