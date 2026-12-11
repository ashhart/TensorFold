"""Persist only typed errors and approved runtime facts, never arbitrary native diagnostic strings."""
import argparse
import errno
import os
import re
import select

WIRE_MODEL = "ek"
PROFILE = re.compile(r"\[round-profile\] n=\d+ rows=\d+ offers=\d+ kept=\d+ held=[\d.]+ fwd=[\d.]+ "
                     r"keep=[\d.]+ absorb=[\d.]+ hold=[\d.]+")
ADMISSION = ("fixed --parallel exceeds the CUDA memory budget", "not enough memory for the requested parallelism",
             "CUDA memory admission refused", "error: Qwen4PathDoesNotFit")
DRAFTERS = ("MTP + copies", "DFlash2 + copies", "MTP + DFlash2 + copies", "MTP + DFlash2",
            "DFlash2", "MTP", "copies only", "none", "off")


def diagnostic(exc, label):
    kind = type(exc).__name__
    code = errno.errorcode.get(getattr(exc, "errno", None))
    return f"{kind}{'(' + code + ')' if code else ''}: {label}"


class PublicArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, diagnostic(ValueError(), "command arguments") + "\n")


def native_facts(line):
    if not line.strip():
        return ""
    facts = [m.group() for m in PROFILE.finditer(line)]
    facts += [message for message in ADMISSION if message in line]
    if "MTP drafting is off" in line:
        facts.append("Qwen4: MTP drafting is off; copied drafts remain")
    if "decoding this resumed reply without drafts" in line:
        facts.append("decoding this resumed reply without drafts")
    shown = re.search(r"drafts: ([^;\n\r]+)", line)
    if shown:
        drafter = re.sub(r" \([^;\n\r]*\)", "", shown.group(1).strip())
        drafter = re.sub(r", draft KV \d+ bytes, (?:bf16|f16|f32), per (?:stream at maximum context|stream|rank)$",
                         "", drafter)
        facts.append(f"serving ek (drafts: {drafter if drafter in DRAFTERS else 'unknown'};)")
    if re.search(r"decode graph \S+ captured", line):
        facts.append("decode graph runtime captured")
    facts += [m.group() for m in re.finditer(r"graphs: \d+ calls, \d+ captured", line)]
    memory = re.fullmatch(r"\s*(\d+(?:\.\d+)+),\s*(\d+) MiB\s*", line)
    if memory:
        facts.append(f"driver {memory[1]}, memory {memory[2]} MiB")
    return "\n".join(facts or ["native output omitted"]) + "\n"


class NativeLog:
    def __init__(self, pipe, path, append=False):
        self.pipe, self.path = pipe, path
        self.pending, self.discarding, self.closed = b"", False, False
        if not append:
            path.write_bytes(b"")

    def drain(self, final=False):
        if self.closed:
            return
        with self.path.open("ab") as stream:
            while select.select([self.pipe], [], [], 0)[0]:
                data = os.read(self.pipe.fileno(), 8192)
                if not data:
                    final = True
                    break
                for chunk in data.splitlines(keepends=True):
                    self.pending += chunk
                    if len(self.pending) > 8192:
                        self.pending, self.discarding = b"", True
                    if chunk.endswith(b"\n"):
                        text = "" if self.discarding else self.pending.decode(errors="replace").rstrip("\r\n")
                        stream.write(native_facts(text).encode())
                        self.pending, self.discarding = b"", False
            if final:
                if self.pending or self.discarding:
                    text = "" if self.discarding else self.pending.decode(errors="replace")
                    stream.write(native_facts(text).encode())
                self.pipe.close()
                self.closed = True
