"""Enforce authenticated, loopback-published container serve examples in docs/evaluating.md."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE_BLOCK = re.compile(r"```(?:sh|bash)?\n(.*?)```", re.S)


def docker_serve_commands(markdown_text):
    """Extract logical `docker run ... serve ...` commands from fenced shell blocks."""
    commands = []
    for block in CODE_BLOCK.findall(markdown_text):
        joined = re.sub(r"\\\n\s*", " ", block)
        for line in joined.splitlines():
            stripped = line.strip()
            if stripped.startswith("docker run ") and " serve " in stripped:
                commands.append(stripped)
    return commands


class ContainerDocsSecurityTests(unittest.TestCase):
    def test_evaluating_docker_serve_examples_require_api_key_and_loopback_publish(self):
        text = (ROOT / "docs/evaluating.md").read_text()
        cmds = docker_serve_commands(text)
        self.assertTrue(cmds, "expected at least one docker run ... serve example in docs/evaluating.md")
        for cmd in cmds:
            has_key = any(flag in cmd for flag in ("--api-key-file", "--api-key", "TENSORFOLD_API_KEY"))
            self.assertTrue(has_key, f"container serve example missing API key: {cmd}")
            for port_arg in re.findall(r"(?:-p|--publish)(?:\s+|=)(\S+)", cmd):
                self.assertTrue(
                    port_arg.startswith("127.0.0.1:") or port_arg.startswith("[::1]:"),
                    f"container serve example publishes non-loopback port {port_arg!r}: {cmd}",
                )


if __name__ == "__main__":
    unittest.main()
