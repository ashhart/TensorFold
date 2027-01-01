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

    def test_dockerfile_pins_every_external_from_by_sha256_digest(self):
        digest_re = re.compile(r"@sha256:[0-9a-f]{64}$")
        stages = set()
        found = 0
        for line_no, raw in enumerate((ROOT / "Dockerfile").read_text().splitlines(), 1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if parts[0].upper() != "FROM":
                continue
            found += 1
            tokens = [tok for tok in parts[1:] if not tok.startswith("--")]
            image = tokens[0]
            if image not in stages and image != "scratch":  # reserved: the empty image, nothing to pull
                self.assertRegex(image, digest_re, f"Dockerfile:{line_no} unpinned FROM {image}")
            if len(tokens) >= 3 and tokens[1].upper() == "AS":
                stages.add(tokens[2])
        self.assertGreaterEqual(found, 2)


if __name__ == "__main__":
    unittest.main()
