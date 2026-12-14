"""CLI errors retain public labels and nonzero exits without exposing operator input."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from ek_fixture import BASH, complete_campaign, ek_cells, hermetic_env, write_run

ROOT = Path(__file__).resolve().parents[2]
MARK = "cli-private.example-sk-dummy"


class CliPrivacy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix=MARK)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rows, manifest = complete_campaign()
        write_run(self.root, rows, manifest)
        self.reference = self.root / "reference.jsonl"
        self.reference.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def invoke(self, script, *args, env=None):
        if script.endswith(".sh") and not BASH:
            self.skipTest("ek_matrix.sh needs a POSIX bash (Git Bash on Windows); none found")
        command = [BASH] if script.endswith(".sh") else [sys.executable, "-B"]
        return subprocess.run([*command, (ROOT / "tools" / "boxq" / script).as_posix(), *map(str, args)],
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)

    def safe(self, result, code, label):
        self.assertEqual(result.returncode, code)
        console = result.stdout + result.stderr
        for private in (str(self.root), str(ROOT), MARK, "Traceback", "unbound variable"):
            self.assertNotIn(private, console)
        self.assertIn(label, console)

    def test_shell_binary_preflight(self):
        smi = self.root / "nvidia-smi"
        smi.write_text("#!/bin/sh\nexit 0\n")
        smi.chmod(0o755)
        env = hermetic_env(self.root)
        binary = self.root / "server"
        for exists in (False, True):
            if exists:
                binary.write_text("nonexecutable fixture")
            with self.subTest(exists=exists):
                self.safe(self.invoke("ek_matrix.sh", "--model", self.root, "--out", self.root,
                                      "--bin", binary, env=env), 2, "server binary unavailable")

    def test_shell_unknown_argument(self):
        self.safe(self.invoke("ek_matrix.sh", "--" + MARK), 2, "unknown argument")

    def test_shell_missing_operands(self):
        for option in ("--model", "--out", "--bin", "--batches", "--contexts", "--prompts",
                       "--reference", "--drafter", "--long", "--cap-gib"):
            with self.subTest(option=option):
                self.safe(self.invoke("ek_matrix.sh", option), 2, "option requires a value")

    def test_parser_reference_errors(self):
        for content in (None, "{\"" + MARK):
            ref = self.root / "missing-reference.jsonl"
            if content is not None:
                ref.write_text(content)
            with self.subTest(content=content):
                self.safe(self.invoke("ek_parse.py", self.root, "--reference", ref), 1, "summary input/output")

    def test_parser_summary_output_error(self):
        self.safe(self.invoke("ek_parse.py", self.root, "--reference", self.reference,
                              "--output", self.root), 1, "summary input/output")

    def test_client_prompt_input_errors(self):
        prompt = self.root / "missing-prompts.json"
        for content in (None, "{\"" + MARK, json.dumps({"schema": 1, "prompts": {
                MARK: {"ids": [1], "sha256": "wrong"}}})):
            if content is not None:
                prompt.write_text(content)
            with self.subTest(content=content):
                self.safe(self.invoke("ek_cells.py", "gate", "--base", "http://127.0.0.1:1",
                                      "--prompts", prompt, "--out", self.root / "output"), 1, "cell input/output")

    def test_client_pin_error(self):
        self.safe(self.invoke("ek_cells.py", "pin", "--base", "http://127.0.0.1:1", "--contexts", MARK,
                              "--out", self.root / "prompts.json"), 1, "cell input/output")

    def test_client_pin_and_row_output_errors(self):
        for mode in ("pin", "gate"):
            with self.subTest(mode=mode), mock.patch.object(ek_cells.ek_prompts, "pin", return_value={}), \
                    mock.patch.object(ek_cells.ek_prompts, "load", return_value={}), \
                    mock.patch.object(ek_cells, "gate_cell", return_value=[{}]):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = ek_cells.main([mode, "--base", "http://127.0.0.1:1", "--out", str(self.root)])
                self.safe(subprocess.CompletedProcess([], code, out.getvalue(), err.getvalue()),
                          1, "cell input/output")

    def test_python_argument_errors(self):
        for script in ("ek_parse.py", "ek_cells.py"):
            with self.subTest(script=script):
                self.safe(self.invoke(script, "--" + MARK), 2, "command arguments")

    def test_valid_cli_controls(self):
        result = self.invoke("ek_parse.py", self.root, "--reference", self.reference, "--scope", "exact")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads((self.root / "summary.json").read_text())["exact_passed"])

    def test_valid_shell_plan(self):
        result = self.invoke("ek_matrix.sh", "--model", self.root, "--out", self.root, "--plan")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CELL batched gate", result.stdout)
        self.assertNotIn(str(self.root), result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
