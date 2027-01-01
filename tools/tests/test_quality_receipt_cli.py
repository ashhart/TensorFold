"""Quality receipt pinning and command line: pack digests, launched and running arms, labels without paths."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quality_receipt_fixture import PROVENANCE, Model, serve, write_launcher  # noqa: E402
sys.path.insert(0, str(HERE.parent / "quality_receipt"))
import qr_collect  # noqa: E402
import qr_pack  # noqa: E402
from qr_receipt import QualityError  # noqa: E402

spec = importlib.util.spec_from_file_location("qr_main", HERE.parent / "quality_receipt" / "__main__.py")
qr_main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qr_main)
SMALL = ["--tokens", "8", "--needle-tokens", "6", "--needle-lengths", "700"]
IDS = ["--head", PROVENANCE["head"], "--device", "stub-0", "--checkpoint", "toy@0001"]


class Cli(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def main(self, *argv):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = qr_main.main([str(a) for a in argv])
        return code, err.getvalue()

    def test_pin_fits_needles_and_load_checks_digests(self):
        httpd, url, seen = serve(Model())
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        server = qr_collect.Server(url)
        doc = qr_pack.pin(lambda m, t: server.tokenize(m, t, {"enable_thinking": False}), 8, 6, (700, 1500), 0.4)
        kinds = [i["kind"] for i in doc["items"]]
        self.assertEqual((kinds.count("domain"), kinds.count("tool"), kinds.count("needle")), (16, 4, 2))
        for item in (i for i in doc["items"] if i["kind"] == "needle"):
            target = item["length"] - 6 - 64
            self.assertTrue(0.9 * target <= len(item["ids"]) <= target, (item["length"], len(item["ids"])))
            self.assertEqual(item["answer"], qr_pack.needle(item["length"])[1])
        self.assertTrue(all(b["chat_template_kwargs"] == {"enable_thinking": False} for _, b in seen))
        self.assertEqual(sum("tools" in b for _, b in seen), 4)
        path = self.tmp / "pack.json"
        path.write_text(json.dumps(doc))
        self.assertEqual(qr_pack.load(path)[1], hashlib.sha256(path.read_bytes()).hexdigest())
        doc["items"][3]["ids"][0] += 1
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(QualityError, "does not match its digest"):
            qr_pack.load(path)

    @unittest.skipIf(os.name == "nt", "launches a POSIX shell stand-in for the binary")
    def test_launcher_preserves_paths_and_arguments(self):
        python = self.tmp / "user's python"
        python.symlink_to(sys.executable)
        script = self.tmp / "model's fixture.py"
        script.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
        fake = write_launcher(self.tmp, python=python, script=script)
        args = ["serve", "toy model", "", "user's $HOME", "*"]
        output = subprocess.check_output([fake, *args], text=True, timeout=10)
        self.assertEqual(json.loads(output), args)

    @unittest.skipIf(os.name == "nt", "launches a POSIX shell stand-in for the binary")
    def test_run_launches_each_arm_with_its_own_environment(self):
        fake, out = write_launcher(self.tmp), self.tmp / "out"
        # the shell already holds the opt-in's variable: the reference must not inherit it, or both arms match
        with mock.patch.dict(os.environ, {"QR_TOY_BUMP": "1"}):
            code, err = self.main("run", "--out", out, "--bin", fake, "--model", "toy", "--opt-env", "QR_TOY_BUMP=1",
                                  *IDS, *SMALL, "--max-kl-mean", "0")
        self.assertEqual(code, 1, err)
        rc = json.loads((out / "quality-receipt.json").read_text())
        self.assertEqual(rc["verdict"], "fail")
        sha = hashlib.sha256(fake.read_bytes()).hexdigest()
        self.assertEqual([a["provenance"]["switch"] for a in rc["arms"].values()], ["default", "QR_TOY_BUMP=1"])
        self.assertEqual({a["provenance"]["binary_sha256"] for a in rc["arms"].values()}, {sha})
        self.assertIn("# Quality receipt: fail", (out / "quality-receipt.md").read_text())
        prompt = [(c["measured"], c["eligible"]) for c in rc["checks"] if c.get("path") == "prompt"]
        self.assertEqual(prompt, [(24, 24)] * 4 + [(32, 32)])  # the fills resolved every union on the prompt path
        # the arm files judge again without thresholds: ungated, exit 0
        code, err = self.main("compare", "--pack", out / "pack.json", out / "reference.json", out / "optin.json",
                              "--out", self.tmp / "again")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads((self.tmp / "again" / "quality-receipt.json").read_text())["verdict"], "ungated")

    @unittest.skipIf(os.name == "nt", "launches a POSIX shell stand-in for the binary")
    def test_labels_never_copy_paths(self):
        private = "/srv/qr-private/t.j2"
        model = str(self.tmp / "private" / "toy-model")  # the stand-in serves it under this id
        base = ["run", "--out", self.tmp / "out", "--bin", write_launcher(self.tmp), "--model", model, *IDS, *SMALL]
        for extra in (["--opt-args", f"--chat-template {private}"], ["--opt-env", f"TF_TEMPLATE={private}"],
                      ["--opt-env", "TF_X_API_KEY=k"]):
            with self.subTest(extra=extra):
                code, err = self.main(*base, *extra)
                self.assertEqual(code, 2)
                self.assertIn("--opt-switch is required", err)
        code, err = self.main(*base, "--opt-args", f"--chat-template {private}", "--opt-switch", f"template={private}")
        self.assertEqual(code, 2)
        self.assertIn("provenance switch", err)
        code, err = self.main(*base, "--opt-args", f"--chat-template {private}", "--opt-switch", "chat-template-b")
        self.assertEqual(code, 0, err)
        rc = json.loads((self.tmp / "out" / "quality-receipt.json").read_text())
        self.assertEqual(rc["arms"]["optin"]["served_model_sha256"], hashlib.sha256(model.encode()).hexdigest())
        for path in [*self.tmp.glob("out/*.json"), *self.tmp.glob("out/*.md")]:
            text = path.read_text()
            self.assertNotIn("/srv/qr-private", text, path.name)
            self.assertNotIn(model, text, path.name)

    def test_running_servers_are_taken_as_they_are(self):
        urls = []
        for _ in range(2):
            httpd, url, _ = serve(Model())
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            urls += [url]
        base = ["run", "--out", self.tmp / "out", "--ref-url", urls[0], "--opt-url", urls[1], *IDS, *SMALL]
        code, err = self.main(*base)
        self.assertEqual(code, 2)
        self.assertIn("--ref-switch is required", err)
        labels = ["--ref-switch", "default", "--opt-switch", "QR_TOY_BUMP=1"]
        code, err = self.main(*base, *labels)
        self.assertEqual(code, 2)
        self.assertIn("reference arm: provenance binary_sha256", err)
        labels += ["--ref-binary-sha256", "c" * 64, "--opt-binary-sha256", "c" * 64]
        # settings a running server cannot take are refused, never recorded as applied
        for extra, message in ((["--opt-env", "QR_TOY_BUMP=1"], "--opt-url serves as it was started: --opt-env"),
                               (["--opt-args", "--context 64"], "--opt-args cannot reach it"),
                               (["--ref-model", "toy"], "--ref-model cannot reach it"),
                               (["--bin", sys.executable], "--bin and --model launch a server")):
            with self.subTest(extra=extra):
                code, err = self.main(*base, *labels, *extra)
                self.assertEqual(code, 2)
                self.assertIn(message, err)
        code, err = self.main(*base, *labels, "--max-kl-mean", "0", "--max-kl-p99", "0", "--min-top1", "1")
        rc = json.loads((self.tmp / "out" / "quality-receipt.json").read_text())
        self.assertEqual((code, rc["verdict"]), (0, "pass"), err)
        # the toy never writes the probes' tool names: reported as missed by the reference, never as passing
        self.assertEqual({t["status"] for t in rc["tool_margins"]}, {"reference_missed"})
        # a fill with nothing to score still refuses settings that cannot reach its server, and writes nothing
        out, filled = self.tmp / "out", self.tmp / "filled.json"
        fill = ["fill", "--arm", "ref", "--pack", out / "pack.json", "--in", out / "reference.json", "--against",
                out / "optin.json", "--out", filled, "--ref-url", "http://127.0.0.1:9"]  # nothing listens there
        for extra in (["--ref-env", "QR_TOY_BUMP=1"], ["--ref-args", "--context 64"], ["--ref-model", "toy"]):
            with self.subTest(fill=extra):
                code, err = self.main(*fill, *extra)
                self.assertEqual((code, filled.exists()), (2, False))
                self.assertIn("cannot reach it", err)
        self.assertEqual((self.main(*fill)[0], filled.exists()), (0, True))

    def test_collect_and_fill_require_pack_with_exit_two(self):
        cases = (
            ["collect", "--arm", "ref", "--out", str(self.tmp / "ref.json")],
            ["fill", "--arm", "ref", "--in", str(self.tmp / "in.json"),
             "--against", str(self.tmp / "opt.json"), "--out", str(self.tmp / "out.json")],
        )
        for argv in cases:
            with self.subTest(command=argv[0]):
                err = io.StringIO()
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit) as cm:
                        qr_main.main(argv)
                self.assertEqual(cm.exception.code, 2)
                self.assertIn("--pack", err.getvalue())

    def test_launch_refuses_lossy_args_and_env_before_starting_server(self):
        for extra in (
            ["--opt-args=--kv-cache fp8", "--opt-switch", "kv-fp8"],
            ["--opt-args=--allow-lossy", "--opt-switch", "lossy"],
            ["--opt-env", "TF_NEMOCHONK_MOE_COMPACT=1"],
            ["--ref-env", "TF_TEST_LOSSY=1"],
        ):
            with self.subTest(extra=extra):
                out = self.tmp / f"lossy-{abs(hash(tuple(extra)))}"
                code, err = self.main(
                    "run", "--out", out, "--bin", sys.executable, "--model", "toy",
                    "--head", "a" * 40, "--device", "gb10", "--checkpoint", "org/model@rev",
                    *extra,
                )
                self.assertEqual(code, 2)
                self.assertIn("refused", err)


if __name__ == "__main__":
    unittest.main()
