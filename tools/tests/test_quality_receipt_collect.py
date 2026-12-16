"""Quality receipt collection against toy servers: both paths, fills, flips, recall, refusals and launch readiness."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_receipt_fixture import PROVENANCE, VOCAB, Model, bumped, serve, word  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality_receipt"))
import qr_collect  # noqa: E402
import qr_receipt  # noqa: E402
from qr_receipt import QualityError, digest  # noqa: E402

SHA = "a" * 64
GATES = {"max_kl_mean": 0.0, "max_kl_p99": 0.0, "min_top1": 1.0, "max_tool_flips": 0, "max_recall_losses": 0,
         "tool_max_margin": 100.0}  # the toy's margins are wide: this bound only admits them
PATHS = ["prompt", "decode"]
TOOL, NEEDLE = [9, 2, 6], [5, 3, 5]


def pack():
    """Two domain prompts, a tool probe whose decision is the reference's fourth token, and a needle."""
    t, n = Model().greedy(TOOL, 8), Model().greedy(NEEDLE, 6)
    items = [{"name": "code-1", "kind": "domain", "domain": "code", "ids": [3, 1, 4, 1, 5], "tokens": 12},
             {"name": "prose-1", "kind": "domain", "domain": "prose", "ids": [2, 7, 1, 8], "tokens": 12},
             {"name": "tool-1", "kind": "tool", "ids": TOOL, "tokens": 8, "expect": word(t[2]) + word(t[3]),
              "rivals": [word(t[2]) + "zz"]},
             {"name": "needle-64", "kind": "needle", "ids": NEEDLE, "tokens": 6, "length": 64,
              "answer": word(n[0]) + word(n[1])}]
    return {"schema": "tensorfold.quality-receipt.pack/1", "texts_sha256": "t",
            "items": [dict(i, sha256=digest(i["ids"])) for i in items]}


def targeted(ctx, xs):
    """Flip the tool probe's decision token and the needle's first answer token; leave every other row alone."""
    t, n = Model().greedy(TOOL, 8), Model().greedy(NEEDLE, 1)
    if ctx == TOOL + t[:3]:
        xs[(t[3] + 1) % VOCAB] += 20
    if ctx == NEEDLE:
        xs[(n[0] + 1) % VOCAB] += 20


class Collect(unittest.TestCase):
    def server(self, model, **kw):
        httpd, url, seen = serve(model, **kw)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return qr_collect.Server(url), seen

    def arms(self, opt_model, paths=PATHS, k=8, **kw):
        p, (rs, _), (os_, _) = pack(), self.server(Model()), self.server(opt_model, **kw)
        ref = qr_collect.collect(rs, p, SHA, "reference", PROVENANCE, paths, k)
        opt = qr_collect.collect(os_, p, SHA, "optin", dict(PROVENANCE, switch="QR_X=1"), paths, k, ref)
        qr_collect.fill(os_, p, opt, ref)
        qr_collect.fill(rs, p, ref, opt)
        return ref, opt, qr_receipt.compare(ref, opt, p, SHA, GATES)

    def test_identical_arms_pass_on_both_paths(self):
        ref, opt, rc = self.arms(Model())
        for path, positions in (("prompt", 12), ("decode", 11)):  # a reply's first row is its prompt's last row
            for domain in ("code", "prose"):
                s = rc["domains"][path][domain]
                self.assertEqual((s["eligible"], s["kl_positions"], s["top1_positions"], s["kl_max"],
                                  s["top1_agreement"]), (positions, positions, positions, 0.0, 1.0))
        self.assertFalse(any("fill" in r for a in (ref, opt) for i in a["items"].values()
                             for r in i.get("prompt_rows", [])))
        self.assertEqual({i["name"]: (i["first_divergence"], i["restarts"]) for i in rc["items"]},
                         {"code-1": (None, 0), "prose-1": (None, 0), "tool-1": (None, 0), "needle-64": (None, None)})
        self.assertEqual(rc["verdict"], "pass")

    def test_perturbed_arm_is_detected_on_both_paths_along_the_reference(self):
        ref, opt, rc = self.arms(Model(bumped))
        for path in PATHS:
            s = rc["domains"][path]["code"]
            self.assertGreater(s["kl_mean"], 0.01)
            self.assertLess(s["top1_agreement"], 1.0)
        self.assertEqual(rc["verdict"], "fail")
        for domain in ("code", "prose"):  # the fills scored every union
            prompt = rc["domains"]["prompt"][domain]
            self.assertEqual((prompt["kl_positions"], prompt["unresolved"]), (12, 0))
        self.assertTrue(any("fill" in row for arm in (ref, opt) for row in arm["items"]["prose-1"]["prompt_rows"]))
        item, prompt = opt["items"]["code-1"], pack()["items"][0]["ids"]
        forced = ref["items"]["code-1"]["free_ids"]
        self.assertGreater(item["restarts"], 0)
        self.assertNotEqual(item["free_ids"], forced)
        # every decode row was computed after the reference's tokens, restarts included
        self.assertEqual([r["best"] for r in item["decode_rows"]],
                         [Model(bumped).ranked(prompt + forced[:i])[0][0] for i in range(len(forced))])

    def test_decode_only_change_is_seen_only_on_the_decode_path(self):
        ref, opt, rc = self.arms(Model(bumped), prompt_model=Model())
        self.assertEqual(rc["domains"]["prompt"]["code"]["kl_max"], 0.0)
        self.assertGreater(rc["domains"]["decode"]["code"]["kl_mean"], 0.01)
        self.assertEqual({c["path"] for c in rc["checks"] if not c["passed"] and "path" in c}, {"decode"})

    def test_fills_score_the_other_arms_tokens_on_the_same_server(self):
        p, (rs, _), (os_, seen) = pack(), self.server(Model()), self.server(Model(bumped))
        ref = qr_collect.collect(rs, p, SHA, "reference", PROVENANCE, PATHS, 8)
        opt = qr_collect.collect(os_, p, SHA, "optin", PROVENANCE, PATHS, 8, ref)
        with self.assertRaisesRegex(QualityError, "filled against"):
            qr_receipt.compare(ref, opt, p, SHA, GATES)
        todo = qr_collect.wanted(p, opt, ref)
        self.assertTrue(todo)
        name, j, context, token = todo[0]
        before = len(seen)
        qr_collect.fill(os_, p, opt, ref)
        self.assertEqual(len(seen) - before, len(todo))
        row = opt["items"][name]["prompt_rows"][j]
        self.assertEqual(dict(row["fill"])[token], dict(Model(bumped).ranked(context))[token])
        with self.assertRaisesRegex(QualityError, "another server answered"):  # the reference's server is not opt's
            qr_collect.fill(os_, p, ref, opt)
        qr_collect.fill(rs, p, ref, opt)
        self.assertEqual(qr_receipt.compare(ref, opt, p, SHA, GATES)["verdict"], "fail")

    def test_tool_flip_and_recall_loss(self):
        ref, opt, rc = self.arms(Model(targeted))
        t = Model().greedy(TOOL, 8)
        ranked = dict(Model().ranked(TOOL + t[:3]))
        want = ranked[t[3]] - max(lp for tok, lp in ranked.items() if tok != t[3])
        for row in rc["tool_margins"]:
            self.assertEqual((row["status"], row["position"], row["flipped"]), ("scored", 3, True))
            self.assertAlmostEqual(row["reference_margin"], want, places=9)
            self.assertLess(row["optin_margin"], 0)
        self.assertEqual([(r["reference"], r["optin"]) for r in rc["recall"]], [(True, False)])
        for domain in ("code", "prose"):  # nothing else moved
            self.assertEqual(rc["domains"]["prompt"][domain]["kl_max"], 0.0)
        self.assertEqual({c["check"] for c in rc["checks"] if not c["passed"]}, {"max_tool_flips", "max_recall_losses"})

    def test_served_ids_are_kept_only_as_hashes(self):
        for name, marker in (("alias-/srv/qr-private/model", "/srv/qr-private"), ("API_KEY=qr-test-x", "qr-test-x")):
            ref, opt, rc = self.arms(Model(), name=name)
            self.assertEqual(rc["arms"]["optin"]["served_model_sha256"], hashlib.sha256(name.encode()).hexdigest())
            self.assertFalse([doc for doc in (opt, rc) if marker in json.dumps(doc)])

    def test_missing_logprob_fields_fail_loudly(self):
        cases = {"choices.0.logprobs.top_logprobs": "logprobs.top_logprobs",
                 "choices.0.prompt_logprobs": "prompt_logprobs", "tensorfold": "tensorfold"}
        for drop, message in cases.items():
            with self.subTest(drop=drop):
                server, _ = self.server(Model(), drop=drop)
                with self.assertRaisesRegex(QualityError, f"reply has no .*{message}"):
                    qr_collect.collect(server, pack(), SHA, "reference", PROVENANCE, PATHS, 8)
        server, _ = self.server(Model(), caps={"logprobs": True})
        with self.assertRaisesRegex(QualityError, "capabilities.prompt_logprobs"):
            qr_collect.collect(server, pack(), SHA, "reference", PROVENANCE, PATHS, 8)

    def test_provenance_is_checked_before_any_request(self):
        server, seen = self.server(Model())
        for field in PROVENANCE:
            with self.subTest(field=field):
                prov = dict(PROVENANCE)
                del prov[field]
                with self.assertRaisesRegex(QualityError, f"provenance {field}"):
                    qr_collect.collect(server, pack(), SHA, "reference", prov, PATHS, 8)
        with self.assertRaisesRegex(QualityError, "needs the reference arm's file"):
            qr_collect.collect(server, pack(), SHA, "optin", PROVENANCE, PATHS, 8)
        self.assertEqual(seen, [])

    def test_need_and_malformed_server_replies_raise_quality_error(self):
        for obj, keys in (([], ("choices", 0)), ([1], (-1,)), ([1], (False,))):
            with self.subTest(obj=obj, keys=keys), self.assertRaises(QualityError):
                qr_collect.need(obj, *keys)
        server = qr_collect.Server("http://127.0.0.1:1")
        with mock.patch.object(qr_collect.http.client, "HTTPConnection") as conn_cls:
            conn = conn_cls.return_value
            conn.getresponse.side_effect = qr_collect.http.client.IncompleteRead(b"")
            with self.subTest(case="http_exception"), self.assertRaises(QualityError):
                server.call("/v1/models")
            reply = mock.Mock(status=200)
            reply.read.return_value = b"{bad-json"
            conn.getresponse.side_effect = None
            conn.getresponse.return_value = reply
            with self.subTest(case="bad_json"), self.assertRaises(QualityError):
                server.call("/v1/models")
        bad_gen = [
            {"tensorfold": {"token_ids": None}, "choices": [{"text": "a", "logprobs": {"tokens": ["a"], "token_logprobs": [-0.1], "top_logprobs": [{"a": -0.1}]}}]},
            {"tensorfold": {"token_ids": [1]}, "choices": [{"text": "a", "logprobs": {"tokens": ["a"], "token_logprobs": [True], "top_logprobs": [{"a": -0.1}]}}]},
            {"tensorfold": {"token_ids": [1]}, "choices": [{"text": "a", "logprobs": {"tokens": ["a"], "token_logprobs": [float("nan")], "top_logprobs": [{"a": -0.1}]}}]},
        ]
        for payload in bad_gen:
            with self.subTest(payload=payload), mock.patch.object(server, "call", return_value=payload):
                with self.assertRaises(QualityError):
                    server.generate([1], 1, 1)
        bad_score = [
            {"choices": [{"prompt_logprobs": None}]},
            {"choices": [{"prompt_logprobs": [{"1": {"logprob": True, "rank": 1}}]}]},
            {"choices": [{"prompt_logprobs": [{"bad": {"logprob": -0.1, "rank": 1}, "1": {"logprob": -0.1, "rank": 2}}]}]},
        ]
        for payload in bad_score:
            with self.subTest(score=payload), mock.patch.object(server, "call", return_value=payload):
                with self.assertRaises(QualityError):
                    server.score([1], 0, 1)



class _InterruptOnClose:
    """A log file whose close, after the child has started, raises ``error``: an interrupt between spawn and the wait."""
    def __init__(self, f, pid, error):
        self.f, self.pid, self.error = f, pid, error

    def __enter__(self):
        return self.f

    def __exit__(self, *_):
        self.f.close()
        while not self.pid.exists():
            time.sleep(0.01)
        raise self.error


@unittest.skipIf(os.name == "nt", "--listen-fd passes a POSIX socket")
class Launch(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp, self.pid = Path(folder.name), Path(folder.name) / "pid"
        httpd, _, _ = serve(Model())  # a healthy server already listens on loopback, as an older one may
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

    def refused(self, body, error, health=None):
        """Launch a stand-in running ``body``; ``error`` propagates, the child is stopped and reaped, socket gone."""
        fake, sock = self.tmp / "tensorfold", self.tmp / "sock"
        fake.write_text(f"#!/bin/sh\necho $$ > {self.pid}.tmp && mv {self.pid}.tmp {self.pid}\n{body}\n")
        fake.chmod(0o755)
        sock.mkdir()
        self.pid.unlink(missing_ok=True)
        with mock.patch.object(qr_collect.tempfile, "mkdtemp", return_value=str(sock)), \
                mock.patch.object(qr_collect, "health", health or qr_collect.health), self.assertRaises(error) as got:
            qr_collect.launch(str(fake), "toy", dict(os.environ), [], self.tmp / "log", 2)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(self.pid.read_text()), 0)
        self.assertFalse(sock.exists())
        return str(got.exception)

    def test_ready_only_on_the_childs_own_reply_and_stopped_when_not(self):
        self.assertIn("not ready after 2 s", self.refused("exec sleep 30", QualityError))
        self.assertIn("exited with 3", self.refused("exit 3", QualityError))

    def test_an_interrupted_start_still_stops_the_child(self):
        for interrupt in (KeyboardInterrupt, SystemExit):  # Ctrl-C, or the command line's SIGTERM handler
            def health(*_):
                while not self.pid.exists():
                    time.sleep(0.01)
                raise interrupt
            with self.subTest(interrupt=interrupt.__name__):
                self.refused("exec sleep 30", interrupt, health)

    def test_an_interrupt_between_spawn_and_the_wait_still_stops_the_child(self):
        for interrupt in (KeyboardInterrupt, SystemExit):  # raised as the log closes, before the readiness wait
            def log(path, mode, interrupt=interrupt):
                return _InterruptOnClose(open(path, mode), self.pid, interrupt)
            with self.subTest(interrupt=interrupt.__name__), mock.patch.object(qr_collect, "open", log, create=True):
                self.refused("exec sleep 30", interrupt)


if __name__ == "__main__":
    unittest.main()
