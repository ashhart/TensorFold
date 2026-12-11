"""Engine head provenance, whole-matrix exactness, explicit MISSING evidence, plan binding and declared conditions."""
import contextlib
import copy
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from ek_fixture import BOXQ, HEAD, PROMPTS, complete_campaign, ek_parse, ek_prompts, write_run
import test_bench_ek_lifecycle as lifecycle


def checkout(path):
    git = lambda *a: subprocess.run(["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],  # noqa: E731
                                    check=True, capture_output=True, text=True).stdout.strip()
    path.mkdir()
    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "engine")
    return path, git("rev-parse", "HEAD")


@unittest.skipUnless(os.name == "posix", "the CUDA campaign supervisor requires POSIX process groups")
class EngineHead(unittest.TestCase):
    def campaign(self, head, *extra, inside=None, no_git=False):
        """The nine programs copied to a plain folder or into an unrelated checkout, run against stub servers."""
        root, env, command = lifecycle.Lifecycle().fixture(self.enterContext(tempfile.TemporaryDirectory()), "nofit")
        bundle = Path(self.enterContext(tempfile.TemporaryDirectory(dir=inside)))
        for program in BOXQ.glob("ek_*"):
            shutil.copy(program, bundle)
        if no_git:
            (root / "git").write_text("#!/bin/sh\necho 'fatal: not a git repository' >&2\nexit 128\n")
            (root / "git").chmod(0o755)
        env.update(EK_BOXQ=str(bundle), EK_HEAD=head or "", TENSORFOLD_CUDA_MEMORY_LIMIT_GB="12")
        if head is None:
            del env["EK_HEAD"]
        proc = subprocess.run([command[0], str(bundle / "ek_matrix.sh"), *command[2:], *extra], env=env,
                              capture_output=True, text=True, timeout=60)
        read = lambda name: json.loads((root / "out" / name).read_text()) if (root / "out" / name).exists() else None  # noqa: E731
        started = "server " in ((root / "events").read_text() if (root / "events").exists() else "")
        return proc, read("meta.json"), read("summary.json"), read("campaign.json"), started

    def test_env_head_wins_and_explicit_source_is_the_only_fallback(self):
        unrelated, _ = checkout(Path(self.enterContext(tempfile.TemporaryDirectory())) / "unrelated")
        engine, engine_head = checkout(unrelated.parent / "engine")
        for head, extra, inside, no_git, want in [(HEAD, [], None, True, (HEAD, "EK_HEAD")),
                                                  (HEAD, [], unrelated, False, (HEAD, "EK_HEAD")),
                                                  (None, ["--engine-src", str(engine)], None, False, (engine_head, "engine-src"))]:
            with self.subTest(head=head, inside=inside):
                proc, meta, _, campaign, started = self.campaign(head, *extra, inside=inside, no_git=no_git)
                self.assertEqual(((meta["head"], meta["head_source"]), len(meta["binary_sha256"]), started), (want, 64, True))
                applied = {s["name"]: s["effective"] for s in campaign["servers"]}
                self.assertIsNone(applied["roomy"]["TENSORFOLD_CUDA_MEMORY_LIMIT_GB"])  # inherited cap is not applied
                self.assertTrue(applied["capped"]["TENSORFOLD_CUDA_MEMORY_LIMIT_GB"].isdigit())

    def test_missing_or_invalid_head_is_typed_and_starts_nothing(self):
        repo, _ = checkout(Path(self.enterContext(tempfile.TemporaryDirectory())) / "unrelated")
        (repo / "sub").mkdir()
        for head, extra, inside in [(None, [], None), ("", [], None), (None, [], repo), (None, ["--engine-src", str(repo.parent)], None),
                                    (None, ["--engine-src", str(repo / "sub")], None), ("abc", ["--engine-src", str(repo)], None),
                                    (HEAD.upper(), [], None), (HEAD + "0", [], None)]:
            with self.subTest(head=head, extra=extra, inside=inside):
                proc, meta, summary, _, started = self.campaign(head, *extra, inside=inside)
                self.assertEqual((proc.returncode, started, summary["status"], summary["gate_passed"]), (1, False, "incomplete", False))
                self.assertNotIn("Traceback", proc.stdout + proc.stderr)
                self.assertRegex(summary["reason"], "engine head missing" if not head else "EK_HEAD must")
                self.assertEqual(meta and (meta["head"], meta["head_source"]), (None, "missing") if not head else None)


def retoken(r, pos):
    """One different token with internally valid wire evidence (final IDs, hash and anchors agree)."""
    ids = list(r["token_ids"])
    ids[pos] += 1
    r.update(token_ids=ids, final_token_ids=ids[:], runtime=dict(r["runtime"], token_sha256=ek_prompts.digest(ids)),
             anchors=[[v, n, ids[n - 1] if n else None] for v, n, _ in r["anchors"]])


def summary(rows, manifest, reference=None, **receipts):
    with tempfile.TemporaryDirectory() as tmp:
        write_run(Path(tmp), rows, manifest)
        for name, change in receipts.items():
            change(Path(tmp) / name)
        return ek_parse.summarise(Path(tmp), reference, 0, Path(tmp))


def pick(rows, **fields):
    return next(i for i, r in enumerate(rows) if all(r.get(k) == v for k, v in fields.items()))


CLASSES = [dict(cell="batch", sampler="greedy", draft="off", stream=3), dict(cell="batch", sampler="greedy", draft="on", stream=1),
           dict(cell="batch", sampler="seeded", draft="off", stream=2), dict(cell="batch", sampler="seeded", draft="on", stream=3),
           dict(role="companion", label="budget-plain"), dict(role="oracle", seed=1213), dict(label="solo-plain", prompt="tool"),
           dict(label="solo-draft", sampler="seeded"), dict(role="resumed", label="batched-draft"),
           *[dict(cell="admit", stream=i, draft=d) for i in range(4) for d in ("off", "on")]]


class WholeMatrix(unittest.TestCase):
    def test_one_token_in_any_claimed_row_fails(self):
        rows, manifest = complete_campaign()
        for where, fields in [("current", f) for f in CLASSES] + [("reference", dict(role="companion"))]:
            for pos in (0, -1):
                with self.subTest(where=where, row=fields, position=pos):
                    changed = copy.deepcopy(rows)
                    r = changed[pick(changed, **fields)]
                    retoken(r, pos)
                    self.assertEqual(ek_parse.row_errors(r), [])
                    doc = summary(rows, manifest, changed) if where == "reference" else summary(changed, manifest)
                    end = f"{r['cell_id']}/{r['probe']}/{r['stream']}"
                    self.assertTrue(any(c["status"] == "differs" and end in (c["left"], c["right"]) for c in doc["gate"]))
                    self.assertEqual((doc["status"], doc["exact_passed"], doc["gate_passed"]), ("failed", False, False))


class MissingEvidence(unittest.TestCase):
    def test_missing_endpoint_comparison_and_receipt_is_missing_not_pass(self):
        rows, manifest = complete_campaign()
        end = lambda r: f"{r['cell_id']}/{r['probe']}/{r['stream']}"  # noqa: E731
        resumed = next(x for x in manifest["comparisons"] if x["check"] == "resumed == fresh")
        cases = {"oracle row": lambda rs, m: end(rs.pop(pick(rs, role="oracle"))),
                 "candidate row": lambda rs, m: end(rs.pop(pick(rs, cell="admit", stream=3))),
                 "both endpoints": lambda rs, m: [end(rs.pop(pick(rs, role=role, prompt="admit-16384")))
                                                  for role in ("stream", "stream", "oracle")][-1],
                 "duplicate row": lambda rs, m: end(rs.append(copy.deepcopy(rs[pick(rs, role="resumed")])) or rs[-1]),
                 "planned comparison": lambda rs, m: m["comparisons"].remove(resumed) or f"comparison {resumed['id']} ",
                 "comparison list": lambda rs, m: m.pop("comparisons") and "expected comparison list",
                 "resumed link": lambda rs, m: rs[pick(rs, role="resumed")].update(resumed_from="json-0") or "changed probe resumed",
                 "resumed offset": lambda rs, m: rs[pick(rs, role="resumed")].update(resume_offset=2) or "changed probe resumed"}
        receipts = {"meta.json": (Path.unlink, "engine head"), "prompts.json": (Path.unlink, "verified prompt file"),
                    "prompts.sha256": (lambda p: p.write_text("0" * 64), "verified prompt file"),
                    "index.tsv": (lambda p: p.write_text(""), "index receipt c0000"), "plan.txt": (Path.unlink, "intended plan")}
        for name, mutate in [*cases.items(), *((n, (c, w)) for n, (c, w) in receipts.items())]:
            with self.subTest(name=name):
                rs, m = copy.deepcopy(rows), copy.deepcopy(manifest)
                if name in receipts:
                    doc, expected = summary(rs, m, rs, **{name: mutate[0]}), mutate[1]
                else:
                    expected = mutate(rs, m)
                    doc = summary(rs, m)
                found = [x for x in doc["missing_checks"] + doc["coverage_errors"] if expected in x and not x.startswith("reference ")]
                self.assertTrue(found, doc["missing_checks"])
                self.assertEqual((doc["status"], doc["exact_passed"]), ("incomplete", False))


class Conditions(unittest.TestCase):
    def test_equal_tokens_do_not_establish_requested_conditions(self):
        rows, manifest = complete_campaign()
        doc = summary(rows, manifest)
        self.assertEqual((doc["status"], doc["exact_passed"], doc["gate_passed"]), ("exact_only", True, False))
        self.assertEqual(doc["conditions"]["fixed_vs_automatic_chunks"]["status"], "missing")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            write_run(Path(tmp), rows, manifest)
            self.assertEqual([ek_parse.main([tmp, *scope]) for scope in ([], ["--scope", "exact"])], [1, 0])

    def test_condition_receipts(self):
        rows, _ = complete_campaign()
        prompts = copy.deepcopy(PROMPTS)
        prompts["prompts"]["recall-4096"]["ids"] = list(range(3700))
        recall = dict(prompt="recall-4096", usage=dict(prompt_tokens=3700))
        servers = [dict(name="r", effective={"CUDA_VISIBLE_DEVICES": "0"}),
                   dict(name="c", effective={"CUDA_VISIBLE_DEVICES": "0", "TENSORFOLD_CUDA_MEMORY_LIMIT_GB": "40"})]
        plan = dict(long=4096, prompt_tokens={"recall-4096": 3700}, servers=servers,
                    cells=[dict(label="roomy-plain", server="r"), dict(label="capped-plain", server="c")])
        peaks = [dict(label="roomy-plain", peak_mib=30000), dict(label="capped-plain", peak_mib=20000)]
        tool = lambda top: [dict(r, top_logprobs=top) for r in rows if r["prompt"] == "tool" and r["role"] == "probe"] + [recall]  # noqa: E731
        state = lambda key, m=plan, p=prompts, rs=tool([{"a": -0.1, "b": -0.3}] * 3), x=peaks, t=(0.5, 1): (  # noqa: E731
            ek_parse.conditions(m, p, rs, x, t)[key]["status"])
        cases = [(state("less_vs_more_free_memory"), "established"), (state("tight_margin_tool_call"), "established"),
                 (state("long_recall"), "established"), (state("fixed_vs_automatic_chunks"), "missing"),
                 (state("tight_margin_tool_call", t=None), "missing"), (state("tight_margin_tool_call", rs=tool([])), "not_established"),
                 (state("tight_margin_tool_call", rs=tool([{"a": -0.1, "b": -5.0}])), "not_established"),
                 (state("tight_margin_tool_call", rs=tool([{"a": -0.1, "b": float("-inf")}])), "not_established"),
                 (state("less_vs_more_free_memory", m=dict(plan, servers=[servers[0], dict(servers[0], name="c")])), "not_established"),
                 (state("less_vs_more_free_memory", x=peaks[:1]), "missing"),
                 (state("less_vs_more_free_memory", x=[peaks[0], dict(peaks[1], peak_mib=30000)]), "not_established"),
                 (state("long_recall", m=dict(plan, prompt_tokens={"recall-4096": 2}), p=PROMPTS,
                        rs=[dict(recall, usage=dict(prompt_tokens=2))]), "not_established")]
        self.assertEqual([got for got, _ in cases], [want for _, want in cases])


def swap_code_prompt(run):
    """A different same-length code prompt, with its own digest and the prompt file receipt both updated."""
    path = run / "prompts.json"
    doc = json.loads(path.read_text())
    doc["prompts"]["code-4096"] = dict(ids=[3, 4], sha256=ek_prompts.digest([3, 4]))
    path.write_text(json.dumps(doc))
    (run / "prompts.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")


def planned(manifest, **fields):
    return next(e for c in manifest["cells"] for e in c["expected"] if all(e.get(k) == v for k, v in fields.items()))


class PlanBinding(unittest.TestCase):
    def test_every_intended_edge_is_required(self):
        rows, manifest = complete_campaign()
        specs = manifest["comparisons"]
        source = next(x for x in specs if x["check"] == "drafted == plain" and x["right"][1] == "json-4096:greedy")
        resumed = next(x for x in specs if x["check"] == "resumed == fresh" and x["left"] == source["right"])
        used = {tuple(e) for x in specs if x is not source for e in (x["left"], x["right"])}
        self.assertTrue({tuple(source["left"]), tuple(source["right"])} <= used)  # both endpoints stay claimed without it
        oracle = next(x["left"] for x in specs if x["left"] != source["left"] and x["check"] != "resumed == fresh")
        cases = {"deleted": (source, []), "self-pair": (source, [dict(source, left=source["right"])]),
                 "wrong oracle": (source, [dict(source, left=oracle)]), "offset": (resumed, [dict(resumed, offset=2)])}
        self.assertEqual(summary(rows, manifest)["status"], "exact_only")
        for name, (old, new) in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                m = copy.deepcopy(manifest)
                at = m["comparisons"].index(old)
                m["comparisons"][at:at + 1] = new
                doc = summary(rows, m)
                self.assertTrue([x for x in doc["missing_checks"] if x.startswith(f"comparison {old['id']} ")], doc["missing_checks"])
                self.assertEqual((doc["status"], doc["exact_passed"]), ("incomplete", False))
                write_run(Path(tmp), rows, m)
                self.assertEqual(ek_parse.main([tmp, "--scope", "exact"]), 1)

    def test_requests_bind_to_the_verified_prompt_document(self):
        rows, manifest = complete_campaign()
        doc = summary(rows, manifest, **{"prompts.json": lambda p: swap_code_prompt(p.parent)})
        self.assertNotIn("verified prompt file", doc["missing_checks"])  # the prompt receipts verify; the requests do not
        self.assertTrue([x for x in doc["missing_checks"] if x.startswith("plan binding: ") and "changed expected" in x])
        self.assertEqual((doc["status"], doc["exact_passed"]), ("incomplete", False))
        for field, value, where in [("prompt_sha256", "0" * 64, dict(prompt="code-4096")), ("expected_tokens", 7, dict(role="oracle")),
                                    ("seed", 1, dict(role="oracle", sampler="seeded"))]:
            with self.subTest(field=field):
                m = copy.deepcopy(manifest)
                planned(m, **where)[field] = value
                doc = summary(rows, m)
                self.assertTrue([x for x in doc["missing_checks"] if x.startswith("plan binding: ") and "changed expected" in x])
                self.assertFalse(doc["exact_passed"])

    def test_reference_run_binds_to_its_own_plan_and_prompts(self):
        rows, manifest = complete_campaign()
        def tamper(path):
            m = json.loads(path.read_text())
            planned(m, role="oracle", sampler="seeded")["seed"] = 1
            path.write_text(json.dumps(m))
        for name, change, want in [("intact", None, None), ("campaign.json", tamper, "reference plan binding: "),
                                   ("plan.txt", Path.unlink, "reference intended plan")]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as run, tempfile.TemporaryDirectory() as ref:
                write_run(Path(run), rows, manifest)
                write_run(Path(ref), rows, manifest)
                if change:
                    change(Path(ref) / name)
                doc = ek_parse.summarise(Path(run), rows, 0, Path(ref))
                self.assertEqual(doc["exact_passed"], want is None, doc["missing_checks"])
                self.assertEqual(bool(want) and any(x.startswith(want) for x in doc["missing_checks"]), bool(want))


class ToolMargin(unittest.TestCase):
    def test_threshold_is_finite_and_the_position_recorded(self):
        rows, manifest = complete_campaign()
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp), rows, manifest)
            for bad in ("inf", "nan", "-inf", "1e999", "-0.5", "0.5@-1", f"0.5@{ek_parse.TOOL_TOKENS}", "inf@99999", "x", "0.5@1.5"):
                with self.subTest(cli=bad):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                        ek_parse.main([tmp, "--tool-margin", bad, "--scope", "exact"])
                    self.assertEqual(stop.exception.code, 2)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual([ek_parse.main([tmp, "--tool-margin", ok, "--scope", "exact"]) for ok in ("0", "0.5@47")], [0, 0])
        tool = [dict(r, top_logprobs=[{"a": -0.5, "b": -0.5}, {"a": -0.5, "b": -1.0}])
                for r in rows if r["prompt"] == "tool" and r["role"] == "probe"]
        state = lambda t: ek_parse.conditions({}, None, tool, [], t)["tight_margin_tool_call"]["status"]  # noqa: E731
        cases = [((math.inf, 99999), "invalid"), ((math.inf, None), "invalid"), ((math.nan, None), "invalid"),
                 ((-1.0, None), "invalid"), ((0.5, -1), "invalid"), ((0.5, ek_parse.TOOL_TOKENS), "invalid"),
                 ((True, None), "invalid"), (("0.5", None), "invalid"), ((0.5, 1.0), "invalid"), ((0.5,), "invalid"),
                 ((0.5, 40), "not_established"), ((0.4, 1), "not_established"), ((0.5, 1), "established"),
                 ((0, None), "established"), ((0.0, 0), "established")]
        self.assertEqual([state(t) for t, _ in cases], [want for _, want in cases])


if __name__ == "__main__":
    unittest.main()
