"""The qualification checker's fail-closed rules over the producers' own receipt shapes, and their negative controls."""
import copy
import json
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_profile_exactness import arm_binding, profile_family  # noqa: E402
from bench_profile_guards import Verdict  # noqa: E402
from bench_profile_verify import verify_bundle  # noqa: E402
from fake_profile_receipts import (MALFORMED, META, OLD_CONCURRENT, PROFILES, REAL_CONFORMANCE, cell,  # noqa: E402
                                   clean_bundle, conformance_receipt, concurrent_receipt, full_bundle, rows,
                                   resumed_receipt, sha, solo_receipt)


class BundleTests(unittest.TestCase):
    """Every rule, and the control that must turn it red."""

    rows = staticmethod(rows)
    cell = staticmethod(cell)

    def bundle(self, change=None, meta=None) -> dict:
        receipts = clean_bundle()
        if change is not None:
            change(receipts)
        return verify_bundle({**META, **(meta or {})}, receipts)

    def refuses(self, receipts, *needles, meta=None) -> dict:
        """The verdict a receipt set earns: refused, and naming each expected reason."""
        verdict = verify_bundle({**META, **(meta or {})}, receipts)
        self.assertFalse(verdict["passed"], verdict["failures"])
        text = "\n".join(verdict["failures"])
        for needle in needles:
            self.assertIn(needle, text)
        return verdict

    def fails(self, change, *needles, meta=None) -> dict:
        """The verdict a mutated clean bundle earns: refused, and naming each expected reason."""
        receipts = clean_bundle()
        if change is not None:
            change(receipts)
        return self.refuses(receipts, *needles, meta=meta)

    def test_a_clean_bundle_passes_and_claims_no_qualification(self):
        verdict = self.bundle()
        self.assertTrue(verdict["passed"], verdict["failures"])
        self.assertEqual((verdict["schema"], verdict["scope"], verdict["evidence_scope"]),
                         ("tf-profile-qualify-v1", "receipt_verification_only", "supplied_receipts"))
        self.assertEqual((verdict["fast_exact_enabled"], verdict["device_qualified"]), (False, False))
        self.assertTrue(all(check["passed"] for check in verdict["checks"].values()), verdict["checks"])
        self.assertEqual(verdict["metadata"]["matched_in_receipts"]["family_on_backend"], "qwen3_5 on cuda")
        self.assertIn("resumed timing", "\n".join(verdict["unmeasured"]))
        self.assertEqual((verdict["checks"]["solo"]["measured"], verdict["checks"]["concurrent"]["measured"]),
                         (False, True))  # a check that measured nothing says so
        self.assertTrue(verdict["speed_cells"])

    def test_fixture_evidence_is_named_as_a_fixture(self):
        verdict = verify_bundle({**META, "fixture": True}, clean_bundle())
        self.assertEqual((verdict["evidence_scope"], verdict["device_qualified"]), ("fixture", False))

    def test_metadata_must_be_present_publishable_and_about_a_switch(self):
        home = "/" + "Users/example/model"
        address = "10.0." + "0.5"
        cases = {"family empty": ({"family": ""}, "--family is empty"),
                 "backend empty": ({"backend": None}, "--backend is empty"),
                 "checkpoint empty": ({"checkpoint": " "}, "--checkpoint is empty"),
                 "switch empty": ({"switch": ""}, "--switch is empty"),
                 "backend unknown": ({"backend": "rocm"}, "--backend 'rocm' is not one of"),
                 "home path": ({"checkpoint": home}, "home-directory path"),
                 "remote address": ({"switch": address}, "non-loopback IPv4 address"),
                 "profile named": ({"switch": "--profile fast-exact"}, "--switch names a profile")}
        for why, (meta, needle) in cases.items():
            with self.subTest(why=why):
                verdict = self.fails(None, needle, meta=meta)
                self.assertNotIn("example/model", json.dumps(verdict))
                self.assertNotIn(address, json.dumps(verdict))

    def test_a_supplied_identity_that_is_not_text_is_refused(self):
        cases = {"family number": {"family": 1}, "backend list": {"backend": ["cuda"]},
                 "checkpoint list": {"checkpoint": ["x"]}, "switch number": {"switch": 7}}
        for why, change in cases.items():
            with self.subTest(why=why):
                verdict = verify_bundle({**META, **change}, clean_bundle())
                self.assertFalse(verdict["passed"])
                self.assertTrue(any("is empty" in failure for failure in verdict["failures"]), verdict["failures"])
        self.assertFalse(verify_bundle(None, clean_bundle())["passed"])  # no metadata at all

    def test_the_arms_must_measure_the_same_workload(self):
        cases = {"profile prompts": lambda r: r["candidate_conformance"]["profile"].update(prompts={"poem": "p"}),
                 "profile seed": lambda r: r["candidate_conformance"]["profile"].update(seed=8),
                 "profile tokens": lambda r: r["candidate_conformance"]["profile"].update(tokens=9),
                 "receipt tokens": lambda r: r["candidate_concurrent"].update(tokens=9),
                 "receipt mixed": lambda r: r["candidate_concurrent"].update(mixed=True)}
        for why, change in cases.items():
            with self.subTest(why=why):
                self.fails(change, "differs between the arms")

    def test_arm_identity_must_match_the_supplied_family_backend_and_checkpoint(self):
        cases = {"another family": (lambda r: r["candidate_conformance"]["profile"].update(
            family="gemma4 on CUDA"), "names gemma4 on cuda, not qwen3_5 on cuda"),
                 "another backend": (lambda r: r["stable_conformance"]["profile"].update(family="qwen3_5 on Metal"),
                                     "names qwen3_5 on metal, not qwen3_5 on cuda"),
                 "unreadable family": (lambda r: r["stable_conformance"]["profile"].update(family="qwen3_5"),
                                       "does not read"),
                 "another checkpoint": (lambda r: r["candidate_conformance"]["profile"].update(
                     checkpoint="some other checkpoint"), "does not name --checkpoint"),
                 "another level set": (lambda r: r["candidate_conformance"]["profile"].update(levels=[1, 2]),
                                       "miss [4, 8]")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                self.fails(change, needle)

    def test_every_committed_conformance_profile_binds_to_its_family_and_backend(self):
        profiles = sorted(PROFILES.glob("*.json"))
        self.assertTrue(profiles)
        for path in profiles:
            profile = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(profile=path.name):
                pair = profile_family(profile)
                self.assertIsNotNone(pair, profile["family"])
                family, backend = pair or ("", "")
                verdict = Verdict()
                arm_binding({"family": family, "backend": backend, "checkpoint": profile["checkpoint"]}, profile,
                            "stable", verdict)
                self.assertEqual([failure for failure in verdict.failures
                                  if "names" in failure or "does not read" in failure], [])
        xpu = next(path for path in profiles if path.name == "qwen27-xpu.json")
        self.assertEqual(profile_family(json.loads(xpu.read_text(encoding="utf-8"))), ("qwen3_5", "xpu"))
        self.assertEqual(profile_family({"family": "qwen3_5 on Intel CPU"}), ("qwen3_5", "cpu"))
        mismatch = Verdict()  # the same profile with a backend it does not name still fails closed
        arm_binding({"family": "qwen3_5", "backend": "cuda", "checkpoint": "Intel"},
                    conformance_receipt(family="qwen3_5 on Intel Arc (XPU)")["profile"], "stable", mismatch)
        self.assertIn("names qwen3_5 on xpu, not qwen3_5 on cuda", "\n".join(mismatch.failures))

    def test_malformed_reply_evidence_fails(self):
        cases = {"sha null": ({"sha": None}, "64-hex"),
                 "12-character prefix": ({"sha": "a" * 12}, "64-hex"),
                 "uppercase digest": ({"sha": "A" * 64}, "64-hex"),
                 "no tokens": ({"tokens": 0}, "positive integer"),
                 "status 500": ({"status": 500}, "status 500 is not 200"),
                 "no status": ({"status": None}, "status None is not 200"),
                 "error body": ({"error": "boom"}, "error 'boom'")}
        for why, (changes, needle) in cases.items():
            with self.subTest(why=why):
                def change(receipts, changes=changes):
                    self.rows(receipts, "candidate_conformance", "solo")[0].update(changes)
                self.fails(change, needle)

    def test_missing_requests_and_kinds_fail(self):
        cases = {
            "no solo rows": (lambda r: r["candidate_conformance"].update(
                rows=[row for row in r["candidate_conformance"]["rows"] if row["kind"] != "solo"]),
                "candidate: no solo rows"),
            "no resumed rows": (lambda r: r["candidate_conformance"].update(
                rows=[row for row in r["candidate_conformance"]["rows"] if row["kind"] != "resumed"]),
                "candidate: no resumed rows"),
            "no fresh rows": (lambda r: r["stable_conformance"].update(
                rows=[row for row in r["stable_conformance"]["rows"] if row["kind"] != "fresh"]),
                "stable: no fresh rows"),
            "no level eight": (lambda r: r["candidate_conformance"].update(
                rows=[row for row in r["candidate_conformance"]["rows"] if row["kind"] != "concurrent8"]),
                "candidate: no concurrent8 rows"),
            "one request fewer": (lambda r: r["candidate_conformance"]["rows"].pop(0), "only stable has"),
            "no reply rows": (lambda r: r["stable_conformance"].update(rows=[]),
                              "stable: the receipt has no reply rows"),
            "no overlap peaks": (lambda r: r["candidate_conformance"].update(
                rows=[row for row in r["candidate_conformance"]["rows"] if row["kind"] != "overlap"]),
                "no overlap row with GET /v1/load peaks"),
            "no concurrent cell": (lambda r: [r[name].update(
                cells=[cell for cell in r[name]["cells"] if cell["streams"] != 8])
                for name in ("stable_concurrent", "candidate_concurrent")], "miss levels [8]"),
            "no conformance receipt": (lambda r: r.update(stable_conformance=None),
                                       "stable: no conformance receipt was supplied"),
            "no concurrent receipt": (lambda r: r.update(candidate_concurrent=None),
                                      "candidate: no concurrent receipt was supplied"),
        }
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                self.fails(change, needle)

    def test_a_mixed_batch_is_required(self):
        def change(receipts):
            receipts["candidate_conformance"]["rows"] = [row for row in receipts["candidate_conformance"]["rows"]
                                                         if row["kind"] != "mixed"]
        self.fails(change, "candidate: no mixed rows")

    def test_one_short_overlap_peak_fails(self):
        def change(receipts):
            self.rows(receipts, "candidate_conformance", "overlap")[0]["peaks"] = [1, 2]
        self.fails(change, "never show two requests open at once")

    def test_token_drift_in_any_kind_fails(self):
        cases = {"solo": "solo", "level 1": "concurrent1", "level 2": "concurrent2", "level 4": "concurrent4",
                 "level 8": "concurrent8", "mixed": "mixed", "resumed": "resumed", "fresh": "fresh"}
        for why, kind in cases.items():
            with self.subTest(why=why):
                def change(receipts, kind=kind):
                    self.rows(receipts, "candidate_conformance", kind)[0]["sha"] = sha("drift")
                self.fails(change, f"{kind} [", " != ")

    def test_cache_counts_must_prove_cold_and_reuse(self):
        def resumed_zero(receipts):
            next(row for row in self.rows(receipts, "candidate_conformance", "resumed")
                 if row["key"][1] == 1)["cached"] = 0
        def fresh_warm(receipts):
            self.rows(receipts, "stable_conformance", "fresh")[0]["cached"] = 5
        for why, change, needle in (("resumed turn reused nothing", resumed_zero, "reused no prompt"),
                                    ("fresh turn was warm", fresh_warm, "did not run cold")):
            with self.subTest(why=why):
                self.fails(change, needle)

    def test_unpaired_fresh_and_resumed_turns_fail(self):
        def unpaired(receipts):
            doc = receipts["candidate_conformance"]
            doc["rows"] = [row for row in doc["rows"]
                           if not (row["kind"] == "fresh" and row["key"] == ["greedy", 0])]
        self.fails(unpaired, "is resumed only, so it has no counterpart to pair with")

        def negative(receipts):
            doc = receipts["stable_conformance"]
            for kind, cached in (("fresh", 0), ("resumed", 9)):
                doc["rows"].append({"kind": kind, "key": ["greedy", -1], "status": 200, "sha": sha(("greedy", -1)),
                                    "cached": cached, "tokens": 8})
        self.fails(negative, "has no nonnegative turn index")

        def no_later(receipts):
            doc = receipts["stable_conformance"]
            doc["rows"] = [row for row in doc["rows"]
                           if not (row["kind"] in ("fresh", "resumed") and row["key"][0] == "greedy"
                                   and row["key"][1] > 0)]
        self.fails(no_later, "mode ['greedy'] has no resumed turn after the first")

    def test_planted_skipped_or_failed_gates_fail(self):
        cases = {"planted": (lambda r: r["candidate_conformance"].update(plant="concurrent"),
                             "planted negative control"),
                 "skipped": (lambda r: r["candidate_conformance"]["gates"][0].update(skipped=True), "was skipped"),
                 "failed": (lambda r: r["stable_conformance"]["gates"][2].update(passed=False, line="1 unequal"),
                            "did not pass"),
                 "missing": (lambda r: r["stable_conformance"]["gates"].pop(), "gate record")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                self.fails(change, needle)

    def test_concurrent_cell_health_and_overlap(self):
        cases = {"timing invalid": (lambda c: c.update(timing_valid=False), "timing_valid False"),
                 "failed run": (lambda c: c.update(failed=1), "not fully measured"),
                 "unmeasured run": (lambda c: c.update(unmeasured=1), "not fully measured"),
                 "failed is False": (lambda c: c.update(failed=False), "not fully measured"),
                 "unmeasured is 0.0": (lambda c: c.update(unmeasured=0.0), "not fully measured"),
                 "no alone check": (lambda c: c.pop("alone"), "no alone check"),
                 "alone vacuous": (lambda c: c["alone"].update(vacuous="no two streams decoding at once"),
                                   "alone checks are vacuous"),
                 "serial vacuous": (lambda c: c["serial"].update(vacuous="the drafted runs accepted no draft"),
                                    "serial checks are vacuous"),
                 "alone unequal is False": (lambda c: c["alone"].update(unequal=False), "compared no reply as equal"),
                 "no overlap": (lambda c: c["reps"][0].update(overlapped=False), "never decoded at once"),
                 "short evidence": (lambda c: c["reps"][0]["evidence"].pop(), "evidence rows for 2 streams"),
                 "incomplete reply": (lambda c: c["reps"][0]["evidence"][0].update(complete=False), "is not true"),
                 "no digest": (lambda c: c["reps"][0]["evidence"][0].update(token_sha256=None), "64-hex")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                def mutate(receipts, change=change):
                    change(self.cell(receipts, "candidate_concurrent", "chat", 2))
                self.fails(mutate, needle)

    def test_a_single_regressed_cell_fails_among_improved_ones(self):
        def change(receipts):
            for cell in receipts["candidate_concurrent"]["cells"]:
                for metric in ("aggregate_tps", "per_stream_tps"):
                    cell[metric] *= 1.3
                cell["request"]["decode_tps"] *= 1.3
            slow = self.cell(receipts, "candidate_concurrent", "chat", 4)
            slow["aggregate_tps"] = 399.0  # 0.25% under stable's 400.0, while every other cell improves by 30%
        verdict = self.fails(change, "cell ['chat', 0.0, 4, 'not applicable']: aggregate_tps")
        self.assertEqual([failure for failure in verdict["failures"] if "is worse than stable" in failure],
                         ["concurrent: cell ['chat', 0.0, 4, 'not applicable']: aggregate_tps 399 is worse than "
                          "stable 400 (-0.25%)"])
        self.assertGreater(len(verdict["speed_cells"]), 20)

    def test_non_finite_and_boolean_rates_fail(self):
        cases = {"NaN": float("nan"), "inf": float("inf"), "true": True, "zero": 0, "negative": -1.0}
        for why, value in cases.items():
            for metric in ("aggregate_tps", "per_stream_tps", "request.decode_tps"):
                with self.subTest(why=why, metric=metric):
                    def change(receipts, metric=metric, value=value):
                        slow = self.cell(receipts, "candidate_concurrent", "code", 1)
                        if metric.startswith("request."):
                            slow["request"]["decode_tps"] = value
                        else:
                            slow[metric] = value
                    self.fails(change, "not both finite positive numbers")

    def test_a_ratio_too_large_to_be_finite_stays_serializable(self):
        def change(receipts):
            self.cell(receipts, "stable_concurrent", "code", 1)["aggregate_tps"] = 1e-308
            self.cell(receipts, "candidate_concurrent", "code", 1)["aggregate_tps"] = 1e308
        verdict = self.bundle(change)
        self.assertTrue(verdict["passed"], verdict["failures"])  # a huge improvement, but no printable ratio
        cells = [cell for cell in verdict["speed_cells"]
                 if cell["metric"] == "aggregate_tps" and cell["stable"] == 1e-308]
        self.assertEqual([cell["change_pct"] for cell in cells], [None])
        self.assertNotIn("Infinity", json.dumps(verdict, allow_nan=False))  # a verdict JSON stays standard JSON

    def test_optional_solo_receipts_pass_and_fail(self):
        clean = full_bundle()
        verdict = verify_bundle(META, clean)
        self.assertTrue(verdict["passed"], verdict["failures"])
        self.assertNotIn("solo speed", "\n".join(verdict["unmeasured"]))
        cases = {"slower row": (lambda r: r["candidate_solo"][0].update(decode_tps_median=90.0), "decode_tps_median"),
                 "drifted digest": (lambda r: r["candidate_solo"][0]["evidence"][0].update(token_sha256=sha("x")),
                                    "token_sha256"),
                 "no evidence": (lambda r: r["candidate_solo"][0].update(evidence=[]), "no evidence rows"),
                 "another row set": (lambda r: r["candidate_solo"].pop(), "only stable has"),
                 "not a list": (lambda r: r.update(candidate_solo={}), "non-empty JSON list")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                receipts = full_bundle()
                change(receipts)
                self.refuses(receipts, needle)

    def test_equal_solo_digests_cannot_hide_counts_above_max_tokens(self):
        receipts = full_bundle()
        for arm in ("stable_solo", "candidate_solo"):
            receipts[arm][0]["evidence"][0]["tokens"] = 9  # both requests capped at 8
        self.refuses(receipts, "stable rep 0 reports 9 tokens above max_tokens 8",
                     "candidate rep 0 reports 9 tokens above max_tokens 8")

    def test_solo_repetitions_may_stop_early_but_the_arms_must_agree(self):
        receipts = full_bundle()
        for arm in ("stable_solo", "candidate_solo"):
            for row in receipts[arm]:
                row["temperature"] = 1.0
                row["evidence"].append({"complete": True, "tokens": 5, "token_sha256": sha((row["prompt"], 1235))})
        verdict = verify_bundle(META, receipts)
        self.assertTrue(verdict["passed"], verdict["failures"])
        receipts["candidate_solo"][0]["evidence"][1]["tokens"] = 4
        self.refuses(receipts, "rep 1: stable tokens 5 != candidate tokens 4")

    def test_a_swapped_solo_repetition_fails(self):
        def evidence(*digests):
            return [{"complete": True, "tokens": 8, "token_sha256": value} for value in digests]
        receipts = full_bundle()
        receipts["stable_solo"] = solo_receipt(prompts=("fibonacci-raw",))
        receipts["candidate_solo"] = solo_receipt(prompts=("fibonacci-raw",))
        receipts["stable_solo"][0]["evidence"] = evidence(sha("seed-1234"), sha("seed-1235"))
        receipts["candidate_solo"][0]["evidence"] = evidence(sha("seed-1235"), sha("seed-1234"))
        self.refuses(receipts, "rep 0: token_sha256")

    def test_a_dropped_or_diverged_reference_fails(self):
        def empty_items(part):
            def change(cell):
                for item in cell["reps"][0]["comparisons"]:
                    item.update({part: {}})
            return change
        cases = {"comparisons dropped": (lambda c: c["reps"][0].pop("comparisons"), "comparisons for 2 streams"),
                 "comparisons emptied": (lambda c: c["reps"][0].update(comparisons=[]), "comparisons for 2 streams"),
                 "alone emptied": (empty_items("alone"), "the candidate alone reference reply is missing"),
                 "serial emptied": (empty_items("serial"), "the candidate serial reference reply is missing"),
                 "alone diverged": (lambda c: [item["alone"].update(token_sha256=sha("x"))
                                              for item in c["reps"][0]["comparisons"]], "request 1 alone"),
                 "comparisons not objects": (lambda c: c["reps"][0].update(comparisons=["oops", "oops"]),
                                             "comparison is 'oops', not an object")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                def mutate(receipts, change=change):
                    change(self.cell(receipts, "candidate_concurrent", "chat", 2))
                self.fails(mutate, needle)

    def test_alone_without_serial_passes_with_null_serial_placeholders(self):
        receipts = clean_bundle()
        null_serial = {"tokens": None, "token_sha256": None, "output_sha256": None, "complete": None, "error": None,
                       "thinking": None}
        for name in ("stable_concurrent", "candidate_concurrent"):
            for entry in receipts[name]["cells"]:
                entry.pop("serial", None)
                for rep in entry["reps"]:
                    for item in rep["comparisons"]:
                        item["serial"] = dict(null_serial)  # bench_concurrent writes all-None when --serial is off
        verdict = verify_bundle(META, receipts)
        self.assertTrue(verdict["passed"], verdict["failures"])

    def test_resumed_matching_hashes_require_matching_counts_per_turn(self):
        receipts = full_bundle()
        for arm in ("stable", "candidate"):
            doc = receipts[arm + "_resumed"]
            doc["first_turn"]["completion_tokens"] = 3
            doc["continuation"]["completion_tokens"] = 13
        verdict = verify_bundle(META, receipts)
        self.assertTrue(verdict["passed"], verdict["failures"])

        for turn, count in (("first_turn", 13), ("continuation", 3)):
            with self.subTest(turn=turn):
                changed = copy.deepcopy(receipts)
                changed["candidate_resumed"][turn]["completion_tokens"] = count
                self.refuses(changed, turn, "completion_tokens")

        receipts["candidate_resumed"]["first_turn"]["completion_tokens"] = 13
        receipts["candidate_resumed"]["continuation"]["completion_tokens"] = 3
        self.refuses(receipts, "first_turn", "continuation", "completion_tokens")

    def test_optional_resumed_receipts_pass_and_fail(self):
        verdict = verify_bundle(META, full_bundle())
        self.assertTrue(verdict["passed"], verdict["failures"])
        self.assertNotIn("resumed timing", "\n".join(verdict["unmeasured"]))
        cases = {"slower continuation": (lambda r: r["candidate_resumed"]["continuation"].update(
            client_end_to_end_seconds=1.5), "is worse than stable"),
                 "cache miss": (lambda r: r["candidate_resumed"]["continuation"].update(cached_tokens=0),
                                "reused no prompt"),
                 "drifted digest": (lambda r: r["candidate_resumed"]["first_turn"].update(token_sha256=sha("y")),
                                    "token_sha256"),
                 "another case": (lambda r: r["candidate_resumed"].update(case_id="8k"), "differs between the arms"),
                 "not complete": (lambda r: r["candidate_resumed"].update(first_turn={"complete": False}),
                                  "the first_turn is not complete")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                receipts = full_bundle()
                change(receipts)
                self.refuses(receipts, needle)

    def test_resumed_cache_hits_must_fit_each_reported_prompt_length(self):
        for arm in ("stable", "candidate"):
            for source in ("usage", "tokenizer"):
                for length in (4095, 4096.0, True, None):
                    with self.subTest(arm=arm, source=source, length=length):
                        receipts = full_bundle()
                        doc = receipts[arm + "_resumed"]
                        doc["continuation"]["prompt_tokens"] = length if source == "usage" else 4097
                        doc["continuation_prompt_tokens_tokenizer"] = length if source == "tokenizer" else 4097
                        self.refuses(receipts, arm, "cached_tokens", source)

    def test_resumed_full_and_partial_cache_hits_pass(self):
        for length in (4096, 4097):
            with self.subTest(length=length):
                receipts = full_bundle()
                for arm in ("stable", "candidate"):
                    doc = receipts[arm + "_resumed"]
                    doc["continuation"]["prompt_tokens"] = length
                    doc["continuation_prompt_tokens_tokenizer"] = length
                verdict = verify_bundle(META, receipts)
                self.assertTrue(verdict["passed"], verdict["failures"])

    def test_resumed_hit_requires_at_least_one_prompt_length(self):
        for arm in ("stable", "candidate"):
            for missing in ("usage", "tokenizer", "both"):
                with self.subTest(arm=arm, missing=missing):
                    receipts = full_bundle()
                    doc = receipts[arm + "_resumed"]
                    if missing != "tokenizer":
                        del doc["continuation"]["prompt_tokens"]
                    if missing != "usage":
                        del doc["continuation_prompt_tokens_tokenizer"]
                    if missing == "both":
                        self.refuses(receipts, arm, "cached_tokens", "no prompt length")
                    else:
                        verdict = verify_bundle(META, receipts)
                        self.assertTrue(verdict["passed"], verdict["failures"])

    def test_a_resumed_phase_or_binding_that_differs_fails(self):
        cases = {"phases differ": (lambda r: r["candidate_resumed"].update(phase="yield"),
                                   "receipt 'phase' differs between the arms"),
                 "cold phase": (lambda r: r["candidate_resumed"].update(phase="cold"),
                                "phase 'cold' is not one of ready, yield"),
                 "uppercase phase": (lambda r: [r["stable_resumed"].update(phase="COLD"),
                                                r["candidate_resumed"].update(phase="COLD")],
                                     "phase 'COLD' is not one of ready, yield"),
                 "temperature is a bool": (lambda r: r["candidate_resumed"].update(temperature=False),
                                           "receipt 'temperature' differs between the arms"),
                 "both temperatures are bools": (lambda r: [r["stable_resumed"].update(temperature=False),
                                                            r["candidate_resumed"].update(temperature=False)],
                                                 "receipt 'temperature' differs between the arms"),
                 "blank model": (lambda r: r["candidate_resumed"].update(model=" "),
                                 "receipt 'model' differs between the arms"),
                 "an assertion is false": (lambda r: r["candidate_resumed"]["assertions"].update(
                     continuation_cache_requirement=1), "not qualified (continuation_cache_requirement)"),
                 "not qualified": (lambda r: r["candidate_resumed"].update(qualified=False),
                                   "not qualified"),
                 "no assertions": (lambda r: r["candidate_resumed"].update(assertions={}),
                                   "no assertion is recorded")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                receipts = full_bundle()
                change(receipts)
                self.refuses(receipts, needle)

    def test_omitted_status_and_complete_fail(self):
        cases = {
            "conformance row without status": (lambda r: self.rows(r, "candidate_conformance", "solo")[0].pop("status"),
                                               "status None is not 200"),
            "solo evidence without complete": (lambda r: r["candidate_solo"][0]["evidence"][0].pop("complete"),
                                               "complete None is not true"),
            "concurrent evidence without complete": (
                lambda r: self.cell(r, "candidate_concurrent", "chat", 2)["reps"][0]["evidence"][0].pop("complete"),
                "complete None is not true")}
        for why, (change, needle) in cases.items():
            with self.subTest(why=why):
                receipts = full_bundle()
                change(receipts)
                self.refuses(receipts, needle)

    def test_boolean_levels_fail(self):
        def change(receipts):
            receipts["candidate_conformance"]["profile"]["levels"] = [True, 2, 4, 8]
        self.fails(change, "miss [1]")

    def test_malformed_json_receipts_are_refused_without_raising(self):
        for why, mutate in MALFORMED.items():
            with self.subTest(why=why):
                receipts = full_bundle()
                mutate(receipts)
                verdict = verify_bundle(META, receipts)
                self.assertFalse(verdict["passed"], verdict["failures"])
                json.dumps(verdict, allow_nan=False)  # a refusal is still a written verdict

    def test_a_receipt_profile_that_cannot_be_published_is_refused(self):
        cases = {"a home path on both arms": ("checkpoint", "Org/Model@rev from /" + "Users/alice/models/qwen"),
                 "a home path past 160 chars": ("checkpoint", "Org/Model@rev " + "x" * 160 + " /" + "Users/alice/m"),
                 "a remote address on both arms": ("name", "10.1." + "2.3-qwen")}
        for why, (field, value) in cases.items():
            with self.subTest(why=why):
                def change(receipts, field=field, value=value):
                    for arm in ("stable_conformance", "candidate_conformance"):
                        receipts[arm]["profile"].update({field: value})
                verdict = self.fails(change, "cannot be published")
                self.assertNotIn("alice", json.dumps(verdict))
                self.assertNotIn("10.1.", json.dumps(verdict))

    def test_a_tampered_gate_cannot_certify_diverged_rows(self):
        def concurrent(receipts):
            for arm in ("stable_conformance", "candidate_conformance"):
                for row in self.rows(receipts, arm, "concurrent8"):
                    row["sha"] = sha("tampered")  # both arms agree, and gates still say passed=True
        self.fails(concurrent, "answers", "where the solo row answers")

        def drafted(receipts):
            for arm in ("stable_conformance", "candidate_conformance"):
                self.rows(receipts, arm, "solo")[0]["sha"] = sha("drafted-drift")
        self.fails(drafted, "so drafting changed the tokens")

    def test_the_first_differing_digest_is_reported(self):
        def change(receipts):
            receipts["stable_conformance"] = conformance_receipt(prompts=("poem",))
            receipts["candidate_conformance"] = conformance_receipt(prompts=("poem",))
            self.rows(receipts, "candidate_conformance", "concurrent2")[1]["sha"] = "f" * 64
        verdict = self.fails(change, "the first of 2 sorted digests that differs")
        message = next(failure for failure in verdict["failures"] if "the first of" in failure)
        one, other = message.split(": sha ")[1].split(" != ")
        self.assertNotEqual(one, other)  # index 0 matched, index 1 differed, so the message reports index 1

    def test_a_real_conformance_receipt_is_read_and_refused_for_what_it_lacks(self):
        doc, old = json.loads(REAL_CONFORMANCE.read_text()), json.loads(OLD_CONCURRENT.read_text())
        verdict = verify_bundle({"family": "glm", "backend": "cuda", "checkpoint": "GLM-5.3", "switch": "TF_X=1"},
                                {"stable_conformance": doc, "candidate_conformance": copy.deepcopy(doc),
                                 "stable_concurrent": old, "candidate_concurrent": copy.deepcopy(old)})
        self.assertFalse(verdict["passed"])
        text = "\n".join(verdict["failures"])
        self.assertIn("miss [4, 8]", text)  # the glm53 profile ran levels 1 and 2 only
        self.assertIn("no alone check", text)  # origin/main 857b11bb8 wrote no --alone comparisons
        self.assertEqual(verdict["metadata"]["matched_in_receipts"]["profile"], "glm53-cuda")
        self.assertNotIn("did not run cold", text)  # its resumed cache counts are read, not guessed

    def test_duplicate_gate_record_cannot_overwrite_failure(self):
        def change(receipts):
            gates = receipts["candidate_conformance"]["gates"]
            gates.insert(0, {"gate": "concurrent == solo", "passed": False, "counts": "1 failed"})
        self.fails(change, "duplicate", "concurrent == solo")

    def test_int_and_bool_keys_cannot_collide_or_bypass_resumed_check(self):
        def solo_collision(receipts):
            for arm in ("stable_conformance", "candidate_conformance"):
                rows = receipts[arm]["rows"]
                row = copy.deepcopy(self.rows(receipts, arm, "solo")[0])
                row["key"] = [*row["key"][:-1], 1 if row["key"][-1] is True else 0]
                rows.append(row)
        self.fails(solo_collision, "collides across int and bool")

        def resumed_bool_turn(receipts):
            for arm in ("stable_conformance", "candidate_conformance"):
                for row in self.rows(receipts, arm, "resumed"):
                    if row["key"][-1] == 0:
                        row["key"] = [*row["key"][:-1], False]
                        row["sha"] = sha("tampered-bool-turn")
        self.fails(resumed_bool_turn, "has no nonnegative turn index")


if __name__ == "__main__":
    unittest.main()
