"""Quality receipt arithmetic and comparison on hand-built arms: union KL, coverage, tool rows, loud refusals."""
import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality_receipt"))
import qr_math  # noqa: E402
import qr_receipt  # noqa: E402
from qr_receipt import QualityError, digest  # noqa: E402

L = math.log
PROVENANCE = {"head": "0123456789abcdef0123456789abcdef01234567", "binary_sha256": "b" * 64, "device": "stub-0",
              "checkpoint": "toy@0001", "switch": "default"}
SHA = "a" * 64
PACK = {"schema": "tensorfold.quality-receipt.pack/1", "texts_sha256": "t", "items": [
    {"name": "code-1", "kind": "domain", "domain": "code", "ids": [1, 2], "tokens": 3},
    {"name": "tool-1", "kind": "tool", "expect": "use_b", "rivals": ["use_c"], "ids": [3], "tokens": 2},
    {"name": "needle-64", "kind": "needle", "length": 64, "answer": "amber-falcon-1234", "ids": [4], "tokens": 2}]}
GATES = {"max_kl_mean": 0.0, "max_kl_p99": 0.0, "min_top1": 1.0, "max_tool_flips": 0, "max_recall_losses": 0,
         "tool_max_margin": 1.0}


def prompt_row(forced, probs, fill=None):
    return {"id": forced, "lp": L(probs[forced]), "best": max(probs, key=probs.get),
            "top": [[k, L(p)] for k, p in probs.items()], "fill": [[k, L(p)] for k, p in (fill or {}).items()]}


def decode_row(chosen, text, probs, src):
    return {"id": chosen, "text": text, "lp": L(probs[text]), "best": chosen, "src": src,
            "top": [[k, L(p)] for k, p in probs.items()]}


def item(free, texts, prompt=(), decode=()):
    rec = {"free_ids": free, "free_texts": texts, "free_text": "".join(texts), "forced_sha256": digest(free)}
    if prompt:
        rec.update(prompt_rows=list(prompt), decode_rows=list(decode))
    return rec


def seal(ref, opt):
    """Mark each arm filled against the other's current listing, as collection does."""
    ref["filled_against"], opt["filled_against"] = qr_receipt.listing(opt), qr_receipt.listing(ref)
    return ref, opt


def arms():
    ref = {"schema": qr_receipt.ARM_SCHEMA, "arm": "reference", "provenance": dict(PROVENANCE), "pack_sha256": SHA,
           "paths": ["prompt", "decode"], "top_k": 20, "request": {}, "items": {
               "code-1": item([7, 8, 9], ["a", "b", "c"],
                              [prompt_row(7, {7: .6, 8: .3}), prompt_row(8, {8: .5, 9: .3, 7: .1}),
                               prompt_row(9, {9: .7, 7: .2})],
                              [decode_row(7, "a", {"a": .6, "b": .3}, "prefill"),
                               decode_row(8, "b", {"b": .5, "c": .3, "a": .1}, "decode"),
                               decode_row(9, "c", {"c": .7, "a": .2}, "decode")]),
               "tool-1": item([11, 12], ["use_", "b"], [prompt_row(11, {11: .9}), prompt_row(12, {12: .55, 13: .45})],
                              [decode_row(11, "use_", {"use_": .9}, "prefill"),
                               decode_row(12, "b", {"b": .55, "c": .45}, "decode")]),
               "needle-64": item([21, 22], ["Amber-falcon ", "1234"])}}
    opt = copy.deepcopy(ref)
    opt["arm"] = "optin"
    return seal(ref, opt)


def compare(ref, opt, limits=GATES):
    return qr_receipt.compare(*seal(ref, opt), PACK, SHA, limits)


class Arithmetic(unittest.TestCase):
    def test_kl_takes_the_union_of_listed_tokens(self):
        # the review's case: top-2 lists A/B and A/C, each arm's value for the other's token known (a fill)
        p, q = {"A": L(.40), "B": L(.35), "C": L(.10)}, {"A": L(.40), "C": L(.35), "B": L(.10)}
        self.assertAlmostEqual(qr_math.kl(p, q, {"A", "B", "C"}), .25 * L(3.5), places=12)
        self.assertEqual(qr_math.kl(p, q, {"A"}), 0.0)  # the intersection alone hides the swap
        p, q = {1: L(.5), 2: L(.3)}, {1: L(.4), 2: L(.4)}  # both leave .2 to the rest bucket
        self.assertAlmostEqual(qr_math.kl(p, q, {1, 2}), .5 * L(.5 / .4) + .3 * L(.3 / .4), places=12)
        self.assertEqual(qr_math.kl(p, p, {1, 2}), 0.0)

    def test_reference_rest_against_no_opt_in_rest_is_infinite(self):
        p, q = {1: L(.4), 2: L(.4)}, {1: L(.5), 2: L(.5)}
        self.assertEqual(qr_math.kl(p, q, {1, 2}), math.inf)
        self.assertAlmostEqual(qr_math.kl(q, p, {1, 2}), .5 * L(.5 / .4) * 2, places=12)  # no reference rest: finite

    def test_percentile_margin_and_decision(self):
        self.assertEqual(qr_math.percentile(list(range(1, 101)), 99), 99)
        self.assertEqual(qr_math.percentile([5.0], 99), 5.0)
        row = {1: L(.55), 2: L(.45)}
        self.assertAlmostEqual(qr_math.margin(row, row, 1), L(.55 / .45), places=12)
        self.assertIsNone(qr_math.margin({1: L(.55)}, {1: L(.55)}, 1))  # no rival
        self.assertIsNone(qr_math.margin(row, row, 3))
        texts = ["<call>", "get", "_fore", "cast"]
        self.assertEqual(qr_math.decision(texts, "get_forecast", ["get_current_weather"]), 2)
        self.assertEqual(qr_math.decision(texts, "get_forecast", []), 1)
        self.assertIsNone(qr_math.decision(texts, "set_timer", ["create_reminder"]))


class Compare(unittest.TestCase):
    def test_identical_arms_give_zero_kl_full_agreement_and_pass(self):
        rc = compare(*arms())
        prompt, decode = rc["domains"]["prompt"]["code"], rc["domains"]["decode"]["code"]
        self.assertEqual([(s["eligible"], s["kl_positions"], s["top1_positions"]) for s in (prompt, decode)],
                         [(3, 3, 3), (2, 2, 2)])
        for s in (prompt, decode):
            self.assertEqual((s["kl_mean"], s["kl_max"], s["top1_agreement"]), (0.0, 0.0, 1.0))
        self.assertEqual([t["status"] for t in rc["tool_margins"]], ["scored", "scored"])
        self.assertAlmostEqual(rc["tool_margins"][0]["reference_margin"], L(.55 / .45), places=12)
        self.assertEqual([(r["reference"], r["optin"]) for r in rc["recall"]], [(True, True)])
        self.assertEqual(rc["verdict"], "pass")

    def test_perturbed_arm_is_detected(self):
        ref, opt = arms()
        opt["items"]["code-1"]["prompt_rows"][1] = prompt_row(8, {8: .4, 9: .45, 7: .1})
        opt["items"]["tool-1"]["prompt_rows"][1] = prompt_row(12, {12: .45, 13: .55})
        opt["items"]["needle-64"]["free_text"] = "amber falcon 4321"
        rc = compare(ref, opt)
        kl = .5 * L(.5 / .4) + .3 * L(.3 / .45) + .1 * L(.1 / .05)  # the rest holds .1 and .05
        prompt = rc["domains"]["prompt"]["code"]
        self.assertAlmostEqual(prompt["kl_max"], kl, places=12)
        self.assertAlmostEqual(prompt["kl_mean"], kl / 3, places=12)
        self.assertAlmostEqual(prompt["top1_agreement"], 2 / 3, places=12)
        self.assertAlmostEqual(prompt["nll_delta_mean"], (L(.5) - L(.4)) / 3, places=12)
        self.assertEqual(rc["domains"]["decode"]["code"]["kl_max"], 0.0)  # decode rows were left alone
        tool = rc["tool_margins"][0]
        self.assertEqual((tool["path"], tool["flipped"]), ("prompt", True))
        self.assertAlmostEqual(tool["optin_margin"], L(.45 / .55), places=12)
        failed = {(c["check"], c.get("path")) for c in rc["checks"] if not c["passed"]}
        self.assertEqual(failed, {("max_kl_mean", "prompt"), ("max_kl_p99", "prompt"), ("min_top1", "prompt"),
                                  ("max_tool_flips", None), ("max_recall_losses", None)})
        self.assertEqual(rc["verdict"], "fail")

    def test_a_swapped_tail_with_the_same_top1_fails_and_an_unscored_union_is_unresolved(self):
        ref, opt = arms()
        ref["items"]["code-1"]["prompt_rows"][1] = prompt_row(8, {8: .40, 9: .35}, fill={10: .10})
        opt["items"]["code-1"]["prompt_rows"][1] = prompt_row(8, {8: .40, 10: .35}, fill={9: .10})
        rc = compare(ref, opt)
        prompt = rc["domains"]["prompt"]["code"]
        self.assertAlmostEqual(prompt["kl_max"], .25 * L(3.5), places=12)
        self.assertEqual(prompt["top1_agreement"], 1.0)
        self.assertEqual(rc["verdict"], "fail")
        opt["items"]["code-1"]["prompt_rows"][1]["fill"] = []  # the opt-in arm never scored token 9
        rc = compare(ref, opt, {"max_kl_mean": 1.0, "min_top1": 1.0})
        prompt = rc["domains"]["prompt"]["code"]
        self.assertEqual((prompt["kl_positions"], prompt["top1_positions"], prompt["unresolved"]), (2, 3, 1))
        self.assertEqual([(c["check"], c["passed"]) for c in rc["checks"] if c["path"] == "prompt"],
                         [("max_kl_mean", False), ("min_top1", True)])
        ref, opt = arms()  # decode rows have no fills: different listed tokens leave KL unresolved there
        opt["items"]["code-1"]["decode_rows"][2] = decode_row(9, "c", {"c": .7, "b": .2}, "decode")
        decode = compare(ref, opt)["domains"]["decode"]["code"]
        self.assertEqual((decode["kl_positions"], decode["top1_positions"], decode["unresolved"]), (1, 2, 1))

    def test_decode_restarts_count_against_coverage(self):
        ref, opt = arms()
        opt["items"]["code-1"]["decode_rows"][0] = decode_row(8, "b", {"a": .3, "b": .6}, "prefill")
        self.assertEqual(compare(ref, opt)["verdict"], "pass")  # every arm's first row is a prompt pass
        opt["items"]["code-1"]["decode_rows"][1] = decode_row(9, "c", {"b": .3, "c": .5, "a": .1}, "prefill")
        rc = compare(ref, opt)
        self.assertEqual({k: rc["domains"]["decode"]["code"][k] for k in ("eligible", "kl_positions", "restart")},
                         {"eligible": 2, "kl_positions": 1, "restart": 1})
        self.assertEqual(rc["verdict"], "fail")  # half the decode positions were not decoded
        self.assertEqual(compare(ref, opt, dict(GATES, min_coverage=0.5))["verdict"], "pass")
        opt["items"]["code-1"]["decode_rows"][2]["src"] = "prefill"
        rc = compare(ref, opt, dict(GATES, min_coverage=0.0))
        self.assertEqual(rc["domains"]["decode"]["code"]["top1_positions"], 0)
        self.assertEqual(rc["verdict"], "fail")  # nothing measured never passes

    def test_tool_margins_need_both_values_on_their_own_path(self):
        ref, opt = arms()
        opt["items"]["tool-1"]["decode_rows"][1]["src"] = "prefill"
        rc = compare(ref, opt)
        self.assertEqual([t["status"] for t in rc["tool_margins"]], ["scored", "unqualified"])
        self.assertEqual(rc["verdict"], "fail")
        ref, opt = arms()
        for arm in (ref, opt):  # a singleton row: no rival, so no margin
            arm["items"]["tool-1"]["prompt_rows"][1] = prompt_row(12, {12: .55})
        rc = compare(ref, opt)
        self.assertEqual([t["status"] for t in rc["tool_margins"]], ["unqualified", "scored"])
        self.assertEqual(rc["verdict"], "fail")
        ref, opt = arms()  # the opt-in arm decodes another token and does not list the forced one: no margin
        opt["items"]["tool-1"]["decode_rows"][1] = decode_row(13, "c", {"c": .6, "d": .3}, "decode")
        rc = compare(ref, opt)
        self.assertEqual([(t["status"], t["flipped"]) for t in rc["tool_margins"]],
                         [("scored", False), ("unqualified", True)])
        self.assertEqual(rc["verdict"], "fail")
        rc = compare(*arms(), dict(GATES, tool_max_margin=0.1))  # both margins are ln(.55/.45) = 0.2
        self.assertEqual([t["status"] for t in rc["tool_margins"]], ["wide", "wide"])
        self.assertEqual(rc["verdict"], "fail")
        self.assertEqual(compare(*arms(), dict(GATES, tool_max_margin=0.3))["verdict"], "pass")
        rc = compare(*arms(), dict(GATES, tool_max_margin=None))  # no agreed bound: a diagnostic, never a pass
        self.assertEqual([t["status"] for t in rc["tool_margins"]], ["unbounded", "unbounded"])
        self.assertEqual([c["passed"] for c in rc["checks"] if c["check"] == "max_tool_flips"], [False])

    def test_tool_flips_compare_each_paths_own_choices(self):
        for opt_probs, flipped in (({12: .45, 13: .55}, False), ({12: .55, 13: .45}, True)):
            with self.subTest(flipped=flipped):
                ref, opt = arms()  # the reference's prompt pass prefers 13, though it decoded 12
                ref["items"]["tool-1"]["prompt_rows"][1] = prompt_row(12, {12: .45, 13: .55})
                opt["items"]["tool-1"]["prompt_rows"][1] = prompt_row(12, opt_probs)
                rc = compare(ref, opt, dict(GATES, tool_max_margin=0.3))
                self.assertEqual([(t["status"], t["flipped"]) for t in rc["tool_margins"]],
                                 [("reference_missed", flipped), ("scored", False)])
                self.assertEqual(rc["verdict"], "fail")

    def test_invalid_rows_fail_loudly(self):
        def row(r, o):
            return o["items"]["code-1"]["prompt_rows"][1]
        cases = {"no listed alternatives": lambda r, o: row(r, o).update(top=[]),
                 "finite and at most 0": lambda r, o: row(r, o)["top"].append([20, float("nan")]),
                 "at most 0": lambda r, o: row(r, o)["top"].append([20, 0.5]),
                 "listed twice": lambda r, o: row(r, o)["top"].append([9, L(.01)]),
                 "sum past 1": lambda r, o: row(r, o)["top"].append([20, L(.2)]),
                 "keyed by int": lambda r, o: row(r, o)["top"].append(["9", L(.01)]),
                 "best token": lambda r, o: row(r, o).update(best=9),
                 "own, forced": lambda r, o: row(r, o).update(id=9, lp=L(.3)),
                 "decode row": lambda r, o: o["items"]["code-1"]["decode_rows"][1].update(text="z"),
                 "pack's 3 tokens": lambda r, o: [a["items"]["code-1"]["free_ids"].pop() for a in (r, o)]}
        for message, spoil in cases.items():
            with self.subTest(message=message):
                ref, opt = arms()
                spoil(ref, opt)
                with self.assertRaisesRegex(QualityError, message.replace("decode row", "match its alternatives")):
                    compare(ref, opt)

    def test_provenance_is_required(self):
        for field, bad in [(f, None) for f in PROVENANCE] + [("head", "abc123"), ("checkpoint", "/opt/models/x"),
                                                              ("device", "box 1"), ("switch", "--template=/opt/t.j2"),
                                                              ("checkpoint", "m=/opt/m"), ("switch", "../x")]:
            with self.subTest(field=field, bad=bad):
                ref, opt = arms()
                opt["provenance"][field] = bad
                with self.assertRaisesRegex(QualityError, f"optin arm: provenance {field}"):
                    compare(ref, opt)

    def test_untrustworthy_inputs_fail_loudly(self):
        cases = {"followed another": lambda r, o: o["items"]["code-1"].update(forced_sha256=digest([7, 9])),
                 "no prompt_rows": lambda r, o: o["items"]["code-1"].pop("prompt_rows"),
                 "another prompt pack": lambda r, o: o.update(pack_sha256="c" * 64),
                 "not a reference arm": lambda r, o: r.update(arm="optin"),
                 "do not cover": lambda r, o: o["items"]["code-1"]["decode_rows"].pop(),
                 "same paths": lambda r, o: o.update(paths=["prompt"])}
        for message, spoil in cases.items():
            with self.subTest(message=message):
                ref, opt = arms()
                spoil(ref, opt)
                with self.assertRaisesRegex(QualityError, message):
                    compare(ref, opt)
        ref, opt = arms()
        opt["filled_against"] = "0" * 64
        with self.assertRaisesRegex(QualityError, "filled against"):
            qr_receipt.compare(ref, opt, PACK, SHA, GATES)
        with self.assertRaisesRegex(QualityError, "unknown thresholds"):
            compare(*arms(), {"max_kl": 1.0})

    def test_no_thresholds_is_ungated_and_an_unmeasured_limit_fails(self):
        rc = compare(*arms(), {})
        self.assertEqual((rc["verdict"], rc["checks"]), ("ungated", []))
        ref, opt = arms()
        ref["items"]["needle-64"]["free_text"] = "I cannot find it."
        for cover in (1.0, 0.0):  # nothing measured fails even when no coverage is asked for
            rc = compare(ref, opt, {"max_recall_losses": 0, "min_coverage": cover})
            self.assertEqual([(c["value"], c["measured"], c["passed"]) for c in rc["checks"]], [(0, 0, False)])
            self.assertEqual(rc["verdict"], "fail")

    def test_missing_or_non_int_decode_ids_non_list_fill_and_duplicate_paths_fail(self):
        cases = {
            "missing_decode_id_best": lambda r, o: (
                o["items"]["code-1"]["decode_rows"][1].pop("id"),
                o["items"]["code-1"]["decode_rows"][1].pop("best"),
            ),
            "null_decode_id_best": lambda r, o: o["items"]["code-1"]["decode_rows"][1].update(id=None, best=None),
            "bool_decode_id_best": lambda r, o: o["items"]["code-1"]["decode_rows"][1].update(id=True, best=True),
            "non_list_fill": lambda r, o: o["items"]["code-1"]["prompt_rows"][1].update(fill="bad"),
            "duplicate_paths": lambda r, o: (r.update(paths=["prompt", "prompt"]), o.update(paths=["prompt", "prompt"])),
        }
        for name, spoil in cases.items():
            with self.subTest(case=name):
                ref, opt = arms()
                spoil(ref, opt)
                with self.assertRaises(QualityError):
                    compare(ref, opt)

    def test_oversized_int_logprob_unhashable_text_bool_lp_and_bad_shapes_raise_quality_error(self):
        cases = {
            "oversized_int_logprob": lambda r, o: o["items"]["code-1"]["prompt_rows"][0]["top"].append([99, -(10**400)]),
            "unhashable_decode_text": lambda r, o: o["items"]["code-1"]["decode_rows"][1].update(text=["b"]),
            "bool_lp_zero": lambda r, o: (
                o["items"]["code-1"]["prompt_rows"][0].update(lp=False, top=[[7, 0]]),
                o["items"]["code-1"]["prompt_rows"][0].pop("fill", None),
            ),
            "bool_top_k_coercion": lambda r, o: (r.update(top_k=True), o.update(top_k=1)),
            "null_top_k": lambda r, o: (r.update(top_k=None), o.update(top_k=None)),
            "non_dict_items": lambda r, o: o.update(items=[]),
            "non_list_prompt_rows": lambda r, o: o["items"]["code-1"].update(prompt_rows=42),
            "bool_free_ids": lambda r, o: (
                r["items"]["needle-64"].update(free_ids=[True, 22], forced_sha256=digest([True, 22])),
                o["items"]["needle-64"].update(free_ids=[True, 22], forced_sha256=digest([True, 22])),
            ),
            "non_str_free_text": lambda r, o: o["items"]["needle-64"].update(free_text=123),
        }
        for name, spoil in cases.items():
            with self.subTest(case=name):
                ref, opt = arms()
                spoil(ref, opt)
                with self.assertRaises(QualityError):
                    if name == "non_dict_items":
                        qr_receipt.compare(ref, opt, PACK, SHA, GATES)
                    else:
                        compare(ref, opt)

    def test_invalid_threshold_types_booleans_nans_and_huge_ints_raise_quality_error(self):
        bad_limits = [
            {"min_coverage": True},
            {"min_coverage": "0.5"},
            {"min_coverage": 10**400},
            {"tool_max_margin": True},
            {"tool_max_margin": "1.0"},
            {"tool_max_margin": 10**400},
            {"max_kl_mean": float("nan")},
            {"max_kl_mean": -0.1},
            {"max_kl_mean": True},
            {"max_kl_p99": 10**400},
            {"min_top1": True},
            {"min_top1": 1.5},
            {"max_tool_flips": "0"},
            {"max_recall_losses": -1},
        ]
        for limits in bad_limits:
            with self.subTest(limits=limits):
                with self.assertRaises(QualityError):
                    compare(*arms(), limits)


if __name__ == "__main__":
    unittest.main()
