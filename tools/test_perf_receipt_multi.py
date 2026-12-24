"""Unit tests for TP>1 rank-group receipt assembly and workload profiles (#6216)."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_receipt as pr
import perf_receipt_multi as prm

BASE_SHA = "a" * 40
HEAD_SHA = "b" * 40
ABBA_SECONDS = {"base": (0, 3), "head": (1, 2)}  # when each arm's rounds start in base, head, head, base


def make_group_record(rank_group, arm, tok_s, workload="prefill", concurrency=4,
                      world_size=2, base_sha=BASE_SHA, head_sha=HEAD_SHA,
                      checkpoint_id="org/model@rev1", token_shift=0, seconds=None):
    pack, pack_sha = pr.load_pack(pr.DEFAULT_PACK)
    prompts = {}
    for i, item in enumerate(pack["prompts"]):
        tok_sha = f"{i + 1 + token_shift:064x}"
        out_sha = f"{i + 101 + token_shift:064x}"
        prompts[item["id"]] = {
            "tokens": 64, "prompt_tokens": 2048 if workload == "prefill" else 32,
            "cached_tokens": 1024 if workload == "warm-cache" else 0,
            "complete": True, "token_sha256": tok_sha, "output_sha256": out_sha,
            "tok_s": tok_s, "ttft_s": 0.25 if arm == "base" else 0.12,
        }
    rec = {
        "schema": "tf-receipt-rank-group-v1",
        "pack_id": pack["pack_id"],
        "pack_sha256": pack_sha,
        "generated_at_utc": "2026-12-06T23:00:00Z",
        "arm": arm,
        "rank_group": rank_group,
        "world_size": world_size,
        "topology": f"tp={world_size}",
        "git": {"base_sha": base_sha, "head_sha": head_sha},
        "binary_sha256": "c" * 64 if arm == "base" else "d" * 64,
        "checkpoint_id": checkpoint_id,
        "chip": "gb10-pair",
        "os": "linux",
        "arch": "aarch64",
        "claim": "TP=2 prefill and queue path improves throughput with bit-identical tokens.",
        "control": {"prompt_id": "prose_seeded", "base_token_sha256": "1" * 64, "alt_token_sha256": "2" * 64, "diverged": True} if arm == "base" else None,
        "workload": {
            "profile": workload,
            "cold_cache": workload != "warm-cache",
            "concurrency": concurrency,
            "draft": False,
            "prompt_lengths": {pid: d["prompt_tokens"] for pid, d in prompts.items()},
        },
        "rounds": [
            {"index": i, "arm": arm, "started_at_utc": f"2026-12-06T23:00:{sec:02d}.000000Z", "agg_tok_s": tok_s,
             "prefill_tok_s": tok_s * 10, "median_ttft_s": 0.25 if arm == "base" else 0.12, "wall_s": 1.0}
            for i, sec in enumerate(ABBA_SECONDS[arm] if seconds is None else seconds)
        ],
        "prompts": prompts,
    }
    rec["record_sha256"] = pr.sha256_bytes(pr.canonical_json(rec))
    return rec


def group_args(arm):
    parser = argparse.ArgumentParser()
    prm.add_subparsers(parser.add_subparsers(dest="cmd"))
    return parser.parse_args(["record-group", "--arm", arm, "--url", "http://127.0.0.1:1", "--rank-group", "tp2",
                              "--world-size", "2", "--topology", "tp=2", "--checkpoint-id", "org/model@rev1",
                              "--chip", "gb10-pair", "--claim", "TP=2 decodes with the same tokens.",
                              "--base-sha", BASE_SHA, "--head-sha", HEAD_SHA, "--out", "unused.json"])


def record_with_refusals(arm, refuse):
    """record-group on a fake server that refuses logprobs on the prompts `refuse` picks."""
    def fake_stream(url, model, prompt, draft, seed_override=None, api_key="", timeout=300):
        if refuse(prompt):
            body = json.dumps({"error": {"message": pr.LOGPROBS_REFUSAL, "type": "invalid_request_error"}})
            raise urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(body.encode()))
        seed = prompt.get("seed") if seed_override is None else seed_override
        tok = pr.sha256_bytes(f"{prompt['id']}:{seed}".encode())
        return {"tokens": 64, "prompt_tokens": 32, "cached_tokens": 0, "complete": True, "token_sha256": tok,
                "output_sha256": tok, "tok_s": 100.0, "ttft_s": 0.1, "wall_s": 1.0}
    orig = pr._stream_chat
    pr._stream_chat = fake_stream
    try:
        return prm.record_rank_group(group_args(arm))
    finally:
        pr._stream_chat = orig


class MultiRankReceiptTests(unittest.TestCase):
    def test_tp2_assemble_and_verify_passes(self):
        recs = [
            make_group_record("rank-0", "base", 100.0, workload="prefill", concurrency=4, world_size=2),
            make_group_record("rank-0", "head", 112.0, workload="prefill", concurrency=4, world_size=2),
            make_group_record("rank-1", "base", 100.2, workload="prefill", concurrency=4, world_size=2),
            make_group_record("rank-1", "head", 112.4, workload="prefill", concurrency=4, world_size=2),
        ]
        receipt = prm.assemble_rank_groups(recs, pairs=1)
        errs = prm.verify_assembled(receipt, expect_base=BASE_SHA, expect_head=HEAD_SHA,
                                    expect_world_size=2, expect_workload="prefill")
        self.assertEqual(errs, [])
        self.assertEqual(receipt["environment"]["rank_groups"], ["rank-0", "rank-1"])
        self.assertEqual(receipt["workload"]["concurrency"], 4)
        self.assertTrue(receipt["workload"]["cold_cache"])

    def test_warm_cache_workload_records_cold_cache_false(self):
        recs = [
            make_group_record("tp2-a", "base", 90.0, workload="warm-cache", concurrency=1, world_size=2),
            make_group_record("tp2-a", "head", 98.0, workload="warm-cache", concurrency=1, world_size=2),
        ]
        receipt = prm.assemble_rank_groups(recs)
        self.assertFalse(receipt["workload"]["cold_cache"])
        self.assertEqual(prm.verify_assembled(receipt, expect_world_size=2, expect_workload="warm-cache"), [])

    def test_refuses_git_sha_or_checkpoint_or_missing_arm_mismatch(self):
        b0 = make_group_record("rank-0", "base", 100.0)
        h0_bad_sha = make_group_record("rank-0", "head", 110.0, head_sha="f" * 40)
        with self.assertRaises(ValueError):
            prm.assemble_rank_groups([b0, h0_bad_sha])
        h0_bad_ckpt = make_group_record("rank-0", "head", 110.0, checkpoint_id="org/other@rev2")
        with self.assertRaises(ValueError):
            prm.assemble_rank_groups([b0, h0_bad_ckpt])
        with self.assertRaises(ValueError):
            prm.assemble_rank_groups([b0])

    def test_refuses_tampered_record_digest_and_token_divergence(self):
        b0 = make_group_record("rank-0", "base", 100.0)
        h0 = make_group_record("rank-0", "head", 110.0, token_shift=99)
        receipt = prm.assemble_rank_groups([b0, h0])
        errs = prm.verify_assembled(receipt)
        self.assertTrue(any("token" in e.lower() or "exact" in e.lower() for e in errs))
        b0_tampered = dict(b0)
        b0_tampered["chip"] = "tampered"
        with self.assertRaises(ValueError):
            prm.assemble_rank_groups([b0_tampered, make_group_record("rank-0", "head", 110.0)])

    def test_cli_assemble_via_perf_receipt(self):
        recs = [
            make_group_record("g0", "base", 100.0, workload="concurrent", concurrency=8, world_size=2),
            make_group_record("g0", "head", 108.0, workload="concurrent", concurrency=8, world_size=2),
        ]
        with tempfile.TemporaryDirectory() as td:
            p0 = Path(td) / "b.json"
            p1 = Path(td) / "h.json"
            out = Path(td) / "receipt.json"
            p0.write_text(json.dumps(recs[0]), encoding="utf-8")
            p1.write_text(json.dumps(recs[1]), encoding="utf-8")
            rc = pr.main(["assemble", str(p0), str(p1), "--out", str(out)])
            self.assertEqual(rc, 0)
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(prm.verify_assembled(loaded, expect_world_size=2, expect_workload="concurrent"), [])

    def test_assemble_refuses_a_record_file_with_a_non_finite_number(self):
        rec = make_group_record("g0", "head", 108.0)
        del rec["record_sha256"]
        with tempfile.TemporaryDirectory() as td:
            p0, p1, out = Path(td) / "b.json", Path(td) / "h.json", Path(td) / "receipt.json"
            p0.write_text(json.dumps(make_group_record("g0", "base", 100.0)), encoding="utf-8")
            for bad, literal in ((float("nan"), "NaN"), (float("inf"), "Infinity"), (float("inf"), "1e999")):
                with self.subTest(literal):
                    rec["rounds"][0]["agg_tok_s"] = bad
                    body = json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                    forged = dict(rec, record_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest())
                    p1.write_text(json.dumps(forged).replace("Infinity", literal), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        pr.main(["assemble", str(p0), str(p1), "--out", str(out)])
                    self.assertFalse(out.exists())

    def test_record_group_skips_a_refused_logprobs_prompt_on_both_arms(self):
        recs = [record_with_refusals(arm, lambda p: p.get("logprobs")) for arm in ("base", "head", "head", "base")]
        lp = next(p["id"] for p in pr.load_pack()[0]["prompts"] if p.get("logprobs"))
        self.assertEqual(recs[0]["prompts"][lp], {"skipped": pr.SKIP_REASON})
        receipt = prm.assemble_rank_groups(recs)
        self.assertEqual(receipt["prompts"][lp], {"base": {"skipped": pr.SKIP_REASON},
                                                  "head": {"skipped": pr.SKIP_REASON}})
        self.assertEqual(prm.verify_assembled(receipt, expect_world_size=2, allow_no_speedup=True), [])

    def test_record_group_raises_a_refusal_on_a_prompt_without_logprobs(self):
        with self.assertRaises(urllib.error.HTTPError):
            record_with_refusals("base", lambda p: p["id"] == "prose_greedy")

    def test_assemble_refuses_a_skip_on_one_arm(self):
        lp = next(p["id"] for p in pr.load_pack()[0]["prompts"] if p.get("logprobs"))
        base = make_group_record("g0", "base", 100.0)
        del base["record_sha256"]
        base["prompts"][lp] = {"skipped": pr.SKIP_REASON}
        base["record_sha256"] = pr.sha256_bytes(pr.canonical_json(base))
        with self.assertRaises(ValueError):
            prm.assemble_rank_groups([base, make_group_record("g0", "head", 110.0)])

    def test_assemble_lists_the_launches_rounds_in_the_order_they_ran(self):
        runs = [("base", 100.0, 5), ("head", 110.0, 20), ("head", 112.0, 40), ("base", 101.0, 55)]
        recs = [make_group_record("tp2", arm, tok_s, seconds=(sec,)) for arm, tok_s, sec in runs]
        receipt = prm.assemble_rank_groups([recs[2], recs[3], recs[0], recs[1]])
        self.assertEqual([(r["arm"], r["agg_tok_s"], int(r["started_at_utc"][17:19])) for r in receipt["rounds"]], runs)
        self.assertEqual(receipt["order"], ["base", "head", "head", "base"])
        self.assertEqual(receipt["summary"]["mean_base_tok_s"], 100.5)
        digests = receipt["rank_group_digests"]
        self.assertEqual([digests[k] for k in ("tp2:base", "tp2:head", "tp2:head:2", "tp2:base:2")],
                         [r["record_sha256"] for r in recs])
        self.assertEqual(prm.verify_assembled(receipt, expect_world_size=2), [])

    def test_assemble_refuses_rounds_that_did_not_alternate(self):
        for base, head in (((0, 1), (2, 3)), ((2, 3), (0, 1)), ((0,), (1,)), ((0, 3, 4), (1, 2))):
            with self.subTest(base=base, head=head):
                recs = [make_group_record("tp2", "base", 100.0, seconds=base),
                        make_group_record("tp2", "head", 110.0, seconds=head)]
                with self.assertRaisesRegex(ValueError, "ran (base|head), "):
                    prm.assemble_rank_groups(recs)

    def test_assemble_refuses_a_round_without_its_time(self):
        base = make_group_record("tp2", "base", 100.0)
        del base["record_sha256"], base["rounds"][0]["started_at_utc"]
        base["record_sha256"] = pr.sha256_bytes(pr.canonical_json(base))
        with self.assertRaisesRegex(ValueError, "started_at_utc"):
            prm.assemble_rank_groups([base, make_group_record("tp2", "head", 110.0)])

    def test_assemble_refuses_two_launches_of_an_arm_with_different_tokens(self):
        recs = [make_group_record("tp2", "base", 100.0, seconds=(0,)), make_group_record("tp2", "head", 110.0),
                make_group_record("tp2", "base", 100.0, seconds=(3,), token_shift=7)]
        with self.assertRaisesRegex(ValueError, "base token_sha256 divergence"):
            prm.assemble_rank_groups(recs)

    def test_verify_assembled_rejects_bool_world_size_null_sections_and_bad_digests(self):
        recs = [make_group_record("g0", "base", 100.0), make_group_record("g0", "head", 110.0)]
        receipt = prm.assemble_rank_groups(recs)

        bool_ws = json.loads(json.dumps(receipt))
        bool_ws["environment"]["world_size"] = True
        errs = prm.verify_assembled(bool_ws, expect_world_size=1)
        self.assertTrue(any("world_size" in e for e in errs))

        for field in ("environment", "workload", "rank_group_digests"):
            with self.subTest(null_field=field):
                broken = json.loads(json.dumps(receipt))
                broken[field] = None
                errs = prm.verify_assembled(broken)
                self.assertTrue(errs)

        bad_digest = json.loads(json.dumps(receipt))
        bad_digest["rank_group_digests"]["g0:base"] = ""
        errs = prm.verify_assembled(bad_digest)
        self.assertTrue(any("rank_group_digests" in e for e in errs))

    def test_assemble_rejects_empty_rounds_extra_prompts_and_workload_flag_mismatch(self):
        b0 = make_group_record("g0", "base", 100.0)
        h0 = make_group_record("g0", "head", 110.0)
        del h0["record_sha256"]
        h0["prompts"]["extra_prompt"] = dict(next(iter(h0["prompts"].values())))
        h0["record_sha256"] = pr.sha256_bytes(pr.canonical_json(h0))
        with self.assertRaises(ValueError):
            prm.assemble_rank_groups([b0, h0])

        h_empty = make_group_record("g0", "head", 110.0)
        del h_empty["record_sha256"]
        h_empty["rounds"] = []
        h_empty["record_sha256"] = pr.sha256_bytes(pr.canonical_json(h_empty))
        with self.assertRaises(ValueError):
            prm.assemble_rank_groups([b0, h_empty])

        h_draft = make_group_record("g0", "head", 110.0)
        del h_draft["record_sha256"]
        h_draft["workload"]["draft"] = True
        h_draft["record_sha256"] = pr.sha256_bytes(pr.canonical_json(h_draft))
        with self.assertRaises(ValueError):
            prm.assemble_rank_groups([b0, h_draft])

        args = group_args("base")
        args.rounds = 0
        with self.assertRaises(ValueError):
            prm.record_rank_group(args)

    def test_concurrent_round_counts_a_stream_without_usage_as_no_tokens(self):
        cut = {"tokens": None, "prompt_tokens": None, "cached_tokens": None, "complete": False,
               "token_sha256": "", "output_sha256": "", "tok_s": 0.0, "ttft_s": 0.1, "wall_s": 1.0}
        whole = dict(cut, tokens=64, prompt_tokens=32, cached_tokens=0, complete=True)
        orig = pr._stream_chat
        pr._stream_chat = lambda url, model, prompt, *rest, **kw: dict(cut if prompt["id"] == "b" else whole)
        try:
            out = prm._run_concurrent_round("http://127.0.0.1:9", "m", [{"id": "a"}, {"id": "b"}], False, "", 2)
        finally:
            pr._stream_chat = orig
        self.assertFalse(out["prompts"]["b"]["complete"])
        self.assertGreater(out["agg_tok_s"], 0)
        self.assertGreater(out["prefill_tok_s"], 0)


if __name__ == "__main__":
    unittest.main()
