"""Unit tests for TP>1 rank-group receipt assembly and workload profiles (#6216)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_receipt as pr
import perf_receipt_multi as prm

BASE_SHA = "a" * 40
HEAD_SHA = "b" * 40


def make_group_record(rank_group, arm, tok_s, workload="prefill", concurrency=4,
                      world_size=2, base_sha=BASE_SHA, head_sha=HEAD_SHA,
                      checkpoint_id="org/model@rev1", token_shift=0):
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
            {"index": 0, "arm": arm, "agg_tok_s": tok_s, "prefill_tok_s": tok_s * 10, "median_ttft_s": 0.25 if arm == "base" else 0.12, "wall_s": 1.0},
            {"index": 1, "arm": arm, "agg_tok_s": tok_s, "prefill_tok_s": tok_s * 10, "median_ttft_s": 0.25 if arm == "base" else 0.12, "wall_s": 1.0},
        ],
        "prompts": prompts,
    }
    rec["record_sha256"] = pr.sha256_bytes(pr.canonical_json(rec))
    return rec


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


    def test_record_group_refuses_rounds_below_one_before_any_request(self):
        with tempfile.TemporaryDirectory() as td:
            for arm in ("head", "base"):
                for rounds in ("0", "-1"):
                    argv = ["record-group", "--arm", arm, "--url", "http://127.0.0.1:9", "--rank-group", "rank-0",
                            "--world-size", "2", "--topology", "tp=2", "--checkpoint-id", "org/model@rev1",
                            "--chip", "chip", "--claim", "claim", "--base-sha", BASE_SHA, "--head-sha", HEAD_SHA,
                            "--rounds", rounds, "--out", str(Path(td) / "r.json")]
                    with self.assertRaisesRegex(ValueError, "--rounds must be >= 1"):
                        prm.main(argv)
            self.assertFalse((Path(td) / "r.json").exists())

if __name__ == "__main__":
    unittest.main()
