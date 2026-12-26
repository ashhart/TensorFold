"""Unit tests for tools/v150_proof_report.py (TensorFold-only v1.5.0 proof report builder)."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import v150_proof_report as mod

H_STATE = "a" * 64
H_CONT = "b" * 64
H_PLAIN = "c" * 64
H_SOLO = "d" * 64
H_SESS = "e" * 64


def _first_run_doc():
    return {
        "schema_version": "tf.first_run_check.v1",
        "status": "PASS",
        "code_rev": "a2f12bae6ce7",
        "within_ten_min_budget": True,
        "total_wall_ms": 1420.5,
        "checks": {
            "binary": {"binary_name": "tensorfold", "version": "1.5.0", "cold_startup_ms": 48.2},
            "models": {"selected_model": "mlx-community/Qwen3.5-2B-MLX-4bit", "model_count": 1},
            "agent_session": {
                "checked": True, "turn1_ttft_ms": 312.4, "turn2_ttft_ms": 41.8,
                "silent_tool_drops": 0, "session_sha256": H_SESS,
            },
            "memory": {"latency_ms": 2.1, "energy": {"power_watts": 19.5, "joules": 42.0}},
            "freeze_thaw": {
                "checked": True, "exact_match": True, "state_hash": H_STATE,
                "continuation_hash": H_CONT, "freeze_ms": 12.0, "thaw_ms": 9.5,
            },
        },
    }


def _agent_trace_doc():
    return {
        "schema_version": "tf.agent_trace_bench.v1",
        "status": "PASS",
        "code_rev": "a2f12bae6ce7",
        "model": "mlx-community/Qwen3.5-2B-MLX-4bit",
        "summary": {
            "turns_completed": 48,
            "cold_turn1_ttft_ms": 295.0,
            "warm_turns_ttft_p50_ms": 38.4,
            "warm_prefix_reuse_ratio": 0.9125,
            "mean_decode_tok_s": 84.2,
            "session_wall_ms": 18420.0,
            "silent_tool_drops": 0,
            "malformed_tool_calls": 0,
            "greedy_hash_invariant": True,
            "session_sha256": H_SESS,
            "freeze_resume": {
                "checked": True, "exact_match": True, "state_hash": H_STATE,
                "continuation_hash": H_CONT, "freeze_ms": 14.2, "thaw_ms": 10.1,
            },
        },
    }


def _session_proof_doc():
    return {
        "schema_version": "tf.v150_agent_state_proof.v1",
        "status": "PASS",
        "commit_sha": "a2f12bae6ce7",
        "model": {"label": "mlx-community/Qwen3.5-2B-MLX-4bit"},
        "freeze_thaw": {
            "greedy": {
                "exact_match": True, "control_hash": H_CONT, "continuation_hash": H_CONT,
                "state_hash": H_STATE, "freeze_ms": 11.4, "thaw_ms": 8.7,
                "compression_ratio": 2.65, "ed25519_verified": True,
            },
            "seeded": {
                "exact_match": True, "control_hash": H_CONT, "continuation_hash": H_CONT,
                "state_hash": H_STATE, "freeze_ms": 11.8, "thaw_ms": 8.9,
            },
        },
        "fork": {"branch_count": 8, "all_exact_match": True, "all_receipts_verified": True, "all_chains_verified": True},
        "drafted_vs_plain": {
            "exact_match": True, "plain_hash": H_PLAIN, "drafted_hash": H_PLAIN,
            "tokens_compared": 256, "acceptance_rate": 0.78, "speedup": 2.15,
        },
        "concurrent_vs_solo": {
            "exact_match": True, "solo_hash": H_SOLO, "concurrent_hash": H_SOLO,
            "concurrency": 4, "tokens_compared": 256, "aggregate_tok_s": 192.4,
        },
        "tamper_checks": {"ed25519_tamper_rejected": True, "chain_tamper_rejected": True},
    }


def _energy_doc():
    return {
        "schema_version": "tf.energy_receipt.v1",
        "status": "PASS",
        "commit_sha": "a2f12bae6ce7",
        "model": "mlx-community/Qwen3.5-2B-MLX-4bit",
        "total_joules": 120.0,
        "completed_tasks": 4,
        "joules_per_task": 30.0,
        "power_watts": 24.5,
    }


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


class V150ProofReportTests(unittest.TestCase):
    def test_full_bundle_renders_deterministic_markdown_and_json_with_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fr = _write_json(root / "first-run.json", _first_run_doc())
            at = _write_json(root / "agent-trace.json", _agent_trace_doc())
            sp = _write_json(root / "session-proof.json", _session_proof_doc())
            en = _write_json(root / "energy.json", _energy_doc())
            out_md = root / "out" / "proof.md"
            out_json = root / "out" / "proof.json"

            rc1 = mod.main([
                "--first-run", str(fr), "--agent-trace", str(at), "--session-proof", str(sp),
                "--energy", str(en), "--out", str(out_md), "--json-out", str(out_json),
            ])
            self.assertEqual(rc1, 0)
            md1 = out_md.read_text(encoding="utf-8")
            js1 = out_json.read_text(encoding="utf-8")

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc2 = mod.main([
                    "--first-run", str(fr), "--agent-trace", str(at),
                    "--session-proof", str(sp), "--energy", str(en), "--json",
                ])
            self.assertEqual(rc2, 0)
            self.assertEqual(stdout_buf.getvalue(), js1)

            data = json.loads(js1)
            self.assertEqual(data["status"], "PASS")
            self.assertTrue(data["tensorfold_only"])
            self.assertEqual(len(data["inputs_sha256"]), 64)
            for key in (
                "fresh_vs_resumed", "drafted_vs_plain", "concurrent_vs_solo",
                "energy_per_completed_task", "cold_install_to_first_token", "agent_trace",
            ):
                self.assertEqual(data["sections"][key]["status"], "VERIFIED", key)
            self.assertEqual(data["sections"]["energy_per_completed_task"]["joules_per_task"], 30.0)
            self.assertEqual(data["sections"]["fresh_vs_resumed"]["fork_branches"], 8)
            self.assertEqual(data["sections"]["concurrent_vs_solo"]["concurrency"], 4)
            self.assertIn(data["inputs_sha256"], md1)
            self.assertNotIn("NOT_SUPPLIED", md1)
            self.assertNotIn("\u2014", md1)

    def test_partial_bundle_marks_omitted_sections_not_supplied_without_inventing_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fr_doc = _first_run_doc()
            fr_doc["checks"]["freeze_thaw"] = None
            fr_doc["checks"]["memory"] = {"latency_ms": 1.5}
            fr = _write_json(root / "first-run.json", fr_doc)

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = mod.main(["--first-run", str(fr), "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(out_buf.getvalue())
            self.assertEqual(data["sections"]["cold_install_to_first_token"]["status"], "VERIFIED")
            for missing in ("fresh_vs_resumed", "drafted_vs_plain", "concurrent_vs_solo", "energy_per_completed_task", "agent_trace"):
                self.assertEqual(data["sections"][missing], {"status": "NOT_SUPPLIED"})

            md_buf = io.StringIO()
            with contextlib.redirect_stdout(md_buf):
                rc_md = mod.main(["--first-run", str(fr)])
            self.assertEqual(rc_md, 0)
            self.assertEqual(md_buf.getvalue().count("`NOT_SUPPLIED`"), 5)

    def test_rejects_exact_match_false_and_hash_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            bad_exact = _session_proof_doc()
            bad_exact["freeze_thaw"]["greedy"]["exact_match"] = False
            p1 = _write_json(root / "bad_exact.json", bad_exact)
            err1 = io.StringIO()
            with contextlib.redirect_stderr(err1):
                self.assertEqual(mod.main(["--session-proof", str(p1)]), 1)
            self.assertIn("exact_match", err1.getvalue())

            bad_hash = _session_proof_doc()
            bad_hash["freeze_thaw"]["greedy"]["continuation_hash"] = "f" * 64
            p2 = _write_json(root / "bad_hash.json", bad_hash)
            err2 = io.StringIO()
            with contextlib.redirect_stderr(err2):
                self.assertEqual(mod.main(["--session-proof", str(p2)]), 1)
            self.assertIn("hash mismatch", err2.getvalue())

            bad_draft = _session_proof_doc()
            bad_draft["drafted_vs_plain"]["drafted_hash"] = "0" * 64
            p3 = _write_json(root / "bad_draft.json", bad_draft)
            err3 = io.StringIO()
            with contextlib.redirect_stderr(err3):
                self.assertEqual(mod.main(["--session-proof", str(p3)]), 1)
            self.assertIn("hash mismatch", err3.getvalue())

    def test_rejects_nan_inf_negative_and_inconsistent_energy_or_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            p_nan = root / "nan.json"
            p_nan.write_text(
                '{"status":"PASS","model":"qwen","commit_sha":"abc123","total_joules":NaN,"completed_tasks":1}\n',
                encoding="utf-8",
            )
            err_nan = io.StringIO()
            with contextlib.redirect_stderr(err_nan):
                self.assertEqual(mod.main(["--energy", str(p_nan)]), 1)
            self.assertIn("non-finite", err_nan.getvalue())

            p_inf = root / "inf.json"
            p_inf.write_text(
                '{"status":"PASS","model":"qwen","commit_sha":"abc123","total_wall_ms":Infinity}\n',
                encoding="utf-8",
            )
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--first-run", str(p_inf)]), 1)

            neg_en = _energy_doc()
            neg_en["total_joules"] = -5.0
            p_neg = _write_json(root / "neg.json", neg_en)
            err_neg = io.StringIO()
            with contextlib.redirect_stderr(err_neg):
                self.assertEqual(mod.main(["--energy", str(p_neg)]), 1)
            self.assertIn("non-negative", err_neg.getvalue())

            neg_lat = _first_run_doc()
            neg_lat["total_wall_ms"] = -1.0
            p_nlat = _write_json(root / "neg_lat.json", neg_lat)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--first-run", str(p_nlat)]), 1)

            bad_jpt = _energy_doc()
            bad_jpt["joules_per_task"] = 5.0
            p_jpt = _write_json(root / "bad_jpt.json", bad_jpt)
            err_jpt = io.StringIO()
            with contextlib.redirect_stderr(err_jpt):
                self.assertEqual(mod.main(["--energy", str(p_jpt)]), 1)
            self.assertIn("inconsistent", err_jpt.getvalue())

    def test_rejects_missing_metadata_and_competitor_engine_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            no_model = _energy_doc()
            del no_model["model"]
            p_nm = _write_json(root / "no_model.json", no_model)
            err_nm = io.StringIO()
            with contextlib.redirect_stderr(err_nm):
                self.assertEqual(mod.main(["--energy", str(p_nm)]), 1)
            self.assertIn("model", err_nm.getvalue())

            no_commit = _energy_doc()
            del no_commit["commit_sha"]
            p_nc = _write_json(root / "no_commit.json", no_commit)
            err_nc = io.StringIO()
            with contextlib.redirect_stderr(err_nc):
                self.assertEqual(mod.main(["--energy", str(p_nc)]), 1)
            self.assertIn("commit_sha", err_nc.getvalue())

            for engine in ("vLLM", "llama.cpp", "Ollama", "SGLang", "TensorRT-LLM", "mlx-lm"):
                leaked = _energy_doc()
                leaked["notes"] = f"compared against {engine} on desktop"
                p_leak = _write_json(root / f"leak_{engine.replace('.', '_')}.json", leaked)
                err_l = io.StringIO()
                with contextlib.redirect_stderr(err_l):
                    self.assertEqual(mod.main(["--energy", str(p_leak)]), 1)
                self.assertIn("external engine name", err_l.getvalue())

            report = mod.build_report({"energy": str(_write_json(root / "clean.json", _energy_doc()))})
            report["models"] = ["vllm-leaked-model"]
            with self.assertRaises(mod.ProofValidationError):
                mod.render_outputs(report)

    def test_allows_legitimate_tensorfold_model_names_and_rejects_hygiene_and_cli_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok_doc = _energy_doc()
            ok_doc["model"] = "meta-llama/Llama-3.3-70B-EXL3-MLX-4bit"
            p_ok = _write_json(root / "ok.json", ok_doc)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(mod.main(["--energy", str(p_ok), "--json"]), 0)

            leaked_path = _energy_doc()
            leaked_path["model"] = "/Us" "ers/alice/models/qwen"
            p_hp = _write_json(root / "homepath.json", leaked_path)
            err_hp = io.StringIO()
            with contextlib.redirect_stderr(err_hp):
                self.assertEqual(mod.main(["--energy", str(p_hp)]), 1)
            self.assertIn("home-directory", err_hp.getvalue())

            err_empty = io.StringIO()
            with contextlib.redirect_stderr(err_empty):
                self.assertEqual(mod.main([]), 1)
            self.assertIn("at least one receipt", err_empty.getvalue())

            err_missing = io.StringIO()
            with contextlib.redirect_stderr(err_missing):
                self.assertEqual(mod.main(["--energy", str(root / "does-not-exist.json")]), 1)
            self.assertIn("not found", err_missing.getvalue())

            bad_json = root / "broken.json"
            bad_json.write_text("{not-json", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--energy", str(bad_json)]), 1)

            dup_json = root / "dup.json"
            dup_json.write_text('{"model":"a","model":"b","commit_sha":"1","total_joules":1}\n', encoding="utf-8")
            err_dup = io.StringIO()
            with contextlib.redirect_stderr(err_dup):
                self.assertEqual(mod.main(["--energy", str(dup_json)]), 1)
            self.assertIn("duplicate JSON key", err_dup.getvalue())

    def test_parity_flag_computed_energy_and_bounds_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parity_doc = {
                "status": "PASS", "model": "qwen3.5", "commit_sha": "abc1234",
                "drafted_vs_plain": {"exact_match": True, "plain_hash": H_PLAIN, "drafted_hash": H_PLAIN, "tokens_compared": 128},
                "concurrent_vs_solo": {"exact_match": True, "solo_hash": H_SOLO, "concurrent_hash": H_SOLO, "concurrency": 8},
            }
            en_doc = {"status": "PASS", "model": "qwen3.5", "commit_sha": "abc1234", "total_joules": 90.0, "completed_tasks": 3}
            p_par = _write_json(root / "parity.json", parity_doc)
            p_en = _write_json(root / "energy_calc.json", en_doc)
            out_js = root / "out.json"
            self.assertEqual(mod.main(["--parity", str(p_par), "--energy", str(p_en), "--json", "--out", str(out_js)]), 0)
            data = json.loads(out_js.read_text(encoding="utf-8"))
            self.assertEqual(data["sections"]["energy_per_completed_task"]["joules_per_task"], 30.0)
            self.assertEqual(data["sections"]["drafted_vs_plain"]["source_receipt"], "parity")
            self.assertEqual(data["sections"]["concurrent_vs_solo"]["concurrency"], 8)

            bad_conc = json.loads(json.dumps(parity_doc))
            bad_conc["concurrent_vs_solo"]["concurrency"] = 1
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--parity", str(_write_json(root / "bad_c.json", bad_conc))]), 1)

            bad_status = _energy_doc()
            bad_status["status"] = "FAIL"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--energy", str(_write_json(root / "bad_s.json", bad_status))]), 1)

            bad_ip = _energy_doc()
            bad_ip["model"] = "host-10.20.30.40-model"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--energy", str(_write_json(root / "bad_ip.json", bad_ip))]), 1)

            nested = {"status": "PASS", "model": "qwen", "commit_sha": "abc", "total_joules": 1.0}
            cur = nested
            for _ in range(36):
                cur["next"] = {}
                cur = cur["next"]
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(mod.main(["--energy", str(_write_json(root / "deep.json", nested))]), 1)

if __name__ == "__main__":
    unittest.main()
