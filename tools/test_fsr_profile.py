import json
import unittest
from pathlib import Path
from fsr_profile import TraceError, analyze
from fsr_synthetic import generate


def fixture():
    out = [{"format": "tensorfold-fsr-v1", "layers": 2, "experts": 4,
            "slot_bytes": 10, "workload": "synthetic", "checkpoint": "synthetic-v1",
            "modes": {"target": [0, 1]}}]
    for wid in range(3):
        out += [{"event": "begin", "window": wid, "mode": "target"}]
        for layer in range(2):
            out += [{"event": "route", "window": wid, "layer": layer, "ids": [0, 1, 0]}]
        out += [{"event": "end", "window": wid}]
    return out + [{"event": "closed", "windows": 3}]


def run(events, budgets=(40,)):
    return analyze([json.dumps(x) for x in events], budgets, 10)


class LocalityTests(unittest.TestCase):
    def test_three_stage_trace_uses_each_stage_expert_count_and_six_widths(self):
        path = Path(__file__).resolve().parents[1] / "zig/src/core/fsr/fixtures/mtp-stages.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        stride = events[0]["slot_bytes"]
        events[0]["component_bytes"] = [5898240, 368640] * 3
        result = run(events, (15744 * stride + 3,))
        self.assertEqual(result["windows"], 2)
        fit = result["frontier"][0]
        self.assertEqual(fit["slots"], 15744)
        self.assertEqual(fit["unused_tail_bytes"], 3)
        self.assertEqual(fit["demands"], 84)
        self.assertEqual(fit["coalesced_read_requests"], 84 * 9)
        for bad in (0, True, "128"):
            broken = [dict(event) for event in events]
            broken[0]["mtp_experts"] = bad
            with self.subTest(bad=bad), self.assertRaises(TraceError):
                run(broken)
        for mode in ("range", "missing", "order"):
            broken = [dict(event) for event in events]
            if mode == "range":
                broken[-5]["ids"] = [128]
            elif mode == "missing":
                del broken[-4]
            else:
                broken[-4], broken[-3] = broken[-3], broken[-4]
            with self.subTest(mode=mode), self.assertRaises(TraceError):
                run(broken)

    def test_six_short_components_do_not_inherit_nine_request_accounting(self):
        events = fixture()
        events[0]["component_bytes"] = [4] * 6
        events[0]["slot_bytes"] = 24
        got = run(events, (96,))["frontier"][0]
        self.assertEqual(got["component_reads_without_coalescing"], 24)
        self.assertEqual(got["coalesced_read_requests"], 12)

    def test_main_trace_golden_remains_a_valid_profile_without_stage_metadata(self):
        path = Path(__file__).resolve().parents[1] / "zig/src/core/fsr/fixtures/flashnext-trace.jsonl"
        result = analyze(path.read_text().splitlines(), [8 << 30])
        self.assertEqual(result["windows"], 4)
        self.assertEqual(result["frontier"][0]["slots"], 2796)

    def test_synthetic_routes_are_complete_repeatable_and_preserve_raw_rows(self):
        for locality in ("uniform", "hot80", "sticky"):
            events = list(generate(2, locality, 1039, rows=3, streams=2, prompt=True))
            self.assertEqual(events, list(generate(2, locality, 1039, rows=3, streams=2, prompt=True)))
            self.assertEqual(events[0]["modes"], {"prompt": list(range(48)), "mtp": [48]})
            self.assertEqual(events[0]["slot_bytes"], 3072000)
            for route in (x for x in events if x.get("event") == "route"):
                self.assertEqual(len(route["ids"]), 30)
                for at in range(0, 30, 10):
                    self.assertEqual(len(set(route["ids"][at:at + 10])), 10)
            result = analyze([json.dumps(x) for x in events], [16 * 1024**3], tokens=6)
            self.assertEqual(result["windows"], 4)
            self.assertTrue(result["frontier"][0]["supported_window_fits"])

    def test_uniform_component_io_model_counts_coalescing_and_labels_predictions(self):
        events = fixture()
        events[0]["slot_bytes"] = 36
        events[0]["component_bytes"] = [4] * 9
        got = analyze([json.dumps(x) for x in events], [144], 1000, tokens=3, resident_tps=100,
                      read_latency_ns=100000)["frontier"][0]
        self.assertEqual(got["demands"], 12)
        self.assertAlmostEqual(got["hit_rate"], 2 / 3)
        self.assertEqual(got["component_reads_without_coalescing"], 36)
        self.assertEqual(got["coalesced_read_requests"], 18)
        self.assertEqual(got["mean_read_bytes"], 8)
        self.assertEqual(got["cold_bytes_per_token"], 48)
        self.assertGreater(got["serialized_batched_tps"], got["serialized_baseline_tps"])
        self.assertIn("uncalibrated", got["prediction"])

    def test_malformed_io_geometry_and_unmeasured_rates_refuse(self):
        for parts in ([4] * 8, [True] * 9, [4] * 9):
            events = fixture()
            events[0]["component_bytes"] = parts
            with self.subTest(parts=parts), self.assertRaises(TraceError):
                run(events)
        for kwargs in (dict(tokens=0), dict(resident_tps=float("nan")), dict(read_latency_ns=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(TraceError):
                analyze([json.dumps(x) for x in fixture()], [40], **kwargs)

    def test_hit_observations_preserve_union_and_whole_budget(self):
        result = run(fixture(), (41, 20, 10))
        self.assertEqual(result["observed_union_bytes"], 40)
        fits, pressure, refused = result["frontier"]
        self.assertEqual(fits["misses"], 4)
        self.assertEqual([x["misses"] for x in fits["per_window"]], [4, 0, 0])
        self.assertEqual(fits["unused_tail_bytes"], 1)
        self.assertTrue(fits["observed_union_fits"])
        self.assertEqual(pressure["misses"], 12)
        self.assertFalse(pressure["observed_union_fits"])
        self.assertFalse(refused["supported_window_fits"])
        self.assertNotIn("misses", refused)
        self.assertEqual(pressure["storage_seconds_lower_bound"], 12)

    def test_native_batch_rows_and_streams_remain_visible(self):
        events = fixture()
        events[1].update(rows=8, streams=3)
        result = run(events)
        self.assertEqual(result["growth"][0]["rows"], 8)
        self.assertEqual(result["growth"][0]["streams"], 3)
        for key, bad in (("rows", True), ("streams", 0)):
            events = fixture()
            events[1][key] = bad
            with self.subTest(key=key), self.assertRaises(TraceError):
                run(events)

    def test_truncation_missing_layer_duplicate_and_false_close_refuse(self):
        cases = [fixture()[:-1], fixture()[0:1] + fixture()[2:],
                 fixture()[:3] + fixture()[2:3] + fixture()[3:],
                 fixture()[:3] + fixture()[4:]]
        for events in cases:
            with self.subTest(events=events), self.assertRaises(TraceError):
                run(events)
        events = fixture()
        events[-1]["windows"] = 100
        with self.assertRaises(TraceError):
            run(events)

    def test_bad_metadata_and_forecasts_cannot_claim_actual_union(self):
        for key, value in (("slot_bytes", 0), ("experts", True), ("workload", "")):
            events = fixture()
            events[0][key] = value
            with self.subTest(key=key), self.assertRaises(TraceError):
                run(events)
        events = fixture()
        events[2]["event"] = "forecast"
        with self.assertRaises(TraceError):
            run(events)
        events = fixture()
        events[2]["ids"] = [4]
        with self.assertRaises(TraceError):
            run(events)

    def test_strict_types_bad_json_and_unfitted_ssd_rate_refuse_with_trace_error(self):
        with self.assertRaises(TraceError):
            analyze(["{not-json"], [40])
        for bad_tps in ("fast", 10**400):
            with self.subTest(resident_tps=bad_tps), self.assertRaises(TraceError):
                analyze([json.dumps(x) for x in fixture()], [40], resident_tps=bad_tps)
        with self.assertRaises(TraceError):
            analyze([json.dumps(x) for x in fixture()], [10], ssd_bytes_per_second=0)
        events = fixture()
        events[2]["window"] = False
        with self.assertRaises(TraceError):
            run(events)
        single = [fixture()[0], fixture()[1], fixture()[2], fixture()[3], fixture()[4],
                  {"event": "closed", "windows": True}]
        with self.assertRaises(TraceError):
            run(single)

    def test_huge_component_widths_and_extreme_rates_do_not_overflow_or_divide_by_zero(self):
        huge_part = 10**400
        events = fixture()
        events[0]["component_bytes"] = [huge_part] * 6
        events[0]["slot_bytes"] = huge_part * 6
        got = analyze([json.dumps(x) for x in events], [huge_part * 24], 10**400, tokens=3,
                      resident_tps=100, read_latency_ns=0)["frontier"][0]
        self.assertEqual(got["misses"], 4)
        self.assertIsNone(got["cold_bytes_per_token"])
        self.assertAlmostEqual(got["mean_read_bytes"], 4 * 1024 * 1024)

        normal = fixture()
        normal[0]["slot_bytes"] = 36
        normal[0]["component_bytes"] = [4] * 9
        underflow = analyze([json.dumps(x) for x in normal], [144], 10**400, tokens=3,
                            resident_tps=1e-320, read_latency_ns=0)["frontier"][0]
        self.assertEqual(underflow["storage_seconds_lower_bound"], 0.0)
        self.assertIsNone(underflow["storage_tokens_per_second_ceiling"])
        self.assertIsNone(underflow["serialized_baseline_tps"])
        self.assertIsNone(underflow["serialized_batched_tps"])

    def test_nonfinite_json_deep_nesting_and_nonstring_identity_refuse(self):
        lines = [json.dumps(x) for x in fixture()]
        lines[0] = lines[0][:-1] + ', "extra": NaN}'
        with self.assertRaises(TraceError):
            analyze(lines, [40])
        with self.assertRaises(TraceError):
            analyze(["[" * 1500 + "]" * 1500], [40])
        for field, bad in (("workload", True), ("workload", "   "), ("checkpoint", [1])):
            events = fixture()
            events[0][field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(TraceError):
                run(events)


if __name__ == "__main__":
    unittest.main()
