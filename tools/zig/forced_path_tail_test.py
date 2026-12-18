"""Raw tail scenario receipts, refusals and routing without a server or device."""
import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import forced_path_serve as sweep
import forced_path_tail as tail


def answer(ids: list[int], prompt: int, cached: int) -> dict:
    sha = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    return {"usage": {"prompt_tokens": prompt, "completion_tokens": len(ids), "prompt_tokens_details": {"cached_tokens": cached}},
            "tensorfold": {"token_ids": ids, "token_sha256": sha}}


def server(cached: list[int], prompt: int = 5000, ids: list[list[int]] | None = None):
    calls = []
    replies = iter(ids or [[4, 5], [4, 5], [4, 6], [7]])
    counts = iter(cached)

    def send(body: dict) -> dict:
        calls.append(body)
        return answer(next(replies), prompt, next(counts))
    return send, calls


class TailScenarioTest(unittest.TestCase):
    body = {"model": "m", "max_tokens": 8, "temperature": 0}

    def test_retained_cut_feeds_four_raw_replies_into_one_compared_receipt(self):
        send, calls = server([0, 4096, 4096, 0])
        result = tail.run(send, self.body, 480, 4096, sweep.parse_reply, "tail-retained")
        self.assertEqual([4, 5, 4, 5, 4, 6, 7], sweep.parse_reply(result)["ids"])
        self.assertEqual(4096, result["tensorfold"]["tail_scenario"]["suffix_cached"])
        self.assertTrue(all("prompt" in c and "messages" not in c and c["max_tokens"] == 8 for c in calls))
        fresh, repeat, suffix, prefix = (c["prompt"] for c in calls)
        self.assertEqual(fresh, repeat)
        self.assertEqual(fresh.split()[:-1], suffix.split()[:-2])
        self.assertNotEqual(fresh.split()[-1], suffix.split()[-1])
        self.assertEqual(fresh.split()[1:], prefix.split()[1:])
        self.assertNotEqual(fresh.split()[0], prefix.split()[0])

    def test_default_arm_needs_no_retention_and_the_tail_arm_does(self):
        send, _ = server([0, 0, 0, 0])
        self.assertEqual(7, len(sweep.parse_reply(tail.run(send, self.body, 480, 4096, sweep.parse_reply))["ids"]))
        send, _ = server([0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "not at the 4096-token natural cut"):
            tail.run(send, self.body, 480, 4096, sweep.parse_reply, "tail-retained")

    def test_unproven_states_are_refused(self):
        cases = [
            ([0, 0, 0, 0], 4200, None, "one natural cut needs 4352"),
            ([0, 0, 0, 0], 8192, None, "one natural cut needs"),
            ([5, 0, 0, 0], 5000, None, "needs a fresh server"),
            ([0, 0, 0, 0], 5000, [[4], [5], [6], [7]], "changed its reply"),
            ([0, 4096, 4096, 4096], 5000, None, "edit before the natural cut"),
        ]
        for cached, prompt, ids, message in cases:
            send, _ = server(cached, prompt, ids)
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                tail.run(send, self.body, 480, 4096, sweep.parse_reply)
        with self.assertRaisesRegex(ValueError, "unknown raw tail witness"):
            tail.run(server([0])[0], self.body, 480, 4096, sweep.parse_reply, "retained")

    def test_kernel_receipts_combine_only_when_every_reply_has_one(self):
        send, _ = server([0, 4096, 4096, 0])
        def check(reply: dict) -> dict:
            return {**sweep.parse_reply(reply), "witness": "a" * 64}
        result = tail.run(send, self.body, 480, 4096, check, "tail-retained")
        self.assertEqual(hashlib.sha256(",".join(["a" * 64] * 4).encode()).hexdigest(), result["tensorfold"]["kernel_sha256"])
        send, _ = server([0, 4096, 4096, 0])
        witnesses = iter(["a" * 64, None, None, None])
        def mixed(reply: dict) -> dict:
            return {**sweep.parse_reply(reply), "witness": next(witnesses)}
        with self.assertRaisesRegex(ValueError, "disagree on carrying"):
            tail.run(send, self.body, 480, 4096, mixed, "tail-retained")

    def test_tail_row_requires_the_raw_scenario_and_its_retention_witness(self):
        document = json.loads((Path(__file__).parent / "forced_path_qwen35.json").read_text())
        switch = next(x for x in document["switches"] if x["name"] == "TF_QWEN35_CUDA_TAIL")
        self.assertEqual({"scenario": "raw-tail"}, switch["requires"])
        self.assertEqual([{"value": "1", "expect": "equal", "witness": "tail-retained"}], switch["alternatives"])

    def test_server_sends_raw_tail_prompts_to_completions_with_the_case_witness(self):
        with patch.object(sweep, "free_port", return_value=18081):
            args = sweep.arguments(["--family", "qwen35", "--backend", "cuda", "--checkpoint", "ckpt", "--port", "18081"])
        urls, cached = [], iter([0, 4096, 4096, 0])

        class Response(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *rest):
                return False

        def urlopen(request, timeout=None):
            if isinstance(request, str):
                return Response(b"{}")
            urls.append((request.full_url, json.loads(request.data)))
            return Response(json.dumps(answer([3], 5000, next(cached))).encode())

        class Process:
            returncode = 0
            def poll(self):
                return None
            def terminate(self):
                pass
            def wait(self, timeout=None):
                return 0

        with patch.object(sweep.subprocess, "Popen", return_value=Process()), patch.object(sweep.urllib.request, "urlopen", urlopen):
            runner = sweep.Server(args)
            try:
                switch = {"name": "TF_QWEN35_CUDA_TAIL", "requires": {"scenario": "raw-tail"}}
                case = sweep.effective_case(switch, {"value": "1", "witness": "tail-retained"})
                self.assertEqual([3, 3, 3, 3], runner.call(switch, case)["ids"])
            finally:
                runner.close()
        self.assertEqual(4, len(urls))
        self.assertTrue(all(url == "http://127.0.0.1:18081/v1/completions" for url, _ in urls))
        self.assertTrue(all("prompt" in body and "messages" not in body for _, body in urls))


class TailBoundariesTest(unittest.TestCase):
    body = {"model": "m", "max_tokens": 8, "temperature": 0}
    switch = {"family": "qwen35", "backend": "cuda", "name": "TF_QWEN35_CUDA_TAIL", "requires": {"scenario": "raw-tail"}}

    def receipt(self, ids, enabled=False):
        counts = [0, 4096, 4096, 0] if enabled else [0, 0, 0, 0]
        send, _ = server(counts, ids=ids)
        return sweep.parse_reply(tail.run(send, self.body, 480, 4096, sweep.parse_reply, "tail-retained" if enabled else None))

    def compare(self, a, b):
        return sweep.result_line(self.switch, {"value": "1"}, a, b)

    def test_equal_flat_different_partitions_fail_at_the_fresh_local_token(self):
        a = self.receipt([[4], [4], [4, 4, 4], [5]])
        b = self.receipt([[4, 4], [4, 4], [4], [5]], True)
        self.assertEqual(a["ids"], b["ids"])
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertEqual([1, 1, 3, 1], a["tail_lengths"])
        self.assertEqual([2, 2, 1, 1], b["tail_lengths"])
        line, held = self.compare(a, b)
        self.assertFalse(held)
        self.assertIn("leg=fresh local=1 default=end alternative=4", line)

    def test_equal_partitions_pass_and_each_changed_leg_names_its_local_index(self):
        ids = [[4, 5], [4, 5], [6, 7], [8]]
        a, b = self.receipt(ids), self.receipt(ids, True)
        self.assertTrue(self.compare(a, b)[1])
        for leg, start in zip(tail.LEGS, [0, 2, 4, 6]):
            changed = {**b, "ids": list(b["ids"])}
            changed["ids"][start] = 99
            line, held = self.compare(a, changed)
            self.assertFalse(held)
            self.assertIn(f"leg={leg} local=0", line)

    def test_missing_and_corrupt_boundaries_are_refused(self):
        for lengths in [None, [], [1, 2, 4], [1, 1, 1, 1], [1, 1, -1, 6], [True, 2, 2, 2], [1.0, 2, 2, 2], "2,2,2,1"]:
            result = answer([1, 2, 1, 2, 3, 4, 5], 5000, 0)
            result["tensorfold"]["tail_scenario"] = {"reply_lengths": lengths}
            with self.subTest(lengths=lengths), self.assertRaisesRegex(RuntimeError, "reply lengths"):
                sweep.parse_reply(result)
        result["tensorfold"]["tail_scenario"] = []
        with self.assertRaisesRegex(RuntimeError, "tail_scenario"):
            sweep.parse_reply(result)
        a = sweep.parse_reply(answer([1, 2], 5000, 0))
        self.assertFalse(self.compare(a, a)[1])
        self.assertIn("invalid boundaries", self.compare(a, a)[0])

    def test_one_missing_boundary_receipt_never_counts_as_an_expected_difference(self):
        a = self.receipt([[4], [4], [4, 4, 4], [5]])
        b = {key: value for key, value in a.items() if key != "tail_lengths"}
        line, held = sweep.result_line(self.switch, {"value": "1", "expect": "different", "reason": "control"}, a, b)
        self.assertFalse(held)
        self.assertIn("invalid boundaries", line)


if __name__ == "__main__":
    unittest.main()
