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


if __name__ == "__main__":
    unittest.main()
