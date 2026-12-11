"""Cache-pressure receipts and refusal controls without a server or device."""
import copy
import unittest
import forced_path_cache as cache


class CacheScenarioTest(unittest.TestCase):
    def test_six_turns_admission_pressure_and_observed_victim(self):
        calls = []
        counts = iter([0, 200, 0, 190, 0, 180, 0, 0])
        def send(body):
            calls.append(copy.deepcopy(body))
            return {"usage": {"prompt_tokens_details": {"cached_tokens": next(counts)}}, "tensorfold": {}}
        body = {"messages": [{"role": "user", "content": "Name an element."}], "max_tokens": 8}
        result = cache.run(send, body, 2, 8, lambda reply: None)
        self.assertEqual(8, len(calls))
        self.assertTrue(all(len(c["messages"]) == 11 for c in calls))
        self.assertEqual(calls[0]["messages"], calls[-1]["messages"])
        self.assertNotEqual(calls[2]["messages"], calls[4]["messages"])
        self.assertEqual(8, calls[-1]["max_tokens"])
        self.assertEqual(2, result["tensorfold"]["cache_scenario"]["admitted_pressure_conversations"])

    def test_no_admission_and_no_observed_eviction_are_refused(self):
        body = {"messages": [{"role": "user", "content": "Name an element."}], "max_tokens": 8}
        for count, message in [(0, "did not admit"), (100, "no evicted prefix")]:
            def send(body):
                return {"usage": {"prompt_tokens_details": {"cached_tokens": count}}, "tensorfold": {}}
            with self.assertRaisesRegex(ValueError, message):
                cache.run(send, body, 2, 8, lambda reply: None)


if __name__ == "__main__":
    unittest.main()
