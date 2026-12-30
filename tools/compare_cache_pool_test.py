import copy
import json
from pathlib import Path
import tempfile
import unittest

import compare_cache_pool as check


class ReceiptTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.receipt = Path(tmp.name) / "run.jsonl"
        self.records = [dict(event="setup", binary="0"*64, rounds=1, variants=["a", "b"], total_mib=192, shared=False)]
        for name in ("a", "b"):
            for stage in ("first", "repeat"):
                self.records.append(dict(event="reply", phase=f"0-{name}-{stage}", server=name,
                                         ids=[1], token_sha256=check.digest(b"[1]"), seconds=1.2,
                                         request_sha="a"*64, text_sha256="b"*64, finish="stop",
                                         usage=dict(prompt_tokens=15, completion_tokens=1, total_tokens=16,
                                                    prompt_tokens_details=dict(cached_tokens=0))))

    def read(self):
        self.receipt.write_text("".join(json.dumps(r) + "\n" for r in self.records))
        return check.read(self.receipt)

    def check_reply_servers(self):
        check.verify(self.read(), self.read())
        for row in self.records:
            if row["event"] != "reply":
                continue
            phase, server = row["phase"], row["server"]
            row["server"] = "b" if server == "a" else "a"
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, f"server.*{phase}"):
                check.verify(self.read(), self.read())
            row["server"] = server

    def test_pool_reply_servers(self):
        self.check_reply_servers()

    def test_missing_reply_server(self):
        del self.records[1]["server"]
        with self.assertRaisesRegex(ValueError, "server.*0-a-first"):
            check.verify(self.read(), self.read())

    def test_reject_duplicate_and_missing(self):
        self.records.append(self.records[1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.read()
        self.records = self.records[:-2]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.read()

    def test_appended_shared_run_cannot_supply_a_fixed_baseline(self):
        fixed = self.read()
        setup = self.records[0]
        self.records[0] = dict(setup, shared=True, binary="1" * 64)
        self.records.insert(1, dict(event="sample", phase="opened", observed_reserved_mib=128, total_mib=192))
        self.records.append(dict(event="sample", phase="closed", observed_reserved_mib=0, total_mib=192))
        check.verify(fixed, self.read())

        # A fixed run stopped after setup, then a complete shared run was appended to the same log.
        self.records.insert(0, setup)
        with self.assertRaisesRegex(ValueError, "Duplicate setup"):
            self.read()

    def test_reject_changed_response_or_fixture(self):
        base = self.read()
        for key, change in (("request_sha", "c"*64), ("finish", "length"), ("text_sha256", "d"*64),
                            ("ids", [2]), ("server", "b")):
            other = copy.deepcopy(base)
            other[1]["0-a-first"][key] = change
            with self.assertRaisesRegex(ValueError, "Changed"):
                check.verify(base, other)

    def test_reuse_can_differ_but_accounting_cannot(self):
        base = self.read()
        self.records[2]["usage"]["prompt_tokens_details"]["cached_tokens"] = 12
        check.verify(base, self.read())
        self.records[2]["usage"]["total_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "Invalid usage"):
            self.read()

    def set_fanout(self):
        setup, sample = self.records[:2]
        setup.update(workload="fanout", serial=False)
        self.records = [setup]
        for server in ("a", "b"):
            group = "0-" + server
            for item in (17, 43, 75, 96):
                self.records.append(dict(sample, server=server, phase=f"{group}-{item}",
                                         first=0.3, correct=True))
            self.records.append(dict(event="group", phase=group, seconds=1.4, correct=4))

    def test_fanout_reply_servers(self):
        self.set_fanout()
        self.check_reply_servers()

    def test_fanout_requires_four_correct_responses_per_batch(self):
        self.set_fanout()
        self.assertEqual(check.totals(self.read())["sum_batch_s"], 2.8)
        self.records[1]["correct"] = False
        with self.assertRaisesRegex(ValueError, "Incorrect"):
            self.read()

    def test_missing_ledger_or_stale_locks(self):
        self.records[0]["shared"] = True
        with self.assertRaisesRegex(ValueError, "lifetime"):
            self.read()
        for phase, spent in [("opened", 128), ("closed", 64)]:
            self.records.append(dict(event="sample", phase=phase, observed_reserved_mib=spent, total_mib=192))
        with self.assertRaisesRegex(ValueError, "reservation"):
            self.read()
        self.records[-1]["observed_reserved_mib"] = 0
        self.read()

    def test_rejects_bool_and_non_list_fields(self):
        def check_bad(mutate):
            saved = copy.deepcopy(self.records)
            try:
                mutate(self.records)
                with self.assertRaises(ValueError):
                    self.read()
            finally:
                self.records = saved

        check_bad(lambda rs: rs[0].__setitem__("variants", "ab"))
        check_bad(lambda rs: rs[0].__setitem__("rounds", True))
        check_bad(lambda rs: rs[1]["usage"].__setitem__("completion_tokens", True))
        check_bad(lambda rs: rs[1]["usage"]["prompt_tokens_details"].__setitem__("cached_tokens", False))
        check_bad(lambda rs: rs[1].__setitem__("seconds", True))
        check_bad(lambda rs: rs[1].update(ids="a", token_sha256=check.digest(b'"a"')))
        check_bad(lambda rs: rs[1].__setitem__("request_sha", [0] * 64))

        def bad_closed_bool(rs):
            rs[0]["shared"] = True
            rs.append(dict(event="sample", phase="opened", observed_reserved_mib=128, total_mib=192))
            rs.append(dict(event="sample", phase="closed", observed_reserved_mib=False, total_mib=192))

        check_bad(bad_closed_bool)

        def bad_fanout_first_bool(rs):
            setup, sample = copy.deepcopy(rs[0]), copy.deepcopy(rs[1])
            setup.update(workload="fanout", serial=False)
            rs[:] = [setup]
            for server in ("a", "b"):
                group = "0-" + server
                for item in (17, 43, 75, 96):
                    rs.append(dict(sample, server=server, phase=f"{group}-{item}", first=True, correct=True))
                rs.append(dict(event="group", phase=group, seconds=1.4, correct=4))

        check_bad(bad_fanout_first_bool)

    def test_rejects_non_dict_records_and_nonfinite_json(self):
        self.receipt.write_text("123\n")
        with self.assertRaises(ValueError):
            check.read(self.receipt)
        self.records[1]["seconds"] = float("nan")
        self.receipt.write_text("".join(json.dumps(r) + "\n" for r in self.records))
        with self.assertRaises(ValueError):
            check.read(self.receipt)

    def set_contention(self):
        setup, sample = self.records[:2]
        del setup["rounds"]
        active = dict(sample, phase="active", worst_gap=0.1)
        self.records = [setup, dict(sample, phase="first"), active, dict(sample, phase="contender", server="b"),
                        dict(sample, phase="protected"), dict(sample, phase="restored"), dict(sample, phase="changed"),
                        dict(sample, phase="after-recovery", server="b")]
        return active

    def test_contention_reply_servers(self):
        self.set_contention()
        self.check_reply_servers()

    def test_rejects_invalid_active_worst_gap(self):
        active = self.set_contention()
        for bad_gap in (True, -0.1, float("inf"), None):
            with self.subTest(worst_gap=bad_gap):
                active["worst_gap"] = bad_gap
                with self.assertRaises(ValueError):
                    self.read()


if __name__ == "__main__":
    unittest.main()
