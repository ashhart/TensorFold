from tensorfold_web.health import Checker


def test_reset_above_initial_baseline_starts_a_new_count():
    checker = Checker()
    assert checker.check({"status": "running", "preemptions": 2}, {}) == []
    assert checker.check({"status": "running", "preemptions": 20}, {})[0].evidence.startswith("18 since ")
    assert checker.check({"status": "running", "preemptions": 5}, {}) == []
    found = checker.check({"status": "running", "preemptions": 7}, {})
    assert len(found) == 1 and found[0].evidence.startswith("2 since ")


def test_missing_and_unchanged_readings_keep_the_current_baseline():
    checker = Checker()
    checker.check({"preemptions": 2}, {})
    checker.check({"preemptions": 8}, {})
    checker.check({}, {})
    assert checker.check({"preemptions": 8}, {})[0].evidence.startswith("6 since ")
    checker.reset()
    assert checker.check({"preemptions": 3}, {}) == []
    assert checker.check({"preemptions": 4}, {})[0].evidence.startswith("1 since ")
