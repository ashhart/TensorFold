"""The layers oracle's predicate: a NaN, an infinity or a missing expected tap is a failure, never a pass."""
import math
import unittest

from kolibri11_oracle import breach, route_missing


class Breach(unittest.TestCase):
    def test_nan_and_inf_fail(self):
        self.assertTrue(breach(math.nan, 0.02))
        self.assertTrue(breach(math.inf, 0.02))

    def test_over_bound_fails_under_passes(self):
        self.assertTrue(breach(0.03, 0.02))
        self.assertFalse(breach(0.01, 0.02))

    def test_no_tap_in_this_mode_is_not_a_breach(self):
        self.assertFalse(breach(None, 0.02))


class Route(unittest.TestCase):
    def test_missing_pick_or_weights_is_owed(self):
        self.assertTrue(route_missing(None, object()))
        self.assertTrue(route_missing(object(), None))
        self.assertFalse(route_missing(object(), object()))


if __name__ == "__main__":
    unittest.main()
