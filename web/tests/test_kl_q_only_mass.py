"""The KL lower bound counts what Q's own list already holds: that mass cannot sit on the tokens only P lists."""

import math

import pytest

from tensorfold_web import kl


def test_disjoint_tails_that_fill_q_leave_no_room_for_ps_token():
    # Q's list sums to 1, so Q(b) is 0 while P(b) is 0.4: the bound must not say the two agree
    assert kl.divergence({b"a": 0.6, b"b": 0.4}, {b"a": 0.6, b"c": 0.4}) > 5.0


def test_the_bound_is_the_least_kl_the_two_lists_allow():
    # Q's 0.45 on c leaves at most 0.05 for b; the least KL puts all of it there
    p, q = {b"a": 0.5, b"b": 0.3}, {b"a": 0.5, b"c": 0.45}
    least = 0.3 * math.log(0.3 / 0.05) + 0.2 * math.log(0.2 / 0.45)
    assert kl.divergence(p, q) == pytest.approx(least)


def test_the_bound_never_passes_a_full_kl_that_fits_both_lists():
    full_p = {b"a": 0.5, b"b": 0.3, b"c": 0.05, b"d": 0.15}
    full_q = {b"a": 0.5, b"b": 0.04, b"c": 0.45, b"d": 0.01}
    exact = sum(full_p[t] * math.log(full_p[t] / full_q[t]) for t in full_p)
    assert 0 < kl.divergence({b"a": 0.5, b"b": 0.3}, {b"a": 0.5, b"c": 0.45}) <= exact
