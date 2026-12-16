"""The HTML report's Suites line names what a quality, tool-call or fixed-text KL run asked, not "version None"."""

import re

import pytest

from tensorfold_web import report

BASE = {"id": "r1", "created": 1.7e9, "status": "done", "model": "m", "engine": "e", "machine": {"chip": "X"},
        "protocol": {"temperature": 0.0, "top_p": 1.0, "warmup_tokens": 32},
        "thinking": {"off": True, "sent": "x"}, "results": [], "summary": None}


def _suites_line(mode: str, sv: dict) -> str:
    html = report.html_report({**BASE, "mode": mode, "suites_version": sv})
    return re.search(r"<dt>Suites</dt><dd>([^<]*)</dd>", html).group(1)


@pytest.mark.parametrize(("mode", "sv", "line"), [
    ("quality", {"quality": 1, "digest": "qd"}, "quality items v1, digest qd"),
    ("tools", {"tool_eval_bench": "1.2", "digest": "teb-1.2-short-s7"}, "tool-eval-bench 1.2, digest teb-1.2-short-s7"),
    ("kl", {"kl_text": 12000, "digest": "kd"}, "a fixed text of 12000 characters, digest kd"),
])
def test_a_run_without_a_suites_version_names_what_it_asked(mode, sv, line):
    got = _suites_line(mode, sv)
    assert got == line and "None" not in got


def test_a_suite_run_reads_as_before():
    assert _suites_line("quick", {"version": 3, "digest": "sd"}) == "version 3, digest sd"
    got = _suites_line("quick", {"version": 3, "digest": "sd", "custom": {"custom-a": "cd"}})
    assert got == "version 3, digest sd; custom-a (custom), digest cd"


def test_a_run_with_no_suites_version_has_no_suites_line():
    assert "<dt>Suites</dt>" not in report.html_report({**BASE, "mode": "quick"})
