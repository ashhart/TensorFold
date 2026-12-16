"""A reply that opens an HTML comment and a script tag cannot swallow the end of a report's embedded JSON."""

import json
from pathlib import Path

from tensorfold_web import compare, report

DOCS = Path(__file__).parent / "fixtures"
TEXT = "Example:\n<!--\n<script>run()"     # in script data this keeps the real closing tag from ending the element


def _run() -> dict:
    run = json.loads((DOCS / "2026-10-08-nemotron-m6-profile-power.json").read_text())
    run["results"][0]["text"] = TEXT
    return run


def _embedded(page: str, tag: str) -> str:
    return page.split(f'<script type="application/json" id="{tag}">', 1)[1].rsplit("</script>", 1)[0]


def test_the_receipt_carries_no_markup_the_script_element_could_read():
    run = _run()
    data = _embedded(report.html_report(run), "receipt")
    assert "<" not in data
    assert json.loads(data)["results"][0]["text"] == TEXT


def test_the_comparison_carries_no_markup_the_script_element_could_read():
    run = _run()
    data = _embedded(compare.html_report(run, run, compare.compare(run, run)), "runs")
    assert "<" not in data
    assert json.loads(data)["a"]["results"][0]["text"] == TEXT
