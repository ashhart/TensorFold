import json
import re
from pathlib import Path

import pytest

from tensorfold_web import bench, report

DOCS = Path(__file__).parent / "fixtures"


def _run() -> dict:
    return json.loads((DOCS / "2026-10-08-nemotron-m6-profile-power.json").read_text())


@pytest.mark.parametrize(("value", "currency", "shown"), [
    (6.25e-05, "EUR", "0.000063 €"), (9.99e-05, "USD", "$0.0001"), (4.2e-07, "GBP", "£0.00000042"),
    (0.0002, "EUR", "0.0002 €"), (0.024, "EUR", "0.024 €"), (0.5, "CHF", "0.5 CHF"), (0.0, "EUR", "0 €"),
    (12.345, "USD", "$12.35"), (1234.5, "EUR", "1,234.50 €")])
def test_small_costs_read_as_decimals_like_the_page(value, currency, shown):
    assert report._money(value, currency) == shown


def test_a_short_run_on_a_frugal_machine_reports_its_cost_without_an_exponent():
    run = _run()
    # 900 J (15 W for a minute) at 0.25 €/kWh: about 0.0000625 € for the run, 0.022 € per million tokens
    hw = {**run["hardware"], "energy_j": 900.0, "j_per_token": 0.09}
    run["hardware"] = {**hw, "cost": bench.energy_cost(hw, 0.25, "EUR")}
    page = report.html_report(run)
    shown = re.search(r"<dt>Energy cost</dt><dd>([^<]*)</dd>", page)
    assert shown and shown.group(1) == "0.000063 €"
    found = [f for f in report.findings(run) if "a million tokens cost" in f]
    assert found and "e-0" not in found[0] and "0.0000625" not in found[0]
