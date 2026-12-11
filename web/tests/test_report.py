import json
import re
from pathlib import Path

import pytest

from tensorfold_web import bench, compare, report, series

DOCS = Path(__file__).parent / "fixtures"          # real receipts: Nemotron on the Mac mini M6, 8 Oct 2026


def _run(name: str) -> dict:
    return json.loads((DOCS / f"2026-10-08-nemotron-m6-{name}.json").read_text())


def test_findings_say_only_what_the_profile_shows():
    found = report.findings(_run("profile-power"))
    assert found[0].startswith("All 14 replies came out identical with drafts off")
    assert any(f.startswith("Drafts made writing 41% faster") for f in found)
    assert any(f.startswith("Fastest on Code") for f in found)
    assert any("for the whole machine" in f for f in found)
    # the receipt of 8 October has no throttling, cost or thinking record: nothing is said about them
    assert not any("slowdown" in f or "slowed" in f or "cost" in f or "Thinking" in f for f in found)


def test_findings_of_a_sweep():
    found = report.findings(_run("prefill"))
    assert found == ["Reading prompts: 1,372 tokens per second at 1k, 945 at 128k.",
                     "A 128k-token prompt waits 2 min 19 s before its first token."]


def test_findings_warn_when_things_went_wrong():
    run = _run("profile-power")
    run["status"] = "cancelled"
    run["thinking"] = {"sent": "x", "off": False, "refused": []}
    run["hardware"]["throttle"] = {"reported": True, "throttled": True, "seconds": 12.0, "reasons": ["power cap"]}
    run["hardware"]["coverage"] = 0.6
    run["hardware"]["cost"] = {"price_per_kwh": 0.25, "currency": "EUR", "run": 0.0002, "per_million_tokens": 0.024}
    run["summary"]["overall"]["exact"] = 13
    found = report.findings(run)
    assert found[0].startswith("This run was stopped before the end")
    assert any(f.startswith("Thinking stayed on") for f in found)
    assert any(f.startswith("1 of 14 replies differed") for f in found)
    assert any("slowed itself down for about 12 s (power cap)" in f for f in found)
    assert any("cover 60%" in f for f in found)
    assert any("a million tokens cost 0.024 €" in f for f in found)


def test_share_text_is_short_and_names_the_protocol():
    text = report.share_text(_run("profile-power"))
    lines = text.splitlines()
    assert len(lines) == 5 and lines[0].endswith("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit")
    assert "102 tok/s · 72 without drafts (+41%) · 14/14 identical" in lines[2]
    assert lines[-1].startswith("temperature 0, warm-up, thinking asked off")      # a receipt before the check
    checked = _run("profile-power")
    checked["thinking"] = {"sent": "x", "off": False, "refused": []}
    assert "thinking on" in report.share_text(checked).splitlines()[-1]             # what the run found, not the plan
    assert report._secs(119.7) == "2 min 00 s" and report._secs(59.4) == "59.4 s"


def test_the_html_report_stands_alone_and_carries_its_receipt():
    run = _run("profile-power")
    run["results"][0]["text"] = "</script><script>alert(1)</script>"     # a reply cannot break out of the page
    page = report.html_report(run)
    assert page.startswith("<!doctype html>") and "What this run shows" in page
    assert not re.search(r'(src|href)="https?://', page)                  # nothing fetched from the network
    assert "<script>alert(1)</script>" not in page
    data = page.split('<script type="application/json" id="receipt">', 1)[1].rsplit("</script>", 1)[0]
    receipt = json.loads(data)
    assert receipt["kind"] == "tensorfold-studio-bench-receipt" and receipt["id"] == run["id"]
    assert receipt["results"][0]["text"].startswith("</script>")


def test_a_sweep_report_has_its_chart():
    page = report.html_report(_run("prefill"))
    assert 'aria-label="Prefill speed by prompt size"' in page and "128k" in page


def test_large_gains_read_as_multiples():
    run = _run("profile-power")
    o = run["summary"]["overall"]
    o["tps"], o["tps_no_drafts"], o["gain"] = 32.0, 10.0, 2.2
    assert any(f.startswith("Drafts made writing 3.2× as fast: 32 tokens per second") for f in report.findings(run))


def _synth_row(suite: str, prompt: str, draft: bool, tps: float | None, rt: dict, **extra) -> dict:
    return {"suite": suite, "prompt": prompt, "draft": draft, "error": extra.pop("error", None),
            "text": "ok" if not extra.get("error") else "", "text_sha": "abc",
            "m": {"tps": tps, "tokens": 20 if tps else None, "ttft": 0.2, "prefill_s": 0.1,
                  "gap_p50": 0.01, "gap_p95": 0.02, "runtime": rt}, **extra}


def _synth_run(rows: list[dict], run_id: str = "r1") -> dict:
    suites = list(dict.fromkeys(r["suite"] for r in rows))
    return {"id": run_id, "created": 1700000000.0, "mode": "quick", "status": "done", "model": "M",
            "engine": "TensorFold", "suites": suites, "suite_names": {s: s.title() for s in suites},
            "protocol": {"temperature": 0.0, "top_p": 1.0, "warmup_tokens": 32, "thinking": "off", "output_format": "p"},
            "suites_version": {"version": 1, "digest": "d1"}, "machine": {"chip": "M6"}, "studio": "0.1.0",
            "results": rows, "summary": bench.summarize(rows), "notes": []}


def test_disjoint_successes_suppress_speedup_in_all_consumers():
    on_rt, off_rt = {"drafts": True, "drafted": 10}, {"drafts": False, "drafted": 0}
    run = _synth_run([
        _synth_row("code", "a", True, 120.0, on_rt),
        _synth_row("code", "a", False, None, {}, error="500"),
        _synth_row("code", "b", True, None, {}, error="500"),
        _synth_row("code", "b", False, 40.0, off_rt),
    ])
    ov = run["summary"]["overall"]
    assert ov["gain_pairs"] == 0 and ov["gain"] is None and ov["tps_paired"] is None and ov["tps_no_drafts"] is None
    assert not any("Drafts made" in f for f in report.findings(run))
    assert "without drafts" not in report.share_text(run)
    page = report.html_report(run)
    assert "Without drafts" not in page and "<dt>Gain</dt>" not in page and 'opacity=".55"' not in page
    co = compare._overall(run)
    assert co["gain_pairs"] == 0 and co["gain"] is None and co["tps_paired"] is None and co["tps_no_drafts"] is None
    cmp_page = compare.html_report(run, run, compare.compare(run, run))
    assert "Without drafts" not in cmp_page and "Gain from drafts" not in cmp_page
    mat = series.matrix({"id": "s1", "created": 1.0, "status": "done", "mode": "quick",
                         "configs": [{"model": "Org/M", "drafts": True}], "runs": [run["id"]],
                         "served": [None], "errors": [None]}, lambda _rid: run)
    assert mat["rows"][0]["tps"] == 120.0 and mat["rows"][0]["tps_no_drafts"] is None


def test_partial_valid_pair_displays_matched_pair_rates_everywhere():
    on_rt, off_rt = {"drafts": True, "drafted": 10}, {"drafts": False, "drafted": 0}
    run = _synth_run([
        _synth_row("code", "a", True, 100.0, on_rt),
        _synth_row("code", "a", False, 50.0, off_rt, same=True, compared_by="token_sha"),
        _synth_row("code", "b", True, 200.0, on_rt),
        _synth_row("code", "b", False, None, {}, error="500"),
    ])
    ov = run["summary"]["overall"]
    assert ov["gain_pairs"] == 1 and ov["tps"] == 150.0 and ov["tps_paired"] == 100.0 and ov["tps_no_drafts"] == 50.0
    assert ov["gain"] == pytest.approx(1.0)
    found = report.findings(run)
    assert any("Drafts made writing 2.0× as fast: 100 tokens per second against 50 without." in f for f in found)
    assert not any("150 tokens per second" in f for f in found)
    assert "150 tok/s · 100 vs 50 without drafts (+100%)" in report.share_text(run)
    page = report.html_report(run)
    assert "<dt>With drafts (paired)</dt><dd class=\"\">100 tok/s</dd>" in page
    assert "<dt>Without drafts</dt><dd class=\"\">50 tok/s</dd>" in page
    assert "<dt>Gain</dt><dd class=\"\">+100%</dd>" in page
    assert "<td>150 (100 paired)</td><td>50</td><td>+100%</td>" in page
    assert ">100</text></svg>" in page
    co = compare._overall(run)
    assert co["tps"] == 150.0 and co["tps_paired"] == 100.0 and co["tps_no_drafts"] == 50.0 and co["gain_pairs"] == 1
    cmp_page = compare.html_report(run, run, compare.compare(run, run))
    assert "<td>With drafts (paired)</td><td>100</td><td>100</td>" in cmp_page
    assert "<td>Without drafts</td><td>50</td><td>50</td>" in cmp_page


@pytest.mark.parametrize("a_rt,b_rt,extra", [
    ({}, {}, {}),
    ({"drafts": True}, {"drafts": True}, {}),
    ({"drafts": False}, {"drafts": False}, {}),
    ({"drafts": True}, {"drafts": False}, {"same": None, "compared_by": "unverified"}),
])
def test_unconfirmed_modes_suppress_speedup_in_reports(a_rt, b_rt, extra):
    run = _synth_run([
        _synth_row("code", "a", True, 100.0, a_rt),
        _synth_row("code", "a", False, 50.0, b_rt, **extra),
    ])
    ov = run["summary"]["overall"]
    assert ov["gain_pairs"] == 0 and ov["gain"] is None and ov["tps_paired"] is None and ov["tps_no_drafts"] is None
    assert not any("Drafts made" in f for f in report.findings(run))
    assert "without drafts" not in report.share_text(run)
    page = report.html_report(run)
    assert "Without drafts" not in page and "<dt>Gain</dt>" not in page and 'opacity=".55"' not in page
    co = compare._overall(run)
    assert co["gain"] is None and co["tps_no_drafts"] is None and co["gain_pairs"] == 0
    mat = series.matrix({"id": "s1", "created": 1.0, "status": "done", "mode": "quick",
                         "configs": [{"model": "Org/M", "drafts": True}], "runs": [run["id"]],
                         "served": [None], "errors": [None]}, lambda _rid: run)
    assert mat["rows"][0]["tps_no_drafts"] is None


def test_reopen_old_receipt_rebuilds_draft_gain_from_stored_rows(tmp_path):
    path = tmp_path / "bench.db"
    store = bench.Store(path)
    rows = [_synth_row("code", "a", True, 160, {"drafts": True}),
            _synth_row("code", "b", False, 16, {"drafts": False})]
    run = _synth_run(rows)
    for block in [run["summary"]["overall"], run["summary"]["suites"]["code"]]:
        block.pop("tps_paired", None)
        block.pop("gain_pairs", None)
        block.update(gain=9, tps_no_drafts=16)
    store.save_run({k: v for k, v in run.items() if k != "results"})
    for seq, row in enumerate(rows):
        store.add_result(run["id"], seq, row)
    reopened = bench.Store(path)
    for saved in [reopened.runs()[0], reopened.run(run["id"])]:
        for block in [saved["summary"]["overall"], saved["summary"]["suites"]["code"]]:
            assert block["tps"] == 160
            assert block["gain"] is None and block["gain_pairs"] == 0 and block["tps_no_drafts"] is None
