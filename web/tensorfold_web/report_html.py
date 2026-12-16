"""Report html."""

from __future__ import annotations

import base64
import html
import json
import math
import time

from . import bench, report

CSS = """
:root{--bg:#F4F5F7;--card:#FFF;--ink:#1A1C21;--ink2:#5B6270;--ink3:#8B919C;--line:#E2E5EA;--accent:#5157E4;
--soft:#ECEDFC;--good:#1F9D63;--bad:#C8364C;--warn:#D96A3C}
@media (prefers-color-scheme:dark){:root{--bg:#0F1114;--card:#171A1F;--ink:#E9EBEE;--ink2:#A4AAB5;--ink3:#6F7682;
--line:#272B33;--accent:#8A8FFF;--soft:#23264A;--good:#3FCB8E;--bad:#F27085;--warn:#F0916B}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:960px;margin:0 auto;padding:32px 16px 48px}
header{display:flex;gap:14px;align-items:center;margin-bottom:6px}header img{width:40px;height:40px}
.brand{font-weight:700;letter-spacing:-.01em}.brand small{display:block;font-weight:500;color:var(--ink2)}
h1{font-size:26px;letter-spacing:-.02em;margin:18px 0 4px}h2{font-size:17px;margin:0 0 10px}
.meta{color:var(--ink2);margin:0 0 18px}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:14px 0}
.figs{display:flex;flex-wrap:wrap;gap:12px 32px;margin:0}.figs div{min-width:110px}
.figs dt{font-size:12.5px;color:var(--ink2)}.figs dd{margin:0;font-size:24px;font-weight:650;
font-variant-numeric:tabular-nums;letter-spacing:-.02em}.good{color:var(--good)}.bad{color:var(--bad)}
ul.find{margin:0;padding-left:20px}ul.find li{margin:4px 0}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:6px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:600}
svg{width:100%;height:auto;display:block;margin:6px 0 10px}svg text{font-size:11px;fill:var(--ink3)}
svg text.v{fill:var(--ink)}.legend{font-size:12.5px;color:var(--ink2)}
dl.kv{display:grid;grid-template-columns:max-content 1fr;gap:6px 16px;margin:0;font-size:13.5px}
dl.kv dt{color:var(--ink2)}dl.kv dd{margin:0}
details{margin:6px 0}summary{cursor:pointer;color:var(--ink2)}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--bg);padding:10px 12px;border-radius:8px;font-size:12.5px}
code{font:12.5px ui-monospace,"SF Mono",Menlo,Consolas,monospace}
footer{color:var(--ink3);font-size:12.5px;margin-top:22px}
"""


def _e(x: object) -> str:
    return html.escape(str(x), quote=True)


def _logo() -> str:
    try:
        return "data:image/png;base64," + base64.b64encode(report.LOGO.read_bytes()).decode()
    except OSError:
        return ""


def _identical(b: dict) -> str:
    return f"{b['exact']}/{b['checked']}" if b.get("checked") else "—"


def _bars(run: dict, names: dict[str, str]) -> str:
    """Speed per suite, with drafts and without, as horizontal bars."""

    rows = []
    for k, b in ((run.get("summary") or {}).get("suites") or {}).items():
        paired_on, paired_off = report._paired_rates(b)
        on = paired_on if paired_off else b.get("tps")
        if on:
            rows.append((k, on, paired_off))
    if not rows:
        return ""
    top = max(max(on, off or 0) for _, on, off in rows) or 1
    w, lab, rh = 640, 150, 30
    out = [f'<svg viewBox="0 0 {w} {len(rows) * rh + 8}" role="img" aria-label="Speed per suite">']
    for i, (k, on, off) in enumerate(rows):
        y = i * rh + 4
        span = w - lab - 70
        out.append(f'<text x="0" y="{y + 15}">{_e(names.get(k, k))}</text>')
        out.append(f'<rect x="{lab}" y="{y + 2}" width="{span * on / top:.1f}" height="10" rx="3" '
                   'fill="var(--accent)"/>')
        if off:
            out.append(f'<rect x="{lab}" y="{y + 14}" width="{span * off / top:.1f}" height="7" rx="3" '
                       'fill="var(--ink3)" opacity=".55"/>')
        out.append(f'<text class="v" x="{lab + span * on / top + 6:.1f}" y="{y + 12}">{report._tps(on)}</text>')
    out.append("</svg>")
    legend = ("Tokens per second: with drafts (colour), without (grey)."
              if any(off for _, _, off in rows) else "Tokens per second: with drafts.")
    return "".join(out) + f'<div class="legend">{legend}</div>'


def _sweep_chart(pts: list[dict]) -> str:
    if len(pts) < 2:
        return ""
    w, h, left, bottom = 640, 200, 44, 24
    xs = [math.log2(p["size"]) for p in pts]
    top = max(p["prefill_tps"] for p in pts) * 1.1

    def x(v: float) -> float:
        return left + (v - xs[0]) / ((xs[-1] - xs[0]) or 1) * (w - left - 16)

    def y(v: float) -> float:
        return 10 + (h - bottom - 10) * (1 - v / top)

    path = " ".join(f"{'M' if i == 0 else 'L'}{x(xs[i]):.1f},{y(p['prefill_tps']):.1f}" for i, p in enumerate(pts))
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Prefill speed by prompt size">',
           f'<path d="{path}" fill="none" stroke="var(--accent)" stroke-width="2"/>']
    for i, p in enumerate(pts):
        out.append(f'<circle cx="{x(xs[i]):.1f}" cy="{y(p["prefill_tps"]):.1f}" r="3" fill="var(--accent)"/>')
        out.append(f'<text x="{x(xs[i]):.1f}" y="{h - 6}" text-anchor="middle">{report._k(p["size"])}</text>')
        out.append(f'<text class="v" x="{x(xs[i]):.1f}" y="{y(p["prefill_tps"]) - 8:.1f}" text-anchor="middle">'
                   f'{report._n(p["prefill_tps"])}</text>')
    out.append("</svg>")
    return "".join(out) + '<div class="legend">Prompt tokens read per second, by prompt size.</div>'


def _load_chart(lv: list[dict]) -> str:
    """Total and per-request speed against requests at once, on a doubling axis."""

    pts = [x for x in lv if x.get("total_tps")]
    if len(pts) < 2:
        return ""
    w, h, left, bottom = 640, 200, 44, 24
    top = max(x["total_tps"] for x in pts) * 1.1

    def x_(i: int) -> float:
        return left + i / (len(pts) - 1) * (w - left - 16)

    def y_(v: float) -> float:
        return 10 + (h - bottom - 10) * (1 - (v or 0) / top)

    total = " ".join(f"{'M' if i == 0 else 'L'}{x_(i):.1f},{y_(p['total_tps']):.1f}" for i, p in enumerate(pts))
    each = " ".join(f"{'M' if i == 0 else 'L'}{x_(i):.1f},{y_(p.get('per_request_tps') or 0):.1f}" for i, p in enumerate(pts))
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Speed by requests at once">',
           f'<path d="{total}" fill="none" stroke="var(--accent)" stroke-width="2"/>',
           f'<path d="{each}" fill="none" stroke="var(--ink3)" stroke-width="2" stroke-dasharray="4 4"/>']
    for i, p in enumerate(pts):
        out.append(f'<text x="{x_(i):.1f}" y="{h - 6}" text-anchor="middle">{p["concurrency"]}</text>')
        out.append(f'<text class="v" x="{x_(i):.1f}" y="{y_(p["total_tps"]) - 8:.1f}" text-anchor="middle">'
                   f'{report._tps(p["total_tps"])}</text>')
    out.append("</svg>")
    return "".join(out) + '<div class="legend">Total tokens per second (line) and each request\'s (dashes), by requests at once.</div>'


def _power_chart(hw: dict) -> str:
    rows = [r for r in hw.get("series") or [] if r[1] is not None]
    if len(rows) < 2:
        return ""
    w, h = 640, 120
    t0, t1 = rows[0][0], rows[-1][0] or 1
    top = max(r[1] for r in rows) or 1

    def x(t: float) -> float:
        return (t - t0) / ((t1 - t0) or 1) * w

    pts = " ".join(f"L{x(r[0]):.1f},{10 + (h - 20) * (1 - r[1] / top):.1f}" for r in rows)
    area = f"M{x(rows[0][0]):.1f},{h - 10} {pts} L{x(rows[-1][0]):.1f},{h - 10} Z"
    slow = "".join(f'<rect x="{x(r[0]) - 2:.1f}" y="{h - 8}" width="4" height="6" fill="var(--bad)"/>'
                   for r in rows if len(r) > 5 and r[5])
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Power during the run"><path d="{area}" '
            f'fill="var(--soft)" stroke="var(--accent)" stroke-width="1.5"/>{slow}</svg>'
            f'<div class="legend">Power, up to {report._n(top)} W, over {report._n(t1 - t0)} s{"; red marks: slowed down" if slow else ""}.</div>')


def html_report(run: dict) -> str:
    """One HTML file with no outside resource: the report, then the receipt itself as JSON at the end."""

    names = {**report._names(), **(run.get("suite_names") or {})}
    o = (run.get("summary") or {}).get("overall") or {}
    hw = run.get("hardware") or {}
    m = run.get("machine") or {}
    kind = report.KIND.get(run.get("mode"), run.get("mode"))
    when = time.strftime("%d %B %Y, %H:%M", time.localtime(run.get("created") or 0))
    body: list[str] = []
    figs: list[tuple[str, str, str]] = []
    if run.get("mode") == "prefill":
        pts = report._sweep_points(run)
        if pts:
            figs += [(f"Prefill at {report._k(pts[0]['size'])}", f"{report._n(pts[0]['prefill_tps'])} tok/s", ""),
                     (f"Prefill at {report._k(pts[-1]['size'])}", f"{report._n(pts[-1]['prefill_tps'])} tok/s", ""),
                     (f"First token at {report._k(pts[-1]['size'])}", report._secs(pts[-1].get("ttft")), "")]
    elif run.get("mode") == "kl" and (run.get("kl") or {}).get("positions"):
        k = run["kl"]
        figs += [("Mean KL", f"{k['mean_kl']:.4f} nats", ""), ("KL p99", f"{k['p99_kl']:.4f}", ""),
                 ("Same top token", f"{k['same_top'] * 100:.1f}%", ""),
                 ("Same distributions", f"{k.get('same_distribution', 0) * 100:.1f}%", "") if run.get("kl_text") is not None
                 else ("Identical replies", f"{k['identical'] * 100:.0f}%", ""), ("Positions", f"{k['positions']:,}", "")]
    elif run.get("mode") == "tools" and run.get("tools"):
        tl = run["tools"]
        figs += [("Score", f"{tl.get('final_score')} of 100", ""), ("Points", f"{tl.get('points')}/{tl.get('max_points')}", ""),
                 ("Scenarios", str(tl.get("scenarios")), "")]
    elif run.get("mode") == "quality" and (run.get("summary") or {}).get("quality"):
        q = run["summary"]["quality"]
        figs.append(("Right", f"{q['overall']['passed']} of {q['overall']['items']}", ""))
        figs += [(names.get(k, k), f"{v['passed']}/{v['items']}", "") for k, v in q["categories"].items()]
    elif run.get("mode") == "load" and (run.get("summary") or {}).get("load"):
        lv = run["summary"]["load"]
        best = max(lv, key=lambda x: x.get("total_tps") or 0)
        figs += [("Alone", f"{report._tps(lv[0].get('total_tps'))} tok/s", ""),
                 (f"Total at {best['concurrency']} at once", f"{report._tps(best.get('total_tps'))} tok/s", ""),
                 ("Each, then", f"{report._tps(best.get('per_request_tps'))} tok/s", ""),
                 ("First token p95, then", report._secs(best.get("ttft_p95")), "")]
    elif o:
        paired_on, paired_off = report._paired_rates(o)
        figs.append(("Writing", f"{report._tps(o.get('tps'))} tok/s", ""))
        if paired_on and paired_off and o.get("gain") is not None:
            if paired_on != o.get("tps"):
                figs.append(("With drafts (paired)", f"{report._tps(paired_on)} tok/s", ""))
            figs += [("Without drafts", f"{report._tps(paired_off)} tok/s", ""), ("Gain", report._pct(o.get("gain")), "")]
        if o.get("checked"):
            figs.append(("Identical", f"{o['exact']} of {o['checked']}", "good" if o["exact"] == o["checked"] else "bad"))
        figs.append(("First token", report._secs(o.get("ttft")), ""))
    if (run.get("memory") or {}).get("engine_peak_bytes"):
        figs.append(("Engine memory, peak", report._gb(run["memory"]["engine_peak_bytes"]), ""))
    if figs:
        body.append('<section><dl class="figs">' + "".join(
            f'<div><dt>{_e(a)}</dt><dd class="{c}">{_e(b)}</dd></div>' for a, b, c in figs) + "</dl></section>")
    found = report.findings(run)
    if found:
        body.append("<section><h2>What this run shows</h2><ul class=\"find\">" +
                    "".join(f"<li>{_e(f)}</li>" for f in found) + "</ul></section>")
    suites = ((run.get("summary") or {}).get("suites") or {})
    if run.get("mode") in ("quality", "tools"):
        missed = [r for r in run.get("results") or [] if r.get("passed") is False]   # an ungraded request is not missed
        if missed:
            rows = "".join(f"<tr><td>{_e(names.get(r['suite'], r['suite']))}</td><td>{_e(r['prompt'])}</td>"
                           f"<td>{_e(r.get('expected') or '—')}</td><td>{_e(r.get('read') or '')}</td></tr>" for r in missed)
            body.append("<section><h2>Items missed</h2><div class=\"tw\"><table><thead><tr><th>Category</th><th>Item</th>"
                        f"<th>expected</th><th>read</th></tr></thead><tbody>{rows}</tbody></table></div></section>")
    if run.get("mode") == "load" and (run.get("summary") or {}).get("load"):
        lv = run["summary"]["load"]
        rows = "".join(
            f"<tr><td>{x['concurrency']}</td><td>{report._tps(x.get('total_tps'))}</td><td>{report._tps(x.get('per_request_tps'))}</td>"
            f"<td>{report._secs(x.get('ttft_p50'))}</td><td>{report._secs(x.get('ttft_p95'))}</td><td>{x['requests']}</td>"
            f"<td>{x['errors'] or ''}</td></tr>" for x in lv)
        body.append("<section><h2>Requests at once</h2>" + _load_chart(lv) +
                    '<div class="tw"><table><thead><tr><th>At once</th><th>total tok/s</th><th>each, tok/s</th>'
                    "<th>first token p50</th><th>p95</th><th>requests</th><th>failed</th></tr></thead><tbody>" + rows +
                    "</tbody></table></div></section>")
    if run.get("mode") in ("quick", "profile") and suites:
        row_html = []
        for k, b in suites.items():
            paired_on, paired_off = report._paired_rates(b)
            tps_cell = (f"{report._tps(b.get('tps'))} ({report._tps(paired_on)} paired)"
                        if paired_on and paired_off and paired_on != b.get("tps") else report._tps(b.get("tps")))
            gain_cell = report._pct(b.get("gain") if paired_on and paired_off else None)
            row_html.append(
                f"<tr><td>{_e(names.get(k, k))}</td><td>{tps_cell}</td><td>{report._tps(paired_off)}</td>"
                f"<td>{gain_cell}</td><td>{report._secs(b.get('ttft'))}</td>"
                f"<td>{report._secs(b.get('gap_p50'))} / {report._secs(b.get('gap_p95'))}</td>"
                f"<td>{_identical(b)}</td></tr>")
        rows = "".join(row_html)
        body.append("<section><h2>By use</h2>" + _bars(run, names) +
                    '<div class="tw"><table><thead><tr><th>Suite</th><th>tok/s</th><th>no drafts</th><th>gain</th>'
                    "<th>first token</th><th>gaps p50 / p95</th><th>identical</th></tr></thead><tbody>" + rows +
                    "</tbody></table></div></section>")
    if run.get("mode") == "prefill":
        allpts = (run.get("summary") or {}).get("sweep") or []
        rows = "".join(
            f"<tr><td>{report._k(p['size'])}</td><td>{report._n(p.get('prompt_tokens'))}</td><td>{report._n(p.get('cached'))}</td>"
            f"<td>{report._secs(p.get('prefill_s'))}</td><td>{report._n(p.get('prefill_tps'))}</td>"
            f"<td>{_e(p['error']) if p.get('error') else report._secs(p.get('ttft'))}</td></tr>" for p in allpts)
        body.append("<section><h2>Prompt reading by size</h2>" + _sweep_chart(report._sweep_points(run)) +
                    '<div class="tw"><table><thead><tr><th>Size</th><th>prompt tokens</th><th>from cache</th>'
                    "<th>prefill</th><th>prefill tok/s</th><th>first token</th></tr></thead><tbody>" + rows +
                    "</tbody></table></div></section>")
    if hw:
        t = hw.get("throttle") or {}
        slow = {True: f"yes, {report._n(t.get('seconds'))} s", False: "no"}.get(t.get("throttled"), "not reported")
        pf = [("Average power", f"{report._n(hw.get('avg_watts'))} W"), ("Peak", f"{report._n(hw.get('peak_watts'))} W"),
              ("Idle", f"{report._n(hw.get('idle_watts'), 1)} W"), ("Hottest GPU", f"{report._n(hw.get('peak_gpu_c'))} °C"),
              ("Slowed down", slow)]
        if run.get("mode") != "prefill":
            pf.insert(0, ("Energy per token", report._joules(hw.get("j_per_token"))))
        cost = hw.get("cost") or {}
        if cost:
            pf.append(("Energy cost", report._money(cost.get("run"), cost.get("currency", ""))))
        scope = ("Measured for the whole machine" if hw.get("whole_machine")
                 else f"An estimate: {_e(hw.get('source'))} measures the {_e(hw.get('scope'))} only")
        body.append("<section><h2>Power and heat</h2><dl class=\"figs\">" + "".join(
            f"<div><dt>{_e(a)}</dt><dd>{_e(b)}</dd></div>" for a, b in pf) + "</dl>" + _power_chart(hw) +
            f'<div class="legend">{scope} ({_e(hw.get("source"))}), over the measured part of the run.</div></section>')
    p = run.get("protocol") or {}
    th = run.get("thinking") or {}
    sv = run.get("suites_version") or {}
    at_once = (f"up to {run['max_concurrency']} requests at once" if run.get("mode") == "load" and run.get("max_concurrency")
               else "one request at a time")
    kv = [("Sampling", (f"temperature {p.get('temperature')}, top_p {p.get('top_p')}, {at_once}, "
                        f"{p.get('warmup_tokens')}-token warm-up")),
          ("Thinking", (("off" if th.get("off") else "still on") + (f", sent as {th['sent']}" if th.get("sent") else ""))
           if th else p.get("thinking")),
          ("Output format", p.get("output_format"))]
    if sv:
        # a quality, tool-call or fixed-text KL run records what it asked in place of a suites version
        what = (f"quality items v{sv['quality']}" if "quality" in sv else
                f"tool-eval-bench {sv['tool_eval_bench']}" if "tool_eval_bench" in sv else
                f"a fixed text of {sv['kl_text']} characters" if "kl_text" in sv else f"version {sv.get('version')}")
        kv.append(("Suites", f"{what}, digest {sv.get('digest')}" + "".join(
            f"; {names.get(k, k)} (custom), digest {d}" for k, d in (sv.get("custom") or {}).items())))
    kv += [("Machine", f"{report._machine(run)}, {m.get('os') or ''} {m.get('os_version') or ''}".strip(", ")),
           ("Engine", run.get("engine") or "not identified"), ("TensorFold Web", run.get("studio")),
           ("Run", f"{run.get('id')}, {report.STATUS.get(run.get('status'), run.get('status'))}")]
    body.append("<section><h2>Protocol</h2><dl class=\"kv\">" + "".join(
        f"<dt>{_e(a)}</dt><dd>{_e(b)}</dd>" for a, b in kv) + "</dl>" +
        ("<ul>" + "".join(f"<li>{_e(n)}</li>" for n in run.get("notes") or []) + "</ul>" if run.get("notes") else "") +
        "</section>")
    replies = [r for r in run.get("results") or [] if r.get("draft") and run.get("mode") in ("quick", "profile")]
    if replies:
        body.append("<section><h2>Replies</h2>" + "".join(
            f"<details><summary>{_e(names.get(r['suite'], r['suite']))}: {_e(r['prompt'])} · "
            f"{report._n((r.get('m') or {}).get('tokens'))} tokens, {report._tps((r.get('m') or {}).get('tps'))} tok/s</summary>"
            f"<pre>{_e(r.get('error') or r.get('text') or '')}</pre></details>" for r in replies) + "</section>")
    data = json.dumps(bench.receipt(run), ensure_ascii=False).replace("<", "\\u003c")   # no markup in script data
    logo = _logo()
    img = f'<img src="{logo}" alt="">' if logo else ""
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{_e(kind)}: {_e(run.get('model'))}</title><style>{CSS}</style></head><body><main>"
        f"<header>{img}"
        '<div class="brand">TensorFold Web<small>Bench report</small></div></header>'
        f"<h1>{_e(kind)}: {_e(run.get('model'))}</h1>"
        f'<p class="meta">{_e(when)} · {_e(report._machine(run))} · {_e(run.get("engine") or "engine not identified")}</p>'
        + "".join(body) +
        "<footer>Made by TensorFold Web from the run's receipt, which is embedded at the end of this file as JSON "
        "(<code>#receipt</code>). Nothing here reaches the network.</footer>"
        f'</main><script type="application/json" id="receipt">{data}</script></body></html>')
