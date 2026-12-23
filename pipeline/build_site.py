"""Build the static dashboard (GitHub Pages) from data/ and research/.

    python pipeline/build_site.py   -> site/index.html, site/live.json, site/*.png
"""
from __future__ import annotations

import html
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from creditengine.live import build_live  # noqa: E402

SITE = ROOT / "site"
REPO = "https://github.com/SachinMS206/Credit-Derivatives-Engine"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "font.size": 9.5, "figure.dpi": 140, "legend.frameon": False, "lines.linewidth": 1.8})


def charts(live: dict) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.1))
    for k, a, c in (("IG", ax[0], BLUE), ("HY", ax[1], ORANGE)):
        h = pd.DataFrame(live[k]["history"], columns=["d", "v"])
        a.plot(pd.to_datetime(h["d"]), h["v"], color=c)
        a.set_title(f"CDX {k} 5y, average traded level (bp)")
        loc = matplotlib.dates.AutoDateLocator(maxticks=6)
        a.xaxis.set_major_locator(loc)
        a.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(loc))
    fig.tight_layout(); fig.savefig(SITE / "spreads.png", bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    z = live["zero_rates_pct"]
    ax.plot([int(t) for t in z], list(z.values()), "o-", color=BLUE, label="Zero (bootstrapped)")
    par = {1: "ust_1y", 2: "ust_2y", 3: "ust_3y", 5: "ust_5y", 7: "ust_7y", 10: "ust_10y", 20: "ust_20y", 30: "ust_30y"}
    ax.plot(list(par), [live["treasury_par_pct"].get(v) for v in par.values()], "s--", color=GREY, label="Par (CMT)")
    ax.set_xlabel("Years"); ax.set_ylabel("%"); ax.set_title(f"US Treasury curve, {live['curve_date']}"); ax.legend()
    fig.tight_layout(); fig.savefig(SITE / "curve.png", bbox_inches="tight"); plt.close(fig)
    og_card(live)


def intraday_section() -> str:
    """Today's CDX IG/HY from DTCC's ~20-second slice reports (data/cdx_intraday.json)."""
    ip = ROOT / "data" / "cdx_intraday.json"
    if not ip.exists():
        return ""
    r = json.loads(ip.read_text())
    ix = r.get("indices", {})
    if not ix:
        return ""
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 2.9))
    rows = ""
    for a, (nm, lab, c) in zip(ax, (("CDX.NA.IG", "CDX IG 5y (bp)", BLUE), ("CDX.NA.HY", "CDX HY 5y (price)", ORANGE))):
        v = ix.get(nm)
        a.set_title(lab)
        if not v:
            a.text(0.5, 0.5, "no trades yet", ha="center", transform=a.transAxes, color=GREY)
            continue
        t = pd.to_datetime([x[0] for x in v["series"]]).tz_convert("America/New_York")
        a.plot(t, [x[1] for x in v["series"]], "-o", ms=3, color=c)
        if "prev" in v:
            a.axhline(v["prev"], color=GREY, lw=1, ls="--")
            a.annotate("prior day avg", (t[0], v["prev"]), fontsize=8, color=GREY, va="bottom")
        a.xaxis.set_major_locator(matplotlib.dates.HourLocator(interval=2, tz=t.tz))
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M", tz=t.tz))
        a.set_xlabel("New York time", fontsize=8, color=GREY)
        u = "bp" if v["unit"] == "bp" else ""
        ch = f"{v['change']:+.2f}{u}" if "change" in v else "n/a"
        last_t = pd.Timestamp(v["last_ts"]).tz_convert("America/New_York").strftime("%H:%M ET")
        rows += (f"<tr><td>{lab.split(' (')[0]}</td><td>{v['maturity']}</td><td><b>{v['last']:.2f}{u}</b> ({last_t})</td>"
                 f"<td>{ch}</td><td>{v['low']:.2f}-{v['high']:.2f}</td><td>{v['trades']}</td>"
                 f"<td>${v['notional_mm'] / 1e3:,.1f}bn</td></tr>")
    fig.tight_layout(); fig.savefig(SITE / "cdx_intraday.png", bbox_inches="tight"); plt.close(fig)
    return (f"<h2>CDX intraday, trade by trade (session of {r['date']}; checked {r['asof'][11:16]} UTC)</h2>"
            "<p>Real on-the-run CDX trades from DTCC's intraday slice reports, which publish the swap tape in files every ~20 seconds; "
            "the dashboard pulls them every 15 minutes in US hours. Same parser and error/correction handling as the end-of-day report; "
            "the chart shows the notional-weighted level per 15 minutes. Change is against the prior day's DTCC average.</p>"
            "<table><tr><th>Contract</th><th>Maturity</th><th>Last trade</th><th>Change</th><th>Range</th><th>Trades</th>"
            f"<th>Notional</th></tr>{rows}</table><img src='cdx_intraday.png' alt='CDX IG and HY intraday from DTCC slices'>")


def og_card(live: dict) -> None:
    """1200x627 link-preview image (LinkedIn, X, Slack) with the live IG/HY spread history."""
    fig = plt.figure(figsize=(12, 6.27), dpi=100, facecolor="#ffffff")
    fig.text(0.05, 0.86, "Credit Derivatives Engine", fontsize=34, weight="bold", color="#191919")
    fig.text(0.05, 0.79, "ISDA CDS · CDX indices · index options · CDO tranches · live in Python",
             fontsize=16, color="#555555")
    ig, hy = live["IG"], live["HY"]
    fig.text(0.05, 0.71, f"IG {ig['spread_used_bp']:.0f}bp   HY {hy['spread_used_bp']:.0f}bp   (CDX 5y, traded {ig['level_date']})",
             fontsize=15, color="#257de0", weight="bold")
    ax_ig = fig.add_axes([0.05, 0.12, 0.42, 0.5])
    ax_hy = fig.add_axes([0.54, 0.12, 0.42, 0.5])
    for k, a, c in (("IG", ax_ig, BLUE), ("HY", ax_hy, ORANGE)):
        h = pd.DataFrame(live[k]["history"], columns=["d", "v"])
        a.plot(pd.to_datetime(h["d"]), h["v"], color=c, lw=2.2)
        a.set_title(f"CDX {k} 5y (bp), one year", fontsize=13, loc="left")
        loc = matplotlib.dates.AutoDateLocator(maxticks=5)
        a.xaxis.set_major_locator(loc)
        a.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(loc))
        a.tick_params(labelsize=11)
    fig.text(0.96, 0.03, "sachinms206.github.io/Credit-Derivatives-Engine", fontsize=12, color="#888888", ha="right")
    fig.savefig(SITE / "og.png", dpi=100, facecolor="#ffffff")
    plt.close(fig)


def f(x, nd=1, suffix=""):
    if x is None:
        return "–"
    return f"{x:,.{nd}f}{suffix}"


def page(live: dict, research: dict | None, log: list[dict]) -> str:
    def contract_rows(k):
        c = live[k]["contract"]
        return (f"<tr><td>{k}</td><td>{f(live[k]['spread_used_bp'])}</td><td>{c['coupon_bp']}</td>"
                f"<td>{f(c['upfront_pct'], 2, '%')}</td><td>{f(c['price'], 2)}</td><td>{f(c['risky_duration'], 2)}</td>"
                f"<td>${f(c['cs01_per_10mm'], 0)}</td><td>${f(c['jtd_per_10mm'] / 1e6, 2)}m</td>"
                f"<td>{f(c['default_prob_5y'] * 100, 1, '%')}</td></tr>")

    def option_rows(k):
        o = live[k]["contract"]["options"]
        return "".join(f"<tr><td>{k}</td><td>{f(r['strike_bp'])}</td><td>{f(r['payer_bp'])}</td><td>{f(r['receiver_bp'])}</td></tr>"
                       for r in o["rows"])

    def nowcast(k):
        n = live[k]["nowcast"]
        if not n:
            return f"<tr><td>{k}</td><td colspan=5>waiting for the next fit</td></tr>"
        mv = "–" if n.get("move_bp") is None else f"{n['move_bp']:+.1f}"
        return (f"<tr><td>{k}</td><td>{f(n['close_bp'])} <span class=m>({n['close_date']})</span></td>"
                f"<td>{mv}</td><td><b>{f(n.get('live_bp'))}</b></td><td>{n['beta_credit']:+.1f} / {n['beta_rates']:+.1f}</td>"
                f"<td>{n['r2_oos']:.2f}</td></tr>")

    res_html = "<p class=m>The study runs once the ETF history has been downloaded.</p>"
    if research:
        hy = research["books"]["HY"]["strategies"]
        rows = ""
        for name in ("combined", "benchmark", "equity_momentum", "credit_momentum", "vol_regime", "value"):
            s = hy[name]
            p = s["periods"]
            rows += (f"<tr><td>{name.replace('_', ' ')}</td><td>{p['development']['sharpe']:.2f}</td>"
                     f"<td>{p['validation']['sharpe']:.2f}</td><td>{p['holdout']['sharpe']:.2f}</td>"
                     f"<td>{s['full_sharpe']:.2f}</td><td>{s['deflated_sharpe']:.2f}</td><td>{s['max_drawdown'] * 100:.1f}%</td></tr>")
        checks = "".join(f"<li>{'✅' if v else '❌'} {html.escape(k.replace('_', ' '))}</li>" for k, v in research["pass_criteria"].items())
        res_html = (f"<p>Verdict on the pre-registered criteria: <b>{research['verdict']}</b>.</p><ul class=checks>{checks}</ul>"
                    f"<table><tr><th>HY (HYG vs IEI)</th><th>Dev Sharpe</th><th>Validation</th><th>Holdout</th><th>Full</th>"
                    f"<th>Deflated SR</th><th>Max DD</th></tr>{rows}</table>"
                    f"<img src='credit_timing.png' alt='Growth of $1 for each HY strategy'>")
    study2_html = ""
    s2p = ROOT / "research" / "results_study2.json"
    if s2p.exists():
        s2 = json.loads(s2p.read_text())
        rows2 = "".join(f"<tr><td>{k.replace('_', ' ')}</td><td>{v['sharpe']:.2f}</td><td>{v.get('deflated_sharpe', float('nan')):.2f}</td>"
                        f"<td>{v['max_drawdown'] * 100:.0f}%</td><td>{'✅' if v.get('passes') else ('–' if k == 'benchmark' else '❌')}</td></tr>"
                        for k, v in s2["pooled_fresh"].items())
        study2_html = (f"<h3>Study 2: can anything beat holding hedged credit?</h3><p>Five strategies that keep the carry, "
                       f"<a href='{REPO}/blob/main/research/PREREGISTRATION_2.md'>pre-registered</a> and tested on three ETFs "
                       f"nobody had looked at (fallen angels ANGL, loans BKLN, EM debt EMB), deflated for all 43 trials. "
                       f"Verdict: <b>{s2['verdict']}</b>. The ensemble is the near-miss, and its position is tracked in the live log above.</p>"
                       f"<table><tr><th>Fresh books, pooled</th><th>Sharpe</th><th>Deflated SR</th><th>Max DD</th><th>Passed</th></tr>{rows2}</table>"
                       f"<img src='study2.png' alt='Study 2 strategies on the fresh books'>")
        shutil.copy(ROOT / "charts" / "07_study2.png", SITE / "study2.png")
    s3p = ROOT / "research" / "results_study3.json"
    if s3p.exists():
        s3 = json.loads(s3p.read_text())
        n_beat = sum(v["fresh_sharpe"] > v["fresh_benchmark"] for v in s3["signals"].values())
        study2_html += (f"<h3>Study 3: 19 signals from the literature</h3><p><a href='{REPO}/blob/main/research/PREREGISTRATION_3.md'>"
                        f"Pre-registered</a>, tested on seven more fresh credit ETFs, deflated for 81 trials. {n_beat} of 19 beat holding "
                        f"hedged credit on the fresh ETFs, but <b>{s3['verdict']}</b>. The leaders are all risk-off filters, and most of their edge "
                        f"is sidestepping March 2020. The most consistent, a financial-conditions (NFCI) filter, is tracked live.</p>"
                        f"<img src='study3.png' alt='Study 3 signals vs benchmark with confidence intervals'>")
        shutil.copy(ROOT / "charts" / "08_study3.png", SITE / "study3.png")
    log_rows = "".join(f"<tr><td>{r['date']}</td><td>{r['combined']:+.2f}</td><td>{r['target_position']:+.2f}×</td>"
                       f"<td class=h>{r['hash'][:16]}…</td></tr>" for r in reversed(log[-12:]))
    sig = log[-1] if log else None
    sig_html = (f"<p>Latest HY signal ({sig['date']}): <b>{sig['combined']:+.2f}</b>, so the target is "
                f"<b>{sig['target_position']:+.2f}×</b> duration-hedged HYG at 10% vol. "
                f"Components: " + ", ".join(f"{k.replace('_', ' ')} {v:+.2f}" for k, v in sig["signals"].items()) + ".</p>") if sig else ""
    tj = ROOT / "research" / "trade_1.json"
    trade_html = ""
    if tj.exists():
        t = json.loads(tj.read_text())
        intro = (f"<p>A single <a href='{REPO}/blob/main/research/TRADE_1.md'>pre-registered</a> relative-value trade, sized with this "
                 "engine's CS01s: <b>sell $10m CDX HY 5y protection, buy beta-weighted CDX IG 5y protection</b> (IG CS01 = 3.67 × HY CS01), "
                 "betting that HY retraces its excess widening versus IG. Rules (entry, target, stop, 60-day time stop) were frozen and hashed "
                 f"before entry (<span class=h>{t['params_sha256'][:16]}…</span>). Paper trade; the rules run on ICE bond-index spreads, which may not be republished, so status and P&L are shown but not levels. P&L is illustrative.</p>")
        if t["status"] == "AWAITING_ENTRY":
            body = (f"<p><b>Awaiting entry</b>: enters at the first spread observation dated on or after {t['params']['registered']}. "
                    f"Target {t['params']['target_X_bp']:+.1f}bp, stop entry + {t['params']['stop_offset_bp']}bp.</p>")
        elif t["status"] == "VOID":
            body = f"<p><b>Void</b>: X at entry ({t['entry_date']}) was below the registered threshold.</p>"
        else:
            st = "Open" if t["status"] == "OPEN" else f"Closed ({t['exit_reason']})"
            body = (f"<table><tr><th>Status</th><th>Entry</th><th>Target</th><th>Stop</th><th>IG notional</th>"
                    f"<th>Net carry / yr</th><th>Days held</th><th>P&L (incl. carry)</th></tr><tr><td>{st}</td><td>{t['entry_date']}</td>"
                    f"<td>X ≤ {t['params']['target_X_bp']:+.1f}bp</td><td>entry + {t['params']['stop_offset_bp']}bp</td>"
                    f"<td>${t['ig_notional'] / 1e6:,.1f}m</td><td>${t['net_carry_usd_per_year']:,}</td><td>{t['days_held']}</td>"
                    f"<td><b>${t['pnl_usd']:,}</b> ({t['last_mark']})</td></tr></table>"
                    "<img src='trade1.png' alt='Trade 1 P&L'>")
            shadow = json.loads((ROOT / "research" / "trade_1_cdx.json").read_text()) if (ROOT / "research" / "trade_1_cdx.json").exists() else {}
            if shadow.get("marks"):
                m_ = shadow["marks"][-1]
                body += (f"<p>The same position marked at the levels CDX actually traded: <b>${m_['pnl']:,}</b> ({m_['date']}).</p>")
        trade_html = "<h2>Trade 1: CDX HY vs IG compression (live paper trade)</h2>" + intro + body
    rec_rows, closed, wins = "", 0, 0
    for n, label in ((1, "CDX HY vs IG compression"), (2, "2s10s Treasury steepener"), (3, "Single-B vs BB decompression")):
        jp = ROOT / "research" / f"trade_{n}.json"
        if not jp.exists():
            continue
        r_ = json.loads(jp.read_text())
        stt = {"OPEN": "Open", "CLOSED": f"Closed ({r_.get('exit_reason')})", "AWAITING_ENTRY": "Awaiting entry", "VOID": "Void"}[r_["status"]]
        pnl = (("−" if r_["pnl_usd"] < 0 else "") + f"${abs(r_['pnl_usd']):,}") if "pnl_usd" in r_ else "–"
        if r_["status"] == "CLOSED":
            closed += 1
            wins += r_["pnl_usd"] > 0
        rec_rows += (f"<tr><td>{n}</td><td><a href='{REPO}/blob/main/research/TRADE_{n}.md'>{label}</a></td><td>{r_['params']['registered']}</td>"
                     f"<td>{r_.get('entry_date', '–')}</td><td>{stt}</td><td>{pnl}</td><td class=h>{r_['params_sha256'][:12]}…</td></tr>")
    if rec_rows:
        hit = f"{wins}/{closed} closed trades profitable" if closed else "no trade has closed yet"
        trade_html = ("<h2>Pre-registered trade record</h2><p>Every trade's rules are written, hashed and committed before its entry "
                      "observation exists, and every trade stays on this page whether it wins or loses. Hit rate: <b>" + hit + "</b>.</p>"
                      "<table><tr><th>#</th><th>Trade</th><th>Registered</th><th>Entry</th><th>Status</th><th>P&L (incl. carry)</th>"
                      "<th>Rules hash</th></tr>" + rec_rows + "</table>" + trade_html)
    for n, img, key, unit in ((2, "trade2.png", "spread", "2s10s"), (3, "trade3.png", None, "Y = B − 1.33 × BB")):
        jp = ROOT / "research" / f"trade_{n}.json"
        if not jp.exists():
            continue
        r_ = json.loads(jp.read_text())
        title = r_["trade"].split(": ", 1)[1]
        lat = r_.get(f"latest_{key}_bp")
        if key is None and r_["status"] in ("OPEN", "CLOSED"):    # rules run on ICE spreads: no levels shown
            stt = "Open" if r_["status"] == "OPEN" else f"Closed ({r_['exit_reason']})"
            p_ = r_["params"]
            body = (f"<table><tr><th>Status</th><th>Entry</th><th>Target</th><th>Stop</th><th>Days held</th><th>P&L (incl. carry)</th></tr>"
                    f"<tr><td>{stt}</td><td>{r_['entry_date']}</td><td>entry + {p_['target_offset_bp']:.0f}bp</td><td>entry − {p_['stop_offset_bp']:.0f}bp</td>"
                    f"<td>{r_['days_held']}</td><td><b>${r_['pnl_usd']:,}</b> ({r_['last_mark']})</td></tr></table>"
                    f"<p class=m>{unit}, on ICE bond-index spreads that may not be republished.</p><img src='{img}' alt='Trade {n} P&L'>")
        elif key is None:
            body = f"<p><b>{'Awaiting entry' if r_['status'] == 'AWAITING_ENTRY' else 'Void'}</b>.</p>"
        elif r_["status"] == "AWAITING_ENTRY":
            body = (f"<p><b>Awaiting entry</b>: enters at the first observation dated on or after {r_['params']['entry_on_or_after']}. "
                    f"Latest {unit} = <b>{lat:+.1f}bp</b> ({r_['latest_date']}).</p>")
        elif r_["status"] == "VOID":
            body = f"<p><b>Void</b>: the entry level ({r_.get('entry_' + key + '_bp')}bp on {r_['entry_date']}) failed the registered entry test.</p>"
        else:
            stt = "Open" if r_["status"] == "OPEN" else f"Closed ({r_['exit_reason']})"
            body = (f"<table><tr><th>Status</th><th>Entry</th><th>{unit} entry / now (bp)</th><th>Target / stop (bp)</th><th>P&L (incl. carry)</th></tr>"
                    f"<tr><td>{stt}</td><td>{r_['entry_date']}</td><td>{r_['entry_' + key + '_bp']:+.1f} / {r_['series'][-1][key + '_bp']:+.1f}</td>"
                    f"<td>{r_['target_bp']:+.1f} / {r_['stop_bp']:+.1f}</td><td><b>${r_['pnl_usd']:,}</b> ({r_['last_mark']})</td></tr></table>"
                    f"<img src='{img}' alt='Trade {n} chart'>")
        trade_html += (f"<h2>Trade {n}: {title} (live paper trade)</h2><p><a href='{REPO}/blob/main/research/TRADE_{n}.md'>Pre-registered</a> "
                       f"on {r_['params']['registered']}; rules hashed (<span class=h>{r_['params_sha256'][:16]}…</span>). Paper trade on proxies, "
                       "so P&L is illustrative.</p>" + body)
    cdx_html = intraday_section()
    cdxp = ROOT / "data" / "cdx_daily.csv"
    if cdxp.exists():
        import pandas as _pd
        cd = _pd.read_csv(cdxp)
        last_d = cd["date"].max()
        t = cd[cd["date"] == last_d].set_index("index")
        rows_ = ""
        for nm, lab in (("CDX.NA.IG", "CDX IG 5y"), ("CDX.NA.HY", "CDX HY 5y")):
            if nm not in t.index:
                continue
            r_ = t.loc[nm]
            lvl = f"{r_['spread_bp']:.2f}bp" if nm.endswith("IG") else f"{r_['price']:.3f} ({r_['spread_bp']:.1f}bp)"
            rng = (f"{r_['low']:.2f}-{r_['high']:.2f}bp" if nm.endswith("IG") else f"{r_['low']:.2f}-{r_['high']:.2f}")
            if nm.endswith("HY"):
                chk = "price-quoted: cash = price + accrued, ties exactly"
            else:
                chk = (f"{r_['cash_check_median_bp']:.2f}bp ({int(r_['cash_check_trades'])} trades)"
                       if _pd.notna(r_.get("cash_check_median_bp")) else "n/a")
            rows_ += (f"<tr><td>{lab}</td><td>{r_['maturity']}</td><td>{lvl}</td><td>{rng}</td><td>{int(r_['trades'])}</td>"
                      f"<td>${r_['notional_mm'] / 1e3:,.1f}bn</td><td>{chk}</td></tr>")
        hist = cd.pivot(index="date", columns="index", values="spread_bp").dropna()
        cdx_html += (f"<h2>Real CDX trades (DTCC public tape, {last_d})</h2><p>Every on-the-run CDX trade reported to the DTCC swap "
                    "data repository that day, notional-weighted. HY trades in price and is converted to a quoted spread through the "
                    "ISDA engine. The last column is the engine checked against the market: the median gap between the settlement "
                    "cash the engine computes from each trade's level and the cash actually reported (bp of notional; discounting on the SOFR curve "
                    "built from the same day's reported SOFR swaps, the market's own discount curve).</p>"
                    "<table><tr><th>Contract</th><th>Maturity</th><th>Avg level</th><th>Range</th><th>Trades</th><th>Notional</th>"
                    f"<th>Engine vs reported cash</th></tr>{rows_}</table>"
                    f"<p class=m>{len(hist)} day(s) of history so far; the series builds daily.</p>")
    msp = ROOT / "research" / "results_microstructure.json"
    if msp.exists():
        ms = json.loads(msp.read_text())
        op = ms.get("options", {})
        vrows = ""
        for nm in ("CDX.NA.IG", "CDX.NA.HY"):
            o_ = op.get(nm)
            if o_ and o_.get("atm_vol_latest") is not None:
                rng_ = o_["atm_vol_range"]
                vrows += (f"<tr><td>{nm.replace('CDX.NA.', 'CDX ')}</td><td>{o_['atm_vol_latest'] * 100:.0f}%</td>"
                          f"<td>{rng_[0] * 100:.0f}-{rng_[1] * 100:.0f}%</td><td>{o_['share_payers'] * 100:.0f}%</td></tr>")
        lrows = ""
        for nm in ("CDX.NA.IG", "CDX.NA.HY"):
            q = ms["liquidity"].get(nm)
            if q:
                lrows += (f"<tr><td>{nm.replace('CDX.NA.', 'CDX ')}</td><td>{q['median_daily_trades']:.0f}</td>"
                          f"<td>${q['median_daily_notional_bn']:.1f}bn</td><td>${q['trade_size_mm']['median']:.0f}m</td>"
                          f"<td>{q['share_block_trades'] * 100:.0f}%</td></tr>")
        roll_txt = ""
        for r_ in ms.get("rolls", []):
            roll_txt += (f"<li>{r_['index'].replace('CDX.NA.', 'CDX ')} roll on {r_['roll_date']} "
                         f"({r_['old_maturity'][:7]} to {r_['new_maturity'][:7]}): new series took 80% of volume by "
                         f"{r_['first_day_new_series_80pct_of_volume'] or 'n/a'}; median roll spread "
                         f"{r_['median_roll_spread_after_roll']} {r_['unit']}</li>")
        cdx_html += (f"<h2>How CDX trades: liquidity, rolls and implied vols ({ms['period'][0]} to {ms['period'][1]})</h2>"
                     "<table><tr><th>On-the-run</th><th>Median trades/day</th><th>Median notional/day</th>"
                     f"<th>Median trade</th><th>Block trades</th></tr>{lrows}</table>"
                     + (f"<ul>{roll_txt}</ul>" if roll_txt else "")
                     + "<img src='cdx_micro.png' alt='CDX liquidity and roll'>"
                     + ("<p>Implied vols from real option trades (Pedersen model; payer or receiver inferred only where exactly "
                        "one is consistent with the premium):</p><table><tr><th>Index</th><th>ATM vol, latest</th><th>Range</th>"
                        f"<th>Payers</th></tr>{vrows}</table><img src='cdx_vols.png' alt='CDX implied vols'>" if vrows else ""))
    snp = ROOT / "research" / "results_single_name.json"
    if snp.exists():
        sn = json.loads(snp.read_text())
        ents = sorted(((k_, v_) for k_, v_ in sn["entities"].items() if v_.get("enough_data", True)),
                      key=lambda kv: -kv[1]["trades"])[:15]
        rows_ = ""
        for k_, v_ in ents:
            rng_ = v_.get("spread_5y_range_bp")
            pd5 = v_.get("default_prob_5y")
            flag = "" if v_.get("consistent", True) else " (quoted and cash prints disagree)"
            rows_ += (f"<tr><td>{k_.title()}{flag}</td><td>{v_['sector']}</td><td>{v_['trades']:,}</td>"
                      f"<td>{v_['spread_5y_latest_bp'] if v_['spread_5y_latest_bp'] is not None else 'n/a'}</td>"
                      f"<td>{f'{rng_[0]:.0f}-{rng_[1]:.0f}' if rng_ else 'n/a'}</td><td>{len(v_['term_structure_bp'])}</td>"
                      f"<td>{f'{pd5 * 100:.1f}%' if pd5 is not None else 'n/a'}</td></tr>")
        cdx_html += (f"<h2>Single-name CDS from real trades (SEC-reported tape, {sn['period'][0]} to {sn['period'][1]})</h2>"
                     "<p>Each single-name trade names its reference entity. Where only the settlement cash is reported, the "
                     "direction is fixed by economics when only one is possible, or by nearby quoted trades on the same name; "
                     "mis-keyed prints are dropped by a robust filter. Curves are bootstrapped through the ISDA engine on the "
                     "SOFR curve.</p><table><tr><th>Entity</th><th>Type</th><th>Trades used</th><th>5y now (bp)</th>"
                     f"<th>5y range (bp)</th><th>Tenors</th><th>5y default prob.</th></tr>{rows_}</table>"
                     "<img src='single_names.png' alt='Single-name CDS curves'>")
    ec_html = ""
    ecp = ROOT / "research" / "results_equity_credit.json"
    if ecp.exists():
        ec = json.loads(ecp.read_text())
        o, l = ec["out_of_sample"], ec["latest"]
        ec_html = (f"<h2>Equity-implied credit (CreditGrades)</h2><p>The structural model turns the S&P 500 and VIX into an "
                   f"implied 5y corporate spread, fitted on 2003-14 and then frozen. Out of sample ({o['months']} months) it tracks the "
                   f"Gilchrist-Zakrajsek bond spread with a monthly-change correlation of {o['corr_monthly_changes']:.2f} "
                   f"(level correlation {o['corr_levels']:.2f}, RMSE {o['rmse_bp']:.0f}bp). Latest ({l['month']}): bonds "
                   f"{l['gz_bp']:.0f}bp vs equity-implied {l['model_bp']:.0f}bp, a gap of {l['gap_bp']:+.0f}bp "
                   f"(z = {l['gap_z_vs_oos']:+.1f} vs its out-of-sample history). Descriptive, index level: not a trading signal.</p>"
                   "<img src='equity_credit.png' alt='Equity-implied vs bond-market credit spread'>")
    if (ROOT / "research" / "results_cva.json").exists():
        ec_html += ("<h2>Counterparty risk: CVA and wrong-way risk</h2><p>CVA on 5y protection bought on a 200bp name, by default "
                    "correlation between dealer and reference entity (Gaussian copula). Semi-analytic lines, Monte Carlo dots.</p>"
                    "<img src='cva.png' alt='CVA by default correlation'>")
    ssp = ROOT / "research" / "results_swap_spreads.json"
    if ssp.exists():
        ss = json.loads(ssp.read_text())
        lt, md = ss["latest"], ss["median_bp"]
        cells = "".join(f"<tr><td>{k}</td><td>{lt[k]:+.1f}</td><td>{md[k]:+.1f}</td><td>{ss['range_bp'][k][0]:+.0f} to "
                        f"{ss['range_bp'][k][1]:+.0f}</td></tr>" for k in ("2y", "5y", "10y", "30y") if lt.get(k) is not None)
        ec_html += (f"<h2>US swap spreads from the public tape ({ss['period'][0]} to {ss['period'][1]})</h2>"
                    "<p>SOFR OIS par swap rate (median of the day's DTCC-reported swaps at that tenor, the same rates the "
                    "engine's discount curve is built from) minus the Treasury constant-maturity yield, as the market quotes it. "
                    "Negative spreads mean swaps yield less than Treasuries: dealers' balance-sheet cost and heavy Treasury supply. "
                    "This is the price relative-value funds trade when they buy Treasuries and pay fixed on swaps.</p>"
                    f"<table><tr><th>Tenor</th><th>Latest (bp)</th><th>Median (bp)</th><th>Range (bp)</th></tr>{cells}</table>"
                    "<img src='swap_spreads.png' alt='US SOFR swap spreads by tenor'>")
    tp = live["treasury_par_pct"]
    gen = datetime.fromisoformat(live["generated"]).strftime("%d %b %Y %H:%M UTC")
    return f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Credit Derivatives Engine: live</title>
<meta name=description content="ISDA CDS, CDX, index option and tranche pricing in Python, validated against Markit and QuantLib, pricing real CDX, SOFR and Treasury levels.">
<meta property="og:title" content="Credit Derivatives Engine: live">
<meta property="og:description" content="ISDA CDS, CDX, index option and tranche pricing in Python, validated against Markit and QuantLib, pricing real CDX, SOFR and Treasury levels.">
<meta property="og:image" content="https://sachinms206.github.io/Credit-Derivatives-Engine/og.png">
<meta property="og:image:width" content="1200"><meta property="og:image:height" content="627">
<meta property="og:url" content="https://sachinms206.github.io/Credit-Derivatives-Engine/">
<meta property="og:type" content="website"><meta name="twitter:card" content="summary_large_image">
<style>
body{{font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#191919;max-width:1040px;margin:0 auto;padding:24px 18px 60px;background:#fbfbfa}}
h1{{font-size:26px;margin:0}} h2{{font-size:18px;margin:34px 0 8px;border-bottom:1px solid #e4e4e4;padding-bottom:4px}}
.m{{color:#6b6b6b;font-size:13px}} .strip{{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:8px;margin-top:14px}}
.k{{background:#fff;border:1px solid #e6e6e6;border-radius:8px;padding:8px 10px}} .k b{{display:block;font-size:17px;white-space:nowrap;font-variant-numeric:tabular-nums}}
.k span{{font-size:12px;color:#6b6b6b}} table{{border-collapse:collapse;width:100%;background:#fff;font-variant-numeric:tabular-nums;font-size:14px;margin:8px 0}}
th,td{{border-bottom:1px solid #eee;padding:6px 8px;text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{font-weight:600;color:#444;font-size:13px}}
img{{max-width:100%;border:1px solid #eee;border-radius:6px;background:#fff;margin:6px 0}} .row{{display:grid;grid-template-columns:2fr 1fr;gap:12px}}
.h{{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:#666}} .note{{background:#f3f6fb;border-left:3px solid #257de0;padding:8px 12px;font-size:13.5px}}
.checks{{list-style:none;padding:0}} a{{color:#1f63b8}} @media(max-width:720px){{.row{{grid-template-columns:1fr}} table{{display:block;overflow-x:auto}}}}
</style></head><body>
<h1>Credit Derivatives Engine: live</h1>
<p class=m>Updated {gen} · rates as of {live['curve_date']}, CDX as of {live['IG']['level_date']} · <a href="{REPO}">source and validation on GitHub</a> · <a href="api/creditengine.html">API docs</a></p>
<div class=strip>
<div class=k><span>CDX IG 5y</span><b>{f(live['IG']['spread_used_bp'], 1)}bp</b><span>{live['IG']['percentile_1y'] * 100:.0f}th pct, 1y</span></div>
<div class=k><span>CDX HY 5y</span><b>{f(live['HY']['spread_used_bp'], 0)}bp</b><span>{live['HY']['percentile_1y'] * 100:.0f}th pct, 1y</span></div>
<div class=k><span>CDX HY price</span><b>{f(live['HY']['contract']['price'], 2)}</b><span>500bp coupon</span></div>
<div class=k><span>HY / IG</span><b>{live['HY']['spread_used_bp'] / live['IG']['spread_used_bp']:.1f}×</b><span>spread ratio</span></div>
<div class=k><span>UST 2y / 10y</span><b>{f(tp.get('ust_2y'), 2)} / {f(tp.get('ust_10y'), 2)}</b><span>%</span></div>
<div class=k><span>SOFR</span><b>{f(live['sofr_pct'], 2)}%</b><span>overnight</span></div>
</div>

<h2>Can credit ETFs predict CDX?</h2>
<p>Daily moves in CDX spreads are regressed on same-day credit-ETF and Treasury-ETF returns, then today's ETF returns move the last traded level. It works for high yield and barely for investment grade, as the out-of-sample R² shows. Real trades are in the CDX section below.</p>
<table><tr><th>Index</th><th>Last daily level</th><th>Predicted move today (bp)</th><th>Nowcast</th><th>β credit / β rates (bp per 1%)</th><th>Out-of-sample R²</th></tr>{nowcast('IG')}{nowcast('HY')}</table>

<h2>Live pricing through the ISDA engine</h2>
<p class=note>5y CDX at the last level it actually traded on the DTCC public tape ({live['IG']['level_date']}), at standard coupons (IG 100bp, R=40%; HY 500bp, R=30%), discounted on {live.get('discount_curve', 'US Treasuries')}. The pricing is the same ISDA code that reconciles to Markit to $0.0004 on $10m.</p>
<table><tr><th>Contract</th><th>Spread (bp)</th><th>Coupon</th><th>Upfront</th><th>Price</th><th>Risky dur.</th><th>CS01 / $10m</th><th>JTD / $10m</th><th>5y default prob.</th></tr>{contract_rows('IG')}{contract_rows('HY')}</table>
<p class=m>Index options (Pedersen model, expiry {live['IG']['contract']['options']['expiry']}, vol = 3m realised vol of CDX spreads: IG {live['IG']['realised_vol_3m'] * 100:.0f}%, HY {live['HY']['realised_vol_3m'] * 100:.0f}%), premium in bp upfront:</p>
<table><tr><th>Contract</th><th>Strike (bp)</th><th>Payer</th><th>Receiver</th></tr>{option_rows('IG')}{option_rows('HY')}</table>
<div class=row><img src="spreads.png" alt="IG and HY spread history"><img src="curve.png" alt="Treasury curve"></div>

{cdx_html}
{trade_html}
{ec_html}
<h2>Systematic credit timing: live forward test</h2>
<p>A pre-registered study (<a href="{REPO}/blob/main/research/PREREGISTRATION.md">committed before the data was downloaded</a>) of four signals for timing duration-hedged high-yield exposure. <b>It failed its pass criteria</b> (backtest below). Simply holding hedged HY beat every timing signal. The signal is still published and hash-chained each day, so its live record builds up and can't be edited after the fact. It is a record, not a recommendation.</p>
{sig_html}
<table><tr><th>Date</th><th>Combined signal</th><th>Target position</th><th>Study 2 ensemble (candidate)</th><th>NFCI filter (candidate)</th><th>SHA-256 (chained)</th></tr>{log_rows or '<tr><td colspan=6>starts with the first run</td></tr>'}</table>
<h3>Backtest on the pre-registered criteria</h3>
{res_html}
{study2_html}
<p class=m>Data: DTCC public swap tape (CDX, single-name CDS, SOFR swaps), FRED (Treasury yields, SOFR) and the Federal Reserve. The studies and Trades 1 and 3 also use licensed ICE BofA, Moody's, Cboe and Tiingo data, which is not republished here. Not investment advice.</p>
</body></html>"""


def build_api_docs() -> None:
    """API reference from the docstrings (pdoc), published at /api/. Skipped if pdoc is missing."""
    try:
        import pdoc
    except ImportError:
        return
    import creditengine
    pdoc.render.configure(docformat="markdown", footer_text=f"creditengine {creditengine.__version__}")
    pdoc.pdoc("creditengine", output_directory=SITE / "api")   # submodules are included


def main() -> None:
    SITE.mkdir(exist_ok=True)
    live = build_live()
    (SITE / "live.json").write_text(json.dumps({k: v for k, v in live.items()}, default=str))
    charts(live)
    rp = ROOT / "research" / "results.json"
    research = json.loads(rp.read_text()) if rp.exists() else None
    lp = ROOT / "research" / "forward_log.jsonl"
    log = [json.loads(x) for x in lp.read_text().splitlines()] if lp.exists() else []
    if (ROOT / "charts" / "06_credit_timing.png").exists():
        shutil.copy(ROOT / "charts" / "06_credit_timing.png", SITE / "credit_timing.png")
    if (ROOT / "charts" / "09_trade1.png").exists():
        shutil.copy(ROOT / "charts" / "09_trade1.png", SITE / "trade1.png")
    for src, dst in (("16_trade2.png", "trade2.png"), ("17_trade3.png", "trade3.png")):
        if (ROOT / "charts" / src).exists():
            shutil.copy(ROOT / "charts" / src, SITE / dst)
    for src, dst in (("10_equity_credit.png", "equity_credit.png"), ("11_cva_wrong_way.png", "cva.png"),
                     ("12_cdx_microstructure.png", "cdx_micro.png"), ("13_cdx_vols.png", "cdx_vols.png"),
                     ("14_single_name_curves.png", "single_names.png"), ("15_swap_spreads.png", "swap_spreads.png")):
        if (ROOT / "charts" / src).exists():
            shutil.copy(ROOT / "charts" / src, SITE / dst)
    build_api_docs()
    (SITE / "index.html").write_text(page(live, research, log))
    print("site built", datetime.now(timezone.utc).isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
