"""Wrong-way risk chart: CVA on 5y protection bought from a dealer, by default correlation.

    python research/cva_wrong_way.py -> research/results_cva.json, charts/11_cva_wrong_way.png
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from creditengine.cva import cva_monte_carlo, cva_semi_analytic  # noqa: E402

T, R, COUPON, r = 5.0, 0.4, 0.01, 0.04
REF_BP, DEALERS_BP = 200, {"strong dealer (50bp)": 50, "weak dealer (150bp)": 150}


def main():
    hR = REF_BP / 1e4 / (1 - R)
    rhos = np.round(np.arange(-0.4, 0.951, 0.05), 2)
    out = {"setup": {"tenor": T, "reference_spread_bp": REF_BP, "coupon_bp": COUPON * 1e4,
                     "recovery": R, "rate": r, "copula": "Gaussian"}, "curves": {}, "mc_checks": []}
    for name, bp in DEALERS_BP.items():
        hC = bp / 1e4 / (1 - R)
        out["curves"][name] = [cva_semi_analytic(T, hR, hC, float(p), r, R, R, COUPON).cva_running_bp for p in rhos]
        for p in (0.0, 0.5, 0.9):
            a = cva_semi_analytic(T, hR, hC, p, r, R, R, COUPON)
            m = cva_monte_carlo(T, hR, hC, p, r, R, R, COUPON, n_paths=100_000)
            out["mc_checks"].append({"dealer": name, "rho": p, "semi_analytic_bp": a.cva_running_bp,
                                     "monte_carlo_bp": m.cva_running_bp,
                                     "mc_se_bp": m.std_err / a.cva * a.cva_running_bp if a.cva else 0.0})
    out["rhos"] = rhos.tolist()
    (ROOT / "research/results_cva.json").write_text(json.dumps(out, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = {"strong dealer (50bp)": "#1f3b73", "weak dealer (150bp)": "#c0392b"}
    for name, ys in out["curves"].items():
        ax.plot(rhos, ys, color=colors[name], lw=2, label=f"Bought from a {name}")
    for c in out["mc_checks"]:
        ax.errorbar(c["rho"], c["monte_carlo_bp"], yerr=2 * c["mc_se_bp"], fmt="o", ms=4,
                    color=colors[c["dealer"]], capsize=3)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_xlabel("Default correlation between dealer and reference entity (Gaussian copula)")
    ax.set_ylabel("CVA, bp running")
    ax.set_title(f"Wrong-way risk: buying 5y protection on a {REF_BP}bp name (100bp coupon)\n"
                 "lines: semi-analytic; dots: Monte Carlo with 2 s.e. bars", fontsize=10.5, loc="left")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.6)
    fig.tight_layout()
    fig.savefig(ROOT / "charts/11_cva_wrong_way.png", dpi=150)
    return out


if __name__ == "__main__":
    o = main()
    for k, v in o["curves"].items():
        print(k, {p: round(y, 2) for p, y in zip(o["rhos"], v) if p in (-0.4, 0.0, 0.5, 0.9)})
    for c in o["mc_checks"]:
        print(c)
