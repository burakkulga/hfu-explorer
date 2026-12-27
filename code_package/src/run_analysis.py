"""
Command-line analysis of a core data set (default: the synthetic example).

    python src/run_analysis.py                      # data/synthetic_plugs.csv
    python src/run_analysis.py my_plugs.csv --K 4 --R 3000

Writes <input>_results.csv and <input>_figures.png next to the input file.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import hfu

ROOT = Path(__file__).resolve().parent.parent


def pick(df, names):
    for c in df.columns:
        if c.lower() in names:
            return df[c].to_numpy(float)
    raise KeyError(f"none of {names} found in columns {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", default=ROOT / "data" / "synthetic_plugs.csv", type=Path)
    ap.add_argument("--K", default="4",
                    help="number of slope units (default 4, as in the paper), or 'auto' "
                         "(lowest BIC of a Gaussian mixture of log FZI)")
    ap.add_argument("--min-pts", type=int, default=3, help="minimum plugs per segment")
    ap.add_argument("--drt-c", type=float, default=10.6, help="DRT constant")
    ap.add_argument("--sd-phi", type=float, default=0.005, help="porosity uncertainty (fraction)")
    ap.add_argument("--sd-lnk", type=float, default=0.20, help="permeability uncertainty (ln k)")
    ap.add_argument("--R", type=int, default=3000, help="Monte Carlo realizations")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    phi = pick(d, {"poro_frac", "porosity", "phi", "poro"})
    k = pick(d, {"perm_md", "permeability", "k", "perm"})
    if phi.max() > 1:
        phi = phi / 100

    lf = np.log10(hfu.fzi(phi, k))
    if str(a.K).lower() == "auto":
        a.K, bic = hfu.choose_k(lf, min_pts=a.min_pts)
        print(f"K chosen automatically: {a.K}  (BIC by K: "
              + ", ".join(f"{q}: {b:.1f}" for q, b in bic.items()) + ")")
    else:
        a.K = int(a.K)
    hu, limits = hfu.slope_units(phi, k, a.K, a.min_pts)
    dr = hfu.drt(phi, k, a.drt_c)
    fs, fd = hfu.fit_stats(hu, phi, k), hfu.fit_stats(dr, phi, k)
    f1 = hfu.fit_stats(np.zeros(len(k), int), phi, k)
    mc = hfu.monte_carlo(phi, k, a.K, a.min_pts, a.drt_c, a.sd_phi, a.sd_lnk, a.R, a.seed)

    print(f"{a.csv.name}: {len(k)} plugs")
    print("slope limits, FZI (um):", np.round(10 ** limits, 3).tolist())
    print("plugs per slope unit:", np.bincount(hu)[1:].tolist())
    print("DRT classes:", {int(u): int(c) for u, c in zip(*np.unique(dr, return_counts=True))})
    rows = [("single unit", f1, None), ("slope", fs, mc["slope_fixed"]),
            ("slope, limits re-derived", None, mc["slope_rederived"]), ("DRT", fd, mc["drt"])]
    print(f"\n{'method':26s} {'units':>5s} {'R2':>6s} {'RMSE':>6s} {'BIC':>8s} {'MC %':>6s} {'95% range':>12s}")
    for name, s, m in rows:
        u = f"{s['units']:5d} {s['R2']:6.3f} {s['RMSE']:6.3f} {s['BIC']:8.1f}" if s else " " * 28
        r = (f"{m['pct'].mean():6.1f} {np.percentile(m['pct'], 2.5):5.1f}-{np.percentile(m['pct'], 97.5):<5.1f}"
             if m else "")
        print(f"{name:26s} {u} {r}")

    out = d.copy()
    out["phi_z"] = hfu.phi_z(phi)
    out["RQI_um"] = hfu.rqi(phi, k)
    out["FZI_um"] = 10 ** lf
    out["HU_slope"] = [f"HU{u}" for u in hu]
    out["DRT"] = dr
    out["k_pred_slope_mD"] = 10 ** fs["log10_k_pred"]
    out["k_pred_DRT_mD"] = 10 ** fd["log10_k_pred"]
    out["retention_slope"] = mc["slope_fixed"]["retention"]
    out["retention_DRT"] = mc["drt"]["retention"]
    res = a.csv.with_name(a.csv.stem + "_results.csv")
    out.to_csv(res, index=False)
    print(f"\nwrote {res}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    limits_, cuts, xs, ys = hfu.segment(lf, a.K, a.min_pts)
    ax[0, 0].plot(xs, 10 ** ys, "k.", ms=5)
    for i, j in cuts:
        b, c = np.polyfit(xs[i:j], ys[i:j], 1)
        ax[0, 0].plot(xs[[i, j - 1]], 10 ** (b * xs[[i, j - 1]] + c), lw=2)
    for l in limits_:
        ax[0, 0].axvline(l, color="0.6", ls="--", lw=0.8)
    ax[0, 0].set(yscale="log", xlabel="log10 FZI (um)", ylabel="cumulative frequency (%)", title="Slope method")
    for lab, axx, ttl in ((hu, ax[0, 1], "Slope units"), (dr, ax[1, 0], "DRT")):
        for u in np.unique(lab):
            m = lab == u
            axx.loglog(out.phi_z[m], out.RQI_um[m], "o", ms=5, label=str(u))
        axx.set(xlabel="phi_z", ylabel="RQI (um)", title=ttl)
        axx.legend(fontsize=7, ncol=2)
    ax[1, 1].loglog(k, out.k_pred_slope_mD, "o", ms=4, label=f"slope (RMSE {fs['RMSE']:.3f})")
    ax[1, 1].loglog(k, out.k_pred_DRT_mD, "D", ms=4, label=f"DRT (RMSE {fd['RMSE']:.3f})")
    lo, hi = k.min() / 2, k.max() * 2
    ax[1, 1].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[1, 1].set(xlabel="measured k (mD)", ylabel="predicted k (mD)", title="Permeability reproduction")
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    png = a.csv.with_name(a.csv.stem + "_figures.png")
    fig.savefig(png, dpi=200)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
