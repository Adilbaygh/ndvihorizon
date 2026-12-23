"""Figures of the paper: (1) acceptance rule, (2) map of the share issued and one pixel's forecasts."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from datetime import date, timedelta
ROOT = Path(__file__).resolve().parents[1]; F = ROOT / "results/figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})
z = np.load(ROOT / "data/processed/forecasts.npz"); te = z["year"] >= 2022; o, st, y = z["o"][:, te], z["st"][:, te], z["y"][:, te]; T = z["T"][te]; wb = z["wb"][te]
R = (o[..., 1] - o[..., 0]) / 2; ok = np.isfinite(y); acc = (st == 0)[..., None] & (R <= .05)
share = np.array([a[k].mean() if k.any() else np.nan for a, k in zip(acc[..., 0], ok[..., 0])])
d = np.load(ROOT / "data/raw/dem.npz"); fig, ax = plt.subplots(2, 1, figsize=(2.95, 3.2), height_ratios=[1.75, 1])
ax[0].scatter(d["lon"][d["sea"]], d["lat"][d["sea"]], s=.6, c="#e4e4e4", lw=0, rasterized=True)
p = ax[0].scatter(z["lon"], z["lat"], s=3, c=share, cmap="viridis", vmin=0, vmax=1, lw=0); c = fig.colorbar(p, ax=ax[0], fraction=.04, pad=.02); c.set_label("Share issued"); c.outline.set_linewidth(.4)
ax[0].set_xlabel("Longitude (°E)", labelpad=1); ax[0].set_ylabel("Latitude (°N)"); ax[0].set_aspect(1.41); ax[0].set_title("(a)", loc="left", fontsize=8)
# example pixel: 0.75 quantile of p95 among the fifth with the most targets; chosen by rule, not by accuracy
n = ok[..., 0].sum(1); cand = np.nonzero(n >= np.quantile(n, .8))[0]; i = cand[np.argsort(z["p95"][cand])[int(.75 * len(cand))]]
day = lambda v: date(2010, 1, 1) + timedelta(int(v)); k = (T >= (date(2022, 1, 1) - date(2010, 1, 1)).days) & (T < (date(2025, 1, 1) - date(2010, 1, 1)).days)
for t in np.nonzero(k)[0]:
    if st[i, t] == 0:
        good = acc[i, t, 0]; ax[1].fill_between([day(wb[t, 0]), day(wb[t, 0] + 15)], *[[v] * 2 for v in o[i, t, 0]], color="#2a78b5" if good else "#c9c9c9", alpha=.55, lw=0)
m = k & ok[i, :, 0]; ax[1].plot([day(v + 8) for v in wb[m, 0]], y[i, m, 0], "k.", ms=2.6); ax[1].set_ylabel("NDVI"); ax[1].set_title("(b)", loc="left", fontsize=8)
ax[1].xaxis.set_major_locator(matplotlib.dates.YearLocator()); ax[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
fig.tight_layout(pad=.3, h_pad=.6); fig.savefig(F / "fig2.png"); print("example pixel", i, z["lat"][i].round(3), z["lon"][i].round(3), "p95", z["p95"][i].round(3), "targets", m.sum(), "covered", ((y[i, m, 0] >= o[i, m, 0, 0]) & (y[i, m, 0] <= o[i, m, 0, 1])).sum(), "with interval", (st[i, m] == 0).sum())
a = pd.read_csv(ROOT / "results/tables/acceptance.csv"); fig, ax = plt.subplots(1, 2, figsize=(2.95, 1.85)); S = {"Set-membership (proposed)": ("Set-membership", "#1f5fa8", "o", "-"), "Quantile boosting (CQR)": ("Boosting", "#d1711c", "s", "--"), "Kalman filter": ("Kalman", "#0f9d8a", "^", "-."), "Seasonal profile": ("Seasonal profile", "#8e4fa8", "v", (0, (4, 1, 1, 1, 1, 1))), "Persistence": ("Persistence", "#777777", "d", ":")}
for n, (l, c, mk, ls) in S.items():
    b = a[(a.method == n) & (a.window == 1)]; ax[0].plot(b.tau, b.rate, color=c, marker=mk, ms=2.8, lw=1, ls=ls, label=l); ax[1].plot(b.tau, b.within, color=c, marker=mk, ms=2.8, lw=1, ls=ls)
ax[0].set_ylabel("Share accepted"); ax[1].set_ylabel("Accepted with error ≤ τ"); ax[0].set_title("(a)", loc="left", fontsize=8); ax[1].set_title("(b)", loc="left", fontsize=8)
for q in ax: q.set_xlabel("Tolerance τ", labelpad=1)
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=6.6, columnspacing=.9, handlelength=1.6, handletextpad=.3); fig.tight_layout(pad=.3, rect=(0, .14, 1, 1)); fig.savefig(F / "fig1.png")
