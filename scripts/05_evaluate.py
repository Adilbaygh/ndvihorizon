"""Test-year evaluation: comparison, ablations, acceptance rule, breakdowns, block bootstrap."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ndvihorizon.study import Study, scores, CFG
from ndvihorizon import baselines as bl
from ndvihorizon.data import ROOT
OUT = ROOT / "results/tables"; th = {k: json.load(open(OUT / f"theta_{k}.json"))["theta"] for k in ("main", "noq", "middle", "delay0", "constant")}; t0 = time.time()
S = Study(); every = np.ones(len(S.T), bool); R = {}
m = bl.middle(S); s2 = S.s[:, None]; one = np.ones((1, 1)); R["season_profile"] = [S.K0, S.lam0]   # best seasonal profile by inner validation
k, kp = bl.kalman(S, CFG["grid"]["season"]); b, bc, bi = bl.boosting(S, [[S.K0, S.lam0], [th["main"]["K"], th["main"]["lam"]]])
o, st, age = S.forecast(th["main"], every); hist = bl.history(S)
M = {"Set-membership (proposed)": (o, o.mean(-1))}
pers = np.repeat(hist[0][:, :, :1], 2, 2); M["Persistence"] = (bl.conformal(S, pers, dict(scaled=s2, glob=one))[0], pers)
M["Seasonal profile"] = (bl.conformal(S, m, dict(scaled=s2, glob=one))[0], m)
M["Kalman filter"] = (k, k.mean(-1)); R["kalman"] = kp
M["Quantile boosting (CQR)"] = (b, bc); R["boosting"] = bi
print("fitted", round(time.time() - t0), "s", kp, bi, flush=True)
fin = np.isfinite(S.y) & S.test[None, :, None]; ok = fin & (st == 0)[..., None] & np.isfinite(pers)
R["cases"] = dict(good_targets=int(fin.sum()), compared=int(ok.sum()), **{f"compared_h{h+1}": int(ok[..., h].sum()) for h in range(2)},
                  inconsistent=int((fin & (st == 1)[..., None]).sum()), no_observation=int((fin & (st == 2)[..., None]).sum()),
                  pixels=int(ok.any((1, 2)).sum()), issue_days=int(ok.any((0, 2)).sum()))
rows = []
for n, (I, C) in M.items():
    for h in range(2):
        g = ok[..., h]; rows.append(dict(method=n, window=h + 1, **scores(S.y[..., h][g], I[..., h, 0][g], I[..., h, 1][g], C[..., h][g])))
pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
bad = fin & (st == 1)[..., None]; R["inconsistent_MAE"] = {n: float(np.nanmean(np.abs(S.y - C)[bad])) for n, (I, C) in M.items() if n[:3] != "Set"}
for h in range(2):                  # the same by window: refusals, coverage of all good targets, persistence error where the model refused
    e = np.abs(S.y - pers)[..., h]; f = fin[..., h]; hit = ok[..., h] & (S.y[..., h] >= o[..., h, 0]) & (S.y[..., h] <= o[..., h, 1])
    R[f"window{h+1}"] = dict(good_targets=int(f.sum()), with_persistence=int((f & np.isfinite(pers[..., h])).sum()), interval=int((f & (st == 0)).sum()), inconsistent=int((f & (st == 1)).sum()), no_observation=int((f & (st == 2)).sum()), covered=int(hit.sum()),
        persistence_MAE_inconsistent=float(np.nanmean(e[f & (st == 1)])), persistence_MAE_interval=float(e[ok[..., h]].mean()))
iso = lambda d: str(np.datetime64("2010-01-01") + np.timedelta64(int(d), "D"))
late = {}
for t, L in S.asof.items():
    for i, v in L: late.setdefault(iso(S.start[i]) + (" left out" if v is None else " earlier version" if v[0] < S.made[i] else " newer version"), []).append(iso(S.T[t]))
keep = S.asof; S.asof = {}; v = S.forecast(th["main"], every); S.asof = keep; g = [np.isfinite(S.y[..., h]) & S.test & (v[1] == 0) for h in range(2)]
R["versions"] = dict(calibration_freeze=iso(S.freeze), composites={k: dict(first=v[0], last=v[-1], issue_days=len(v)) for k, v in late.items()}, proposed_with_latest_versions=[scores(S.y[..., h][g[h]], v[0][..., h, 0][g[h]], v[0][..., h, 1][g[h]]) for h in range(2)])
# --- block bootstrap (0.5-degree cells x calendar years) of differences to the proposed model
B = CFG["bootstrap"]; cell = np.unique(np.stack([(S.lat // B["block_deg"]), (S.lon // B["block_deg"])], 1), axis=0, return_inverse=True)[1].ravel()
yr = S.year - S.year.min(); nb = cell.max() + 1; blk = (cell[:, None] * (yr.max() + 1) + yr[None]); rng = np.random.default_rng(B["seed"])
def per(I, C, h):
    y = S.y[..., h]; L, U = I[..., h, 0], I[..., h, 1]
    return dict(MAE=np.abs(y - C[..., h]), IS=U - L + 20*(np.maximum(L - y, 0) + np.maximum(y - U, 0)), cov=((y >= L) & (y <= U)).astype(float), W=U - L)
def boot(x, g):
    ids = blk[g]; u, inv = np.unique(ids, return_inverse=True); sm = np.bincount(inv, x[g]); c = np.bincount(inv); i = rng.integers(0, len(u), (B["n"], len(u)))
    d = sm[i].sum(1) / c[i].sum(1); return [float(x[g].mean()), *map(float, np.quantile(d, [.025, .975])), len(u)]
R["bootstrap"] = {}
for h in range(2):
    g = ok[..., h]; p0 = per(*M["Set-membership (proposed)"], h); R["bootstrap"][f"coverage_h{h+1}"] = boot(p0["cov"], g)
    for n, v in M.items():
        if n[:3] == "Set": continue
        q = per(*v, h)
        for k_ in ("MAE", "IS", "W"): R["bootstrap"][f"{n}|{k_}|h{h+1}"] = boot(q[k_] - p0[k_], g)
        R["bootstrap"][f"{n}|coverage|h{h+1}"] = boot(q["cov"], g)
# --- ablations: variant and full model on the same cases; paired differences (variant minus full)
rows = []; pf = [per(*M["Set-membership (proposed)"], h) for h in range(2)]; R["ablation_difference"] = {}
def add(name, S_, o_, st_, how):
    for h in range(2):
        g = np.isfinite(S_.y[..., h]) & S_.test & (st_ == 0) & ok[..., h]; f = np.isfinite(S_.y[..., h]) & S_.test
        rows.append(dict(variant=name, setting=how, window=h + 1, inconsistent=float((st_[f] == 1).mean()), **scores(S_.y[..., h][g], o_[..., h, 0][g], o_[..., h, 1][g]), **{f"full_{a}": b for a, b in scores(S.y[..., h][g], o[..., h, 0][g], o[..., h, 1][g]).items()}))
        if name != "full": q = per(o_, o_.mean(-1), h); R["ablation_difference"][f"{name}|{how}|h{h+1}"] = dict(share_of_cases=float(g.sum() / ok[..., h].sum()), **{x: boot(q[x] - pf[h][x], g) for x in ("MAE", "IS", "cov", "W")})
add("full", S, o, st, "main")
for n, kw in (("box", dict(boxed=True)), ("single_day", dict(single=True))): v = S.forecast(th["main"], every, **kw); add(n, S, v[0], v[1], "same theta")
v = S.forecast(dict(th["main"], ratio=1.), every); add("one_error_bound", S, v[0], v[1], "same theta")
v = S.forecast(th["noq"], every); add("one_error_bound", S, v[0], v[1], "re-tuned")
S2 = Study(date="middle"); v = S2.forecast(th["main"], every); add("window_middle_date", S2, v[0], v[1], "same theta"); v = S2.forecast(th["middle"], every); add("window_middle_date", S2, v[0], v[1], "re-tuned")
S0 = Study(delay=0); v = S0.forecast(th["delay0"], every); add("delay_0", S0, v[0], v[1], "re-tuned"); ablation = rows
# --- RMSE differences to the proposed model, same block samples of squared errors
def boot_rmse(a, b, g):
    u, inv = np.unique(blk[g], return_inverse=True); A, B_ = (np.bincount(inv, x[g]) for x in (a, b)); c = np.bincount(inv); i = rng.integers(0, len(u), (B["n"], len(u))); m = c[i].sum(1)
    d = np.sqrt(A[i].sum(1) / m) - np.sqrt(B_[i].sum(1) / m); return [float(np.sqrt(a[g].mean()) - np.sqrt(b[g].mean())), *map(float, np.quantile(d, [.025, .975])), len(u)]
for h in range(2):
    for n, (I, C) in M.items():
        if n[:3] != "Set": R["bootstrap"][f"{n}|RMSE|h{h+1}"] = boot_rmse((S.y[..., h] - C[..., h])**2, (S.y[..., h] - o[..., h, :].mean(-1))**2, ok[..., h])
# --- acceptance rule
rows = []
for tau in CFG["tau"]:
    for n, (I, C) in M.items():
        for h in range(2):
            c = I[..., h, :].mean(-1); w = (I[..., h, 1] - I[..., h, 0]) / 2; g = fin[..., h] & np.isfinite(pers[..., 0]); a = g & (w <= tau) & ((st == 0) | (n[:3] != "Set")); e = np.abs(S.y[..., h] - C[..., h])
            r = dict(tau=tau, method=n, window=h + 1, rate=a.sum() / g.sum(), MAE_acc=e[a].mean() if a.any() else np.nan, within=(e[a] <= tau).mean() if a.any() else np.nan)
            rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "acceptance.csv", index=False)
rad = (o[..., 1] - o[..., 0]) / 2; T = S.test
R["horizon"] = {str(tau): [float((h_[:, T] == j).mean()) for j in range(3)] for tau in CFG["tau"] for h_ in [np.where((st == 0) & (rad[..., 0] <= tau), np.where(rad[..., 1] <= tau, 2, 1), 0)]}
# --- breakdowns of the proposed model
rows = []; doy = np.broadcast_to(S.doy, age.shape); terc = np.quantile(S.p95, [1/3, 2/3]); veg = np.broadcast_to(np.digitize(S.p95, terc)[:, None], age.shape); lastq = hist[3][..., 0]
groups = {"age 13-24": age <= 24, "age 25-32": (age > 24) & (age <= 32), "age 33-48": (age > 32) & (age <= 48), "age > 48": age > 48, "last good": lastq == 0, "last marginal": lastq == 1,
          "Mar-May": (doy > 59) & (doy <= 151), "Jun-Aug": (doy > 151) & (doy <= 243), "Sep-Nov": (doy > 243) & (doy <= 334), "Dec-Feb": (doy <= 59) | (doy > 334), **{f"p95 tercile {i+1}": veg == i for i in range(3)}, **{str(y): np.broadcast_to(S.year == y, age.shape) for y in range(2022, 2027)}}
for n, g0 in groups.items():
    for h in range(2):
        g = ok[..., h] & g0
        if g.sum() > 20: rows.append(dict(group=n, window=h + 1, accept05=float((rad[..., h][g] <= .05).mean()), **scores(S.y[..., h][g], o[..., h, 0][g], o[..., h, 1][g])))
pd.DataFrame(rows).to_csv(OUT / "breakdown.csv", index=False); R["p95_terciles"] = terc.tolist()
# --- vegetation terciles (0.95 quantile of training NDVI): good targets, share with an interval, coverage with its interval
R["terciles"] = {f"{i+1}|h{h+1}": dict(good_targets=int((fin[..., h] & (veg == i)).sum()), interval=int((ok[..., h] & (veg == i)).sum()), coverage=boot(pf[h]["cov"], ok[..., h] & (veg == i))) for i in range(3) for h in range(2)}
# --- window 2 passes at tau = 0.05 although window 1 does not (horizon 0)
w2 = (st == 0) & (rad[..., 0] > .05) & (rad[..., 1] <= .05) & T; R["only_window2_passes"] = dict(cases=int(w2.sum()), good_targets=int((w2 & fin[..., 1]).sum()), pairs=int(T.sum() * len(S.s)))
# --- interval centers of all methods, at tau = 0.05 and at the share of forecasts issued by the proposed model (narrowest intervals first)
R["center"] = {}
for h in range(2):
    g = fin[..., h] & np.isfinite(pers[..., 0]); n0 = int((g & (st == 0) & (rad[..., h] <= .05)).sum())
    for n, (I, C) in M.items():
        if n == "Persistence": continue                 # one width per window, no ranking
        e = np.abs(S.y[..., h] - I[..., h, :].mean(-1)); w = np.where(g & ((st == 0) | (n[:3] != "Set")), np.round(I[..., h, 1] - I[..., h, 0], 12), np.inf); a = w <= .1; j = np.argsort(w, axis=None, kind="stable")[:n0]
        R["center"][f"{n}|h{h+1}"] = dict(eligible=int(g.sum()), issued=int(a.sum()), within=float((e[a] <= .05).mean()), equal_share=n0 / int(g.sum()), equal_MAE=float(e.ravel()[j].mean()), equal_within=float((e.ravel()[j] <= .05).mean()))
# --- sensitivity of (11) to a minimum share of calibration cases with an interval
Cal = pd.read_csv(OUT / "calibration_main.csv"); Cal = Cal[Cal.ok]; rows = []
for share in (0, .85, .9):
    v = Cal[1 - Cal.V - Cal.none >= share].sort_values("MPIW", kind="stable").iloc[0]; q = {x: v[x] for x in ("mode", "a", "eps0", "ratio", "m", "lam")} | {x: int(v[x]) for x in ("H", "nu", "K")}; o_, s_, _ = S.forecast(q, every)
    for h in range(2):
        f = fin[..., h]; g = f & (s_ == 0); z = scores(S.y[..., h][g], o_[..., h, 0][g], o_[..., h, 1][g])
        rows.append(dict(minimum_share=share, H=q["H"], calibration_share=1 - v.V - v.none, calibration_MPIW=v.MPIW, window=h + 1, interval_share=g.sum() / f.sum(), covered_share=z["PICP"] * g.sum() / f.sum(), accept05=(g & (o_[..., h, 1] - o_[..., h, 0] <= .1)).sum() / f.sum(), **z))
pd.DataFrame(rows).to_csv(OUT / "issue_share.csv", index=False); S.params(th["main"])
# --- constant residual (a = 0, no slope), selected again by (11) and with all other parameters unchanged
v = S.forecast(th["constant"], every); rows = ablation; add("constant_residual", S, v[0], v[1], "re-tuned"); v = S.forecast(dict(th["main"], a=0., nu=1e12), every); add("constant_residual", S, v[0], v[1], "same theta"); pd.DataFrame(rows).to_csv(OUT / "ablation.csv", index=False); S.params(th["main"])
# --- test issue days on which the variant without delay uses a file produced later
R["delay_0_later_files"] = dict(issue_days=int(sum(((S0.end <= t) & (S0.end + S.delay > t) & (S0.made > t)).any() for t in S0.T[S0.test])), of=int(T.sum()))
# --- window 2 forecasts that also pass in window 1 (horizon 2), and targets for which both the model and boosting issue a forecast
g = fin[..., 1] & np.isfinite(pers[..., 1]) & (st == 0) & (rad[..., 1] <= .05); R["window2_issued"] = dict(alone=int(g.sum()), with_window1=int((g & (rad[..., 0] <= .05)).sum())); R["both_issued"] = {}
for h in range(2):
    g = fin[..., h] & np.isfinite(pers[..., h]) & (st == 0) & (rad[..., h] <= .05) & (b[..., h, 1] - b[..., h, 0] <= .1); R["both_issued"][f"h{h+1}"] = dict(cases=int(g.sum()), proposed=float((np.abs(S.y - o.mean(-1))[..., h][g] <= .05).mean()), boosting=float((np.abs(S.y - bc)[..., h][g] <= .05).mean()))
# --- Table 1 without the last composite as a target: Terra MODIS stopped collecting science data on 1 December 2026, one day before its end
i = len(S.start) - 1; u = S.q[:, i] < 2; R["without_last_composite"] = dict(start=iso(S.start[i]), last_usable_day=iso(S.day[u, i].max()), rows=[])
for n, (I, C) in M.items():
    for h in range(2):
        g = ok[..., h] & (S.tidx[:, h] != i)[None]; R["without_last_composite"]["rows"].append(dict(method=n, window=h + 1, **scores(S.y[..., h][g], I[..., h, 0][g], I[..., h, 1][g], C[..., h][g])))
# --- horizon at all scheduled composite starts, also without a file of either window
SA = Study(all_starts=True); v = SA.forecast(th["main"], SA.test); i = np.isin(SA.T[SA.test], S.T[T]); assert np.array_equal(v[1][:, i], st[:, T]) and np.allclose(v[0][:, i], o[:, T], atol=1e-12, equal_nan=True)
q = (v[0][..., 1] - v[0][..., 0]) / 2 <= .05; q = np.where(q[..., 0], np.where(q[..., 1], 2, 1), 0); R["horizon_all_starts"] = dict(issue_days=len(i), pairs=int(q.size), share=[float((q == j).mean()) for j in range(3)], issued_without_files=int((q[:, ~i] > 0).sum()))
# --- endpoint rule (Corollary 1) and run time
a = S.params(th["main"])["a"]; d2 = np.abs(np.diff(S.seas, 2, axis=1)); chk = tot = same = 0
for t in np.nonzero(T)[0]:
    for h in range(2):
        i = S.wb[t, h] - S.seas0; c = d2[:, i:i + 14].max(1) <= a; chk += c.sum(); tot += len(c)
R["endpoint_share"] = float(chk / tot); t1 = time.time(); S.forecast(th["main"], T); print("forecasts for", int(T.sum() * len(S.s)), "pixel and issue day pairs in", round(time.time() - t1, 3), "s")
np.savez_compressed(ROOT / "data/processed/forecasts.npz", o=o, st=st, age=age, y=S.y, T=S.T, wb=S.wb, year=S.year, lat=S.lat, lon=S.lon, p95=S.p95, s=S.s)
json.dump(R, open(OUT / "evaluation.json", "w"), indent=1); print("time", round(time.time() - t0), "s")
