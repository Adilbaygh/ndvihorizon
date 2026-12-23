"""Study set-up shared by the experiment scripts: pixels, issue days, targets, seasonal fit, scoring."""
import numpy as np, yaml
from . import data, season, sets
CFG = yaml.safe_load(open(data.ROOT / "configs/default.yaml"))

class Study:
    def __init__(self, delay=None, date="actual", cfg=CFG, all_starts=False):
        """all_starts: test issue days also for scheduled composites without a file of either window (forecasts, no targets)."""
        self.cfg = cfg; self.all_starts = all_starts; D = data.load(); c = cfg; sp = c["split"]
        self.delay = c["delay_days"] if delay is None else delay
        tr = D["start"] < data.day(sp["train"][1] + 1)
        good = (D["q"] == 0) & tr; n = good.sum(1)
        p95 = np.array([np.quantile(y[g], .95) if g.any() else -1 for y, g in zip(D["ndvi"], good)])
        px = c["pixels"]; land = D["land"][:, tr].mean(1) >= px["land_share"]
        self.counts = dict(seabed=len(n), land=int(land.sum()), enough=int((land & (n >= px["min_good_train"])).sum()))
        k = land & (n >= px["min_good_train"]) & (p95 >= px["p95_min"]); self.counts["studied"] = int(k.sum())
        for f in ("ndvi", "day", "q"): setattr(self, f, D[f][k])
        for f in ("lat", "lon", "z"): setattr(self, f, D[f][k])
        self.p95 = p95[k]; self.start, self.end, self.made = D["start"], D["end"], D["made"].copy()
        self.true_day = self.day
        if date == "middle": self.day = np.broadcast_to((self.start + self.end) // 2, self.day.shape).copy()
        self.use_versions(D["earlier"], k, date)
        self.good = good[k]; self.fit_season(tr); self.issues()

    def use_versions(self, earlier, k, date):
        """Fitting and calibration use the newest version of every file produced by the first test issue day (`freeze`).
        self.versions[i]: all versions (production day, day, ndvi, q) of the composites with more than one, oldest first."""
        self.freeze = data.day(self.cfg["split"]["test"][0]) - 1; self.versions = {}; self.day, self.ndvi, self.q = (x.copy() for x in (self.day, self.ndvi, self.q))
        for v in earlier:
            i = int(np.nonzero(self.start == v["start"])[0][0]); d = np.full(len(self.ndvi), (v["start"] + v["end"]) // 2) if date == "middle" else v["day"][k]
            self.versions.setdefault(i, []).append((v["made"], d, v["ndvi"][k], v["q"][k]))
        for i, L in self.versions.items():
            L.append((int(self.made[i]), self.day[:, i].copy(), self.ndvi[:, i].copy(), self.q[:, i].copy())); L.sort(key=lambda v: v[0])
            old = [v for v in L if v[0] <= self.freeze]
            if old: self.made[i], self.day[:, i], self.ndvi[:, i], self.q[:, i] = old[-1]

    def fit_season(self, tr):
        c = self.cfg["season"]; cut = data.day(c["inner_split"]); best = None; self.season_cv = []
        a = self.good & (self.start < cut); b = self.good & (self.start >= cut)
        ok = (a.sum(1) >= 20) & (b.sum(1) > 0)
        for K in c["K"]:
            for lam in c["lambda"]:
                if lam == 0 and K == 3: continue
                B = season.fit(self.day[ok], self.ndvi[ok], a[ok], K, lam); e = (self.ndvi[ok] - season.evaluate(B, self.day[ok]))[b[ok]]
                s = float(np.sqrt(np.mean(e ** 2))); self.season_cv.append((K, lam, s))
                if best is None or s < best[0] - 1e-9: best = (s, K, lam)
        self.K0, self.lam0 = best[1:]; self.set_season(self.K0, self.lam0)

    def set_season(self, K, lam):
        """Fit m(d) on the training years and derive the residuals and the three pixel units used for a and eps."""
        self.K, self.lam = K, lam; self.B = season.fit(self.day, self.ndvi, self.good, K, lam)
        self.res = self.ndvi - season.evaluate(self.B, self.day); r = np.where(self.good, self.res, np.nan)
        self.s = np.maximum(np.nanstd(r, 1), .003); self.rbar = np.nanmax(np.abs(r), 1); step = self.s.copy()
        for p in range(len(step)):       # 0.9 quantile of the changes between good observations at most 48 days apart
            i = np.nonzero(self.good[p])[0]; g = np.abs(np.diff(self.res[p, i]))[np.diff(self.day[p, i]) <= 48]
            if len(g) > 5: step[p] = max(.003, np.quantile(g, .9))
        self.units = {"scaled": self.s, "step": step, "global": np.full_like(self.s, np.median(self.s))}
        self.seas0 = int(self.start[0]); self.seas = season.evaluate(self.B, np.arange(self.seas0, int(self.end[-1]) + 40))
        return self

    def issues(self):
        """Issue day T = day before the nominal start of a composite; targets: that composite and the next one."""
        y0, y1 = self.cfg["split"]["train"][0] + 1, self.cfg["split"]["test"][1]; S = []; pos = {int(s): i for i, s in enumerate(self.start)}
        for y in range(y0, y1 + 1):
            for d in range(1, 366, 16):
                b = data.day(y) + d - 1; b2 = data.day(y) + d + 15 if d < 353 else data.day(y + 1)
                if b in pos or b2 in pos or (self.all_starts and y >= self.cfg["split"]["test"][0] and b <= self.start[-1]): S.append((y, d, b, b2, pos.get(b, -1), pos.get(b2, -1)))
        S = np.array(S); self.year, self.doy = S[:, 0], S[:, 1]; self.T = S[:, 2] - 1
        self.wb = S[:, 2:4]; self.we = self.wb + 15; self.tidx = S[:, 4:6]
        self.last = np.array([(self.end + self.delay <= T).sum() for T in self.T])
        n = len(self.ndvi); self.y = np.full((n, len(S), 2), np.nan); self.yq = np.full((n, len(S), 2), 2, np.int8)
        for h in range(2):
            j = self.tidx[:, h]; g = j >= 0; self.yq[:, g, h] = self.q[:, j[g]]; self.y[:, g, h] = self.ndvi[:, j[g]]
        self.y[self.yq != 0] = np.nan                                  # targets: good quality only
        c = self.cfg["split"]; self.cal = (self.year >= c["calibration"][0]) & (self.year <= c["calibration"][1])
        self.test = self.year >= c["test"][0]; self.trn = (self.year <= c["train"][1]) & (self.we[:, 1] < data.day(c["calibration"][0]))
        self.cal &= self.we[:, 1] < data.day(c["test"][0]) + 3          # both windows end before the test years
        for h in range(2):                                             # calibration targets not produced by the first test issue day
            self.y[:, self.cal & (self.tidx[:, h] >= 0) & (self.made[self.tidx[:, h]] > self.freeze), h] = np.nan

        self.asof = {}                 # test issue days whose newest existing version of an available composite differs from the stored one
        for t in np.nonzero(self.test)[0]:
            for i in np.nonzero(self.end + self.cfg["delay_days"] <= self.T[t])[0]:
                if i not in self.versions and self.made[i] <= self.T[t]: continue
                v = [e for e in self.versions.get(int(i), []) if e[0] <= self.T[t]]
                if not v or v[-1][0] != self.made[i]: self.asof.setdefault(int(t), []).append((int(i), v[-1] if v else None))

    def at(self, t):
        """Acquisition day, NDVI, residual and quality as they existed on issue day t: the newest version of a file produced by
        then, or no observation if there was none."""
        if t not in self.asof: return self.day, self.ndvi, self.res, self.q
        d, y, r, q = self.day.copy(), self.ndvi.copy(), self.res.copy(), self.q.copy()
        for i, v in self.asof[t]:
            if v is None: q[:, i] = 2; continue
            _, d[:, i], y[:, i], q[:, i] = v; r[:, i] = y[:, i] - season.evaluate(self.B, d[:, i:i+1])[:, 0]
        return d, y, r, q

    def params(self, th):
        if (th["K"], th["lam"]) != (self.K, self.lam): self.set_season(th["K"], th["lam"])
        u = self.units[th["mode"]]; m = th.get("m", 1.)
        e0 = m * th["eps0"] * u
        return dict(a=m * th["a"] * u, eps0=e0, eps1=e0 * th["ratio"], H=th["H"], vbar=self.rbar / th["nu"])

    def forecast(self, th, which, boxed=False, single=False):
        p = self.params(th); t = np.nonzero(which)[0]
        def run(t, d, r, q):
            return sets.forecast_all(self.T[t], self.wb[t], self.we[t], self.last[t], d.astype(np.int64), r, q,
                                     self.seas, self.seas0, p["H"], self.rbar, p["vbar"], p["a"], p["eps0"], p["eps1"], boxed, single)
        out = run(t, self.day, self.res, self.q)
        for j, k in enumerate(t):
            if int(k) in self.asof:
                d, _, r, q = self.at(int(k))
                for a, b in zip(out, run(t[j:j+1], d, r, q)): a[:, j] = b[:, 0]
        return out

def scores(y, L, U, c=None, alpha=.1):
    """y, L, U, centre: 1-D arrays of evaluable cases."""
    c = (L + U) / 2 if c is None else c; e = y - c
    return dict(n=len(y), MAE=np.abs(e).mean(), RMSE=np.sqrt((e**2).mean()), PICP=((y >= L) & (y <= U)).mean(), MPIW=(U - L).mean(),
                IS=((U - L) + 2/alpha * (np.maximum(L - y, 0) + np.maximum(y - U, 0))).mean())
