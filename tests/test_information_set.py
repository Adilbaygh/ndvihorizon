"""Checks on the real arrays (skipped if the data have not been fetched)."""
import json
import numpy as np, pytest
from ndvihorizon import data
if not (data.ROOT / "data/raw/dem.npz").exists(): pytest.skip("no data", allow_module_level=True)
from ndvihorizon.study import Study
TH = dict(K=1, lam=30.0, mode="global", a=3e-4, eps0=.7, ratio=2.0, H=64, nu=400)

@pytest.fixture(scope="module")
def S(): return Study()

def test_delay_1_to_13_days_gives_one_information_set(S):
    for d in range(1, 14): assert np.array_equal([(S.end + d <= T).sum() for T in S.T], S.last)

def test_inputs_precede_issue_day_and_targets_follow(S):
    for t, T in enumerate(S.T):
        L = S.last[t]; assert S.end[:L].max() + S.delay <= T and S.wb[t, 0] == T + 1
        assert (S.day[:, :L][S.q[:, :L] < 2] <= T).all()

def test_future_and_unavailable_values_do_not_change_a_forecast(S):
    t = np.nonzero(S.test)[0][40]; w = np.zeros(len(S.T), bool); w[t] = True; a = S.forecast(TH, w)
    keep = S.res.copy(); S.res[:, S.last[t]:] = 9.0; b = S.forecast(TH, w); S.res[:] = keep
    assert np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1])

def test_training_quantities_ignore_later_years(S):
    assert S.start[S.good.any(0)].max() < data.day(2019)
    assert S.we[S.trn].max() < data.day(2019) and S.we[S.cal].max() <= data.day(2022) + 2 and S.wb[S.test].min() >= data.day(2022)

def test_acquisition_days_lie_in_the_window(S):
    ok = S.q < 2; off = (S.true_day - S.start)[ok]; assert off.min() >= 0 and off.max() <= 15

def test_files_produced_after_the_issue_day_are_not_used(S):
    assert len(S.asof) >= 4
    for t in np.nonzero(S.test)[0]:
        d, _, r, q = S.at(t); L = S.last[t]; late = np.nonzero(S.made[:L] > S.T[t])[0]
        assert sorted(late) == sorted(i for i, _ in S.asof.get(int(t), []))
        for i, v in S.asof.get(int(t), []): assert (q[:, i] == 2).all() if v is None else v["made"] <= S.T[t] and np.array_equal(q[:, i], v["q"])
    t, i = next((t, i) for t, L in S.asof.items() for i, v in L if v is None); assert S.end[i] > S.T[t] - 40; w = np.zeros(len(S.T), bool); w[t] = True   # the late file has no influence
    a = S.forecast(TH, w); keep = S.res[:, i].copy(); S.res[:, i] = 9.0; b = S.forecast(TH, w); S.res[:, i] = keep
    assert np.array_equal(a[0], b[0], equal_nan=True)
