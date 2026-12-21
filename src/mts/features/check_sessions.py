"""Тест на утечки и корректность признаков.

Для случайных сессий пересчитывает признаки «в лоб» — только по сессиям,
закончившимся строго до start, — и сравнивает с features.parquet.
Также проверяет, что ни один признак не меняется, если «испортить будущее»
(перемешать длительности всех сессий, начавшихся после start).

Запуск: python -m mts.features.check_sessions [n_samples]
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

from mts.features.sessions import PROCESSED, build_features, feature_columns, haversine_m

RTOL, ATOL = 1e-4, 1e-4


def brute_force(s: pd.DataFrame, by_user: dict, by_tower: dict, by_ut: dict, row) -> dict:
    t0 = row.start
    h = by_user[row.user_id]
    h = h[h.finish < t0]
    out = {"u_n": len(h)}
    ld = np.log1p(h.duration_s.to_numpy(dtype="float64"))
    out["u_mean_ld"] = ld.mean() if len(ld) else np.nan
    out["u_std_ld"] = ld.std(ddof=1) if len(ld) > 1 else np.nan
    w = h[h.finish >= t0 - pd.Timedelta(days=7)]
    out["u7_n"] = len(w)
    ht = h[h.has_tower]
    out["u_n_towers"] = ht.tower_id.nunique()
    if len(ht):
        p = ht.tower_id.value_counts(normalize=True).to_numpy()
        out["u_tower_entropy"] = float(-(p * np.log(p)).sum())
    else:
        out["u_tower_entropy"] = np.nan
    hh = h[h.start.dt.hour == t0.hour]
    out["uh_n"] = len(hh)
    if len(h):
        last = h.loc[h.finish.idxmax()] if (h.finish == h.finish.max()).sum() == 1 else None
        if last is not None:
            out["gap_prev_h"] = (t0 - last.finish).total_seconds() / 3600
            out["prev_ld"] = np.log1p(last.duration_s)
    if row.has_tower:
        u = by_ut.get((row.user_id, row.tower_id))
        u = u[u.finish < t0] if u is not None else u
        out["ut_n"] = 0 if u is None else len(u)
        tt = by_tower[row.tower_id]
        tt = tt[tt.finish < t0]
        out["t_n"] = len(tt)
        out["t_users"] = tt.user_id.nunique()
        out["t_mean_ld"] = np.log1p(tt.duration_s.to_numpy(dtype="float64")).mean() if len(tt) else np.nan
        night = ht[ht.start.dt.hour < 6]
        if len(night):
            # самая частая ночная вышка; при равенстве — та, что первой достигла максимума (как в features.py)
            night = night.sort_values("finish", kind="stable")
            c = night.groupby("tower_id").cumcount() + 1
            leader = night.tower_id[c > c.cummax().shift().fillna(0)].iloc[-1]
            out["is_home"] = float(leader == row.tower_id)
    return out


def main(n: int = 1000, seed: int = 0) -> int:
    s = pd.read_parquet(PROCESSED / "sessions.parquet")
    f = pd.read_parquet(PROCESSED / "features.parquet").set_index("session_id")
    rng = np.random.default_rng(seed)
    sample = s.iloc[rng.choice(len(s), size=n, replace=False)]

    users = set(sample.user_id)
    towers_ = set(sample.tower_id[sample.has_tower])
    by_user = {u: g for u, g in s[s.user_id.isin(users)].groupby("user_id", observed=True)}
    by_tower = {t: g for t, g in s[s.tower_id.isin(towers_)].groupby("tower_id")}
    sub = s[s.user_id.isin(users) & s.has_tower]
    by_ut = {k: g for k, g in sub.groupby(["user_id", "tower_id"], observed=True)}

    mismatches, checked = [], 0
    for row in sample.itertuples(index=False):
        exp = brute_force(s, by_user, by_tower, by_ut, row)
        got = f.loc[row.session_id]
        for k, v in exp.items():
            g = got[k]
            checked += 1
            both_nan = pd.isna(v) and pd.isna(g)
            if not both_nan and not np.isclose(float(g), float(v), rtol=RTOL, atol=ATOL):
                mismatches.append((row.session_id, k, v, g))
    print(f"[1] brute-force: проверено {checked:,} значений на {n} сессиях, расхождений: {len(mismatches)}")
    for m in mismatches[:15]:
        print("    ", m)

    # [2] «испорченное будущее»: признаки сессий до момента T не должны зависеть от данных после T
    T = pd.Timestamp("2014-09-15")
    s2 = s.copy()
    fut = s2.start >= T
    s2.loc[fut, "duration_s"] = rng.permutation(s2.loc[fut, "duration_s"].to_numpy())
    s2.loc[fut, "finish"] = s2.loc[fut, "start"] + pd.to_timedelta(s2.loc[fut, "duration_s"], unit="s")
    s2.loc[fut, "tower_id"] = rng.permutation(s2.loc[fut, "tower_id"].to_numpy())
    towers = pd.read_parquet(PROCESSED / "towers.parquet")
    f2 = build_features(s2, towers).set_index("session_id")
    f1 = f
    past_ids = s.session_id[s.finish < T - pd.Timedelta(days=1)]   # далеко от границы
    cols = feature_columns(f1.reset_index())
    a = f1.loc[past_ids, cols].astype("float64")
    b = f2.loc[past_ids, cols].astype("float64")
    diff = ~((a - b).abs().le(1e-5) | (a.isna() & b.isna()))
    bad = diff.sum()
    bad = bad[bad > 0]
    print(f"[2] будущее после {T.date()} перемешано: признаков, изменившихся в прошлом: {len(bad)}")
    if len(bad):
        print(bad.to_string())
    return int(bool(mismatches) or len(bad) > 0)


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000))
