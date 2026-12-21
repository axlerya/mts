"""Point-in-time признаки сессий.

Правило: признаки сессии i считаются только по сессиям того же ключа,
которые ЗАКОНЧИЛИСЬ СТРОГО ДО start_i (finish_j < start_i). Строго — потому что
у сессий нулевой длины finish == start, и нестрогое условие подтянуло бы их
собственную длительность.

Все агрегаты — кумулятивные суммы по событиям «сессия закончилась»,
присоединённые к моменту старта через merge_asof. Это точно на уровне сессии
и одинаково считается для обучения и для онлайн-применения.

Запуск: python -m mts.features.sessions  ->  data/processed/features.parquet
Проверка на утечки: python -m mts.features.check_sessions
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from mts.config import CN_HOLIDAYS, DATA_START, OUTAGE_DAYS, PROCESSED  # noqa: F401
from mts.geo import EARTH_R, haversine_m  # noqa: F401

FEATURES_VERSION = "v1"

SHORT_S, LONG_S = 60, 3600
WINDOW = pd.Timedelta(days=7)
NIGHT_HOURS = range(0, 6)          # «домашняя» вышка
WORK_HOURS = range(10, 18)         # «рабочая» вышка (будни)


# ----------------------------------------------------------------------------- helpers
def asof(queries: pd.DataFrame, events: pd.DataFrame, by: list[str], cols: list[str],
         q_time: str = "start", e_time: str = "finish") -> pd.DataFrame:
    """Для каждой строки queries — последнее событие той же группы `by`
    со временем e_time < q_time (строго). Возвращает cols в порядке queries.index."""
    q = queries[by + [q_time]].copy()
    q["_qidx"] = np.arange(len(q))
    q = q.sort_values(q_time, kind="stable")
    e = events[by + [e_time] + cols].rename(columns={e_time: "_etime"}).sort_values("_etime", kind="stable")
    m = pd.merge_asof(q, e, left_on=q_time, right_on="_etime", by=by,
                      direction="backward", allow_exact_matches=False)
    return m.sort_values("_qidx")[cols].set_axis(queries.index)


def cum_events(ev: pd.DataFrame, by: list[str], values: dict[str, pd.Series]) -> pd.DataFrame:
    """Кумулятивные суммы значений по группе `by` в порядке finish (ev уже отсортирован по finish)."""
    out = ev[by + ["finish"]].copy()
    tmp = pd.DataFrame(values, index=ev.index)
    out[list(values)] = tmp.groupby([ev[b] for b in by], sort=False).cumsum()
    return out


def windowed(s: pd.DataFrame, ev: pd.DataFrame, by: list[str], cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Кумулятивные значения на момент start и на момент start - 7 дней."""
    now = asof(s, ev, by, cols).fillna(0.0)
    shifted = s[by].assign(start=s.start - WINDOW)
    past = asof(shifted, ev, by, cols).fillna(0.0)
    return now, past


def mean_std(n, sx, sxx):
    n = n.astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, sx / n, np.nan)
        var = np.where(n > 1, (sxx - sx ** 2 / n) / (n - 1), np.nan)
    return mean, np.sqrt(np.clip(var, 0, None))


def running_mode(ev: pd.DataFrame, key: str) -> pd.DataFrame:
    """Самая частая вышка пользователя «на данный момент» по событиям ev (отсортированы по finish).
    Возвращает таблицу событий: uid, finish, <key> — для последующего asof."""
    c = ev.groupby(["uid", "tower_id"], sort=False).cumcount() + 1
    prev_max = c.groupby(ev.uid, sort=False).cummax().groupby(ev.uid, sort=False).shift().fillna(0)
    new_leader = c > prev_max
    out = ev.loc[new_leader, ["uid", "finish", "tower_id"]].rename(columns={"tower_id": key})
    return out


# ----------------------------------------------------------------------------- main builder
def build_features(sessions: pd.DataFrame, towers: pd.DataFrame) -> pd.DataFrame:
    s = sessions.sort_values(["user_id", "start", "finish"]).reset_index(drop=True).copy()
    s["uid"] = s.user_id.cat.codes.astype("int32")
    s["ld"] = np.log1p(s.duration_s.astype("float64"))
    s["hour"] = s.start.dt.hour.astype("int8")
    has_t = s.has_tower.to_numpy()

    f = pd.DataFrame({"session_id": s.session_id})

    # --- время (известно в момент старта)
    mod = s.start.dt.hour * 60 + s.start.dt.minute
    day = s.start.dt.normalize()
    f["hour"] = s.hour
    f["mod_sin"] = np.sin(2 * np.pi * mod / 1440).astype("float32")
    f["mod_cos"] = np.cos(2 * np.pi * mod / 1440).astype("float32")
    f["dow"] = s.start.dt.day_of_week.astype("int8")
    f["is_weekend"] = (f.dow >= 5).astype("int8")
    f["is_holiday"] = day.isin(CN_HOLIDAYS).astype("int8")
    f["is_tariff_boundary"] = (s.start.dt.hour.isin([7, 23]) & (s.start.dt.minute == 0)).astype("int8")
    f["is_outage_day"] = day.isin(OUTAGE_DAYS).astype("int8")

    # --- события «сессия закончилась», упорядоченные по finish
    ev = s.sort_values("finish", kind="stable")
    one = pd.Series(1.0, index=ev.index)
    vals = {"n": one, "sx": ev.ld, "sxx": ev.ld ** 2,
            "n_short": (ev.duration_s < SHORT_S).astype("float64"),
            "n_long": (ev.duration_s > LONG_S).astype("float64")}

    # --- пользователь: всё прошлое + окно 7 дней
    cols = list(vals)
    e_u = cum_events(ev, ["uid"], vals)
    now, past = windowed(s, e_u, ["uid"], cols)
    f["u_n"] = now.n
    f["u_mean_ld"], f["u_std_ld"] = mean_std(now.n, now.sx, now.sxx)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["u_share_short"] = np.where(now.n > 0, now.n_short / now.n, np.nan)
        f["u_share_long"] = np.where(now.n > 0, now.n_long / now.n, np.nan)
    w = now[["n", "sx", "sxx"]] - past[["n", "sx", "sxx"]]
    f["u7_n"] = w.n
    f["u7_mean_ld"], _ = mean_std(w.n, w.sx, w.sxx)

    # --- пользователь: разнообразие вышек (только сессии с вышкой)
    evt = ev[ev.has_tower]
    c_prev = evt.groupby(["uid", "tower_id"], sort=False).cumcount().astype("float64")   # визитов до этого
    xlogx = lambda x: np.where(x > 0, x * np.log(np.maximum(x, 1)), 0.0)
    lat0, lon0 = np.radians(31.2), 121.45
    px = np.radians(evt.lon - lon0) * np.cos(lat0) * EARTH_R / 1000      # км, локальная проекция
    py = np.radians(evt.lat) * EARTH_R / 1000 - np.radians(31.2) * EARTH_R / 1000
    e_div = cum_events(evt, ["uid"], {
        "nt": pd.Series(1.0, index=evt.index),
        "new_tower": (c_prev == 0).astype("float64"),
        "d_xlogx": pd.Series(xlogx(c_prev + 1) - xlogx(c_prev), index=evt.index),
        "px": px, "py": py, "pxx": px ** 2, "pyy": py ** 2,
    })
    d = asof(s, e_div, ["uid"], ["nt", "new_tower", "d_xlogx", "px", "py", "pxx", "pyy"])
    nt = d.nt
    f["u_n_towers"] = d.new_tower.fillna(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["u_tower_entropy"] = np.where(nt > 0, np.log(nt) - d.d_xlogx / nt, np.nan)
        rg2 = d.pxx / nt + d.pyy / nt - (d.px / nt) ** 2 - (d.py / nt) ** 2
        f["u_rg_km"] = np.sqrt(np.clip(rg2, 0, None))

    # --- пользователь × вышка
    e_ut = cum_events(evt, ["uid", "tower_id"], {"n": pd.Series(1.0, index=evt.index), "sx": evt.ld, "sxx": evt.ld ** 2})
    e_ut["last_finish"] = e_ut.finish
    ut = asof(s, e_ut, ["uid", "tower_id"], ["n", "sx", "sxx", "last_finish"])
    f["ut_n"] = np.where(has_t, ut.n.fillna(0), np.nan)
    f["ut_mean_ld"], _ = mean_std(ut.n.fillna(0), ut.sx, ut.sxx)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["ut_share"] = np.where(has_t & (nt > 0), f.ut_n / nt, np.nan)
    f["ut_hours_since_last"] = (s.start - ut.last_finish).dt.total_seconds() / 3600

    # --- пользователь × час старта
    ev_h = ev.assign(hour=ev.start.dt.hour.astype("int8"))
    e_uh = cum_events(ev_h, ["uid", "hour"], {"n": one, "sx": ev.ld, "sxx": ev.ld ** 2})
    uh = asof(s, e_uh, ["uid", "hour"], ["n", "sx", "sxx"])
    f["uh_n"] = uh.n.fillna(0)
    f["uh_mean_ld"], _ = mean_std(uh.n.fillna(0), uh.sx, uh.sxx)

    # --- вышка: всё прошлое + окно 7 дней + час
    c_ut_prev = evt.groupby(["tower_id", "uid"], sort=False).cumcount()
    e_t = cum_events(evt, ["tower_id"], {"n": pd.Series(1.0, index=evt.index), "sx": evt.ld, "sxx": evt.ld ** 2,
                                         "users": (c_ut_prev == 0).astype("float64")})
    now, past = windowed(s, e_t, ["tower_id"], ["n", "sx", "sxx", "users"])
    f["t_n"] = now.n
    f["t_mean_ld"], f["t_std_ld"] = mean_std(now.n, now.sx, now.sxx)
    f["t_users"] = now.users
    w = now[["n", "sx", "sxx"]] - past[["n", "sx", "sxx"]]
    f["t7_n"] = w.n
    f["t7_mean_ld"], _ = mean_std(w.n, w.sx, w.sxx)
    evt_h = evt.assign(hour=evt.start.dt.hour.astype("int8"))
    e_th = cum_events(evt_h, ["tower_id", "hour"], {"n": pd.Series(1.0, index=evt.index), "sx": evt.ld})
    th = asof(s, e_th, ["tower_id", "hour"], ["n", "sx"])
    days_elapsed = ((s.start - DATA_START).dt.total_seconds() / 86400).clip(lower=1)
    f["th_rate"] = th.n.fillna(0) / days_elapsed
    with np.errstate(invalid="ignore", divide="ignore"):
        f["th_mean_ld"] = np.where(th.n > 0, th.sx / th.n, np.nan)
    tower_cols = ["t_n", "t_mean_ld", "t_std_ld", "t_users", "t7_n", "t7_mean_ld", "th_rate", "th_mean_ld"]
    f.loc[~has_t, tower_cols] = np.nan

    # --- предыдущая сессия (последняя, закончившаяся до старта)
    e_prev = ev[["uid", "finish", "tower_id", "lat", "lon", "ld", "start"]].rename(
        columns={"tower_id": "p_tower", "lat": "p_lat", "lon": "p_lon", "ld": "p_ld", "start": "p_start"})
    e_prev["p_finish"] = e_prev.finish
    p = asof(s, e_prev, ["uid"], ["p_tower", "p_lat", "p_lon", "p_ld", "p_finish"])
    f["prev_tower"] = p.p_tower.astype("float64")          # -1 = без вышки, NaN = нет истории
    f["prev_ld"] = p.p_ld
    f["gap_prev_h"] = (s.start - p.p_finish).dt.total_seconds() / 3600
    f["prev_same_tower"] = np.where(p.p_tower.notna() & has_t, (p.p_tower == s.tower_id).astype("float64"), np.nan)
    f["dist_prev_km"] = haversine_m(s.lat, s.lon, p.p_lat, p.p_lon) / 1000

    # --- «домашняя» и «рабочая» вышки на момент старта
    tw = towers.set_index("tower_id")
    for key, mask in [("home", evt.start.dt.hour.isin(NIGHT_HOURS)),
                      ("work", evt.start.dt.hour.isin(WORK_HOURS) & (evt.start.dt.day_of_week < 5))]:
        e_mode = running_mode(evt[mask], f"{key}_tower")
        m = asof(s, e_mode, ["uid"], [f"{key}_tower"])[f"{key}_tower"]
        f[f"is_{key}"] = np.where(m.notna() & has_t, (m == s.tower_id).astype("float64"), np.nan)
        hl = tw.reindex(m.fillna(-1).astype(int).to_numpy())
        f[f"dist_{key}_km"] = haversine_m(s.lat, s.lon, hl.lat.to_numpy(), hl.lon.to_numpy()) / 1000

    # --- идентификаторы/служебные (не признаки модели)
    f["user_id"] = s.user_id.to_numpy()
    f["tower_id"] = s.tower_id.to_numpy()
    f["start"] = s.start.to_numpy()
    f["finish"] = s.finish.to_numpy()
    f["duration_s"] = s.duration_s.to_numpy()
    f["has_tower"] = s.has_tower.to_numpy()

    fcols = [c for c in f.columns if c.startswith(("u_", "u7_", "ut_", "uh_", "t_", "t7_", "th_", "prev_", "dist_", "gap_", "is_"))]
    f[fcols] = f[fcols].astype("float32")
    return f


ID_COLS = ["session_id", "user_id", "tower_id", "start", "finish", "duration_s", "has_tower"]
FORBIDDEN = ["n_records", "finish", "overlaps_prev", "duration_s"]   # утечки для задачи 1.1


def feature_columns(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c not in ID_COLS]


if __name__ == "__main__":
    t0 = time.time()
    sessions = pd.read_parquet(PROCESSED / "sessions.parquet")
    towers = pd.read_parquet(PROCESSED / "towers.parquet")
    f = build_features(sessions, towers)
    f.attrs["features_version"] = FEATURES_VERSION
    f.to_parquet(PROCESSED / "features.parquet", index=False)
    print(f"{len(f):,} rows x {len(feature_columns(f))} features, {time.time() - t0:.0f}s, version {FEATURES_VERSION}")
