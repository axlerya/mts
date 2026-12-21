"""Задача 1.2: вышка следующей сессии (notebooks/t1_session/02_next_tower.ipynb).

Момент прогноза — finish текущей сессии i. Что известно к этому моменту:
- визит пользователя на вышку известен с момента start визита;
- переход j -> j+1 известен с момента start_{j+1}.
Все счётчики считаются по событиям со временем СТРОГО меньше finish_i (mts.pit.PIT).
Пары с паузой < 0 (следующая сессия началась до конца текущей) исключаются:
в них «следующая» вышка уже известна в момент прогноза.

Кандидаты берутся из СНИМКА таблиц на начало периода (дёшево) плюс недавние вышки
пользователя (точно на момент прогноза). Признаки пары «сессия × кандидат» — точные.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mts.config import OUTAGE_DAYS
from mts.geo import haversine_m
from mts.pit import NT, PIT, SHIFT, T0, key, leader_events, tsec  # noqa: F401  (реэкспорт для ноутбуков)

H_S = 24 * 3600
K_MAX = 50
SOURCES = ["cur", "pers", "recent", "user_top", "glob", "near"]   # порядок = приоритет при равном ранге


# ----------------------------------------------------------------------------- цепочка и пары
def build_chain(sessions: pd.DataFrame) -> pd.DataFrame:
    """Сессии с вышкой в порядке (user, start); следующая вышка и признак допустимой пары."""
    c = sessions[sessions.has_tower].sort_values(["user_id", "start", "finish"]).reset_index(drop=True)
    ch = pd.DataFrame({
        "session_id": c.session_id.to_numpy(),
        "uid": c.user_id.cat.codes.to_numpy().astype(np.int64),
        "tower": c.tower_id.to_numpy().astype(np.int64),
        "lat": c.lat.to_numpy(), "lon": c.lon.to_numpy(),
        "start": c.start.to_numpy(), "finish": c.finish.to_numpy(),
        "ld": np.log1p(c.duration_s.to_numpy().astype(float)),
    })
    ch["ts"], ch["tf"] = tsec(ch.start), tsec(ch.finish)
    same_u = ch.uid.eq(ch.uid.shift(-1)).to_numpy()
    ch["nxt"] = np.where(same_u, ch.tower.shift(-1).fillna(-1), -1).astype(np.int64)
    nxt_ts = ch.ts.shift(-1).fillna(-1).to_numpy().astype(np.int64)
    ch["nxt_ts"] = np.where(same_u, nxt_ts, -1)
    ch["gap_s"] = np.where(same_u, ch.nxt_ts - ch.tf, np.nan)
    day = ch.start.dt.normalize()
    outage = day.isin(OUTAGE_DAYS).to_numpy() | np.r_[day.isin(OUTAGE_DAYS).to_numpy()[1:], False]
    ch["pair_ok"] = same_u & (ch.gap_s >= 0) & (ch.gap_s <= H_S) & ~outage
    ch["hour_f"] = ch.finish.dt.hour.astype(np.int64)
    ch["dp_f"] = ch.hour_f // 6
    h_s = ch.start.dt.hour
    ch["dp_s"] = (h_s // 6).astype(np.int64)
    ch["night"] = h_s.isin(range(0, 6)).to_numpy()
    ch["work"] = (h_s.isin(range(10, 18)) & (ch.start.dt.day_of_week < 5)).to_numpy()
    return ch


class Tables:
    """Point-in-time индексы по всей цепочке. Запрос с t = finish_i видит только прошлое."""

    def __init__(self, ch: pd.DataFrame):
        tr = ch[ch.pair_ok]
        u, cur, nx, te = tr.uid.to_numpy(), tr.tower.to_numpy(), tr.nxt.to_numpy(), tr.nxt_ts.to_numpy()
        dp = tr.dp_f.to_numpy()
        self.uc = PIT(key(u, cur, nx), te)                   # персональные переходы
        self.uc_tot = PIT(key(u, cur), te)
        self.uc_dp = PIT(key(u, cur, nx, dp), te)
        self.g = PIT(key(cur, nx), te)                       # глобальные
        self.g_tot = PIT(key(cur), te)
        ns = cur != nx
        self.uc_ns_tot = PIT(key(u[ns], cur[ns]), te[ns])
        self.g_ns_tot = PIT(key(cur[ns]), te[ns])
        vu, vt, vs = ch.uid.to_numpy(), ch.tower.to_numpy(), ch.ts.to_numpy()
        self.uv = PIT(key(vu, vt), vs)                       # визиты
        self.uv_tot = PIT(vu, vs)
        self.uv_dp = PIT(key(vu, vt, ch.dp_s.to_numpy()), vs)
        n, w = ch.night.to_numpy(), ch.work.to_numpy()
        self.uv_night = PIT(key(vu[n], vt[n]), vs[n])
        self.uv_work = PIT(key(vu[w], vt[w]), vs[w])
        self.t_pop = PIT(vt, vs)
        # лидеры (running mode) для baseline
        self.lead_user = self._lead(vu, vs, vt)
        self.lead_uc = self._lead(key(u, cur), te, nx)
        self.lead_g = self._lead(cur, te, nx)
        self.lead_uc_ns = self._lead(key(u[ns], cur[ns]), te[ns], nx[ns])
        self.lead_g_ns = self._lead(cur[ns], te[ns], nx[ns])

    @staticmethod
    def _lead(k, t, v):
        lk, lt, lv = leader_events(k, t, v)
        return PIT(lk, lt, val=lv)


# ----------------------------------------------------------------------------- baseline
def baselines(P: pd.DataFrame, T: Tables) -> pd.DataFrame:
    """Top-1 прогнозы baseline на момент finish. P: uid, cur, tq."""
    u, c, t = P.uid.to_numpy(), P.cur.to_numpy(), P.tq.to_numpy()
    b = pd.DataFrame(index=P.index)
    b["та же вышка"] = c
    b["топ-вышка пользователя"] = T.lead_user.last_val(u, t)
    b["глобальная цепь"] = T.lead_g.last_val(c, t)
    pers = T.lead_uc.last_val(key(u, c), t)
    b["персональная цепь + откат"] = np.where(pers >= 0, pers, np.where(b["глобальная цепь"] >= 0, b["глобальная цепь"],
                                                                         b["топ-вышка пользователя"]))
    g_ns = T.lead_g_ns.last_val(c, t)
    p_ns = T.lead_uc_ns.last_val(key(u, c), t)
    b["персональная → глобальная без self"] = np.where(p_ns >= 0, p_ns, g_ns)
    return b


# ----------------------------------------------------------------------------- кандидаты (снимок + недавние)
def snapshot_sources(ch: pd.DataFrame, snap_ts: int, n_pers=20, n_glob=20, n_user=10):
    tr = ch[ch.pair_ok & (ch.nxt_ts < snap_ts)]
    pers = tr.groupby(["uid", "tower", "nxt"]).size().rename("n").reset_index()
    pers = pers.sort_values(["uid", "tower", "n"], ascending=[True, True, False])
    pers["rank"] = pers.groupby(["uid", "tower"]).cumcount()
    pers = pers[pers["rank"] < n_pers]
    glob = tr.groupby(["tower", "nxt"]).size().rename("n").reset_index()
    glob = glob.sort_values(["tower", "n"], ascending=[True, False])
    glob["rank"] = glob.groupby("tower").cumcount()
    glob = glob[glob["rank"] < n_glob]
    v = ch[ch.ts < snap_ts].groupby(["uid", "tower"]).size().rename("n").reset_index()
    v = v.sort_values(["uid", "n"], ascending=[True, False])
    v["rank"] = v.groupby("uid").cumcount()
    v = v[v["rank"] < n_user]
    return pers, glob, v


def nearest_towers(towers: pd.DataFrame, k=5) -> pd.DataFrame:
    tw = towers.sort_values("tower_id")
    lat, lon = tw.lat.to_numpy(), tw.lon.to_numpy()
    d = haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, axis=1)[:, :k]
    ids = tw.tower_id.to_numpy()
    return pd.DataFrame({"tower": np.repeat(ids, k), "nxt": ids[idx].ravel(), "rank": np.tile(np.arange(k), len(ids))})


def recent_towers(ch: pd.DataFrame, n=10, lags=40) -> pd.DataFrame:
    """Последние n различных вышек пользователя, включая текущую сессию (известны к finish)."""
    u, tw = ch.uid.to_numpy(), ch.tower.to_numpy()
    rows, ranks, cands = [], [], []
    seen = np.full((len(ch), n), -1, dtype=np.int64)
    filled = np.zeros(len(ch), dtype=np.int64)
    for lag in range(lags):
        if lag == 0:
            x, ok = tw, np.ones(len(ch), bool)
        else:
            x = np.r_[np.full(lag, -1), tw[:-lag]]
            ok = np.r_[np.zeros(lag, bool), u[lag:] == u[:-lag]]
        new = ok & (filled < n) & ~(seen == x[:, None]).any(1)
        i = np.where(new)[0]
        seen[i, filled[i]] = x[i]
        filled[i] += 1
    r, c = np.nonzero(seen >= 0)
    return pd.DataFrame({"row": r, "nxt": seen[r, c], "rank": c})


def build_candidates(P: pd.DataFrame, ch: pd.DataFrame, snap_ts: int, near: pd.DataFrame,
                     recent: pd.DataFrame, k_max=K_MAX) -> pd.DataFrame:
    """P: пары (index = номер строки цепочки) с uid, cur. Возвращает длинную таблицу (pid, cand, src-флаги, prio)."""
    pers, glob, utop = snapshot_sources(ch, snap_ts)
    base = pd.DataFrame({"pid": np.arange(len(P)), "row": P.index.to_numpy(), "uid": P.uid.to_numpy(), "cur": P.cur.to_numpy()})
    parts = [base.assign(cand=base.cur, rank=0, src="cur")[["pid", "cand", "rank", "src"]]]
    m = base.merge(pers.rename(columns={"tower": "cur", "nxt": "cand"}), on=["uid", "cur"])
    parts.append(m.assign(src="pers")[["pid", "cand", "rank", "src"]])
    m = base.merge(recent.rename(columns={"nxt": "cand"}), on="row")
    parts.append(m.assign(src="recent")[["pid", "cand", "rank", "src"]])
    m = base.merge(utop.rename(columns={"tower": "cand"}), on="uid")
    parts.append(m.assign(src="user_top")[["pid", "cand", "rank", "src"]])
    m = base.merge(glob.rename(columns={"tower": "cur", "nxt": "cand"}), on="cur")
    parts.append(m.assign(src="glob")[["pid", "cand", "rank", "src"]])
    m = base.merge(near.rename(columns={"tower": "cur", "nxt": "cand"}), on="cur")
    parts.append(m.assign(src="near")[["pid", "cand", "rank", "src"]])
    L = pd.concat(parts, ignore_index=True)
    L["cand"] = L.cand.astype(np.int64)
    L["prio"] = L["rank"] * len(SOURCES) + L.src.map({s: i for i, s in enumerate(SOURCES)})
    for s in SOURCES:
        L[f"src_{s}"] = (L.src == s).astype(np.int8)
        L[f"rk_{s}"] = np.where(L.src == s, L["rank"], 99).astype(np.int16)
    agg = {"prio": "min", **{f"src_{s}": "max" for s in SOURCES}, **{f"rk_{s}": "min" for s in SOURCES}}
    C = L.groupby(["pid", "cand"], sort=False).agg(agg).reset_index()
    C = C.sort_values(["pid", "prio"], kind="stable")
    C["cand_rank"] = C.groupby("pid").cumcount()
    C = C[C.cand_rank < k_max].reset_index(drop=True)
    C["n_src"] = C[[f"src_{s}" for s in SOURCES]].sum(1).astype(np.int8)
    return C


# ----------------------------------------------------------------------------- признаки пары
CTX_FEATS = ["u_n", "u_n_towers", "u_tower_entropy", "u_rg_km"]


def pair_features(C: pd.DataFrame, P: pd.DataFrame, T: Tables, towers: pd.DataFrame):
    """C: кандидаты (pid, cand, ...); P: пары с uid, cur, tq, hour_f, dp_f, dow, cur_ld, gap_prev_h.
    Возвращает C с признаками (на месте)."""
    pid = C.pid.to_numpy()
    u, cur, t = P.uid.to_numpy()[pid], P.cur.to_numpy()[pid], P.tq.to_numpy()[pid]
    dp = P.dp_f.to_numpy()[pid]
    c = C.cand.to_numpy()
    f = C
    f["is_cur"] = (c == cur).astype(np.int8)
    f["uc_n"] = T.uc.count(key(u, cur, c), t)
    uc_tot = T.uc_tot.count(key(u, cur), t)
    uc_ns_tot = T.uc_ns_tot.count(key(u, cur), t)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["uc_share"] = np.where(uc_tot > 0, f.uc_n / uc_tot, np.nan).astype(np.float32)
        f["uc_ns_share"] = np.where((uc_ns_tot > 0) & (c != cur), f.uc_n / uc_ns_tot, np.nan).astype(np.float32)
    f["uc_tot"] = uc_tot
    f["uc_dp_n"] = T.uc_dp.count(key(u, cur, c, dp), t)
    lt = T.uc.last_t(key(u, cur, c), t)
    f["uc_last_h"] = np.where(lt >= 0, (t - lt) / 3600, np.nan).astype(np.float32)
    f["ucr_n"] = T.uc.count(key(u, c, cur), t)                     # обратный переход cand -> cur
    f["g_n"] = T.g.count(key(cur, c), t)
    g_tot = T.g_tot.count(cur, t)
    g_ns_tot = T.g_ns_tot.count(cur, t)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["g_share"] = np.where(g_tot > 0, f.g_n / g_tot, np.nan).astype(np.float32)
        f["g_ns_share"] = np.where((g_ns_tot > 0) & (c != cur), f.g_n / g_ns_tot, np.nan).astype(np.float32)
    f["uv_n"] = T.uv.count(key(u, c), t)
    uv_tot = T.uv_tot.count(u, t)
    with np.errstate(invalid="ignore", divide="ignore"):
        f["uv_share"] = np.where(uv_tot > 0, f.uv_n / uv_tot, np.nan).astype(np.float32)
    lt = T.uv.last_t(key(u, c), t)
    f["uv_last_h"] = np.where(lt >= 0, (t - lt) / 3600, np.nan).astype(np.float32)
    f["uv_dp_n"] = T.uv_dp.count(key(u, c, dp), t)
    f["uv_night"] = T.uv_night.count(key(u, c), t)
    f["uv_work"] = T.uv_work.count(key(u, c), t)
    g = C.groupby("pid", sort=False)
    for col, name in [("uv_night", "is_home"), ("uv_work", "is_work")]:
        mx = g[col].transform("max").to_numpy()
        f[name] = ((f[col].to_numpy() == mx) & (mx > 0)).astype(np.int8)
    f["t_pop"] = T.t_pop.count(c, t)
    tw = towers.set_index("tower_id")
    lat_c, lon_c = tw.lat.reindex(c).to_numpy(), tw.lon.reindex(c).to_numpy()
    lat_0, lon_0 = tw.lat.reindex(cur).to_numpy(), tw.lon.reindex(cur).to_numpy()
    f["dist_km"] = (haversine_m(lat_0, lon_0, lat_c, lon_c) / 1000).astype(np.float32)
    # ранги внутри сессии по главным счётчикам
    for col in ["uc_n", "g_n", "uv_n"]:
        f[f"{col}_rk"] = g[col].rank(ascending=False, method="min").astype(np.float32)
    f["n_cands"] = g.cand.transform("size").astype(np.int16)
    # контекст сессии
    for col in ["hour_f", "dow", "cur_ld", "gap_prev_h"] + [c for c in CTX_FEATS if c in P]:
        f[col] = P[col].to_numpy()[pid].astype(np.float32)
    return f


RANK_FEATS = (["prio", "cand_rank", "n_src"] + [f"src_{s}" for s in SOURCES] + [f"rk_{s}" for s in SOURCES] +
              ["is_cur", "uc_n", "uc_share", "uc_ns_share", "uc_tot", "uc_dp_n", "uc_last_h", "ucr_n",
               "g_n", "g_share", "g_ns_share", "uv_n", "uv_share", "uv_last_h", "uv_dp_n", "uv_night", "uv_work",
               "is_home", "is_work", "t_pop", "dist_km", "uc_n_rk", "g_n_rk", "uv_n_rk", "n_cands",
               "hour_f", "dow", "cur_ld", "gap_prev_h"] + CTX_FEATS)


def make_pairs(ch: pd.DataFrame, lo: str, hi: str, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """Пары для периода [lo, hi) по start текущей сессии."""
    m = ch.pair_ok & (ch.start >= lo) & (ch.start < hi)
    P = ch[m].rename(columns={"tower": "cur"}).copy()
    P["tq"] = P.tf
    P["dow"] = P.finish.dt.day_of_week
    P["cur_ld"] = P.ld
    prev_tf = ch.tf.shift(1)
    same = ch.uid.eq(ch.uid.shift(1))
    P["gap_prev_h"] = np.where(same[m], (P.ts - prev_tf[m]) / 3600, np.nan)
    P["is_change"] = P.nxt != P.cur
    if feats is not None:
        P = P.merge(feats[["session_id"] + CTX_FEATS], on="session_id", how="left").set_axis(P.index)
    return P
