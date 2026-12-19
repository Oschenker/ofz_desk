import asyncio
from datetime import date, timedelta

import aiohttp
import numpy as np
from scipy.optimize import brentq, least_squares

MOEX_BASE = "https://iss.moex.com/iss"
VALID_OFZ_PREFIXES = ("SU262", "262")


def get_settlement_date(today: date | None = None) -> date:
    d = (today or date.today()) + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


async def _fetch_json(session: aiohttp.ClientSession, url: str, params: dict | None = None) -> dict:
    timeout = aiohttp.ClientTimeout(total=30)
    async with session.get(url, params=params, timeout=timeout) as resp:
        resp.raise_for_status()
        return await resp.json()


async def load_ofz_universe(session: aiohttp.ClientSession) -> list[dict]:
    url = f"{MOEX_BASE}/engines/stock/markets/bonds/boards/TQOB/securities.json"
    data = await _fetch_json(session, url, {"iss.meta": "off"})

    sec_cols = data["securities"]["columns"]
    sec_rows = data["securities"]["data"]
    mkt_cols = data["marketdata"]["columns"]
    mkt_rows = data["marketdata"]["data"]

    mkt_map = {dict(zip(mkt_cols, r))["SECID"]: dict(zip(mkt_cols, r)) for r in mkt_rows}

    universe = []
    for row in sec_rows:
        s = dict(zip(sec_cols, row))
        secid = s["SECID"]
        if not secid.startswith(VALID_OFZ_PREFIXES):
            continue

        m = mkt_map.get(secid, {})
        fallback = m.get("LAST") or s.get("PREVPRICE")
        bid = m.get("BID") or fallback
        offer = m.get("OFFER") or fallback
        if not bid or not offer or bid <= 0 or offer <= 0:
            continue

        universe.append({
            "secid": secid,
            "shortname": s.get("SHORTNAME", secid),
            "facevalue": float(s.get("FACEVALUE") or 1000.0),
            "matdate": date.fromisoformat(s["MATDATE"]),
            "bid_pct": float(bid),
            "offer_pct": float(offer),
        })
    return universe


async def load_cashflows(session: aiohttp.ClientSession, secid: str, settle_date: date) -> tuple[float, list[tuple[float, float]]]:
    url = f"{MOEX_BASE}/statistics/engines/stock/markets/bonds/bondization/{secid}.json"
    data = await _fetch_json(session, url, {"iss.meta": "off", "limit": 500})

    c_cols = data["coupons"]["columns"]
    c_rows = [dict(zip(c_cols, r)) for r in data["coupons"]["data"]]

    a_cols = data["amortizations"]["columns"]
    a_rows = [dict(zip(a_cols, r)) for r in data["amortizations"]["data"]]

    if len(a_rows) > 1:
        return 0.0, []

    accrued = 0.0
    flows_by_date: dict[date, float] = {}

    for c in c_rows:
        c_date = date.fromisoformat(c["coupondate"])
        start_d = date.fromisoformat(c["startdate"])
        val_rub = float(c.get("value_rub") or c.get("value") or 0.0)
        if val_rub <= 0:
            continue

        if start_d <= settle_date < c_date:
            total_days = (c_date - start_d).days
            passed_days = (settle_date - start_d).days
            if total_days > 0:
                accrued = val_rub * (passed_days / total_days)

        if c_date > settle_date:
            flows_by_date[c_date] = flows_by_date.get(c_date, 0.0) + val_rub

    for a in a_rows:
        a_date = date.fromisoformat(a["amortdate"])
        val_rub = float(a.get("value_rub") or a.get("value") or 0.0)
        if a_date > settle_date and val_rub > 0:
            flows_by_date[a_date] = flows_by_date.get(a_date, 0.0) + val_rub

    cashflows = []
    for f_date in sorted(flows_by_date.keys()):
        t_years = (f_date - settle_date).days / 365.0
        if t_years > 0:
            cashflows.append((t_years, flows_by_date[f_date]))

    return accrued, cashflows


def calc_ytm_and_duration(dirty_price: float, cashflows: list[tuple[float, float]]) -> tuple[float, float, float]:
    if not cashflows or dirty_price <= 0:
        return 0.0, 0.0, 0.0

    def npv_diff(y: float) -> float:
        return sum(cf / ((1.0 + y) ** t) for t, cf in cashflows) - dirty_price

    try:
        ytm = brentq(npv_diff, -0.50, 2.00, xtol=1e-9)
    except ValueError:
        return 0.0, 0.0, 0.0

    pv_weighted_t = sum(t * cf / ((1.0 + ytm) ** t) for t, cf in cashflows)
    mac_duration = pv_weighted_t / dirty_price
    mod_duration = mac_duration / (1.0 + ytm)

    conv_sum = sum(t * (t + 1.0) * cf / ((1.0 + ytm) ** (t + 2.0)) for t, cf in cashflows)
    convexity = conv_sum / dirty_price

    return ytm, mod_duration, convexity


def ns_zero_rate(t: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Спотовая бескупонная ставка непрерывного начисления s(t) по модели Нельсона-Сигеля."""
    b0, b1, b2, tau = params
    t_safe = np.maximum(t, 1e-5)
    x = t_safe / tau
    f1 = (1.0 - np.exp(-x)) / x
    f2 = f1 - np.exp(-x)
    return b0 + b1 * f1 + b2 * f2


def ns_forward_rate(t: float, params: np.ndarray) -> float:
    """Мгновенная форвардная ставка f(t) = s(t) + t * ds(t)/dt."""
    b0, b1, b2, tau = params
    t_safe = max(t, 1e-5)
    x = t_safe / tau
    return float(b0 + b1 * np.exp(-x) + b2 * x * np.exp(-x))


def fit_zcyc_by_dirty_prices(bonds: list[dict]) -> tuple[np.ndarray, float]:
    """
    Честный фитинг бескупонной кривой s(t) минимизацией взвешенной ошибки грязных цен:
    e_j = (P_model_j - P_market_j) / (D_mod_j * P_market_j)
    """
    bond_tensors = []
    for b in bonds:
        t_arr = np.array([cf[0] for cf in b["cashflows"]], dtype=np.float64)
        cf_arr = np.array([cf[1] for cf in b["cashflows"]], dtype=np.float64)
        p_mid = 0.5 * (b["dirty_bid"] + b["dirty_offer"])
        weight = max(b["mod_dur"] * p_mid, 1.0)
        bond_tensors.append((t_arr, cf_arr, p_mid, weight))

    def residuals(params: np.ndarray) -> np.ndarray:
        errs = np.empty(len(bond_tensors), dtype=np.float64)
        for idx, (t_arr, cf_arr, p_mid, weight) in enumerate(bond_tensors):
            rates = ns_zero_rate(t_arr, params)
            p_model = float(np.sum(cf_arr * np.exp(-rates * t_arr)))
            errs[idx] = (p_model - p_mid) / weight
        return errs

    median_y = float(np.median([b["ytm_offer"] for b in bonds]))
    p0 = np.array([median_y, -0.02, 0.01, 2.5], dtype=np.float64)
    bounds = ([0.0, -0.5, -0.5, 0.2], [0.6, 0.5, 0.5, 15.0])

    res = least_squares(residuals, p0, bounds=bounds)
    rmse_bps = float(np.sqrt(np.mean(res.fun ** 2)) * 10000.0)
    return res.x, rmse_bps


async def build_market_snapshot(horizon_days: int = 90) -> dict:
    settle_date = get_settlement_date()
    dt_years = horizon_days / 365.0

    async with aiohttp.ClientSession() as session:
        universe = await load_ofz_universe(session)
        cf_tasks = [load_cashflows(session, item["secid"], settle_date) for item in universe]
        cf_results = await asyncio.gather(*cf_tasks)

    valid_bonds = []
    for item, (accrued, cashflows) in zip(universe, cf_results):
        if not cashflows or cashflows[-1][0] < 0.75:
            continue

        fv = item["facevalue"]
        dirty_bid = (item["bid_pct"] / 100.0) * fv + accrued
        dirty_offer = (item["offer_pct"] / 100.0) * fv + accrued

        ytm_bid, mod_dur, conv = calc_ytm_and_duration(dirty_bid, cashflows)
        ytm_offer, _, _ = calc_ytm_and_duration(dirty_offer, cashflows)

        if ytm_offer <= 0 or mod_dur <= 0.5:
            continue

        valid_bonds.append({
            **item,
            "accrued": accrued,
            "cashflows": cashflows,
            "dirty_bid": dirty_bid,
            "dirty_offer": dirty_offer,
            "ytm_offer": ytm_offer,
            "ytm_bid": ytm_bid,
            "spread_bps": (ytm_offer - ytm_bid) * 10000.0,
            "mod_dur": mod_dur,
            "convexity": conv,
        })

    if len(valid_bonds) < 5:
        raise RuntimeError("Недостаточно ликвидных выпусков ОФЗ-ПД для построения кривой.")

    params, rmse_bps = fit_zcyc_by_dirty_prices(valid_bonds)

    for b in valid_bonds:
        t_arr = np.array([cf[0] for cf in b["cashflows"]], dtype=np.float64)
        cf_arr = np.array([cf[1] for cf in b["cashflows"]], dtype=np.float64)

        # Теоретическая справедливая грязная цена по бескупонной кривой s(t)
        zero_rates = ns_zero_rate(t_arr, params)
        fair_dirty = float(np.sum(cf_arr * np.exp(-zero_rates * t_arr)))
        fair_ytm, _, _ = calc_ytm_and_duration(fair_dirty, b["cashflows"])

        # Спред недооценки бумаги к бескупонной кривой (в б.п.)
        mispricing = b["ytm_offer"] - fair_ytm

        # Расчёт Roll-Down через сдвиг всех денежных потоков влево на dt_years: t_i -> t_i - dt_years
        t_shifted = np.maximum(t_arr - dt_years, 1e-4)
        zero_rates_shifted = ns_zero_rate(t_shifted, params)
        rolled_dirty = float(np.sum(cf_arr * np.exp(-zero_rates_shifted * t_shifted)))
        rolled_ytm, _, _ = calc_ytm_and_duration(rolled_dirty, b["cashflows"])

        d = b["mod_dur"]
        d_next = max(0.1, d - dt_years)
        roll_down_annual = (d_next * (fair_ytm - rolled_ytm)) / dt_years

        # Консервативная оценка: закладываем 40% схождения локального миспрайсинга за период удержания
        spread_cost_annual = (b["ytm_offer"] - b["ytm_bid"]) / dt_years
        total_exp_ret = b["ytm_offer"] + roll_down_annual + 0.40 * mispricing - spread_cost_annual

        b["spot_zcyc"] = float(ns_zero_rate(np.array([d]), params)[0])
        b["forward_rate"] = ns_forward_rate(d, params)
        b["mispricing_bps"] = mispricing * 10000.0
        b["roll_down_annual_pct"] = roll_down_annual * 100.0
        b["total_exp_ret_pct"] = total_exp_ret * 100.0

    valid_bonds.sort(key=lambda x: x["total_exp_ret_pct"], reverse=True)

    return {
        "settle_date": settle_date,
        "params": params,
        "rmse_bps": rmse_bps,
        "bonds": valid_bonds,
    }
