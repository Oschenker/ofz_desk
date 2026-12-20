import asyncio
from datetime import date, timedelta

import aiohttp
import numpy as np
import requests
from django.conf import settings
from scipy.optimize import brentq, least_squares

MOEX_ZCYC_A_NODES = np.array([0.0, 0.6, 1.5, 3.0, 5.2, 8.2, 12.1, 17.1, 23.6], dtype=np.float64)
MOEX_ZCYC_B_NODES = np.array([0.6, 0.9, 1.5, 2.2, 3.0, 3.9, 5.0, 6.5, 8.4], dtype=np.float64)

MOEX_BASE = "https://iss.moex.com/iss"
VALID_OFZ_PREFIXES = ("SU262", "262")

import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def fetch_iss_block(
    endpoint_path: str,
    block_name: str,
    params: dict | None = None,
    paginate: bool = False,
) -> tuple[list[str], list[list]]:
    clean_path = endpoint_path.lstrip("/")
    url = f"{MOEX_BASE.rstrip('/')}/{clean_path}"
    query = {"iss.meta": "off"}
    if params:
        query.update(params)

    headers = {"User-Agent": "Mozilla/5.0"}
    ca_verify = getattr(settings, "CA_PATH", True)

    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))

    all_rows: list[list] = list()
    cols: list[str] = list()
    start = 0

    while True:
        if paginate:
            query["start"] = start
        resp = session.get(url, params=query, headers=headers, timeout=25, verify=ca_verify)
        resp.raise_for_status()

        block = resp.json().get(block_name, dict())
        if not cols:
            cols = [str(c).lower() for c in block.get("columns", list())]
        rows = block.get("data", list())
        if not rows:
            break

        all_rows.extend(rows)
        if not paginate or len(rows) < 100:
            break
        start += len(rows)
        time.sleep(0.6)

    return cols, all_rows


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


def moex_zcyc_spot_and_forward(t: np.ndarray, params_dict: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Вычисляет официальную спотовую S(t) и мгновенную форвардную f(t) кривые Мосбиржи
    (в % годовых, эффективная доходность) по 13 параметрам (B1, B2, B3, T1, G1..G9).
    """
    b0 = float(params_dict["b1"])
    b1 = float(params_dict["b2"])
    b2 = float(params_dict["b3"])
    tau = float(params_dict["t1"])
    g = np.array([float(params_dict.get(f"g{i}") or 0.0) for i in range(1, 10)], dtype=np.float64)

    t_safe = np.maximum(np.asarray(t, dtype=np.float64), 1e-4)
    x = t_safe / tau
    exp_x = np.exp(-x)
    factor1 = (1.0 - exp_x) / x

    # Основная часть Нельсона-Сигеля (в базисных пунктах, непрерывное начисление)
    g_ns = b0 + (b1 + b2) * factor1 - b2 * exp_x
    dg_ns_dt = (b1 + b2) * (exp_x * (x + 1.0) - 1.0) / (t_safe * x) + (b2 / tau) * exp_x

    # Матрица гауссовых поправок: shape (len(t_safe), 9)
    diff = t_safe[:, None] - MOEX_ZCYC_A_NODES[None, :]
    gauss = np.exp(-((diff / MOEX_ZCYC_B_NODES[None, :]) ** 2))

    g_corr = gauss @ g
    dg_corr_dt = (gauss * (-2.0 * diff / (MOEX_ZCYC_B_NODES[None, :] ** 2))) @ g

    spot_bp = g_ns + g_corr
    fwd_bp = spot_bp + t_safe * (dg_ns_dt + dg_corr_dt)

    spot_eff_pct = (np.exp(spot_bp / 10000.0) - 1.0) * 100.0
    fwd_eff_pct = (np.exp(fwd_bp / 10000.0) - 1.0) * 100.0
    return spot_eff_pct, fwd_eff_pct


def fetch_moex_zcyc_on_date(target_date: date | None = None, max_lookback_days: int = 7) -> dict:
    """
    Загружает из ISS MOEX параметры официальной КБД и точки реальных выпусков ОФЗ ('securities')
    на указанную дату (или текущую внутридневную кривую, если target_date=None).
    """
    url = f"{MOEX_BASE}/engines/stock/zcyc.json"
    search_dates: list[date | None] = (
        [None]
        if target_date is None
        else [target_date - timedelta(days=i) for i in range(max_lookback_days + 1)]
    )

    for d in search_dates:
        req_params = {"iss.meta": "off"}
        if d is not None:
            req_params["date"] = d.isoformat()

        resp = requests.get(
            url,
            params=req_params,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
            verify=getattr(settings, "CA_PATH", True),
        )
        resp.raise_for_status()
        payload = resp.json()

        p_block = payload.get("params", {})
        p_rows = p_block.get("data", [])
        if not p_rows:
            continue

        p_cols = [c.lower() for c in p_block["columns"]]
        raw_params = dict(zip(p_cols, p_rows[0]))
        actual_date = str(raw_params.get("tradedate") or (d.isoformat() if d else date.today().isoformat()))
        actual_time = str(raw_params.get("tradetime") or "18:50:00")

        tenors = np.linspace(0.25, 15.0, 60)
        spot_vals, fwd_vals = moex_zcyc_spot_and_forward(tenors, raw_params)

        # Извлекаем реальные выпуски ОФЗ-ПД из блока 'securities'
        s_block = payload.get("securities", {})
        s_cols = [c.lower() for c in s_block.get("columns", [])]
        bonds = []
        for row in s_block.get("data", []):
            b = dict(zip(s_cols, row))
            dur_days = b.get("crtduration") or b.get("bidduration") or b.get("askduration")
            ytm_val = b.get("crtyield") or b.get("trdyield") or b.get("clcyield")
            if dur_days and ytm_val and float(dur_days) > 0 and float(ytm_val) > 0:
                dur_years = float(dur_days) / 365.0
                if dur_years <= 15.0:
                    # Считаем G-spread выпуска к теоретической спотовой кривой в б.п.
                    spot_at_dur, _ = moex_zcyc_spot_and_forward(np.array([dur_years]), raw_params)
                    g_spread_bp = (float(ytm_val) - float(spot_at_dur[0])) * 100.0
                    bonds.append({
                        "secid": b.get("secid"),
                        "shortname": b.get("shortname") or b.get("secid"),
                        "x": round(dur_years, 2),
                        "y": round(float(ytm_val), 2),
                        "spread_bp": round(g_spread_bp, 1),
                    })

        return {
            "actual_date": actual_date,
            "actual_time": actual_time,
            "tenors": [round(float(x), 2) for x in tenors],
            "spot": [round(float(x), 2) for x in spot_vals],
            "forward": [round(float(x), 2) for x in fwd_vals],
            "bonds": bonds,
        }

    raise ValueError(f"Нет данных КБД Мосбиржи в окне {max_lookback_days} дн. до {target_date}")