import asyncio
import logging
import time
from datetime import date
from decimal import Decimal

import aiohttp
import grpc
import numpy as np
from django.db import transaction

from ofz_desk.api import TkAPI
from ofz_desk.curve_math import (
    calc_ytm_and_duration,
    fit_zcyc_by_dirty_prices,
    get_settlement_date,
    load_cashflows,
    load_ofz_universe,
    ns_forward_rate,
    ns_zero_rate,
)
from ofz_desk.models import (
    BondQuoteSnapshot,
    BotConfig,
    CbrMeetingRelease,
    CurveSnapshot,
    TradeTransaction,
)

logger = logging.getLogger(__name__)

_STATIC_CACHE: dict = {
    "settle_date": None,
    "universe": {},
    "figi_to_secid": {},
    "secid_to_figi": {},
}


def _calc_macro_curve_shift(t_arr: np.ndarray, horizon_days: int) -> tuple[np.ndarray, float]:
    """
    Возвращает вектор ожидаемого сдвига спотовой кривой dS(t) (в долях, не в %)
    на горизонте horizon_days на основе последнего NLP-индекса риторики ЦБ.
    """
    latest_rel = CbrMeetingRelease.objects.order_by("-meeting_date").first()
    score = float(latest_rel.future_outlook_score) if latest_rel else 0.0

    # Калибровка сдвига на 90 дней на 1.0 балл future_outlook_score:
    # 10 б.п. параллельный сдвиг + до 15 б.п. поворот (bear/bull steepening)
    scale_90d = horizon_days / 90.0
    k_parallel = 0.0010  # 10 б.п. в долях
    k_steep = 0.0015     # 15 б.п. в долях

    steep_profile = 1.0 - np.exp(-np.maximum(t_arr, 0.0) / 2.5)
    shift_vec = (k_parallel + k_steep * steep_profile) * score * scale_90d
    return shift_vec, score

async def _fetch_static_async(settle_date: date) -> dict[str, dict]:
    sem = asyncio.Semaphore(5)

    async def bounded_cf(session: aiohttp.ClientSession, secid: str):
        async with sem:
            return await load_cashflows(session, secid, settle_date)

    async with aiohttp.ClientSession() as session:
        raw_universe = await load_ofz_universe(session)
        cf_tasks = [bounded_cf(session, item["secid"]) for item in raw_universe]
        cf_results = await asyncio.gather(*cf_tasks)

    result = {}
    for item, (accrued, cashflows) in zip(raw_universe, cf_results):
        if not cashflows or cashflows[-1][0] < 0.75:
            continue
        result[item["secid"]] = {
            **item,
            "accrued": accrued,
            "cashflows": cashflows,
        }
    return result


def _ensure_static_cache(token: str, live_quotes: dict) -> dict[str, str]:
    settle_date = get_settlement_date()
    if _STATIC_CACHE["settle_date"] == settle_date and _STATIC_CACHE["universe"]:
        return _STATIC_CACHE["figi_to_secid"]

    universe = asyncio.run(_fetch_static_async(settle_date))
    for secid, meta in universe.items():
        live_quotes.setdefault(secid, {"bid": meta["bid_pct"], "offer": meta["offer_pct"]})

    figi_to_secid = {}
    secid_to_figi = {}
    if token:
        with TkAPI(token, sandbox=True) as api:
            resp = api.get_instruments_list(instrument_type="bonds")
            wanted = set(universe.keys())
            for inst in resp.instruments:
                if inst.ticker in wanted and inst.class_code == "TQOB":
                    figi_to_secid[inst.figi] = inst.ticker
                    secid_to_figi[inst.ticker] = inst.figi

    if secid_to_figi:
        universe = {k: v for k, v in universe.items() if k in secid_to_figi}

    _STATIC_CACHE["settle_date"] = settle_date
    _STATIC_CACHE["universe"] = universe
    _STATIC_CACHE["figi_to_secid"] = figi_to_secid
    _STATIC_CACHE["secid_to_figi"] = secid_to_figi
    return figi_to_secid

def run_ofz_step(live_quotes: dict | None = None) -> dict[str, str]:
    """
    Пересчитывает бескупонную кривую ОФЗ по актуальным котировкам, сохраняет снимок в БД
    и при активном флаге is_active выполняет ребалансировку в песочнице Т-Банка.
    Возвращает словарь {figi: secid} для подписки на стрим стаканов.
    """
    if live_quotes is None:
        live_quotes = {}

    cfg, _ = BotConfig.objects.get_or_create(name="default")
    figi_to_secid = _ensure_static_cache(cfg.tbank_token, live_quotes)
    secid_to_figi = _STATIC_CACHE["secid_to_figi"]
    universe = _STATIC_CACHE["universe"]
    settle_date = _STATIC_CACHE["settle_date"]

    dt_years = cfg.horizon_days / 365.0
    valid_bonds = []

    for secid, meta in universe.items():
        q = live_quotes.get(secid)
        if not q or q["bid"] <= 0 or q["offer"] <= 0:
            continue

        fv = meta["facevalue"]
        accrued = meta["accrued"]
        cashflows = meta["cashflows"]

        dirty_bid = (q["bid"] / 100.0) * fv + accrued
        dirty_offer = (q["offer"] / 100.0) * fv + accrued

        ytm_bid, mod_dur, conv = calc_ytm_and_duration(dirty_bid, cashflows)
        ytm_offer, _, _ = calc_ytm_and_duration(dirty_offer, cashflows)
        if ytm_offer <= 0 or mod_dur <= 0.5:
            continue

        valid_bonds.append({
            **meta,
            "bid_pct": q["bid"],
            "offer_pct": q["offer"],
            "dirty_bid": dirty_bid,
            "dirty_offer": dirty_offer,
            "ytm_offer": ytm_offer,
            "ytm_bid": ytm_bid,
            "spread_bps": (ytm_offer - ytm_bid) * 10000.0,
            "mod_dur": mod_dur,
            "convexity": conv,
        })

    if len(valid_bonds) < 5:
        logger.warning("Недостаточно выпусков ОФЗ-ПД для построения кривой.")
        return figi_to_secid

    params, rmse_bps = fit_zcyc_by_dirty_prices(valid_bonds)

    for b in valid_bonds:
        t_arr = np.array([cf[0] for cf in b["cashflows"]], dtype=np.float64)
        cf_arr = np.array([cf[1] for cf in b["cashflows"]], dtype=np.float64)

        zero_rates = ns_zero_rate(t_arr, params)
        fair_dirty = float(np.sum(cf_arr * np.exp(-zero_rates * t_arr)))
        fair_ytm, _, _ = calc_ytm_and_duration(fair_dirty, b["cashflows"])
        mispricing = b["ytm_offer"] - fair_ytm

        t_shifted = np.maximum(t_arr - dt_years, 1e-4)
        macro_shift_vec, _ = _calc_macro_curve_shift(t_shifted, cfg.horizon_days)
        expected_future_rates = ns_zero_rate(t_shifted, params) + macro_shift_vec
        rolled_dirty = float(np.sum(cf_arr * np.exp(-expected_future_rates * t_shifted)))
        rolled_ytm, _, _ = calc_ytm_and_duration(rolled_dirty, b["cashflows"])

        d = b["mod_dur"]
        d_next = max(0.1, d - dt_years)
        roll_down_annual = (d_next * (fair_ytm - rolled_ytm)) / dt_years
        spread_cost_annual = (b["ytm_offer"] - b["ytm_bid"]) / dt_years

        total_exp_ret = b["ytm_offer"] + roll_down_annual + 0.40 * mispricing - spread_cost_annual

        b["spot_zcyc"] = float(ns_zero_rate(np.array([d]), params)[0])
        b["forward_rate"] = ns_forward_rate(d, params)
        b["mispricing_bps"] = mispricing * 10000.0
        b["roll_down_annual_pct"] = roll_down_annual * 100.0
        b["total_exp_ret_pct"] = total_exp_ret * 100.0

    valid_bonds.sort(key=lambda x: x["total_exp_ret_pct"], reverse=True)

    with transaction.atomic():
        cs = CurveSnapshot.objects.create(
            settle_date=settle_date,
            b0=float(params[0]),
            b1=float(params[1]),
            b2=float(params[2]),
            tau=float(params[3]),
            rmse_bps=rmse_bps,
        )
        BondQuoteSnapshot.objects.bulk_create([
            BondQuoteSnapshot(
                snapshot=cs,
                secid=b["secid"],
                figi=secid_to_figi.get(b["secid"], ""),
                shortname=b["shortname"],
                matdate=b["matdate"],
                facevalue=b["facevalue"],
                accrued=round(b["accrued"], 2),
                bid_pct=b["bid_pct"],
                offer_pct=b["offer_pct"],
                ytm_offer=b["ytm_offer"],
                ytm_bid=b["ytm_bid"],
                spread_bps=round(b["spread_bps"], 1),
                mod_duration=round(b["mod_dur"], 3),
                convexity=round(b["convexity"], 3),
                spot_zcyc=b["spot_zcyc"],
                forward_rate=b["forward_rate"],
                mispricing_bps=round(b["mispricing_bps"], 1),
                roll_down_annual_pct=round(b["roll_down_annual_pct"], 2),
                total_exp_ret_pct=round(b["total_exp_ret_pct"], 2),
            )
            for b in valid_bonds
        ])

    if cfg.is_active and cfg.tbank_token and secid_to_figi:
        _rebalance_sandbox(cfg, valid_bonds, secid_to_figi)

    return figi_to_secid

def _rebalance_sandbox(cfg: BotConfig, bonds: list[dict], secid_to_figi: dict[str, str]):
    by_secid = {b["secid"]: b for b in bonds}
    positions = TradeTransaction.get_current_positions()
    cash = TradeTransaction.get_cash_balance()

    if cash == 0.0 and not positions:
        TradeTransaction.objects.create(
            secid="RUB",
            side="DEPOSIT",
            cash_delta_rub=cfg.initial_capital_rub,
            reason="Инициализация виртуального депозита в песочнице",
        )
        cash = cfg.initial_capital_rub

    with TkAPI(cfg.tbank_token, sandbox=True) as api:
        try:
            accounts = list(api.get_sandbox_accounts().accounts)
            if cfg.sandbox_account_id and any(a.id == cfg.sandbox_account_id for a in accounts):
                acc_id = cfg.sandbox_account_id
            elif accounts:
                acc_id = accounts[0].id
            else:
                acc_id = api.open_sandbox_account().account_id
                api.sandbox_pay_in(acc_id, Decimal(str(cfg.initial_capital_rub)))

            if acc_id != cfg.sandbox_account_id:
                cfg.sandbox_account_id = acc_id
                cfg.save(update_fields=["sandbox_account_id"])

            portfolio = api.get_sandbox_portfolio(acc_id)
            total_rub = api.money_to_decimal(portfolio.total_amount_currencies)
            if total_rub < Decimal("10000"):
                api.sandbox_pay_in(acc_id, Decimal(str(cfg.initial_capital_rub)))


            top_candidates = [b for b in bonds if b["secid"] in secid_to_figi and b["secid"] not in positions]
            if positions and top_candidates:
                held_list = [by_secid[s] for s in positions if s in by_secid]
                held_list.sort(key=lambda x: x["total_exp_ret_pct"])
                worst_held = held_list[0]
                best_new = top_candidates[0]

                advantage_bps = (best_new["total_exp_ret_pct"] - worst_held["total_exp_ret_pct"]) * 100.0
                if advantage_bps >= cfg.min_advantage_bps:
                    sec_sell = worst_held["secid"]
                    qty_sell = positions[sec_sell]
                    figi_sell = secid_to_figi[sec_sell]

                    api.post_sandbox_order(
                        quantity=qty_sell,
                        direction=api.ORDER_DIRECTION.ORDER_DIRECTION_SELL,
                        account_id=acc_id,
                        order_type=api.ORDER_TYPE.ORDER_TYPE_MARKET,
                        instrument_id=figi_sell,
                    )
                    time.sleep(1.5)
                    proceeds = qty_sell * worst_held["dirty_bid"]
                    comm = round(proceeds * 0.0004, 2)
                    TradeTransaction.objects.create(
                        secid=sec_sell,
                        figi=figi_sell,
                        side="SELL",
                        lots_delta=-qty_sell,
                        clean_price_pct=worst_held["bid_pct"],
                        accrued_rub=round(worst_held["accrued"] * qty_sell, 2),
                        cash_delta_rub=round(proceeds - comm, 2),
                        commission_rub=comm,
                        ytm_at_trade=worst_held["ytm_bid"],
                        exp_ret_at_trade=worst_held["total_exp_ret_pct"],
                        reason=f"Ротация: +{advantage_bps:.1f} б.п. в пользу {best_new['secid']}",
                    )
                    del positions[sec_sell]
                    cash += proceeds - comm

            slots_free = cfg.target_positions_count - len(positions)
            if slots_free > 0 and cash > 5000.0:
                budget_per_slot = (cash * 0.98) / slots_free
                buy_queue = [b for b in bonds if b["secid"] in secid_to_figi and b["secid"] not in positions][:slots_free]

                for target_b in buy_queue:
                    sec_buy = target_b["secid"]
                    figi_buy = secid_to_figi[sec_buy]
                    lots = int(budget_per_slot // target_b["dirty_offer"])
                    if lots <= 0:
                        continue

                    api.post_sandbox_order(
                        quantity=lots,
                        direction=api.ORDER_DIRECTION.ORDER_DIRECTION_BUY,
                        account_id=acc_id,
                        order_type=api.ORDER_TYPE.ORDER_TYPE_MARKET,
                        instrument_id=figi_buy,
                    )
                    cost = lots * target_b["dirty_offer"]
                    comm = round(cost * 0.0004, 2)
                    TradeTransaction.objects.create(
                        secid=sec_buy,
                        figi=figi_buy,
                        side="BUY",
                        lots_delta=lots,
                        clean_price_pct=target_b["offer_pct"],
                        accrued_rub=round(target_b["accrued"] * lots, 2),
                        cash_delta_rub=-round(cost + comm, 2),
                        commission_rub=comm,
                        ytm_at_trade=target_b["ytm_offer"],
                        exp_ret_at_trade=target_b["total_exp_ret_pct"],
                        reason=f"Вход по кривой: ExpRet={target_b['total_exp_ret_pct']:.2f}%",
                    )
                    cash -= cost + comm
        except grpc.RpcError as e:
            err = api.handle_rpc_error(e, "исполнения в песочнице Т-Банка")
            logger.error(err["error"])