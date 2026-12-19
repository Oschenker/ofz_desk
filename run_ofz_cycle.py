import asyncio
from decimal import Decimal

import grpc
from django.core.management.base import BaseCommand
from django.db import transaction

from ofz_desk.curve_math import build_market_snapshot
from ofz_desk.models import (
    BondQuoteSnapshot,
    BotConfig,
    CurveSnapshot,
    TradeTransaction,
)
from tradehub.api_tk import TkAPI


class Command(BaseCommand):
    help = "Пересчёт бескупонной кривой ОФЗ и ребалансировка в песочнице Т-Банка через gRPC"

    def handle(self, *args, **options):
        cfg, _ = BotConfig.objects.get_or_create(name="default")
        self.stdout.write(f"Запуск расчёта кривой (горизонт {cfg.horizon_days} дн.)...")

        snap_data = asyncio.run(build_market_snapshot(horizon_days=cfg.horizon_days))
        params = snap_data["params"]
        bonds = snap_data["bonds"]

        figi_map: dict[str, str] = {}
        if cfg.tbank_token:
            with TkAPI(cfg.tbank_token, sandbox=True) as api:
                try:
                    wanted = {b["secid"] for b in bonds}
                    resp = api.get_instruments_list(instrument_type="bonds")
                    for inst in resp.instruments:
                        if inst.ticker in wanted and inst.class_code == "TQOB":
                            figi_map[inst.ticker] = inst.figi
                except grpc.RpcError as e:
                    err = api.handle_rpc_error(e, "загрузки списка облигаций")
                    self.stderr.write(err["error"])
                    return

        with transaction.atomic():
            cs = CurveSnapshot.objects.create(
                settle_date=snap_data["settle_date"],
                b0=float(params[0]),
                b1=float(params[1]),
                b2=float(params[2]),
                tau=float(params[3]),
                rmse_bps=snap_data["rmse_bps"],
            )
            BondQuoteSnapshot.objects.bulk_create([
                BondQuoteSnapshot(
                    snapshot=cs,
                    secid=b["secid"],
                    figi=figi_map.get(b["secid"], ""),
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
                for b in bonds
            ])

        self.stdout.write(f"Снимок кривой сохранён (RMSE={snap_data['rmse_bps']:.1f} б.п., выпусков={len(bonds)}).")

        if not cfg.is_active or not cfg.tbank_token:
            self.stdout.write("Режим автоторговли выключен или не задан токен Т-Банка.")
            return

        self._rebalance_grpc(cfg, bonds, figi_map)

    def _ensure_sandbox_account(self, api: TkAPI, cfg: BotConfig) -> str:
        acc_resp = api.get_sandbox_accounts()
        accounts = list(acc_resp.accounts)
        if cfg.sandbox_account_id and any(a.id == cfg.sandbox_account_id for a in accounts):
            return cfg.sandbox_account_id
        if accounts:
            return accounts[0].id

        opened = api.open_sandbox_account()
        acc_id = opened.account_id
        api.sandbox_pay_in(acc_id, Decimal(str(cfg.initial_capital_rub)))
        return acc_id

    def _rebalance_grpc(self, cfg: BotConfig, bonds: list[dict], figi_map: dict[str, str]):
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
                acc_id = self._ensure_sandbox_account(api, cfg)
                if acc_id != cfg.sandbox_account_id:
                    cfg.sandbox_account_id = acc_id
                    cfg.save(update_fields=["sandbox_account_id"])

                # 1. Ротация худшей бумаги при достижении порога преимущества по кривой
                top_candidates = [b for b in bonds if b["secid"] in figi_map and b["secid"] not in positions]
                if positions and top_candidates:
                    held_list = [by_secid[s] for s in positions if s in by_secid]
                    held_list.sort(key=lambda x: x["total_exp_ret_pct"])
                    worst_held = held_list[0]
                    best_new = top_candidates[0]

                    advantage_bps = (best_new["total_exp_ret_pct"] - worst_held["total_exp_ret_pct"]) * 100.0
                    if advantage_bps >= cfg.min_advantage_bps:
                        sec_sell = worst_held["secid"]
                        qty_sell = positions[sec_sell]
                        figi_sell = figi_map[sec_sell]

                        api.post_sandbox_order(
                            quantity=qty_sell,
                            direction=api.ORDER_DIRECTION.ORDER_DIRECTION_SELL,
                            account_id=acc_id,
                            order_type=api.ORDER_TYPE.ORDER_TYPE_MARKET,
                            instrument_id=figi_sell,
                        )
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
                            reason=f"Ротация по кривой: +{advantage_bps:.1f} б.п. в пользу {best_new['secid']}",
                        )
                        del positions[sec_sell]
                        cash += proceeds - comm
                        self.stdout.write(f"[SELL gRPC] {sec_sell} x{qty_sell} по {worst_held['bid_pct']}%")

                # 2. Покупка лучших бумаг кривой в свободные слоты
                slots_free = cfg.target_positions_count - len(positions)
                if slots_free > 0 and cash > 5000.0:
                    budget_per_slot = (cash * 0.98) / slots_free
                    buy_queue = [b for b in bonds if b["secid"] in figi_map and b["secid"] not in positions][:slots_free]

                    for target_b in buy_queue:
                        sec_buy = target_b["secid"]
                        figi_buy = figi_map[sec_buy]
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
                            reason=f"Вход по кривой: ExpRet={target_b['total_exp_ret_pct']:.2f}%, RollDown={target_b['roll_down_annual_pct']:.2f}%",
                        )
                        cash -= cost + comm
                        self.stdout.write(f"[BUY gRPC] {sec_buy} x{lots} по {target_b['offer_pct']}%")

            except grpc.RpcError as e:
                err = api.handle_rpc_error(e, "исполнения в песочнице Т-Банка")
                self.stderr.write(err["error"])
