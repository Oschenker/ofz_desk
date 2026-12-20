# Create your views here.
import threading
from datetime import date, timedelta

import numpy as np
from django.contrib.auth.mixins import LoginRequiredMixin
from django.contrib.auth.views import LoginView
from django.core.cache import cache
from django.http import JsonResponse
from django.shortcuts import redirect
from django.urls import reverse_lazy
from django.views import View
from django.views.generic import TemplateView

from ofz_desk.curve_math import fetch_moex_zcyc_on_date, ns_forward_rate, ns_zero_rate
from ofz_desk.models import (
    BotConfig,
    CbrMeetingRelease,
    CurveSnapshot,
    TradeTransaction,
)
from ofz_desk.rhetoric_nlp import (
    fit_empirical_rhetoric_weights,
    get_sync_status,
    start_cbr_sync_thread,
)
from ofz_desk.services import run_ofz_step

# Опорные заседания СД ЦБ для таймлапса и быстрого перехода
CBR_MEETINGS_PRESETS = [
    {
        "date": "2025-06-06",
        "key_rate": "20.00%",
        "decision": "-100 б.п.",
        "score": -1.5,
        "tag": "Разворот цикла",
        "quote": "Инфляционное давление продолжает снижаться. Дальнейшие решения будут приниматься в зависимости от скорости и устойчивости снижения инфляции.",
    },
    {
        "date": "2026-06-19",
        "key_rate": "14.25%",
        "decision": "-25 б.п.",
        "score": +1.5,
        "tag": "Бюджетный сигнал",
        "quote": "Проинфляционные риски на будущее заметно выросли: бюджетная политика в ближайшие 3 года будет более стимулирующей.",
    },
    {
        "date": "2026-07-24",
        "key_rate": "14.00%",
        "decision": "-25 б.п.",
        "score": +0.5,
        "tag": "Дно цикла",
        "quote": "Текущий рост цен замедляется, однако инфляционные ожидания остаются повышенными.",
    },
    {
        "date": "2026-09-11",
        "key_rate": "14.00%",
        "decision": "Пауза",
        "score": +2.0,
        "tag": "Bear Steepening",
        "factors": [
            "+1.5: ценовое давление существенно усилилось",
            "+0.5: сокращение производственных мощностей"
        ],
        "quote": "Текущее ценовое давление существенно усилилось, устойчивый рост цен ускорился до 5–6% из-за сокращения производственных мощностей.",
    },
    {
        "date": "2026-10-23",
        "key_rate": "14.00%",
        "decision": "Пауза",
        "score": +1.0,
        "tag": "Опорное заседание",
        "quote": "Банк России исходит из объявленных параметров бюджетной политики; в случае их изменения потребуется корректировка ДКП.",
    },
    {
        "date": "2026-12-18",
        "key_rate": "14.00%",
        "decision": "Пауза (жесткая)",
        "score": +3.0,
        "tag": "Жесткий сигнал",
        "factors": [
            "+2.0: сигнал «оценивать целесообразность повышения КС»",
            "+1.0: устойчивая инфляция ускорилась до 5–7%",
        ],
        "quote": "Устойчивая инфляция возросла до 5–7%. Банк России будет оценивать целесообразность повышения ключевой ставки на ближайших заседаниях.",
    },
]



def _serialize_db_releases() -> list[dict]:
    """Возвращает все заседания из БД в формате для фазовой плоскости и таймлайна."""
    releases = CbrMeetingRelease.objects.all().order_by("meeting_date")
    result = []
    for r in releases:
        delta_str = "Пауза" if r.rate_delta_bps == 0 else f"{r.rate_delta_bps:+d} б.п."
        result.append({
            "date": r.meeting_date.isoformat(),
            "key_rate": f"{r.key_rate:.2f}%",
            "key_rate_num": r.key_rate,
            "rate_delta_bps": r.rate_delta_bps,
            "decision": delta_str,
            "score": r.rhetoric_score,
            "tag": r.regime_tag or "Нейтральный сигнал",
            "signals": r.matched_signals or list(),
            "has_text": bool(r.raw_text),
            "source_url": r.source_url,
        })
    return result


class OfzLoginView(LoginView):
    template_name = "ofz_desk/login.html"
    redirect_authenticated_user = True

    def get_success_url(self):
        return reverse_lazy("ofz_dashboard")

class DashboardView(LoginRequiredMixin, TemplateView):
    template_name = "ofz_desk/dashboard.html"
    login_url = reverse_lazy("ofz_login")

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        cfg, _ = BotConfig.objects.get_or_create(name="default")
        latest_snap = CurveSnapshot.objects.first()
        quotes = list(latest_snap.quotes.all()) if latest_snap else []
        for q in quotes:
            q.ytm_offer_pct = round(q.ytm_offer * 100.0, 2)
            q.spot_zcyc_pct = round(q.spot_zcyc * 100.0, 2)
            q.forward_rate_pct = round(q.forward_rate * 100.0, 2)

        # Подготовка точек для графика: рыночный YTM выпусков + гладкая спотовая ZCYC + форвардная кривая
        curve_chart = {"tenors": [], "spot": [], "forward": [], "bonds": []}
        if latest_snap:
            params = np.array([latest_snap.b0, latest_snap.b1, latest_snap.b2, latest_snap.tau])
            tenors = np.linspace(0.5, 15.0, 60)
            spot_vals = ns_zero_rate(tenors, params) * 100.0
            fwd_vals = [ns_forward_rate(float(t), params) * 100.0 for t in tenors]

            curve_chart["tenors"] = [round(float(t), 2) for t in tenors]
            curve_chart["spot"] = [round(float(v), 2) for v in spot_vals]
            curve_chart["forward"] = [round(float(v), 2) for v in fwd_vals]
            curve_chart["bonds"] = [
                {
                    "x": round(q.mod_duration, 2),
                    "y": round(q.ytm_offer * 100.0, 2),
                    "label": q.secid,
                }
                for q in quotes
            ]

        # Текущие открытые позиции с переоценкой по актуальному BID
        pos_map = TradeTransaction.get_current_positions()
        quote_by_sec = {q.secid: q for q in quotes}
        positions_rows = []
        total_bonds_val = 0.0

        for secid, lots in pos_map.items():
            q = quote_by_sec.get(secid)
            dirty_bid = ((q.bid_pct / 100.0) * q.facevalue + q.accrued) if q else 0.0
            market_val = round(lots * dirty_bid, 2)
            total_bonds_val += market_val
            positions_rows.append({
                "secid": secid,
                "shortname": q.shortname if q else secid,
                "lots": lots,
                "bid_pct": q.bid_pct if q else 0.0,
                "ytm_bid_pct": round(q.ytm_bid * 100.0, 2) if q else 0.0,
                "exp_ret_pct": q.total_exp_ret_pct if q else 0.0,
                "market_val": market_val,
            })

        cash_bal = TradeTransaction.get_cash_balance()
        ctx.update({
            "cfg": cfg,
            "latest_snap": latest_snap,
            "quotes": quotes,
            "positions": positions_rows,
            "cash_balance": cash_bal,
            "total_equity": round(cash_bal + total_bonds_val, 2),
            "transactions": TradeTransaction.objects.all()[:30],
            "curve_chart_json": curve_chart,
        })
        return ctx


class UpdateConfigView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def post(self, request):
        cfg, _ = BotConfig.objects.get_or_create(name="default")
        cfg.tbank_token = request.POST.get("tbank_token", "").strip()
        cfg.is_active = request.POST.get("is_active") == "on"
        cfg.horizon_days = int(request.POST.get("horizon_days") or 90)
        cfg.target_positions_count = int(request.POST.get("target_positions_count") or 3)
        cfg.min_advantage_bps = float(request.POST.get("min_advantage_bps") or 35.0)
        cfg.save()
        return redirect("ofz_dashboard")


class RunCycleNowView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def post(self, request):
        threading.Thread(target=run_ofz_step, daemon=True).start()
        return redirect("ofz_dashboard")


class CurveAnalyticsView(LoginRequiredMixin, TemplateView):
    template_name = "ofz_desk/analytics.html"
    login_url = reverse_lazy("ofz_login")

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        db_meetings = _serialize_db_releases()
        default_dt = db_meetings[-1]["date"] if db_meetings else date.today().isoformat()
        ctx["meetings_json"] = db_meetings
        ctx["default_date"] = default_dt
        ctx["today_str"] = date.today().isoformat()
        return ctx


class CurveHistoryApiView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def _get_cached_curve(self, d: date | None) -> dict:
        if d is not None:
            # 1. Сначала ищем предвычисленную кривую в таблице CbrMeetingRelease (0 мс)
            rel_t0 = CbrMeetingRelease.objects.filter(meeting_date=d).first()
            if rel_t0 and rel_t0.curve_t0_json:
                return rel_t0.curve_t0_json

            rel_t30 = CbrMeetingRelease.objects.filter(meeting_date=d - timedelta(days=30)).first()
            if rel_t30 and rel_t30.curve_t30_json:
                return rel_t30.curve_t30_json

        if d is None or d >= date.today():
            return fetch_moex_zcyc_on_date(None)

        cache_key = f"moex_zcyc_v2_{d.isoformat()}"
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        data = fetch_moex_zcyc_on_date(d)
        cache.set(cache_key, data, timeout=86400 * 30)
        return data

    def get(self, request):
        date_str = request.GET.get("date", "").strip()
        compare_mode = request.GET.get("compare", "plus_30d")
        snapshot_id = request.GET.get("snapshot_id", "").strip()

        try:
            target_dt = date.fromisoformat(date_str) if date_str else date.today()
        except ValueError:
            return JsonResponse({"error": "Неверный формат даты (ожидается YYYY-MM-DD)"}, status=400)

        try:
            main_curve = self._get_cached_curve(target_dt)
        except Exception as exc:
            return JsonResponse({"error": str(exc)}, status=404)

        compare_curve = None
        if compare_mode == "prev_day":
            try:
                base_dt = date.fromisoformat(main_curve["actual_date"]) - timedelta(days=1)
                compare_curve = self._get_cached_curve(base_dt)
            except Exception:
                compare_curve = None
        elif compare_mode == "plus_30d":
            try:
                future_dt = min(date.fromisoformat(main_curve["actual_date"]) + timedelta(days=30), date.today())
                compare_curve = self._get_cached_curve(future_dt)
            except Exception:
                compare_curve = None

        actual_dt = date.fromisoformat(main_curve["actual_date"])
        bot_snaps_qs = CurveSnapshot.objects.filter(created_at__date=actual_dt).order_by("created_at")
        intraday_snapshots = [
            {
                "id": s.id,
                "time": s.created_at.strftime("%H:%M"),
                "rmse_bps": round(s.rmse_bps, 1),
            }
            for s in bot_snaps_qs
        ]

        bot_custom_curve = None
        if snapshot_id.isdigit():
            snap = CurveSnapshot.objects.filter(id=int(snapshot_id)).first()
            if snap:
                params = np.array([snap.b0, snap.b1, snap.b2, snap.tau])
                tenors = np.linspace(0.25, 15.0, 60)
                spot_vals = ns_zero_rate(tenors, params) * 100.0
                fwd_vals = [ns_forward_rate(float(t), params) * 100.0 for t in tenors]
                bot_custom_curve = {
                    "time": snap.created_at.strftime("%H:%M"),
                    "tenors": [round(float(t), 2) for t in tenors],
                    "spot": [round(float(v), 2) for v in spot_vals],
                    "forward": [round(float(v), 2) for v in fwd_vals],
                }

        spot_arr = main_curve.get("spot", list())
        slope_bp = round((spot_arr[-1] - spot_arr[0]) * 100.0, 0) if len(spot_arr) >= 2 else 0

        return JsonResponse({
            "main": main_curve,
            "compare": compare_curve,
            "slope_10y_3m_bp": slope_bp,
            "intraday_snapshots": intraday_snapshots,
            "bot_custom_curve": bot_custom_curve,
        })

class SyncCbrReleasesApiView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def get(self, request):
        status = get_sync_status()
        if not status.get("running"):
            status["meetings"] = _serialize_db_releases()
        return JsonResponse(status)

    def post(self, request):
        years_back = int(request.POST.get("years_back") or 3)
        started = start_cbr_sync_thread(years_back=years_back)
        status = get_sync_status()
        status["started"] = started
        return JsonResponse(status)

class RecalculateRhetoricApiView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def post(self, request):
        target_metric = request.POST.get("target", "d_fwd_3y").strip()
        reg_stats = fit_empirical_rhetoric_weights(alpha=0.15, target_metric=target_metric)
        return JsonResponse({
            "regression_stats": reg_stats,
            "meetings": _serialize_db_releases(),
        })

