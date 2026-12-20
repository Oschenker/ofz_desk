# Create your views here.
import threading
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from django.conf import settings
from django.contrib.auth.mixins import LoginRequiredMixin
from django.contrib.auth.views import LoginView
from django.core.cache import cache
from django.http import FileResponse, JsonResponse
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
from ofz_desk.render_cinema_timelapse import render_cinema_video
from ofz_desk.rhetoric_nlp import (
    get_sync_status,
    start_cbr_sync_thread,
    upsert_single_cbr_meeting,
)
from ofz_desk.services import run_ofz_step

# Опорные заседания СД ЦБ для таймлапса и быстрого перехода
CBR_MEETINGS_PRESETS = [
    {
        "date": "2025-06-06",
        "key_rate": "20.00%",
        "decision": "-100 б.п.",
        "future_score": -1.5,
        "tag": "Разворот цикла",
        "quote": "Инфляционное давление продолжает снижаться. Дальнейшие решения будут приниматься в зависимости от скорости и устойчивости снижения инфляции.",
    },
    {
        "date": "2026-06-19",
        "key_rate": "14.25%",
        "decision": "-25 б.п.",
        "future_score": +1.5,
        "tag": "Бюджетный сигнал",
        "quote": "Проинфляционные риски на будущее заметно выросли: бюджетная политика в ближайшие 3 года будет более стимулирующей.",
    },
    {
        "date": "2026-07-24",
        "key_rate": "14.00%",
        "decision": "-25 б.п.",
        "future_score": +0.5,
        "tag": "Дно цикла",
        "quote": "Текущий рост цен замедляется, однако инфляционные ожидания остаются повышенными.",
    },
    {
        "date": "2026-09-11",
        "key_rate": "14.00%",
        "decision": "Пауза",
        "future_score": +2.0,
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
        "future_score": +1.0,
        "tag": "Опорное заседание",
        "quote": "Банк России исходит из объявленных параметров бюджетной политики; в случае их изменения потребуется корректировка ДКП.",
    },
    {
        "date": "2026-12-18",
        "key_rate": "14.00%",
        "decision": "Пауза (жесткая)",
        "future_score": +3.0,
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
            "release_time": r.release_time,
            "key_rate": f"{r.key_rate:.2f}%",
            "key_rate_num": r.key_rate,
            "rate_delta_bps": r.rate_delta_bps,
            "decision": delta_str,
            "current_score": r.current_stance_score,
            "future_score": r.future_outlook_score,
            "tag": r.regime_tag or "Нейтральный сигнал",
            "signals": r.matched_signals or list(),
            "has_text": bool(r.raw_text),
            "source_url": r.source_url,
        })
    return result


_VIDEO_LOCK = threading.Lock()
_VIDEO_STATE = {"running": False, "ready": False, "error": ""}

def _video_worker():
    try:
        render_cinema_video()
        with _VIDEO_LOCK:
            _VIDEO_STATE.update({"ready": True, "error": ""})
    except Exception as exc:
        with _VIDEO_LOCK:
            _VIDEO_STATE.update({"error": str(exc)})
    finally:
        with _VIDEO_LOCK:
            _VIDEO_STATE["running"] = False

class RenderTimelapseVideoApiView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def get(self, request):
        if request.GET.get("download") == "1":
            mp4_path = Path(settings.BASE_DIR) / "media" / "ofz_cinema_timelapse.mp4"
            if mp4_path.exists():
                return FileResponse(open(mp4_path, "rb"), as_attachment=True, filename="ofz_cinema_timelapse.mp4")
            return JsonResponse({"error": "Файл еще не сформирован"}, status=404)
        with _VIDEO_LOCK:
            return JsonResponse(dict(_VIDEO_STATE))

    def post(self, request):
        with _VIDEO_LOCK:
            if not _VIDEO_STATE["running"]:
                _VIDEO_STATE.update({"running": True, "ready": False, "error": ""})
                threading.Thread(target=_video_worker, daemon=True).start()
            return JsonResponse(dict(_VIDEO_STATE))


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


from ofz_desk.rhetoric_nlp import (
    recalculate_all_rhetoric,
    score_and_highlight_release,
)


class RecalculateRhetoricApiView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def post(self, request):
        updated = recalculate_all_rhetoric()
        return JsonResponse({
            "updated": updated,
            "meetings": _serialize_db_releases(),
        })

class CurveHistoryApiView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def _get_cached_curve(self, d: date | None) -> dict | None:
        if d is None or d > date.today():
            return None

        rel_t0 = CbrMeetingRelease.objects.filter(meeting_date=d).first()
        if rel_t0 and rel_t0.curve_t0_json:
            return rel_t0.curve_t0_json

        rel_t30 = CbrMeetingRelease.objects.filter(meeting_date=d - timedelta(days=30)).first()
        if rel_t30 and rel_t30.curve_t30_json:
            return rel_t30.curve_t30_json

        cache_key = f"moex_zcyc_v3_{d.isoformat()}"
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            data = fetch_moex_zcyc_on_date(d)
            cache.set(cache_key, data, timeout=86400 * 30)
            return data
        except Exception:
            return None

    def get(self, request):
        date_str = request.GET.get("date", "").strip()
        try:
            target_dt = date.fromisoformat(date_str) if date_str else date.today()
        except ValueError:
            return JsonResponse({"error": "Неверный формат даты"}, status=400)

        curve_t0 = self._get_cached_curve(target_dt)
        if not curve_t0:
            return JsonResponse({"error": f"Нет данных КБД на {target_dt}"}, status=404)

        actual_dt = date.fromisoformat(curve_t0["actual_date"])
        # 4 временных среза вокруг заседания:
        curve_prev = self._get_cached_curve(actual_dt - timedelta(days=1))
        curve_p30 = self._get_cached_curve(actual_dt + timedelta(days=30))
        curve_p60 = self._get_cached_curve(actual_dt + timedelta(days=60))

        # Подсвеченный текст пресс-релиза для выбранной даты (если это день заседания)
        rel_obj = CbrMeetingRelease.objects.filter(meeting_date=target_dt).first()
        highlighted_html = ""
        if rel_obj and rel_obj.raw_text:
            highlighted_html = score_and_highlight_release(
                rel_obj.raw_text, rel_obj.rate_delta_bps
            ).get("highlighted_html", "")

        spot_arr = curve_t0.get("spot", list())
        slope_bp = round((spot_arr[-1] - spot_arr[0]) * 100.0, 0) if len(spot_arr) >= 2 else 0

        return JsonResponse({
            "main": curve_t0,
            "curve_prev": curve_prev,
            "curve_p30": curve_p30,
            "curve_p60": curve_p60,
            "slope_10y_3m_bp": slope_bp,
            "highlighted_html": highlighted_html,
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


class ManageCbrMeetingApiView(LoginRequiredMixin, View):
    login_url = reverse_lazy("ofz_login")

    def post(self, request):
        action = request.POST.get("action", "upsert").strip()
        date_str = request.POST.get("meeting_date", "").strip()
        release_time = request.POST.get("release_time", "13:30").strip()
        manual_url = request.POST.get("source_url", "").strip()

        try:
            m_date = date.fromisoformat(date_str)
        except ValueError:
            return JsonResponse({"error": "Укажите корректную дату заседания (YYYY-MM-DD)"}, status=400)

        if action == "delete":
            CbrMeetingRelease.objects.filter(meeting_date=m_date).delete()
            return JsonResponse({"meetings": _serialize_db_releases()})

        try:
            obj = upsert_single_cbr_meeting(
                meeting_date=m_date,
                release_time=release_time,
                manual_url=manual_url,
            )
        except Exception as exc:
            return JsonResponse({"error": str(exc)}, status=500)

        return JsonResponse({
            "saved_date": obj.meeting_date.isoformat(),
            "has_text": bool(obj.raw_text),
            "meetings": _serialize_db_releases(),
        })
