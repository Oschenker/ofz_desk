# Create your views here.
import json

import numpy as np
from django.contrib.auth.mixins import LoginRequiredMixin
from django.contrib.auth.views import LoginView
from django.core.management import call_command
from django.shortcuts import redirect
from django.urls import reverse_lazy
from django.views import View
from django.views.generic import TemplateView

from ofz_desk.curve_math import ns_forward_rate, ns_zero_rate
from ofz_desk.models import BotConfig, CurveSnapshot, TradeTransaction
from ofz_desk.services import run_ofz_step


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
        run_ofz_step()
        return redirect("ofz_dashboard")
