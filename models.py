import typing

from django.db import models
from django.db.models import Sum


class BotConfig(models.Model):
    name = models.CharField(max_length=64, default="default", unique=True)
    tbank_token = models.CharField(max_length=255, blank=True, default="")
    sandbox_account_id = models.CharField(max_length=64, blank=True, default="")
    is_active = models.BooleanField(default=False)
    horizon_days = models.PositiveIntegerField(default=90)
    target_positions_count = models.PositiveIntegerField(default=3)
    min_advantage_bps = models.FloatField(default=35.0)
    initial_capital_rub = models.FloatField(default=1_000_000.0)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Config ({self.name}) | Active={self.is_active}"


class CurveSnapshot(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    settle_date = models.DateField()
    b0 = models.FloatField()
    b1 = models.FloatField()
    b2 = models.FloatField()
    tau = models.FloatField()
    rmse_bps = models.FloatField(default=0.0)

    class Meta:
        ordering:typing.ClassVar = ["-created_at"]


class BondQuoteSnapshot(models.Model):
    snapshot = models.ForeignKey(CurveSnapshot, on_delete=models.CASCADE, related_name="quotes")
    secid = models.CharField(max_length=32, db_index=True)
    figi = models.CharField(max_length=32, blank=True, default="")
    shortname = models.CharField(max_length=64)
    matdate = models.DateField()
    facevalue = models.FloatField(default=1000.0)
    accrued = models.FloatField(default=0.0)
    bid_pct = models.FloatField()
    offer_pct = models.FloatField()
    ytm_offer = models.FloatField()
    ytm_bid = models.FloatField()
    spread_bps = models.FloatField()
    mod_duration = models.FloatField()
    convexity = models.FloatField()
    spot_zcyc = models.FloatField()
    forward_rate = models.FloatField()
    mispricing_bps = models.FloatField()
    roll_down_annual_pct = models.FloatField()
    total_exp_ret_pct = models.FloatField()

    class Meta:
        ordering:typing.ClassVar = ["-total_exp_ret_pct"]


class TradeTransaction(models.Model):
    SIDE_CHOICES = (
        ("BUY", "Покупка"),
        ("SELL", "Продажа"),
        ("COUPON", "Выплата купона"),
        ("DEPOSIT", "Пополнение"),
    )
    created_at = models.DateTimeField(auto_now_add=True)
    secid = models.CharField(max_length=32, db_index=True)
    figi = models.CharField(max_length=32, blank=True, default="")
    side = models.CharField(max_length=10, choices=SIDE_CHOICES)
    lots_delta = models.IntegerField(default=0)
    clean_price_pct = models.FloatField(default=0.0)
    accrued_rub = models.FloatField(default=0.0)
    cash_delta_rub = models.FloatField(default=0.0)
    commission_rub = models.FloatField(default=0.0)
    ytm_at_trade = models.FloatField(default=0.0)
    exp_ret_at_trade = models.FloatField(default=0.0)
    reason = models.TextField(blank=True, default="")

    class Meta:
        ordering:typing.ClassVar = ["-created_at"]

    @classmethod
    def get_current_positions(cls) -> dict[str, int]:
        rows = (
            cls.objects.exclude(secid="RUB")
            .values("secid")
            .annotate(qty=Sum("lots_delta"))
            .filter(qty__gt=0)
        )
        return {r["secid"]: r["qty"] for r in rows}

    @classmethod
    def get_cash_balance(cls) -> float:
        agg = cls.objects.aggregate(total=Sum("cash_delta_rub"))
        return round(float(agg["total"] or 0.0), 2)

class CbrMeetingRelease(models.Model):

    meeting_date = models.DateField(unique=True, db_index=True)
    release_time = models.CharField(max_length=8, default="13:30", help_text="Время публикации релиза (ЧЧ:ММ, например 13:30 или 10:30)")
    key_rate = models.FloatField(help_text="Ключевая ставка после заседания, %")
    rate_delta_bps = models.IntegerField(default=0, help_text="Изменение ставки на заседании, б.п.")
    current_stance_score = models.FloatField(default=0.0, help_text="Координата Y фазовой плоскости: оценка текущей ситуации (Current Stance)")
    future_outlook_score = models.FloatField(default=0.0, db_index=True, help_text="Координата X фазовой плоскости")
    regime_tag = models.CharField(max_length=64, blank=True, default="")
    source_url = models.URLField(blank=True, default="")
    raw_text = models.TextField(blank=True, default="")
    matched_signals = models.JSONField(default=list, help_text="Сработавшие фразы с весами")
    # Предвычисленные кривые MOEX (на день заседания и +30 дней) — избавляют от тормозов ISS API
    curve_t0_json = models.JSONField(default=dict)
    curve_t30_json = models.JSONField(default=dict)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering:typing.ClassVar = ["meeting_date"]

    def __str__(self):
        return f"{self.meeting_date} | КС={self.key_rate}% | Current Stance = {self.current_stance_score} | Future Score={self.future_outlook_score:+.2f}"
