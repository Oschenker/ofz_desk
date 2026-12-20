import datetime as dt
import html
import logging
import re
import threading
import time
from datetime import date, timedelta

import requests
from django.conf import settings

from ofz_desk.curve_math import fetch_moex_zcyc_on_date
from ofz_desk.models import CbrMeetingRelease

logger = logging.getLogger(__name__)

_SYNC_LOCK = threading.Lock()
_SYNC_STATE: dict = {
    "running": False,
    "progress": 0,
    "total": 0,
    "current_date": "",
    "last_error": "",
    "updated_count": 0,
}


def get_sync_status() -> dict:
    with _SYNC_LOCK:
        return dict(_SYNC_STATE)


# Единый словарь макро-сущностей: (регулярка, метка, базовая полярность: +1 ястреб, -1 голубь, 0 нейтрально, ±2 прямой сигнал)
_ASPECTS = [
    (r"инфляционн\w*\s+ожидани\w*", "инфляционные ожидания", 0),
    (r"проинфляционн\w*\s+риск\w*", "проинфляционные риски", 1),
    (r"дезинфляционн\w*\s+риск\w*", "дезинфляционные риски", -1),
    (r"(текущ\w*\s+)?ценов\w*\s+давлени\w*", "ценовое давление", 0),
    (r"устойчив\w*\s+рост\w*\s+цен\w*", "устойчивый рост цен", 0),
    (r"бюджетн\w*\s+(политик\w*|импульс\w*|дефицит\w*)", "бюджетная политика", 0),
    (r"кредитн\w*\s+активност\w*", "кредитная активность", 0),
    (r"производственн\w*\s+мощност\w*", "производственные мощности", 0),
    (r"целесообразност\w*\s+повышени\w*", "сигнал: повышение КС", 2),
    (r"возможност\w*\s+(дальнейшего\s+)?повышени\w*", "сигнал: допуск повышения", 2),
    (r"целесообразност\w*\s+(дальнейшего\s+)?снижени\w*", "сигнал: снижение КС", -2),
    (r"пространств\w*\s+для\s+(дальнейшего\s+)?снижени\w*", "сигнал: пространство снижения", -2),
    (r"продолжительн\w*\s+период\w*\s+поддержани\w*\s+жестк\w*", "сигнал: долгое удержание жестких ДКУ", 1),
]

# Единый словарь предикатов направления: (регулярка, метка, вектор: +1 рост/усиление, -1 снижение/замедление)
_PREDICATES = [
    (r"усилил\w*|усилива\w*", "усиливаются", 1),
    (r"ускорил\w*|ускоря\w*", "ускоряются", 1),
    (r"выросл\w*|раст\w*|возрос\w*", "растут", 1),
    (r"преоблада\w*|смещен\w*", "преобладают", 1),
    (r"(оста\w*|сохраня\w*)\s+(повышенн\w*|высок\w*|жестк\w*)", "остаются высокими", 1),
    (r"не\s+снижа\w*", "не снижаются", 1),
    (r"стимулирующ\w*", "стимулирующий характер", 1),
    (r"сокращени\w*|выбыти\w*", "сокращение мощностей", 1),
    (r"замедля\w*|замедлил\w*", "замедляются", -1),
    (r"снижа\w*|снизил\w*", "снижаются", -1),
    (r"охлаждени\w*|охлажда\w*", "охлаждаются", -1),
]


def _classify_tag(score: float) -> str:
    if score >= 1.5:
        return "Жесткий ястреб"
    if score >= 0.4:
        return "Умеренный ястреб"
    if score <= -1.5:
        return "Мягкий голубь"
    if score <= -0.4:
        return "Умеренный голубь"
    return "Нейтральный сигнал"


def _extract_clean_body(raw_text: str) -> str:
    """Вырезает содержательный текст пресс-релиза ЦБ, отсекая шапку и подвал сайта."""
    start_idx = raw_text.find("Совет директоров Банка России")
    if start_idx == -1:
        start_idx = 0
    end_markers = (
        "Заявление Председателя Банка России",
        "Следующее заседание Совета директоров",
        "Резюме обсуждения ключевой ставки",
        "При использовании материала ссылка",
    )
    end_idx = len(raw_text)
    for marker in end_markers:
        pos = raw_text.find(marker, start_idx + 50)
        if pos != -1 and pos < end_idx:
            end_idx = pos
    return raw_text[start_idx:end_idx]


def score_and_highlight_release(raw_text: str, rate_delta_bps: int = 0) -> dict:
    """
    Разбирает релиз ЦБ по связкам [Сущность + Предикат]:
    - возвращает прозрачный балл жесткости (ястреб > 0, голубь < 0);
    - формирует HTML текста релиза с подсветкой сработавших предложений.
    """
    clean_body = _extract_clean_body(raw_text)
    if not clean_body.strip():
        base_score = round(max(-3.5, min(3.5, (rate_delta_bps / 100.0) * 0.8)), 2)
        return {
            "score": base_score,
            "tag": _classify_tag(base_score),
            "signals": list(),
            "highlighted_html": "",
        }

    paragraphs = [p.strip() for p in clean_body.split("\n") if len(p.strip()) > 20]
    total_score = 0.0
    signals = list()
    seen_keys = set()
    highlighted_paragraphs = list()

    for p_idx, para in enumerate(paragraphs):
        sec_mult = 1.3 if p_idx < 2 else 0.85
        sentences = re.split(r"(?<=[.!?])\s+", para)
        rendered_sents = list()

        for sent in sentences:
            s_low = sent.lower()
            sent_weight = 0.0
            sent_labels = list()

            for asp_pat, asp_label, asp_pol in _ASPECTS:
                if not re.search(asp_pat, s_low):
                    continue

                if abs(asp_pol) == 2:
                    key = asp_label
                    if key not in seen_keys:
                        seen_keys.add(key)
                        w = round((1.5 if asp_pol > 0 else -1.5) * sec_mult, 2)
                        sent_weight += w
                        sent_labels.append(f"{key} ({w:+.2f})")
                        signals.append({
                            "sentence": sent,
                            "section": key,
                            "weight": w,
                            "polarity": "hawkish" if w > 0 else "dovish",
                        })
                    continue

                for pred_pat, pred_label, pred_dir in _PREDICATES:
                    if not re.search(pred_pat, s_low):
                        continue
                    effective_dir = -pred_dir if asp_pol == -1 else pred_dir
                    key = f"{asp_label} → {pred_label}"
                    if key not in seen_keys:
                        seen_keys.add(key)
                        w = round(0.75 * effective_dir * sec_mult, 2)
                        sent_weight += w
                        sent_labels.append(f"{key} ({w:+.2f})")
                        signals.append({
                            "sentence": sent,
                            "section": key,
                            "weight": w,
                            "polarity": "hawkish" if w > 0 else "dovish",
                        })

            total_score += sent_weight
            safe_sent = html.escape(sent)
            if sent_weight > 0.05:
                badge = f"<span class='hl-tag hl-hawk'>{', '.join(sent_labels)}</span>"
                rendered_sents.append(f"<mark class='hl-hawk-bg'>{safe_sent} {badge}</mark>")
            elif sent_weight < -0.05:
                badge = f"<span class='hl-tag hl-dove'>{', '.join(sent_labels)}</span>"
                rendered_sents.append(f"<mark class='hl-dove-bg'>{safe_sent} {badge}</mark>")
            else:
                rendered_sents.append(safe_sent)

        highlighted_paragraphs.append(f"<p>{' '.join(rendered_sents)}</p>")

    total_score += (rate_delta_bps / 100.0) * 0.4
    final_score = round(max(-4.0, min(4.0, total_score)), 2)

    return {
        "score": final_score,
        "tag": _classify_tag(final_score),
        "signals": signals,
        "highlighted_html": "\n".join(highlighted_paragraphs),
    }


def recalculate_all_rhetoric() -> int:
    """Пересчитывает скоринг для всех релизов, сохраненных в БД."""
    releases = list(CbrMeetingRelease.objects.all())
    for rel in releases:
        res = score_and_highlight_release(rel.raw_text, rel.rate_delta_bps)
        rel.rhetoric_score = res.get("score", 0.0)
        rel.regime_tag = res.get("tag", "")
        rel.matched_signals = res.get("signals", list())

    if releases:
        CbrMeetingRelease.objects.bulk_update(
            releases, ("rhetoric_score", "regime_tag", "matched_signals")
        )
    return len(releases)


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    text = re.sub(r"</(p|div|h\d|li|br)>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _fetch_cbr_keyrate_history(date_from: date, date_to: date) -> dict[date, float]:
    url = "https://" + "www.cbr.ru/hd_base/KeyRate/"
    params = {
        "UniDbQuery.Posted": "True",
        "UniDbQuery.From": date_from.strftime("%d.%m.%Y"),
        "UniDbQuery.To": date_to.strftime("%d.%m.%Y"),
    }
    resp = requests.get(
        url,
        params=params,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
        verify=getattr(settings, "CA_PATH", True),
    )
    resp.raise_for_status()

    rows = re.findall(r"<tr>\s*<td>(\d{2}\.\d{2}\.\d{4})</td>\s*<td>([\d,]+)</td>\s*</tr>", resp.text)
    daily: dict[date, float] = dict()
    for d_str, rate_str in rows:
        d_obj = dt.datetime.strptime(d_str, "%d.%m.%Y").date()
        daily[d_obj] = float(rate_str.replace(",", "."))
    return daily


KNOWN_CBR_MEETING_DATES = (
    "2023-07-21", "2023-08-15", "2023-09-15", "2023-10-27", "2023-12-15",
    "2024-02-16", "2024-03-22", "2024-04-26", "2024-06-07", "2024-07-26",
    "2024-09-13", "2024-10-25", "2024-12-20",
    "2025-02-14", "2025-03-21", "2025-04-25", "2025-06-06", "2025-07-25",
    "2025-09-12", "2025-10-24", "2025-12-19",
    "2026-02-13", "2026-03-20", "2026-04-24", "2026-06-19", "2026-07-24",
    "2026-09-11", "2026-10-23", "2026-12-18",
)


def _discover_cbr_meetings(date_from: date, date_to: date) -> list[dict]:
    daily_rates = _fetch_cbr_keyrate_history(date_from - timedelta(days=14), date_to)
    sorted_days = sorted(daily_rates.keys())

    rate_changes: dict[date, tuple[float, int]] = dict()
    for idx in range(1, len(sorted_days)):
        d_cur = sorted_days[idx]
        r_cur = daily_rates[d_cur]
        r_prev = daily_rates[sorted_days[idx - 1]]
        if abs(r_cur - r_prev) > 1e-4:
            meeting_d = d_cur
            for back in range(1, 5):
                cand = d_cur - timedelta(days=back)
                if cand.weekday() == 4:
                    meeting_d = cand
                    break
            delta_bps = int(round((r_cur - r_prev) * 100))
            rate_changes[meeting_d] = (r_cur, delta_bps)

    discovered_dates = set(rate_changes.keys())
    for d_str in KNOWN_CBR_MEETING_DATES:
        d_obj = date.fromisoformat(d_str)
        if date_from <= d_obj <= date_to:
            discovered_dates.add(d_obj)

    for existing_d in CbrMeetingRelease.objects.filter(
        meeting_date__gte=date_from, meeting_date__lte=date_to
    ).values_list("meeting_date", flat=True):
        discovered_dates.add(existing_d)

    meetings = list()
    for m_date in sorted(discovered_dates):
        if m_date in rate_changes:
            kr, delta = rate_changes[m_date]
        else:
            after_days = [d for d in sorted_days if d >= m_date]
            if after_days:
                kr = daily_rates.get(next(iter(after_days)), 0.0)
            elif sorted_days:
                kr = daily_rates.get(sorted_days[-1], 0.0)
            else:
                kr = 0.0
            delta = 0

        meetings.append({
            "meeting_date": m_date,
            "key_rate": kr,
            "rate_delta_bps": delta,
        })
    return meetings


def _download_release_text(meeting_date: date) -> tuple[str, str]:
    ddmmyyyy = meeting_date.strftime("%d%m%Y")
    base = "https://" + "www.cbr.ru/press/pr/"
    candidates = (
        f"{base}?file={ddmmyyyy}_133000key.htm",
        f"{base}?file={ddmmyyyy}_133000key_rate.htm",
        f"{base}?file={ddmmyyyy}_150000key.htm",
    )
    for url in candidates:
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=15,
                verify=getattr(settings, "CA_PATH", True),
            )
            if resp.ok and "Банк России" in resp.text and "ключевую ставку" in resp.text.lower():
                return url, _strip_html(resp.text)
        except Exception:
            continue
    return "", ""


def _run_sync_background(years_back: int = 3):
    today = date.today()
    date_from = date(today.year - years_back, 1, 1)

    try:
        meetings = _discover_cbr_meetings(date_from, today)
        with _SYNC_LOCK:
            _SYNC_STATE.update({
                "total": len(meetings),
                "progress": 0,
                "updated_count": 0,
            })

        for idx, item in enumerate(meetings, start=1):
            m_date = item.get("meeting_date")
            with _SYNC_LOCK:
                _SYNC_STATE.update({
                    "progress": idx,
                    "current_date": m_date.isoformat(),
                })

            obj, _ = CbrMeetingRelease.objects.get_or_create(
                meeting_date=m_date,
                defaults={
                    "key_rate": item.get("key_rate", 0.0),
                    "rate_delta_bps": item.get("rate_delta_bps", 0),
                },
            )
            obj.key_rate = item.get("key_rate", 0.0)
            obj.rate_delta_bps = item.get("rate_delta_bps", 0)

            if not obj.raw_text:
                src_url, text = _download_release_text(m_date)
                if text:
                    obj.source_url = src_url
                    obj.raw_text = text

            res = score_and_highlight_release(obj.raw_text, obj.rate_delta_bps)
            obj.rhetoric_score = res.get("score", 0.0)
            obj.regime_tag = res.get("tag", "")
            obj.matched_signals = res.get("signals", list())

            if not obj.curve_t0_json:
                try:
                    obj.curve_t0_json = fetch_moex_zcyc_on_date(m_date)
                except Exception as exc:
                    logger.warning("Нет КБД MOEX на %s: %s", m_date, exc)

            if not obj.curve_t30_json and (m_date + timedelta(days=30)) <= today:
                try:
                    obj.curve_t30_json = fetch_moex_zcyc_on_date(m_date + timedelta(days=30))
                except Exception as exc:
                    logger.warning("Нет КБД MOEX на %s + 30d: %s", m_date, exc)

            obj.save()
            with _SYNC_LOCK:
                _SYNC_STATE["updated_count"] = _SYNC_STATE.get("updated_count", 0) + 1

            time.sleep(0.25)

    except Exception as exc:
        logger.exception("Ошибка фоновой синхронизации релизов ЦБ")
        with _SYNC_LOCK:
            _SYNC_STATE["last_error"] = str(exc)
    finally:
        with _SYNC_LOCK:
            _SYNC_STATE["running"] = False


def start_cbr_sync_thread(years_back: int = 3) -> bool:
    with _SYNC_LOCK:
        if _SYNC_STATE.get("running"):
            return False
        _SYNC_STATE.update({
            "running": True,
            "last_error": "",
            "progress": 0,
            "total": 0,
        })

    t = threading.Thread(target=_run_sync_background, args=(years_back,), daemon=True)
    t.start()
    return True
