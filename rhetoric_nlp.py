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

# Классический финансовый словарь тональности коммуникаций ЦБ (леммы/основы)
_CBR_HAWKISH_TERMS = (
    r"ускорил\w*", r"ускоря\w*", r"усилил\w*", r"усилива\w*",
    r"выросл\w*", r"возрос\w*", r"повышенн\w*", r"высок\w*",
    r"проинфляционн\w*", r"перегрев\w*", r"дефицит\w*\s+кадр\w*",
    r"сокращени\w*\s+производственн\w*", r"стимулирующ\w*\s+бюджетн\w*",
    r"целесообразност\w*\s+повышени\w*", r"возможност\w*\s+повышени\w*",
    r"продолжительн\w*\s+период\w*\s+поддержани\w*\s+жестк\w*",
)

_CBR_DOVISH_TERMS = (
    r"замедлил\w*", r"замедля\w*", r"снизил\w*", r"снижа\w*",
    r"охлаждени\w*", r"охлажда\w*", r"дезинфляционн\w*",
    r"сдержанн\w*", r"умеренн\w*", r"сбалансированн\w*",
    r"целесообразност\w*\s+(дальнейшего\s+)?снижени\w*",
    r"пространств\w*\s+для\s+(дальнейшего\s+)?снижени\w*",
)

# Маркеры абзацев, относящихся к Future Outlook (сигнал на будущее и среднесрочные риски)
_OUTLOOK_PARA_MARKERS = (
    r"будет\s+оценивать\s+целесообразност",
    r"будет\s+принимать\s+дальнейшие\s+решения",
    r"допускает\s+возможност",
    r"открывает\s+пространство",
    r"проинфляционн\w*\s+риск",
    r"дезинфляционн\w*\s+риск",
    r"бюджетн\w*\s+политик",
    r"на\s+среднесрочном\s+горизонте",
)

def _classify_tag(score: float) -> str:
    if score >= 0.35:
        return "Жесткий ястреб"
    if score >= 0.10:
        return "Умеренный ястреб"
    if score <= -0.35:
        return "Мягкий голубь"
    if score <= -0.10:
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


def _classify_sentence_cbr(sent_lower: str) -> tuple[int, list[str]]:
    """
    Классифицирует одно предложение по словарю ЦБ с учетом отрицания ('не ') перед термином.
    Возвращает (+1 для ястребиного, -1 для голубиного, 0 для нейтрального) и список найденных маркеров.
    """
    hawk_hits = list()
    dove_hits = list()

    for pat in _CBR_HAWKISH_TERMS:
        for m in re.finditer(pat, sent_lower):
            prefix = sent_lower[max(0, m.start() - 6) : m.start()]
            if re.search(r"\bне\s+$", prefix):
                dove_hits.append(f"не {m.group(0)}")
            else:
                hawk_hits.append(m.group(0))

    for pat in _CBR_DOVISH_TERMS:
        for m in re.finditer(pat, sent_lower):
            prefix = sent_lower[max(0, m.start() - 6) : m.start()]
            if re.search(r"\bне\s+$", prefix):
                hawk_hits.append(f"не {m.group(0)}")
            else:
                dove_hits.append(m.group(0))

    if len(hawk_hits) > len(dove_hits):
        return 1, hawk_hits
    if len(dove_hits) > len(hawk_hits):
        return -1, dove_hits
    return 0, list()


def score_and_highlight_release(raw_text: str, rate_delta_bps: int = 0) -> dict:
    """
    Разделяет текст пресс-релиза ЦБ на две ортогональные компоненты:
    1) Future Outlook (ось X) — Forward Guidance, баланс среднесрочных рисков и бюджетный сигнал;
    2) Current Stance (ось Y) — оценка текущей инфляции, спроса, кредитования и ДКУ.
    """
    clean_body = _extract_clean_body(raw_text)
    if not clean_body.strip():
        fallback = round(max(-1.0, min(1.0, rate_delta_bps / 200.0)), 3)
        return {
            "score": fallback,
            "current_score": fallback,
            "tag": _classify_tag(fallback),
            "signals": list(),
            "highlighted_html": "",
        }

    paragraphs = [p.strip() for p in clean_body.split("\n") if len(p.strip()) > 20]
    out_total, out_hawk, out_dove = 0, 0, 0
    cur_total, cur_hawk, cur_dove = 0, 0, 0

    signals = list()
    highlighted_paragraphs = list()

    for p_idx, para in enumerate(paragraphs):
        p_low = para.lower()
        is_outlook_para = (p_idx == 1) or any(re.search(pat, p_low) for pat in _OUTLOOK_PARA_MARKERS)
        axis_label = "Outlook" if is_outlook_para else "Current"

        sentences = re.split(r"(?<=[.!?])\s+", para)
        rendered_sents = list()

        for sent in sentences:
            s_clean = sent.strip()
            if len(s_clean) < 15:
                continue

            if is_outlook_para:
                out_total += 1
            else:
                cur_total += 1

            pol, markers = _classify_sentence_cbr(s_clean.lower())
            safe_sent = html.escape(s_clean)

            if pol == 1:
                if is_outlook_para:
                    out_hawk += 1
                else:
                    cur_hawk += 1
                badge = f"<span class='hl-tag hl-hawk'>[{axis_label}] Ястреб: {', '.join(markers[:3])}</span>"
                rendered_sents.append(f"<mark class='hl-hawk-bg'>{safe_sent} {badge}</mark>")
                signals.append({
                    "sentence": s_clean,
                    "section": f"{axis_label}: {', '.join(markers[:3])}",
                    "weight": 1.0,
                    "polarity": "hawkish",
                })
            elif pol == -1:
                if is_outlook_para:
                    out_dove += 1
                else:
                    cur_dove += 1
                badge = f"<span class='hl-tag hl-dove'>[{axis_label}] Голубь: {', '.join(markers[:3])}</span>"
                rendered_sents.append(f"<mark class='hl-dove-bg'>{safe_sent} {badge}</mark>")
                signals.append({
                    "sentence": s_clean,
                    "section": f"{axis_label}: {', '.join(markers[:3])}",
                    "weight": -1.0,
                    "polarity": "dovish",
                })
            else:
                rendered_sents.append(safe_sent)

        if rendered_sents:
            highlighted_paragraphs.append(f"<p>{' '.join(rendered_sents)}</p>")

    outlook_index = round((out_hawk - out_dove) / max(out_total, 1), 3)
    current_index = round((cur_hawk - cur_dove) / max(cur_total, 1), 3)

    return {
        "score": outlook_index,
        "current_score": current_index,
        "tag": _classify_tag(outlook_index),
        "signals": signals,
        "highlighted_html": "\n".join(highlighted_paragraphs),
    }


def recalculate_all_rhetoric() -> int:
    """Пересчитывает скоринг для всех релизов, сохраненных в БД."""
    releases = list(CbrMeetingRelease.objects.all())
    for rel in releases:
        res = score_and_highlight_release(rel.raw_text, rel.rate_delta_bps)
        rel.future_outlook_score = res.get("score", 0.0)
        rel.regime_tag = res.get("tag", "")
        rel.matched_signals = res.get("signals", list())

    if releases:
        CbrMeetingRelease.objects.bulk_update(
            releases, ("future_outlook_score", "regime_tag", "matched_signals")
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


def upsert_single_cbr_meeting(
    meeting_date: date,
    release_time: str = "13:30",
    manual_url: str = "",
) -> CbrMeetingRelease:
    """
    Добавляет или обновляет одно конкретное заседание СД ЦБ по заданной дате и времени (ЧЧ:ММ),
    загружает его текст с cbr.ru и кривые КБД с https://moex.com.
    """
    clean_hhmm = release_time.replace(":", "").strip()[:4].ljust(4, "0")
    ddmmyyyy = meeting_date.strftime("%d%m%Y")
    base = "https://www.cbr.ru/press/pr/"

    candidates = list()
    if manual_url.strip():
        candidates.append(manual_url.strip())
    candidates.extend([
        f"{base}?file={ddmmyyyy}_{clean_hhmm}00key.htm",
        f"{base}?file={ddmmyyyy}_{clean_hhmm}00key_rate.htm",
    ])

    headers = {"User-Agent": "Mozilla/5.0"}
    ca_verify = getattr(settings, "CA_PATH", True)

    found_url = ""
    found_text = ""
    for u in candidates:
        try:
            resp = requests.get(u, headers=headers, timeout=15, verify=ca_verify)
            if resp.ok and "Банк России" in resp.text and "ключевую ставку" in resp.text.lower():
                found_url = u
                found_text = _strip_html(resp.text)
                break
        except Exception:
            continue

    # Подтягиваем фактическую ставку и дельту вокруг этой даты из таблицы KeyRate ЦБ
    daily_rates = _fetch_cbr_keyrate_history(
        meeting_date - timedelta(days=10),
        min(meeting_date + timedelta(days=7), date.today()),
    )
    sorted_days = sorted(daily_rates.keys())
    before_days = [d for d in sorted_days if d <= meeting_date]
    after_days = [d for d in sorted_days if d > meeting_date]

    prev_rate = daily_rates[before_days[-1]] if before_days else 0.0
    new_rate = daily_rates[after_days[0]] if after_days else prev_rate
    delta_bps = round((new_rate - prev_rate) * 100)

    obj, _ = CbrMeetingRelease.objects.get_or_create(
        meeting_date=meeting_date,
        defaults={"key_rate": new_rate, "rate_delta_bps": delta_bps},
    )
    obj.release_time = f"{clean_hhmm[:2]}:{clean_hhmm[2:]}"
    obj.key_rate = new_rate
    obj.rate_delta_bps = delta_bps

    if found_text:
        obj.source_url = found_url
        obj.raw_text = found_text

    res = score_and_highlight_release(obj.raw_text, obj.rate_delta_bps)
    obj.future_outlook_score = res.get("score", 0.0)
    obj.regime_tag = res.get("tag", "")
    obj.matched_signals = res.get("signals", list())

    try:
        obj.curve_t0_json = fetch_moex_zcyc_on_date(meeting_date)
    except Exception as exc:
        logger.warning("Нет КБД MOEX на %s: %s", meeting_date, exc)

    if (meeting_date + timedelta(days=30)) <= date.today():
        try:
            obj.curve_t30_json = fetch_moex_zcyc_on_date(meeting_date + timedelta(days=30))
        except Exception as exc:
            logger.warning("Нет КБД MOEX на %s + 30d: %s", meeting_date, exc)

    obj.save()
    return obj


def _discover_cbr_meetings(date_from: date, date_to: date) -> list[dict]:
    daily_rates = _fetch_cbr_keyrate_history(date_from - timedelta(days=14), date_to)
    sorted_days = sorted(daily_rates.keys())

    rate_changes: dict[date, tuple[float, int]] = dict()
    known_objs = [date.fromisoformat(s) for s in KNOWN_CBR_MEETING_DATES]

    for idx in range(1, len(sorted_days)):
        d_cur = sorted_days[idx]
        r_cur = daily_rates[d_cur]
        r_prev = daily_rates[sorted_days[idx - 1]]
        if abs(r_cur - r_prev) > 1e-4:
            near_known = [kd for kd in known_objs if 0 <= (d_cur - kd).days <= 5]
            if near_known:
                meeting_d = near_known[-1]
            else:
                meeting_d = d_cur
                for back in range(1, 5):
                    cand = d_cur - timedelta(days=back)
                    if cand.weekday() == 4:
                        meeting_d = cand
                        break
            delta_bps = round((r_cur - r_prev) * 100)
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
                src_url, text = upsert_single_cbr_meeting(m_date, release_time=obj.release_time)
                if text:
                    obj.source_url = src_url
                    obj.raw_text = text

            res = score_and_highlight_release(obj.raw_text, obj.rate_delta_bps)
            obj.future_outlook_score = res.get("score", 0.0)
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
