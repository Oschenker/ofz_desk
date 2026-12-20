import datetime as dt
import html
import logging
import math
import re
import threading
import time
import typing
from collections import Counter
from datetime import date, timedelta

import numpy as np
import requests
from django.conf import settings

from ofz_desk.curve_math import fetch_moex_zcyc_on_date
from ofz_desk.models import CbrMeetingRelease

logger = logging.getLogger(__name__)

# Глобальное состояние фоновой синхронизации для индикатора прогресса во Vue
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


class CbrRhetoricAnalyzer:
    """
    Структурно-семантический анализатор пресс-релизов Банка России.
    Вычисляет координату X фазовой плоскости в диапазоне [-3.5, +3.5]
    и извлекает доказательные цитаты из текста релиза.
    """

    PATTERNS:typing.ClassVar = [
        # --- Forward Guidance (сигнал на будущие заседания) ---
        (r"будет\s+оценивать\s+целесообразность\s+повышения\s+ключевой\s+ставки", 2.2, "hawkish"),
        (r"допускает\s+возможность\s+(дальнейшего\s+)?повышения\s+ключевой\s+ставки", 2.0, "hawkish"),
        (r"потребуется\s+более\s+продолжительный\s+период\s+поддержания\s+жестких\s+денежно-кредитных", 1.6, "hawkish"),
        (r"более\s+высокая\s+траектория\s+ключевой\s+ставки", 1.8, "hawkish"),
        (r"будет\s+оценивать\s+целесообразность\s+(дальнейшего\s+)?снижения\s+ключевой\s+ставки", -2.2, "dovish"),
        (r"открывает\s+пространство\s+для\s+(дальнейшего\s+)?снижения", -2.0, "dovish"),
        (r"будет\s+принимать\s+дальнейшие\s+решения.*в\s+зависимости\s+от\s+устойчивости\s+замедления", 0.0, "neutral"),

        # --- Баланс проинфляционных и дезинфляционных рисков ---
        (r"проинфляционные\s+риски\s+(существенно\s+|значительно\s+)?преобладают", 1.2, "hawkish"),
        (r"проинфляционные\s+риски\s+(заметно\s+|существенно\s+)?выросли", 1.3, "hawkish"),
        (r"баланс\s+рисков\s+значимо\s+смещен\s+в\s+сторону\s+проинфляционных", 1.4, "hawkish"),
        (r"дезинфляционные\s+риски\s+(усилились|преобладают)", -1.2, "dovish"),
        (r"проинфляционные\s+риски\s+снизились", -1.0, "dovish"),

        # --- Устойчивое ценовое давление, ожидания и бюджетный импульс ---
        (r"(текущее\s+ценовое\s+давление|устойчивый\s+рост\s+цен)\s+(существенно\s+)?(усилил|ускорил|возрос)", 1.1, "hawkish"),
        (r"инфляционные\s+ожидания\s+(остаются\s+повышенными|продолжают\s+расти|возросли)", 0.9, "hawkish"),
        (r"отклонение\s+российской\s+экономики\s+вверх\s+от\s+траектории\s+сбалансированного\s+роста", 0.8, "hawkish"),
        (r"более\s+стимулирующ(ей|ая)\s+бюджетн", 1.0, "hawkish"),
        (r"(текущий\s+рост\s+цен|инфляционное\s+давление)\s+(продолжает\s+снижаться|замедляется)", -1.0, "dovish"),
        (r"охлаждени[ея]\s+кредитной\s+активности", -0.8, "dovish"),
        (r"текущее\s+ценовое\s+давление\s+(существенно\s+)?усилилось", 1.2, "hawkish"),
        (r"инфляционные\s+ожидания\s+остаются\s+высокими", 1.0, "hawkish"),
        (r"проинфляционные\s+риски\s+выросли\s+и\s+преобладают", 1.4, "hawkish"),
        (r"устойчивый\s+рост\s+цен\s+не\s+снижается", 1.1, "hawkish"),
    ]

    def analyze(self, raw_text: str, rate_delta_bps: int = 0) -> dict:
        if not raw_text.strip():
            # Fallback-оценка только по шагу ставки, если текст релиза не загружен
            score = round(max(-3.5, min(3.5, (rate_delta_bps / 100.0) * 0.8)), 2)
            return {
                "score": score,
                "tag": self._classify_tag(score),
                "matches": [],
            }

        paragraphs = [p.strip() for p in raw_text.split("\n") if len(p.strip()) > 30]
        lead_text = " ".join(paragraphs[:3]).lower()
        body_text = " ".join(paragraphs[3:]).lower()

        sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", raw_text))
        total_score = 0.0
        matches: list[dict] = []
        seen_patterns = set()

        for pattern, base_weight, polarity in self.PATTERNS:
            if pattern in seen_patterns:
                continue
            in_lead = bool(re.search(pattern, lead_text))
            in_body = bool(re.search(pattern, body_text))
            if not (in_lead or in_body):
                continue
            seen_patterns.add(pattern)

            sec_mult = 1.35 if in_lead else 0.85
            effective_weight = round(base_weight * sec_mult, 2)
            total_score += effective_weight

            matched_sent = ""
            for s in sentences:
                if re.search(pattern, s.lower()):
                    matched_sent = s.strip()
                    break

            matches.append({
                "sentence": matched_sent,
                "section": "Вводный сигнал" if in_lead else "Аналитический блок",
                "weight": effective_weight,
                "polarity": polarity,
            })

        total_score += (rate_delta_bps / 100.0) * 0.25
        final_score = round(max(-5.5, min(7.5, total_score)), 2)

        return {
            "score": final_score,
            "tag": self._classify_tag(final_score),
            "matches": matches,
        }

    @staticmethod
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


def recalculate_all_rhetoric() -> int:
    """Мгновенно пересчитывает NLP-индекс для всех релизов, уже сохраненных в БД."""
    analyzer = CbrRhetoricAnalyzer()
    releases = list(CbrMeetingRelease.objects.all())
    for rel in releases:
        res = analyzer.analyze(rel.raw_text, rel.rate_delta_bps)
        rel.rhetoric_score = res["score"]
        rel.regime_tag = res["tag"]
        rel.matched_signals = res["matches"]

    if releases:
        CbrMeetingRelease.objects.bulk_update(
            releases, ["rhetoric_score", "regime_tag", "matched_signals"]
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
    """
    Парсит таблицу дневных значений ключевой ставки с cbr.ru/hd_base/KeyRate/
    Возвращает словарь {дата_вступления_в_силу: ставка_в_процентах}.
    """
    url = "https://www.cbr.ru/hd_base/KeyRate/"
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
    daily: dict[date, float] = {}
    for d_str, rate_str in rows:
        d_obj = dt.datetime.strptime(d_str, "%d.%m.%Y").date()
        daily[d_obj] = float(rate_str.replace(",", "."))
    return daily


KNOWN_CBR_MEETING_DATES = [
    "2023-07-21", "2023-08-15", "2023-09-15", "2023-10-27", "2023-12-15",
    "2024-02-16", "2024-03-22", "2024-04-26", "2024-06-07", "2024-07-26",
    "2024-09-13", "2024-10-25", "2024-12-20",
    "2025-02-14", "2025-03-21", "2025-04-25", "2025-06-06", "2025-07-25",
    "2025-09-12", "2025-10-24", "2025-12-19",
    "2026-02-13", "2026-03-20", "2026-04-24", "2026-06-19", "2026-07-24",
    "2026-09-11", "2026-10-23", "2026-12-18",
]

def _discover_cbr_meetings(date_from: date, date_to: date) -> list[dict]:
    """
    Собирает все заседания СД ЦБ (как со сменой ставки, так и с паузами)
    по таблице ключевой ставки и календарю плановых заседаний ЦБ.
    """
    daily_rates = _fetch_cbr_keyrate_history(date_from - timedelta(days=14), date_to)
    sorted_days = sorted(daily_rates.keys())

    # 1. Находим даты смены ставки по таблице KeyRate
    rate_changes: dict[date, tuple[float, int]] = {}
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

    # 2. Добавляем все плановые заседания СД ЦБ (включая паузы) в диапазоне дат
    discovered_dates = set(rate_changes.keys())
    for d_str in KNOWN_CBR_MEETING_DATES:
        d_obj = date.fromisoformat(d_str)
        if date_from <= d_obj <= date_to:
            discovered_dates.add(d_obj)

    # 3. Добавляем уже сохраненные в БД даты
    for existing_d in CbrMeetingRelease.objects.filter(
        meeting_date__gte=date_from, meeting_date__lte=date_to
    ).values_list("meeting_date", flat=True):
        discovered_dates.add(existing_d)

    meetings = []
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
    """Пытается скачать пресс-релиз ЦБ по стандартному шаблону URL за указанную дату."""
    ddmmyyyy = meeting_date.strftime("%d%m%Y")
    base = "https://www.cbr.ru/press/pr/"
    candidates = [
        f"{base}?file={ddmmyyyy}_133000key.htm",
        f"{base}?file={ddmmyyyy}_133000key_rate.htm",
        f"{base}?file={ddmmyyyy}_150000key.htm",
    ]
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
    analyzer = CbrRhetoricAnalyzer()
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

            nlp_res = analyzer.analyze(obj.raw_text, obj.rate_delta_bps)
            obj.rhetoric_score = nlp_res.get("score", 0.0)
            obj.regime_tag = nlp_res.get("tag", "")
            obj.matched_signals = nlp_res.get("matches", list())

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

        fit_empirical_rhetoric_weights(alpha=3.0, target_metric="d_fwd_3y")

    except Exception as exc:
        logger.exception("Ошибка фоновой синхронизации релизов ЦБ")
        with _SYNC_LOCK:
            _SYNC_STATE["last_error"] = str(exc)
    finally:
        with _SYNC_LOCK:
            _SYNC_STATE["running"] = False


def start_cbr_sync_thread(years_back: int = 3) -> bool:
    """Запускает фоновый поток синхронизации, если он еще не запущен."""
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


# Базовые стоп-слова и канцеляризмы ЦБ, не несущие направленного сигнала
_CBR_STOPWORDS = {
    "банк", "россии", "банком", "совет", "директоров", "принял", "решение",
    "ключевую", "ставку", "ключевой", "ставки", "уровне", "годовых", "процентов",
    "процентных", "пунктов", "также", "числе", "этом", "более", "менее",
    "будет", "оценке", "прогнозу", "данным", "течение", "период", "квартале",
    "месяце", "года", "году", "январе", "феврале", "марте", "апреле", "мае",
    "июне", "июле", "августе", "сентябре", "октябре", "ноябре", "декабре",
    "целом", "основном", "стороны", "учетом", "рамках", "случае", "части",
}

def _extract_clean_body(raw_text: str) -> str:
    """Вырезает содержательное тело пресс-релиза ЦБ, отсекая шапку и подвал сайта."""
    start_idx = raw_text.find("Совет директоров Банка России")
    if start_idx == -1:
        start_idx = 0
    end_markers = [
        "Заявление Председателя Банка России",
        "Следующее заседание Совета директоров",
        "Резюме обсуждения ключевой ставки",
        "При использовании материала ссылка",
    ]
    end_idx = len(raw_text)
    for marker in end_markers:
        pos = raw_text.find(marker, start_idx + 50)
        if pos != -1 and pos < end_idx:
            end_idx = pos
    return raw_text[start_idx:end_idx]

def _tokenize_ngrams(clean_text: str) -> tuple[list[str], dict[str, str]]:
    """
    Разбивает текст на очищенные биграммы и триграммы (по основам слов)
    и сохраняет словарь {ключ_стеммов: красивая_оригинальная_фраза} для вывода в UI.
    """
    words_orig = re.findall(r"[а-яё]{4,}", clean_text.lower())
    filtered = [(w, w[:6]) for w in words_orig if w not in _CBR_STOPWORDS]

    ngrams = []
    pretty_map: dict[str, str] = {}

    for n in (2, 3):
        for i in range(len(filtered) - n + 1):
            chunk = filtered[i : i + n]
            stem_key = " ".join(item[1] for item in chunk)
            orig_phrase = " ".join(item[0] for item in chunk)
            ngrams.append(stem_key)
            if stem_key not in pretty_map:
                pretty_map[stem_key] = orig_phrase

    return ngrams, pretty_map


def _build_tfidf_row(tokens: list[str], vocab_idx: dict[str, int], idf: np.ndarray) -> np.ndarray:
    """Строит L2-нормированную строку TF-IDF для одного документа по готовому словарю."""
    n_features = len(vocab_idx)
    row = np.zeros(n_features, dtype=np.float64)
    if not tokens:
        return row
    tf_counts = Counter(tokens)
    doc_len = float(len(tokens))
    for tok, cnt in tf_counts.items():
        j = vocab_idx.get(tok)
        if j is not None:
            row[j] = (cnt / doc_len) * idf[j]
    row_norm = float(np.linalg.norm(row))
    if row_norm > 1e-9:
        row /= row_norm
    return row


def _extract_top_signals(
    clean_body: str,
    tfidf_row: np.ndarray,
    weights_bp: np.ndarray,
    vocab: list[str],
    global_pretty: dict[str, str],
    scale_factor: float,
) -> list[dict]:
    """Извлекает до 4 самых весомых n-грамм релиза и находит соответствующие предложения."""
    contrib = tfidf_row * weights_bp
    top_idx = np.argsort(np.abs(contrib))[::-1][:4]
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", clean_body))

    signals = list()
    for j in top_idx:
        if abs(contrib[j]) < 1.0:
            continue
        phrase_readable = global_pretty.get(vocab[j], vocab[j])
        stem_words = vocab[j].split()
        matched_sent = ""
        for s in sentences:
            s_low = s.lower()
            if all(sw in s_low for sw in stem_words):
                matched_sent = s.strip()
                break
        signals.append({
            "sentence": matched_sent or phrase_readable,
            "section": f"TF-IDF: «{phrase_readable}»",
            "weight": round(float(contrib[j]) / scale_factor, 2),
            "polarity": "hawkish" if contrib[j] > 0 else "dovish",
        })
    return signals


def fit_empirical_rhetoric_weights(alpha: float = 3.0, target_metric: str = "d_fwd_3y") -> dict:
    """
    Обучает TF-IDF + Ridge-регрессию на исторических релизах с известной реакцией рынка (T0 -> T0+30d)
    и применяет обученную модель как к истории (через Leave-One-Out), так и для прогнозного
    скоринга свежих релизов (моложе 30 дней, у которых еще нет curve_t30_json).
    """
    train_releases = list(
        CbrMeetingRelease.objects.exclude(raw_text="")
        .exclude(curve_t0_json={})
        .exclude(curve_t30_json={})
        .order_by("meeting_date")
    )
    n_samples = len(train_releases)
    if n_samples < 8:
        return {"error": "Недостаточно исторических заседаний с кривыми для обучения (нужно минимум 8)"}

    docs_tokens: list[list[str]] = []
    docs_clean_bodies: list[str] = []
    global_pretty: dict[str, str] = {}
    df_counter: Counter = Counter()
    Y = np.zeros(n_samples, dtype=np.float64)

    for i, rel in enumerate(train_releases):
        clean_body = _extract_clean_body(rel.raw_text)
        docs_clean_bodies.append(clean_body)
        tokens, p_map = _tokenize_ngrams(clean_body)
        docs_tokens.append(tokens)
        for k, v in p_map.items():
            if k not in global_pretty:
                global_pretty[k] = v
        for unique_tok in set(tokens):
            df_counter[unique_tok] += 1

        c0 = rel.curve_t0_json
        c30 = rel.curve_t30_json
        spot0, spot30 = c0.get("spot", []), c30.get("spot", [])
        fwd0, fwd30 = c0.get("forward", []), c30.get("forward", [])

        s0_3m, s0_10y = float(spot0[0]), float(spot0[-1])
        s30_3m, s30_10y = float(spot30[0]), float(spot30[-1])
        f0_3y, f30_3y = float(fwd0[11]), float(fwd30[11])

        if target_metric == "d_slope":
            Y[i] = ((s30_10y - s30_3m) - (s0_10y - s0_3m)) * 100.0
        elif target_metric == "d_spot_10y":
            Y[i] = (s30_10y - s0_10y) * 100.0
        else:
            Y[i] = (f30_3y - f0_3y) * 100.0

    min_df = 3
    max_df = max(4, int(n_samples * 0.75))
    vocab = sorted([tok for tok, cnt in df_counter.items() if min_df <= cnt <= max_df])
    n_features = len(vocab)
    if n_features < 5:
        return {"error": "Слишком узкий словарь TF-IDF — загрузите больше релизов"}

    vocab_idx = {tok: j for j, tok in enumerate(vocab)}
    idf = np.array([math.log((n_samples + 1.0) / (df_counter[tok] + 1.0)) + 1.0 for tok in vocab])

    X = np.zeros((n_samples, n_features), dtype=np.float64)
    for i, tokens in enumerate(docs_tokens):
        X[i] = _build_tfidf_row(tokens, vocab_idx, idf)

    y_mean = float(np.mean(Y))
    Y_centered = Y - y_mean

    # Полные веса модели на всей исторической выборке
    reg_matrix = alpha * np.eye(n_features, dtype=np.float64)
    weights_bp = np.linalg.solve(X.T @ X + reg_matrix, X.T @ Y_centered)

    scale_factor = 50.0

    # 1. Out-of-sample (LOOCV) скоринг для исторических заседаний
    for i, rel in enumerate(train_releases):
        mask = np.ones(n_samples, dtype=bool)
        mask[i] = False
        X_tr, Y_tr = X[mask], Y[mask]
        y_tr_mean = float(np.mean(Y_tr))

        w_loo = np.linalg.solve(X_tr.T @ X_tr + reg_matrix, X_tr.T @ (Y_tr - y_tr_mean))
        pred_shift_bp = float(X[i] @ w_loo)
        score = round(max(-4.5, min(5.5, pred_shift_bp / scale_factor)), 2)

        rel.rhetoric_score = score
        rel.regime_tag = CbrRhetoricAnalyzer._classify_tag(score)
        rel.matched_signals = _extract_top_signals(
            docs_clean_bodies[i], X[i], weights_bp, vocab, global_pretty, scale_factor
        )

    # 2. Прогнозный скоринг для свежих релизов (моложе 30 дней, у которых еще нет curve_t30_json)
    fresh_releases = list(
        CbrMeetingRelease.objects.exclude(raw_text="")
        .filter(curve_t30_json={})
        .order_by("meeting_date")
    )
    for rel in fresh_releases:
        clean_body = _extract_clean_body(rel.raw_text)
        tokens, p_map = _tokenize_ngrams(clean_body)
        for k, v in p_map.items():
            if k not in global_pretty:
                global_pretty[k] = v

        x_fresh = _build_tfidf_row(tokens, vocab_idx, idf)
        pred_shift_bp = float(x_fresh @ weights_bp)
        score = round(max(-4.5, min(5.5, pred_shift_bp / scale_factor)), 2)

        rel.rhetoric_score = score
        rel.regime_tag = f"{CbrRhetoricAnalyzer._classify_tag(score)} (прогноз)"
        rel.matched_signals = _extract_top_signals(
            clean_body, x_fresh, weights_bp, vocab, global_pretty, scale_factor
        )

    all_updated = train_releases + fresh_releases
    CbrMeetingRelease.objects.bulk_update(
        all_updated, ["rhetoric_score", "regime_tag", "matched_signals"]
    )

    phrase_ranking = sorted(
        [
            {
                "pattern": global_pretty.get(vocab[j], vocab[j]),
                "hits": int(df_counter[vocab[j]]),
                "impact_bp": round(float(weights_bp[j]), 1),
            }
            for j in range(n_features)
        ],
        key=lambda item: abs(item["impact_bp"]),
        reverse=True,
    )

    y_pred = y_mean + X @ weights_bp
    ss_res = float(np.sum((Y - y_pred) ** 2))
    ss_tot = float(np.sum((Y - y_mean) ** 2))
    r2 = round(1.0 - (ss_res / ss_tot), 3) if ss_tot > 1e-9 else 0.0

    return {
        "samples": n_samples,
        "fresh_scored": len(fresh_releases),
        "vocab_size": n_features,
        "target": target_metric,
        "r2": r2,
        "top_phrases": phrase_ranking[:8],
    }