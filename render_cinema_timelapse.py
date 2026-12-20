import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import django
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ofz_desk.curve_math import fetch_iss_block

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "myproject.settings")
django.setup()

from django.conf import settings

from ofz_desk.models import CbrMeetingRelease
from ofz_desk.rhetoric_nlp import _classify_sentence_cbr, _extract_clean_body

W, H = 1920, 1080
FPS = 30

# Ключевые поворотные заседания, на которых включается эффект чтения текста и голограммы
KEY_DATES = {
    "2023-08-15",
    "2024-07-26",
    "2024-10-25",
    "2025-06-06",
    "2026-06-19",
    "2026-12-18",
}

def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()

FONT_TITLE = load_font(34, bold=True)
FONT_SUB = load_font(22, bold=False)
FONT_TEXT = load_font(30, bold=False)
FONT_TEXT_BOLD = load_font(30, bold=True)
FONT_AXIS = load_font(18, bold=True)
FONT_SMALL = load_font(16, bold=False)
FONT_FINAL = load_font(54, bold=True)

def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def fetch_rgbi_series(date_from: dt.date, date_to: dt.date) -> dict[str, float]:
    cache_file = Path(settings.BASE_DIR) / "media" / "rgbi_cache.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached:
                return cached
        except Exception:
            pass

    try:
        cols, rows = fetch_iss_block(
            endpoint_path="history/engines/stock/markets/index/securities/RGBI.json",
            block_name="history",
            params={
                "from": (date_from - dt.timedelta(days=10)).isoformat(),
                "till": (date_to + dt.timedelta(days=5)).isoformat(),
            },
            paginate=True,
        )
        if rows and "tradedate" in cols and "close" in cols:
            i_d, i_c = cols.index("tradedate"), cols.index("close")
            series = {str(r[i_d]): float(r[i_c]) for r in rows if r[i_c] is not None}
            if series:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(series), encoding="utf-8")
                return series
    except Exception as exc:
        print(f"ISS MOEX недоступен ({exc}), используем расчетный индекс длинных ОФЗ из кривых БД...")

    return dict()

def calc_synthetic_long_ofz_price(c0: dict) -> float:
    """Считает цену эталонной 8-летней ОФЗ с купоном 9.5% по кривой КБД из БД (аналог RGBI)."""
    spot = c0.get("spot", list())
    if not spot:
        return 100.0
    # Берем доходность на горизонте ~7 лет (28-й узел из 60 на сетке 0.25..15)
    y_7y = float(spot[min(27, len(spot) - 1)]) / 100.0
    coupon = 0.095
    pv = sum((coupon / 2.0) * math.exp(-y_7y * (k * 0.5)) for k in range(1, 17))
    pv += math.exp(-y_7y * 8.0)
    return round(pv * 100.0, 2)



def get_nearest_rgbi(rgbi_map: dict[str, float], target_date: dt.date) -> float:
    for back in range(10):
        d_str = (target_date - dt.timedelta(days=back)).isoformat()
        if d_str in rgbi_map:
            return rgbi_map[d_str]
    return 115.0

def prepare_word_tokens(raw_text: str) -> list[dict]:
    """
    Разбивает ключевые абзацы релиза на слова с разметкой полярности:
    0 = обычный текст, +1 = ястребиная фраза (красная вспышка), -1 = голубиная (зеленая вспышка).
    """
    clean = _extract_clean_body(raw_text)
    paragraphs = [p.strip() for p in clean.split("\n") if len(p.strip()) > 25]
    # Берем первые 3–4 самых содержательных абзаца, чтобы они красиво заполняли экран
    selected_text = " ".join(paragraphs[:4])
    sentences = re.split(r"(?<=[.!?])\s+", selected_text)

    tokens = list()
    for sent in sentences:
        s_clean = sent.strip()
        if len(s_clean) < 12:
            continue
        pol, markers = _classify_sentence_cbr(s_clean.lower())
        words = s_clean.split()
        for w in words:
            w_low = re.sub(r"[^а-яё]", "", w.lower())
            is_hot = False
            if pol != 0 and markers:
                for m in markers:
                    m_stem = m.split()[-1][:5]
                    if m_stem and m_stem in w_low:
                        is_hot = True
                        break
            tokens.append({
                "word": w,
                "polarity": pol if is_hot else (pol if len(words) <= 14 else 0),
                "is_marker": is_hot,
            })
        if len(tokens) >= 95:
            break
    return tokens

def render_text_layer(tokens: list[dict], read_progress: float) -> Image.Image:
    """
    Рисует слой текста релиза на весь экран:
    непрочитанные буквы серые, прочитанные становятся светлыми,
    а маркерные слова вспыхивают красным или зеленым с эффектом свечения.
    """
    layer = Image.new("RGBA", (W, H), (11, 14, 20, 255))
    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    glow_draw = ImageDraw.Draw(glow_layer)

    if not tokens:
        return layer

    total_words = len(tokens)
    cursor_pos = read_progress * (total_words + 4)

    margin_x = 110
    max_x = W - 110
    cur_x = margin_x
    cur_y = 145
    line_height = 52

    for idx, tok in enumerate(tokens):
        w_text = tok["word"]
        pol = tok["polarity"]
        font = FONT_TEXT_BOLD if (tok["is_marker"] and idx <= cursor_pos) else FONT_TEXT
        bbox = draw.textbbox((0, 0), w_text + " ", font=font)
        word_w = bbox[2] - bbox[0]

        if cur_x + word_w > max_x:
            cur_x = margin_x
            cur_y += line_height
            if cur_y > H - 90:
                break

        # Степень «прочитанности» текущего слова (0.0 -> 1.0)
        dist = cursor_pos - idx
        if dist <= 0:
            # Еще не прочитано: приглушенный серый
            color = (58, 70, 92, 230)
        else:
            flash = min(1.0, dist / 2.0)
            if pol == 1:
                # Ястребиная вспышка: ярко-красный
                color = (255, 78, 78, 255)
                if dist < 8.0:
                    glow_alpha = int(150 * (1.0 - dist / 8.0))
                    glow_draw.rectangle(
                        [cur_x - 4, cur_y - 2, cur_x + word_w - 4, cur_y + 38],
                        fill=(239, 68, 68, glow_alpha),
                    )
            elif pol == -1:
                # Голубиная вспышка: изумрудный
                color = (34, 211, 153, 255)
                if dist < 8.0:
                    glow_alpha = int(150 * (1.0 - dist / 8.0))
                    glow_draw.rectangle(
                        [cur_x - 4, cur_y - 2, cur_x + word_w - 4, cur_y + 38],
                        fill=(16, 185, 129, glow_alpha),
                    )
            else:
                # Обычный прочитанный текст: светло-серебристый
                c_val = int(70 + 155 * flash)
                color = (c_val, c_val + 10, c_val + 22, 245)

        draw.text((cur_x, cur_y), w_text, font=font, fill=color)
        cur_x += word_w

    glow_blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=14))
    return Image.alpha_composite(glow_blurred, layer)

def render_hologram_charts(
    st: dict,
    nodes: list[dict],
    bounds: dict,
    holo_alpha: float,
) -> Image.Image:
    """
    Рисует полупрозрачный слой (голограмму) поверх текста:
    слева — фазовая плоскость (Текущая оценка Y vs Прогноз X),
    справа сверху — кривая ОФЗ S(t) и f(t), справа снизу — индекс RGBI.
    """
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if holo_alpha <= 0.02:
        return overlay

    draw = ImageDraw.Draw(overlay)
    a_panel = int(210 * holo_alpha)
    a_line = int(245 * holo_alpha)
    a_grid = int(55 * holo_alpha)

    # --- 1. ЛЕВАЯ ПАНЕЛЬ: ФАЗОВАЯ ПЛОСКОСТЬ ---
    px1, py1, px2, py2 = 75, 115, 910, 990
    draw.rounded_rectangle([px1, py1, px2, py2], radius=14, fill=(13, 18, 28, a_panel), outline=(59, 130, 246, int(120 * holo_alpha)), width=2)

    x_min, x_max = bounds["x_min"], bounds["x_max"]
    y_min, y_max = bounds["y_min"], bounds["y_max"]

    def map_px(vx: float) -> float:
        return px1 + 65 + ((vx - x_min) / max(x_max - x_min, 0.1)) * (px2 - px1 - 110)

    def map_py(vy: float) -> float:
        return py2 - 65 - ((vy - y_min) / max(y_max - y_min, 0.1)) * (py2 - py1 - 125)

    x0_pix, y0_pix = map_px(0.0), map_py(0.0)

    # Красное свечение ястребиного квадранта (верх-право)
    hawk_heat = max(0.0, min(1.0, (st["x"] / max(x_max, 0.2)) * 0.6 + (st["y"] / max(y_max, 0.2)) * 0.4))
    draw.rectangle(
        [x0_pix, py1 + 55, px2 - 45, y0_pix],
        fill=(239, 68, 68, int((20 + 85 * hawk_heat) * holo_alpha)),
    )
    draw.rectangle(
        [px1 + 65, y0_pix, x0_pix, py2 - 65],
        fill=(16, 185, 129, int(28 * holo_alpha)),
    )

    # Оси координат (X = Прогноз, Y = Текущая оценка)
    draw.line([x0_pix, py1 + 55, x0_pix, py2 - 65], fill=(148, 163, 184, int(140 * holo_alpha)), width=2)
    draw.line([px1 + 65, y0_pix, px2 - 45, y0_pix], fill=(148, 163, 184, int(140 * holo_alpha)), width=2)

    draw.text((px1 + 24, py1 + 16), "ФАЗОВАЯ ПЛОСКОСТЬ РИТОРИКИ ЦБ", font=FONT_AXIS, fill=(226, 232, 240, a_line))
    draw.text((px2 - 55, y0_pix - 24), "ПРОГНОЗ +", font=FONT_SMALL, fill=(252, 165, 165, a_line), anchor="ra")
    draw.text((x0_pix + 10, py1 + 62), "ТЕКУЩАЯ ОЦЕНКА +", font=FONT_SMALL, fill=(252, 165, 165, a_line))
    draw.text((px2 - 55, py1 + 62), "ЯСТРЕБ", font=FONT_AXIS, fill=(248, 113, 113, a_line), anchor="ra")
    draw.text((px1 + 75, py2 - 90), "ГОЛУБЬ", font=FONT_AXIS, fill=(110, 231, 183, a_line))

    # Пройденная траектория
    n_idx = st["node_idx"]
    pts = [(map_px(nodes[k]["x"]), map_py(nodes[k]["y"])) for k in range(n_idx + 1)]
    pts.append((map_px(st["x"]), map_py(st["y"])))
    if len(pts) >= 2:
        draw.line(pts, fill=(59, 130, 246, int(190 * holo_alpha)), width=3)
    for pt in pts[:-1]:
        px_i, py_i = pt
        draw.ellipse((px_i - 4, py_i - 4, px_i + 4, py_i + 4), fill=(96, 165, 250, int(180 * holo_alpha)))

    # Текущая пульсирующая точка
    cx, cy = pts[-1]
    dot_rgb = (239, 68, 68) if st.get("x", 0.0) > 0.08 else ((16, 185, 129) if st.get("x", 0.0) < -0.08 else (245, 158, 11))
    draw.ellipse((cx - 18, cy - 18, cx + 18, cy + 18), fill=(*dot_rgb, int(70 * holo_alpha)))
    draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=(*dot_rgb, a_line), outline=(255, 255, 255, a_line), width=2)

    # --- 2. ПРАВАЯ ВЕРХНЯЯ ПАНЕЛЬ: КРИВАЯ ОФЗ S(t) И f(t) ---
    cx1, cy1, cx2, cy2 = 945, 115, 1845, 575
    draw.rounded_rectangle((cx1, cy1, cx2, cy2), radius=14, fill=(13, 18, 28, a_panel), outline=(59, 130, 246, int(100 * holo_alpha)), width=2)
    draw.text((cx1 + 24, cy1 + 16), "КРИВАЯ ДОХОДНОСТИ ОФЗ S(t) И ФОРВАРД f(t)", font=FONT_AXIS, fill=(226, 232, 240, a_line))

    def map_cx(t_val: float) -> float:
        return cx1 + 65 + (t_val / 15.0) * (cx2 - cx1 - 95)

    def map_cy(rate_val: float) -> float:
        return cy2 - 45 - ((rate_val - 7.5) / 14.5) * (cy2 - cy1 - 95)

    for r_tick in (8, 11, 14, 17, 20):
        gy = map_cy(r_tick)
        draw.line((cx1 + 65, gy, cx2 - 30, gy), fill=(148, 163, 184, a_grid), width=1)
        draw.text((cx1 + 56, gy - 8), f"{r_tick}%", font=FONT_SMALL, fill=(148, 163, 184, a_line), anchor="ra")

    spot_pts = [(map_cx(t), map_cy(s)) for t, s in zip(st.get("tenors", list()), st.get("spot", list()))]
    fwd_pts = [(map_cx(t), map_cy(f)) for t, f in zip(st.get("tenors", list()), st.get("forward", list()))]
    draw.line(fwd_pts, fill=(245, 158, 11, int(210 * holo_alpha)), width=3)
    draw.line(spot_pts, fill=(59, 130, 246, a_line), width=5)

    # --- 3. ПРАВАЯ НИЖНЯЯ ПАНЕЛЬ: ИНДЕКС ДОЛГОСРОЧНЫХ ОФЗ RGBI ---
    rx1, ry1, rx2, ry2 = 945, 605, 1845, 990
    draw.rounded_rectangle((rx1, ry1, rx2, ry2), radius=14, fill=(13, 18, 28, a_panel), outline=(16, 185, 129, int(100 * holo_alpha)), width=2)
    draw.text((rx1 + 24, ry1 + 16), f"ИНДЕКС ГОСУДАРСТВЕННЫХ ОБЛИГАЦИЙ RGBI: {st.get('rgbi', 0.0):.1f}", font=FONT_AXIS, fill=(110, 231, 183, a_line))

    r_min, r_max = bounds.get("rgbi_min", 95.0), bounds.get("rgbi_max", 130.0)
    n_total_nodes = max(len(nodes) - 1, 1)

    def map_rx(idx_f: float) -> float:
        return rx1 + 65 + (idx_f / n_total_nodes) * (rx2 - rx1 - 95)

    def map_ry(val: float) -> float:
        return ry2 - 42 - ((val - r_min) / max(r_max - r_min, 1.0)) * (ry2 - ry1 - 90)

    rgbi_pts = [(map_rx(k), map_ry(nodes[k].get("rgbi", 115.0))) for k in range(n_idx + 1)]
    rgbi_pts.append((map_rx(n_idx + st.get("alpha_next", 0.0)), map_ry(st.get("rgbi", 115.0))))
    if len(rgbi_pts) >= 2:
        draw.line(rgbi_pts, fill=(16, 185, 129, a_line), width=4)
        lcx, lcy = rgbi_pts[-1]
        draw.ellipse((lcx - 6, lcy - 6, lcx + 6, lcy + 6), fill=(16, 185, 129, a_line), outline=(255, 255, 255, a_line), width=2)

    return overlay


def render_cinema_video(output_path: Path | None = None) -> Path:

    if output_path is None:
        output_path = Path(settings.BASE_DIR) / "media" / "ofz_cinema_timelapse.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    releases = list(CbrMeetingRelease.objects.exclude(curve_t0_json=dict()).order_by("meeting_date"))
    if len(releases) < 2:
        print("Недостаточно данных в CbrMeetingRelease.")
        return

    print("Загрузка индекса RGBI с ISS MOEX...")
    first_rel = next(iter(releases))
    rgbi_map = fetch_rgbi_series(first_rel.meeting_date, releases[-1].meeting_date)

    nodes = list()
    for r in releases:
        c0 = r.curve_t0_json
        if not c0 or not c0.get("spot"):
            continue
        d_str = r.meeting_date.isoformat()
        nodes.append({
            "date": r.meeting_date,
            "date_str": d_str,
            "key_rate": float(r.key_rate),
            "x": float(r.future_outlook_score),
            "y": float(r.current_stance_score),
            "tenors": c0.get("tenors", list()),
            "spot": np.array(c0.get("spot", list()), dtype=np.float64),
            "forward": np.array(c0.get("forward", list()), dtype=np.float64),
            "rgbi": get_nearest_rgbi(rgbi_map, r.meeting_date),
            "tokens": prepare_word_tokens(r.raw_text),
            "is_key": d_str in KEY_DATES,
        })

    all_x = [n.get("x", 0.0) for n in nodes]
    all_y = [n.get("y", 0.0) for n in nodes]
    all_r = [n.get("rgbi", 115.0) for n in nodes]
    bounds = {
        "x_min": min(-0.25, min(all_x) - 0.06),
        "x_max": max(0.45, max(all_x) + 0.06),
        "y_min": min(-0.25, min(all_y) - 0.06),
        "y_max": max(0.35, max(all_y) + 0.06),
        "rgbi_min": math.floor(min(all_r) - 2.0),
        "rgbi_max": math.ceil(max(all_r) + 2.0),
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="ofz_cinema_"))
    clips_dir = Path(settings.BASE_DIR) / "media" / "clips"
    frame_counter = 0

    def save_frame(img: Image.Image):
        nonlocal frame_counter
        img.convert("RGB").save(tmp_dir / f"frame_{frame_counter:05d}.png", optimize=False)
        frame_counter += 1

    try:
        for idx in range(len(nodes)):
            cur = nodes[idx]

            # --- ФАЗА А: Если заседание ключевое — эффект скорочтения текста + проявление голограммы ---
            if cur.get("is_key") and cur.get("tokens"):
                read_frames = 75
                for f in range(read_frames):
                    prog = f / float(read_frames - 1)
                    holo_a = 0.18 + 0.64 * smoothstep(max(0.0, (prog - 0.35) / 0.65))

                    base = render_text_layer(cur.get("tokens", list()), read_progress=prog)
                    st = {
                        "node_idx": idx,
                        "alpha_next": 0.0,
                        "x": cur.get("x", 0.0),
                        "y": cur.get("y", 0.0),
                        "spot": cur.get("spot"),
                        "forward": cur.get("forward"),
                        "tenors": cur.get("tenors"),
                        "rgbi": cur.get("rgbi", 115.0),
                    }
                    holo = render_hologram_charts(st, nodes, bounds, holo_alpha=holo_a)
                    composed = Image.alpha_composite(base, holo)

                    d_draw = ImageDraw.Draw(composed)
                    d_draw.text((75, 42), f"ЗАСЕДАНИЕ ЦБ РФ: {cur.get('date_str')}", font=FONT_TITLE, fill=(248, 250, 252, 255))
                    d_draw.text((1845, 48), f"Ключевая ставка: {cur.get('key_rate', 0.0):.2f}%", font=FONT_SUB, fill=(96, 165, 250, 255), anchor="ra")
                    save_frame(composed)

                # Врезка фото с пресс-конференции при наличии файла media/clips/YYYY-MM-DD.jpg
                clip_img_path = clips_dir / f"{cur.get('date_str')}.jpg"
                if clip_img_path.exists():
                    press_img = Image.open(clip_img_path).convert("RGBA").resize((W, H))
                    for c_f in range(36):
                        fade = math.sin((c_f / 35.0) * math.pi)
                        blended = Image.blend(composed, press_img, alpha=fade * 0.85)
                        save_frame(blended)

            # --- ФАЗА Б: Плавное движение точки по фазовой плоскости и изгиб кривой ---
            if idx < len(nodes) - 1:
                nxt = nodes[idx + 1]
                trans_frames = 28 if (cur.get("is_key") or nxt.get("is_key")) else 14
                bg_tokens = cur.get("tokens") or nxt.get("tokens") or list()

                for step in range(trans_frames):
                    u = smoothstep(step / float(trans_frames))
                    base = render_text_layer(bg_tokens, read_progress=1.0)
                    st = {
                        "node_idx": idx,
                        "alpha_next": u,
                        "x": cur.get("x", 0.0) + (nxt.get("x", 0.0) - cur.get("x", 0.0)) * u,
                        "y": cur.get("y", 0.0) + (nxt.get("y", 0.0) - cur.get("y", 0.0)) * u,
                        "spot": cur.get("spot") + (nxt.get("spot") - cur.get("spot")) * u,
                        "forward": cur.get("forward") + (nxt.get("forward") - cur.get("forward")) * u,
                        "tenors": cur.get("tenors"),
                        "rgbi": cur.get("rgbi", 115.0) + (nxt.get("rgbi", 115.0) - cur.get("rgbi", 115.0)) * u,
                    }
                    holo = render_hologram_charts(st, nodes, bounds, holo_alpha=0.84)
                    composed = Image.alpha_composite(base, holo)

                    d_str = cur.get("date_str") if u < 0.5 else nxt.get("date_str")
                    kr_val = cur.get("key_rate", 0.0) + (nxt.get("key_rate", 0.0) - cur.get("key_rate", 0.0)) * u
                    d_draw = ImageDraw.Draw(composed)
                    d_draw.text((75, 42), f"ДАТА: {d_str}", font=FONT_TITLE, fill=(248, 250, 252, 255))
                    d_draw.text((1845, 48), f"Ключевая ставка: {kr_val:.2f}%", font=FONT_SUB, fill=(96, 165, 250, 255), anchor="ra")
                    save_frame(composed)

        # --- ФИНАЛ: Удержание последней точки + затухание в титр ---
        last = nodes[-1]
        last_base = render_text_layer(last.get("tokens", list()), read_progress=1.0)
        last_st = {
            "node_idx": len(nodes) - 1,
            "alpha_next": 0.0,
            "x": last.get("x", 0.0),
            "y": last.get("y", 0.0),
            "spot": last.get("spot"),
            "forward": last.get("forward"),
            "tenors": last.get("tenors"),
            "rgbi": last.get("rgbi", 115.0),
        }
        last_holo = render_hologram_charts(last_st, nodes, bounds, holo_alpha=0.88)
        final_composed = Image.alpha_composite(last_base, last_holo)
        d_draw = ImageDraw.Draw(final_composed)
        d_draw.text((75, 42), f"ЗАСЕДАНИЕ ЦБ РФ: {last.get('date_str')}", font=FONT_TITLE, fill=(248, 250, 252, 255))
        d_draw.text((1845, 48), f"Ключевая ставка: {last.get('key_rate', 0.0):.2f}%", font=FONT_SUB, fill=(96, 165, 250, 255), anchor="ra")

        for _ in range(45):
            save_frame(final_composed)

        black_screen = Image.new("RGBA", (W, H), (11, 14, 20, 255))
        for t_f in range(110):
            fade_to_black = smoothstep(min(1.0, t_f / 25.0))
            frame_img = Image.blend(final_composed, black_screen, alpha=fade_to_black)
            if t_f > 20:
                text_alpha = int(255 * smoothstep(min(1.0, (t_f - 20) / 25.0)))
                t_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                t_draw = ImageDraw.Draw(t_layer)
                t_draw.text(
                    (W // 2, H // 2),
                    "На рынке всё взаимосвязано.",
                    font=FONT_FINAL,
                    fill=(248, 250, 252, text_alpha),
                    anchor="mm",
                )
                frame_img = Image.alpha_composite(frame_img, t_layer)
            save_frame(frame_img)

        print(f"Сборка {frame_counter} кадров в MP4 через ffmpeg...")
        cmd = (
            "ffmpeg", "-y",
            "-framerate", str(FPS),
            "-i", str(tmp_dir / "frame_%05d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            "-preset", "fast",
            str(output_path),
        )
        subprocess.run(cmd, check=True)
        print(f"Готово! Видео сохранено: {output_path}")
        return output_path

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    out_file = BASE_DIR / "media" / "ofz_cinema_timelapse.mp4"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    render_cinema_video(out_file)



