import datetime as dt
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from django.conf import settings

from ofz_desk.curve_math import fetch_iss_block
from ofz_desk.models import CbrMeetingRelease

W, H = 1920, 1080
FPS = 30

STORY_DATES = [
    "2024-10-25",
    "2025-06-06",
    "2026-12-18",
]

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

FONT_CBR_LOGO = load_font(26, bold=True)
FONT_CBR_CRUMB = load_font(18, bold=False)
FONT_CBR_H1 = load_font(54, bold=True)
FONT_CBR_HUGE = load_font(300, bold=True)
FONT_CBR_FOOTER = load_font(22, bold=False)

FONT_SPEECH = load_font(34, bold=True)
FONT_METHOD_MAIN = load_font(44, bold=True)
FONT_METHOD_SUB = load_font(30, bold=False)

FONT_TITLE = load_font(30, bold=True)
FONT_SUB = load_font(22, bold=False)
FONT_AXIS_BIG = load_font(22, bold=True)
FONT_BADGE_BIG = load_font(24, bold=True)
FONT_SMALL = load_font(18, bold=False)
FONT_FINAL = load_font(56, bold=True)

def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)

def fetch_rgbi_candles(date_from: dt.date, date_to: dt.date) -> list[dict]:
    cache_file = Path(settings.BASE_DIR) / "media" / "rgbi_ohlc_full_cache.json"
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
                "from": date_from.isoformat(),
                "till": date_to.isoformat(),
            },
            paginate=True,
        )
        if rows and all(k in cols for k in ("tradedate", "open", "high", "low", "close")):
            i_d, i_o, i_h, i_l, i_c = (
                cols.index("tradedate"),
                cols.index("open"),
                cols.index("high"),
                cols.index("low"),
                cols.index("close"),
            )
            candles = list()
            for r in rows:
                if r[i_c] is None:
                    continue
                c_val = float(r[i_c])
                o_val = float(r[i_o]) if r[i_o] is not None else c_val
                h_val = float(r[i_h]) if r[i_h] is not None else max(o_val, c_val)
                l_val = float(r[i_l]) if r[i_l] is not None else min(o_val, c_val)
                candles.append({
                    "date": str(r[i_d]),
                    "open": o_val,
                    "high": h_val,
                    "low": l_val,
                    "close": c_val,
                })
            if candles:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(candles), encoding="utf-8")
                return candles
    except Exception:
        pass
    return list()

def build_fallback_candles(releases: list[CbrMeetingRelease]) -> list[dict]:
    candles = list()
    prev_p = 122.0
    for r in releases:
        spot = (r.curve_t0_json or dict()).get("spot", list())
        y_7y = float(spot[min(27, len(spot) - 1)]) / 100.0 if spot else 0.15
        pv = sum((0.095 / 2.0) * math.exp(-y_7y * (k * 0.5)) for k in range(1, 17)) + math.exp(-y_7y * 8.0)
        close_p = round(pv * 100.0, 2)
        candles.append({
            "date": r.meeting_date.isoformat(),
            "open": prev_p,
            "high": max(prev_p, close_p) + 0.5,
            "low": min(prev_p, close_p) - 0.5,
            "close": close_p,
        })
        prev_p = close_p
    return candles

def format_russian_date(d_obj: dt.date) -> str:
    months = (
        "", "января", "февраля", "марта", "апреля", "мая", "июня",
        "июля", "августа", "сентября", "октября", "ноября", "декабря",
    )
    return f"{d_obj.day} {months[d_obj.month]} {d_obj.year} года"

def extract_release_phrases(rel: CbrMeetingRelease) -> list[tuple[str, int]]:
    phrases = list()
    for sig in (rel.matched_signals or list()):
        s = sig.get("sentence", "").strip()
        if s and len(s) <= 135:
            pol = 1 if sig.get("polarity") == "hawkish" else -1
            if not any(s == existing[0] for existing in phrases):
                phrases.append((s, pol))
        if len(phrases) >= 3:
            break
    if not phrases:
        phrases.append(("Банк России принял решение по ключевой ставке.", 1 if rel.rate_delta_bps >= 0 else -1))
    return phrases

def render_cbr_release_banner(rel: CbrMeetingRelease) -> Image.Image:
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    y_grad = np.linspace(42, 74, H)[:, None]
    x_grad = np.linspace(0, 28, W)[None, :]
    g_val = np.clip(y_grad + x_grad, 38, 108).astype(np.uint8)
    arr[:, :, 0] = g_val
    arr[:, :, 1] = np.clip(g_val + 3, 40, 112).astype(np.uint8)
    arr[:, :, 2] = np.clip(g_val + 8, 45, 118).astype(np.uint8)
    arr[:, :, 3] = 255
    bg = Image.fromarray(arr, mode="RGBA")

    draw = ImageDraw.Draw(bg)
    draw.ellipse((85, 42, 133, 90), outline=(255, 255, 255, 255), width=3)
    draw.text((150, 52), "Банк России", font=FONT_CBR_LOGO, fill=(255, 255, 255, 255))
    draw.line((85, 115, W - 85, 115), fill=(255, 255, 255, 65), width=1)
    draw.text((85, 155), "⌂  ·  Новости", font=FONT_CBR_CRUMB, fill=(203, 213, 225, 255))

    kr_str = f"{float(rel.key_rate):.2f}".replace(".", ",")
    draw.text((W - 85, H - 155), kr_str, font=FONT_CBR_HUGE, fill=(255, 255, 255, 195), anchor="rd")

    delta = int(rel.rate_delta_bps)
    if delta > 0:
        title_lines = (
            "Банк России принял решение повысить",
            f"ключевую ставку на {delta} б.п.,",
            f"до {kr_str}% годовых",
        )
    elif delta < 0:
        title_lines = (
            "Банк России принял решение снизить",
            f"ключевую ставку на {abs(delta)} б.п.,",
            f"до {kr_str}% годовых",
        )
    else:
        title_lines = (
            "Банк России принял решение сохранить",
            f"ключевую ставку на уровне {kr_str}%",
            "годовых",
        )

    ty = 235
    for line in title_lines:
        draw.text((85, ty), line, font=FONT_CBR_H1, fill=(255, 255, 255, 255))
        ty += 76

    draw.line((85, H - 130, W - 85, H - 130), fill=(255, 255, 255, 65), width=1)
    draw.text((85, H - 98), format_russian_date(rel.meeting_date), font=FONT_CBR_FOOTER, fill=(241, 245, 249, 255))
    draw.text((540, H - 98), "Пресс-релиз", font=FONT_CBR_FOOTER, fill=(241, 245, 249, 255))
    return bg

def _extract_mp4_frames(d_str: str, num_frames: int, work_dir: Path) -> list[Path]:
    base_dir = Path(settings.BASE_DIR)
    clips_dirs = (
        base_dir / "ofz_desk" / "static" / "ofz_desk" / "clips",
        base_dir / "staticfiles" / "ofz_desk" / "clips",
        base_dir / "media" / "clips",
    )
    mp4_names = (f"nabiullina_{d_str}.mp4", f"{d_str}.mp4", "nabiullina.mp4")

    found_mp4: Path | None = None
    for folder in clips_dirs:
        for fname in mp4_names:
            cand = folder / fname
            if cand.exists():
                found_mp4 = cand
                break
        if found_mp4 is not None:
            break

    if found_mp4 is None:
        return list()

    clip_tmp = work_dir / f"clip_{d_str}"
    clip_tmp.mkdir(parents=True, exist_ok=True)
    vf_filter = f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    cmd = (
        "ffmpeg", "-y",
        "-stream_loop", "-1",
        "-i", str(found_mp4),
        "-vf", vf_filter,
        "-frames:v", str(num_frames),
        str(clip_tmp / "c_%04d.png"),
    )
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return sorted(clip_tmp.glob("c_*.png"))
    except Exception:
        return list()

import textwrap

def render_conference_with_phrases(
    rel: CbrMeetingRelease,
    phrases: list[tuple[str, int]],
    progress: float,
    bg_frame_path: Path | None = None,
) -> Image.Image:
    """
    Чистый киношный кадр пресс-конференции:
    без цветных рамок — крупные субтитры с мягкой тенью сменяют друг друга в нижней трети кадра.
    """
    d_str = rel.meeting_date.isoformat()
    bg: Image.Image | None = None

    if bg_frame_path is not None and bg_frame_path.exists():
        bg = Image.open(bg_frame_path).convert("RGBA")
    else:
        bg = Image.new("RGBA", (W, H), (14, 18, 26, 255))

    # Киношное затемнение нижней трети кадра (градиентная виньетка под титры)
    grad = np.zeros((H, W, 4), dtype=np.uint8)
    alpha_ramp = np.clip(np.linspace(45, 215, H), 45, 215).astype(np.uint8)
    grad[:, :, 0] = 8
    grad[:, :, 1] = 10
    grad[:, :, 2] = 15
    grad[:, :, 3] = alpha_ramp[:, None]
    composed = Image.alpha_composite(bg, Image.fromarray(grad, mode="RGBA"))

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    # Строгий титр в левом верхнем углу без ярких плашек
    draw.text((85, 52), f"ПРЕСС-КОНФЕРЕНЦИЯ БАНКА РОССИИ  ·  {d_str}", font=FONT_SUB, fill=(203, 213, 225, 220))

    # Поочередная смена фраз на одном месте в нижней части экрана
    n_ph = min(len(phrases), 3)
    if n_ph > 0:
        slot_len = 1.0 / n_ph
        idx = min(n_ph - 1, int(progress / slot_len))
        local_u = (progress - idx * slot_len) / slot_len

        # Плавное появление (0..0.22), удержание (0.22..0.78), плавное растворение (0.78..1.0)
        if local_u < 0.22:
            t_alpha = smoothstep(local_u / 0.22)
        elif local_u > 0.78:
            t_alpha = smoothstep((1.0 - local_u) / 0.22)
        else:
            t_alpha = 1.0

        ph_text, pol = phrases[idx]
        wrapped = textwrap.wrap(f"«{ph_text}»", width=54)
        a_txt = int(255 * t_alpha)
        a_shd = int(210 * t_alpha)
        txt_rgb = (255, 110, 110) if pol > 0 else ((74, 222, 128) if pol < 0 else (248, 250, 252))

        base_y = H - 185 - (len(wrapped) - 1) * 26
        for l_i, line_str in enumerate(wrapped):
            ly = base_y + l_i * 52
            # Мягкая темная тень под буквами для 100% читаемости без рамки
            draw.text((W // 2 + 2, ly + 2), line_str, font=FONT_SPEECH, fill=(0, 0, 0, a_shd), anchor="mm")
            draw.text((W // 2, ly), line_str, font=FONT_SPEECH, fill=(*txt_rgb, a_txt), anchor="mm")

    return Image.alpha_composite(composed, layer)

def render_phase_fullscreen(
    all_nodes: list[dict],
    prev_idx: int,
    target_idx: int,
    step_u: float,
    bounds: dict,
    phrases: list[tuple[str, int]],
    phrase_alpha: float,
) -> Image.Image:
    """
    Строгая координатная плоскость в стиле Bloomberg/РБК:
    без кислотных прямоугольников и лишних линий — только чистый крест осей и вектор перехода.
    """
    img = Image.new("RGBA", (W, H), (10, 13, 19, 255))
    draw = ImageDraw.Draw(img)

    draw.text((90, 40), "ИНДЕКС РИТОРИКИ БАНКА РОССИИ  ·  МОДЕЛЬ ЛОГРАНА — МАКДОНАЛЬДА", font=FONT_TITLE, fill=(241, 245, 249, 255))

    px1, py1, px2, py2 = 130, 110, W - 130, H - 85
    draw.rounded_rectangle((px1, py1, px2, py2), radius=12, fill=(15, 20, 30, 255), outline=(42, 54, 74, 255), width=2)

    x_min, x_max = bounds.get("x_min", -0.25), bounds.get("x_max", 0.45)
    y_min, y_max = bounds.get("y_min", -0.25), bounds.get("y_max", 0.35)
    plot_l, plot_r = px1 + 110, px2 - 110
    plot_t, plot_b = py1 + 80, py2 - 80

    def map_px(vx: float) -> float:
        return plot_l + ((vx - x_min) / max(x_max - x_min, 0.1)) * (plot_r - plot_l)

    def map_py(vy: float) -> float:
        return plot_b - ((vy - y_min) / max(y_max - y_min, 0.1)) * (plot_b - plot_t)

    x0_pix, y0_pix = map_px(0.0), map_py(0.0)

    n0 = all_nodes[prev_idx]
    n1 = all_nodes[target_idx]
    cur_x = n0.get("x", 0.0) + (n1.get("x", 0.0) - n0.get("x", 0.0)) * step_u
    cur_y = n0.get("y", 0.0) + (n1.get("y", 0.0) - n0.get("y", 0.0)) * step_u

    # Тонкая координатная сетка
    for gx_v in (-0.2, -0.1, 0.1, 0.2, 0.3, 0.4):
        if x_min < gx_v < x_max:
            gx = map_px(gx_v)
            draw.line((gx, plot_t, gx, plot_b), fill=(30, 41, 59, 180), width=1)
    for gy_v in (-0.2, -0.1, 0.1, 0.2, 0.3):
        if y_min < gy_v < y_max:
            gy = map_py(gy_v)
            draw.line((plot_l, gy, plot_r, gy), fill=(30, 41, 59, 180), width=1)

    # Деликатное полупрозрачное свечение квадрантов (без ярких кирпичей)
    hawk_heat = max(0.0, min(1.0, (cur_x / max(x_max, 0.2)) * 0.65 + (cur_y / max(y_max, 0.2)) * 0.35))
    draw.rectangle((x0_pix, plot_t, plot_r, y0_pix), fill=(239, 68, 68, int(14 + 34 * hawk_heat)))
    draw.rectangle((plot_l, y0_pix, x0_pix, plot_b), fill=(16, 185, 129, 16))

    # Главные оси координат
    draw.line((x0_pix, plot_t, x0_pix, plot_b), fill=(148, 163, 184, 210), width=2)
    draw.line((plot_l, y0_pix, plot_r, y0_pix), fill=(148, 163, 184, 210), width=2)

    # Строгие подписи осей по краям рамки (никогда не пересекаются с точкой)
    draw.text((x0_pix, py1 + 26), "↑  ТЕКУЩЕЕ СОСТОЯНИЕ: ЖЕСТКО (Инфляция / Спрос)", font=FONT_SMALL, fill=(252, 165, 165, 230), anchor="mm")
    draw.text((x0_pix, py2 - 26), "↓  ТЕКУЩЕЕ СОСТОЯНИЕ: МЯГКО (Замедление цен)", font=FONT_SMALL, fill=(110, 231, 183, 230), anchor="mm")
    draw.text((plot_r, y0_pix + 22), "ПРОГНОЗ: ЯСТРЕБ →", font=FONT_SMALL, fill=(252, 165, 165, 230), anchor="ra")
    draw.text((plot_l, y0_pix + 22), "← ПРОГНОЗ: ГОЛУБЬ", font=FONT_SMALL, fill=(110, 231, 183, 230))

    # Только один чистый вектор текущего перехода (n0 -> n1)
    p0 = (map_px(n0.get("x", 0.0)), map_py(n0.get("y", 0.0)))
    p1 = (map_px(cur_x), map_py(cur_y))
    dot_rgb = (239, 68, 68) if cur_x > 0.05 else ((16, 185, 129) if cur_x < -0.05 else (245, 158, 11))

    # Прошлая точка
    draw.ellipse((p0[0] - 6, p0[1] - 6, p0[0] + 6, p0[1] + 6), fill=(148, 163, 184, 220))
    draw.text((p0[0], p0[1] + 18), n0.get("date_str", ""), font=FONT_SMALL, fill=(148, 163, 184, 200), anchor="mm")

    # Вектор и текущая точка
    draw.line((p0, p1), fill=(*dot_rgb, 255), width=5)
    cx, cy = p1
    draw.ellipse((cx - 26, cy - 26, cx + 26, cy + 26), fill=(*dot_rgb, 65))
    draw.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(*dot_rgb, 255), outline=(255, 255, 255, 255), width=3)

    # Умное выравнивание подписи точки (если точка справа — подпись влево от нее)
    lbl_anchor = "ra" if cur_x > 0.15 else ("la" if cur_x < -0.10 else "mm")
    lbl_dx = -18 if cur_x > 0.15 else (18 if cur_x < -0.10 else 0)
    draw.text(
        (cx + lbl_dx, cy - 28),
        f"{n1.get('date_str')}  (Прогноз {cur_x:+.2f} · Состояние {cur_y:+.2f})",
        font=FONT_AXIS_BIG,
        fill=(255, 255, 255, 255),
        anchor=lbl_anchor,
    )

    # Лаконичные цитаты без рамок в левой части экрана
    if phrases and phrase_alpha > 0.05:
        a_p = int(235 * phrase_alpha)
        fy = plot_t + 30
        for ph_text, pol in phrases[:2]:
            col_t = (252, 165, 165, a_p) if pol >= 0 else (110, 231, 183, a_p)
            short_ph = ph_text if len(ph_text) <= 52 else ph_text[:49] + "..."
            draw.text((plot_l + 15, fy), f"«{short_ph}»", font=FONT_SMALL, fill=col_t)
            fy += 36

    return img


def render_methodology_screen(alpha: float) -> Image.Image:
    bg = Image.new("RGBA", (W, H), (8, 10, 15, 255))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    a = int(255 * alpha)

    draw.text((W // 2, H // 2 - 75), "NLP-модель анализа пресс-релизов (методика Лограна — Макдональда)", font=FONT_METHOD_MAIN, fill=(248, 250, 252, a), anchor="mm")
    draw.text((W // 2, H // 2 + 15), "Оценивает сентимент текста в двухмерной плоскости:", font=FONT_METHOD_SUB, fill=(148, 163, 184, a), anchor="mm")
    draw.text((W // 2, H // 2 + 72), "ТЕКУЩЕЕ СОСТОЯНИЕ (Current Stance)   ×   ПРОГНОЗ (Future Outlook)", font=FONT_METHOD_SUB, fill=(96, 165, 250, a), anchor="mm")
    return Image.alpha_composite(bg, layer)


def render_curve_and_candles(
    prev_rel: CbrMeetingRelease,
    cur_rel: CbrMeetingRelease,
    curve_u: float,
    candles_slice: list[dict],
    visible_candles: int,
) -> Image.Image:
    img = Image.new("RGBA", (W, H), (11, 14, 20, 255))
    draw = ImageDraw.Draw(img)

    d_str = cur_rel.meeting_date.isoformat()
    draw.text((75, 36), f"ПОВОРОТ КРИВОЙ ОФЗ И ЦЕНА ОБЛИГАЦИЙ · {d_str}", font=FONT_TITLE, fill=(248, 250, 252, 255))
    draw.text((W - 75, 42), f"Ключевая ставка ЦБ: {float(cur_rel.key_rate):.2f}%", font=FONT_SUB, fill=(96, 165, 250, 255), anchor="ra")

    cx1, cy1, cx2, cy2 = 75, 105, 945, H - 75
    draw.rounded_rectangle((cx1, cy1, cx2, cy2), radius=16, fill=(17, 23, 36, 255), outline=(51, 65, 85, 255), width=2)

    c_prev = prev_rel.curve_t0_json or dict()
    c_cur = cur_rel.curve_t0_json or dict()
    tenors = c_cur.get("tenors", list())
    s_prev = np.array(c_prev.get("spot", c_cur.get("spot", list())), dtype=np.float64)
    s_cur = np.array(c_cur.get("spot", list()), dtype=np.float64)
    f_prev = np.array(c_prev.get("forward", c_cur.get("forward", list())), dtype=np.float64)
    f_cur = np.array(c_cur.get("forward", list()), dtype=np.float64)

    spot = s_prev + (s_cur - s_prev) * curve_u
    fwd = f_prev + (f_cur - f_prev) * curve_u

    idx_10y = min(len(tenors) - 1, int(np.argmin(np.abs(np.array(tenors) - 10.0)))) if tenors else 0
    y_3m = float(spot[0]) if len(spot) > 0 else 15.0
    y_10y = float(spot[idx_10y]) if len(spot) > idx_10y else 16.0
    spread_bp = round((y_10y - y_3m) * 100.0)

    spread_label = f"Спред 10Y−3M: {spread_bp:+d} б.п. ({'Нормальный' if spread_bp >= 0 else 'Инверсия'})"
    spread_col = (110, 231, 183, 255) if spread_bp >= 0 else (252, 165, 165, 255)
    draw.text((cx1 + 28, cy1 + 20), "КРИВАЯ ДОХОДНОСТИ ОФЗ (S(t) и форвард f(t))", font=FONT_AXIS_BIG, fill=(241, 245, 249, 255))
    draw.text((cx1 + 28, cy1 + 52), spread_label, font=FONT_AXIS_BIG, fill=spread_col)

    plot_l, plot_r = cx1 + 88, cx2 - 35
    plot_t, plot_b = cy1 + 100, cy2 - 62

    def map_cx(t_val: float) -> float:
        return plot_l + (t_val / 15.0) * (plot_r - plot_l)

    def map_cy(rate_val: float) -> float:
        return plot_b - ((rate_val - 10.0) / 11.5) * (plot_b - plot_t)

    draw.line((plot_l, plot_t, plot_l, plot_b), fill=(203, 213, 225, 210), width=2)
    draw.line((plot_l, plot_b, plot_r, plot_b), fill=(203, 213, 225, 210), width=2)

    for r_tick in (11, 13, 15, 17, 19, 21):
        gy = map_cy(r_tick)
        draw.line((plot_l, gy, plot_r, gy), fill=(51, 65, 85, 160), width=1)
        draw.text((plot_l - 12, gy - 10), f"{r_tick}%", font=FONT_SMALL, fill=(148, 163, 184, 255), anchor="ra")

    for t_tick in (1, 3, 5, 10, 15):
        gx = map_cx(t_tick)
        draw.text((gx, plot_b + 22), f"{t_tick}Y", font=FONT_AXIS_BIG if t_tick == 10 else FONT_SMALL, fill=(255, 255, 255, 255) if t_tick == 10 else (148, 163, 184, 255), anchor="mm")

    if tenors and len(spot) > 0:
        spot_pts = [(map_cx(t), map_cy(s)) for t, s in zip(tenors, spot)]
        fwd_pts = [(map_cx(t), map_cy(f)) for t, f in zip(tenors, fwd)]
        draw.line(fwd_pts, fill=(245, 158, 11, 230), width=4)
        draw.line(spot_pts, fill=(59, 130, 246, 255), width=7)

        x_10 = map_cx(10.0)
        y_10_pix = map_cy(y_10y)

        for yy in range(int(y_10_pix), int(plot_b), 12):
            draw.line((x_10, yy, x_10, min(int(plot_b), yy + 6)), fill=(250, 204, 21, 235), width=3)
        for xx in range(int(plot_l), int(x_10), 12):
            draw.line((xx, y_10_pix, min(int(x_10), xx + 6), y_10_pix), fill=(250, 204, 21, 235), width=3)

        draw.ellipse((x_10 - 9, y_10_pix - 9, x_10 + 9, y_10_pix + 9), fill=(250, 204, 21, 255), outline=(11, 14, 20, 255), width=2)
        draw.rounded_rectangle((x_10 - 210, y_10_pix - 56, x_10 - 12, y_10_pix - 12), radius=8, fill=(30, 41, 59, 245), outline=(250, 204, 21, 255), width=2)
        draw.text((x_10 - 196, y_10_pix - 46), f"10Y: {y_10y:.2f}%", font=FONT_BADGE_BIG, fill=(254, 240, 138, 255))


    rx1, ry1, rx2, ry2 = 975, 105, W - 75, H - 75
    draw.rounded_rectangle((rx1, ry1, rx2, ry2), radius=16, fill=(17, 23, 36, 255), outline=(51, 65, 85, 255), width=2)

    shown = candles_slice[:max(1, min(len(candles_slice), visible_candles))]
    last_close = shown[-1].get("close", 0.0) if shown else 0.0
    draw.text((rx1 + 28, ry1 + 20), f"ИНДЕКС ГОСОБЛИГАЦИЙ RGBI: {last_close:.2f} п.", font=FONT_AXIS_BIG, fill=(241, 245, 249, 255))
    draw.text((rx1 + 28, ry1 + 52), "Свечной график цены длинных ОФЗ", font=FONT_SMALL, fill=(148, 163, 184, 255))

    if candles_slice:
        lows = [c.get("low", 100.0) for c in candles_slice]
        highs = [c.get("high", 120.0) for c in candles_slice]
        p_min = math.floor(min(lows) - 0.5)
        p_max = math.ceil(max(highs) + 0.5)

        r_l, r_r = rx1 + 88, rx2 - 35
        r_t, r_b = ry1 + 100, ry2 - 62
        draw.line((r_l, r_t, r_l, r_b), fill=(203, 213, 225, 210), width=2)
        draw.line((r_l, r_b, r_r, r_b), fill=(203, 213, 225, 210), width=2)

        def map_ry(price: float) -> float:
            return r_b - ((price - p_min) / max(p_max - p_min, 0.5)) * (r_b - r_t)

        step_p = max(1.0, round((p_max - p_min) / 5.0))
        p_tick = p_min
        while p_tick <= p_max + 1e-6:
            gy = map_ry(p_tick)
            draw.line((r_l, gy, r_r, gy), fill=(51, 65, 85, 160), width=1)
            draw.text((r_l - 12, gy - 10), f"{p_tick:.0f}", font=FONT_SMALL, fill=(148, 163, 184, 255), anchor="ra")
            p_tick += step_p

        slot_w = (r_r - r_l) / max(len(candles_slice), 1)
        body_w = max(5.0, slot_w * 0.62)

        for idx_c, c in enumerate(shown):
            cx_c = r_l + (idx_c + 0.5) * slot_w
            y_o = map_ry(c.get("open", 0.0))
            y_c = map_ry(c.get("close", 0.0))
            y_h = map_ry(c.get("high", 0.0))
            y_l = map_ry(c.get("low", 0.0))

            is_up = c.get("close", 0.0) >= c.get("open", 0.0)
            c_rgb = (16, 185, 129, 255) if is_up else (239, 68, 68, 255)
            draw.line((cx_c, y_h, cx_c, y_l), fill=c_rgb, width=2)
            top_b, bot_b = min(y_o, y_c), max(y_o, y_c)
            if bot_b - top_b < 2.0:
                bot_b = top_b + 2.0
            draw.rectangle((cx_c - body_w / 2.0, top_b, cx_c + body_w / 2.0, bot_b), fill=c_rgb)

    return img

def render_cinema_video(output_path: Path | None = None) -> Path:
    if output_path is None:
        output_path = Path(settings.BASE_DIR) / "media" / "ofz_cinema_timelapse.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    releases = list(CbrMeetingRelease.objects.exclude(curve_t0_json=dict()).order_by("meeting_date"))
    if len(releases) < 2:
        raise RuntimeError("Недостаточно данных в CbrMeetingRelease.")

    all_nodes = [
        {
            "date_str": r.meeting_date.isoformat(),
            "x": float(r.future_outlook_score),
            "y": float(r.current_stance_score),
        }
        for r in releases
    ]
    all_x = [n.get("x", 0.0) for n in all_nodes]
    all_y = [n.get("y", 0.0) for n in all_nodes]
    bounds = {
        "x_min": min(-0.25, min(all_x) - 0.06),
        "x_max": max(0.45, max(all_x) + 0.06),
        "y_min": min(-0.25, min(all_y) - 0.06),
        "y_max": max(0.35, max(all_y) + 0.06),
    }

    first_rel = next(iter(releases))
    all_candles = fetch_rgbi_candles(first_rel.meeting_date - dt.timedelta(days=30), releases[-1].meeting_date + dt.timedelta(days=5))
    if not all_candles:
        all_candles = build_fallback_candles(releases)

    date_to_idx = {r.meeting_date.isoformat(): i for i, r in enumerate(releases)}
    act_indices = [date_to_idx[d] for d in STORY_DATES if d in date_to_idx]
    if not act_indices:
        act_indices = [len(releases) - 1]

    tmp_base = Path(settings.BASE_DIR) / "media" / "tmp_render"
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ofz_cinema_", dir=tmp_base))
    frame_counter = 0

    def save_frame(im: Image.Image):
        nonlocal frame_counter
        im.convert("RGB").save(tmp_dir / f"frame_{frame_counter:05d}.jpg", quality=92)
        frame_counter += 1

    try:
        for f in range(105):
            a_in = smoothstep(min(1.0, f / 18.0))
            a_out = smoothstep(min(1.0, (104 - f) / 18.0))
            save_frame(render_methodology_screen(min(a_in, a_out)))

        for act_num, r_idx in enumerate(act_indices):
            cur_rel = releases[r_idx]
            prev_rel = releases[max(0, r_idx - 1)]
            phrases = extract_release_phrases(cur_rel)

            banner = render_cbr_release_banner(cur_rel)
            for _ in range(70):
                save_frame(banner)

            conf_frames_count = 105
            live_frames = _extract_mp4_frames(cur_rel.meeting_date.isoformat(), conf_frames_count, tmp_dir)
            for f in range(conf_frames_count):
                prog = f / float(conf_frames_count - 1)
                bg_f = live_frames[f] if f < len(live_frames) else None
                conf_im = render_conference_with_phrases(cur_rel, phrases, prog, bg_frame_path=bg_f)
                if f < 12:
                    conf_im = Image.blend(banner, conf_im, alpha=smoothstep(f / 11.0))
                save_frame(conf_im)
            prev_node_idx = max(0, r_idx - 1)
            for f in range(135):
                if f < 25:
                    u = 0.0
                    ph_a = 0.0
                elif f < 105:
                    u = smoothstep((f - 25) / 80.0)
                    ph_a = smoothstep(min(1.0, (f - 25) / 18.0))
                else:
                    u = 1.0
                    ph_a = max(0.0, 1.0 - (f - 105) / 25.0)
                save_frame(render_phase_fullscreen(all_nodes, prev_node_idx, r_idx, u, bounds, phrases, ph_a))

            d_cur_str = cur_rel.meeting_date.isoformat()
            d_start_str = (cur_rel.meeting_date - dt.timedelta(days=55)).isoformat()
            slice_candles = [c for c in all_candles if d_start_str <= c.get("date", "") <= d_cur_str]
            if not slice_candles:
                slice_candles = all_candles[-30:]

            n_c = len(slice_candles)
            for f in range(135):
                c_u = smoothstep(min(1.0, f / 65.0))
                vis_c = max(1, int(round(1 + (n_c - 1) * min(1.0, f / 105.0))))
                save_frame(render_curve_and_candles(prev_rel, cur_rel, c_u, slice_candles, vis_c))

        last_rel = releases[act_indices[-1]]
        end_screen = render_curve_and_candles(releases[max(0, act_indices[-1] - 1)], last_rel, 1.0, all_candles[-30:], 30)
        black_bg = Image.new("RGBA", (W, H), (8, 10, 15, 255))
        for f in range(105):
            fade_b = smoothstep(min(1.0, f / 22.0))
            im_f = Image.blend(end_screen, black_bg, alpha=fade_b)
            if f > 20:
                t_a = int(255 * smoothstep(min(1.0, (f - 20) / 22.0)))
                t_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                t_draw = ImageDraw.Draw(t_layer)
                t_draw.text((W // 2, H // 2), "На рынке всё взаимосвязано.", font=FONT_FINAL, fill=(248, 250, 252, t_a), anchor="mm")
                im_f = Image.alpha_composite(im_f, t_layer)
            save_frame(im_f)

        cmd = (
            "ffmpeg", "-y",
            "-framerate", str(FPS),
            "-i", str(tmp_dir / "frame_%05d.jpg"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            "-preset", "fast",
            str(output_path),
        )
        subprocess.run(cmd, check=True)
        return output_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


