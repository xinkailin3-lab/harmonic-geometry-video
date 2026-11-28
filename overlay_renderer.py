"""High-craft cinematic typography, subtitle, and scientific HUD overlay renderer.

Uses state-key caching so static frames reuse the already-rendered RGBA buffer
at near-zero CPU cost, while fade transitions render silky smooth at 60 fps.
"""

from typing import Dict, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from timeline import (
    WIDTH,
    HEIGHT,
    HARMONIC_ONSETS,
    LISSAJOUS_STAGES,
    CHLADNI_STAGES,
    SUBTITLES,
)

FONT_SERIF = "C:/Windows/Fonts/NotoSerifSC-VF.ttf"
FONT_SANS = "C:/Windows/Fonts/NotoSansSC-VF.ttf"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def load_font(path: str, size: int, weight: Optional[int] = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(path, size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def measure_spaced_text(font: ImageFont.FreeTypeFont, text: str, spacing: float = 0.0) -> Tuple[float, float]:
    if not text:
        return 0.0, 0.0
    total_w = 0.0
    max_h = 0.0
    for i, ch in enumerate(text):
        bbox = font.getbbox(ch)
        adv = font.getlength(ch)
        total_w += adv + (spacing if i < len(text) - 1 else 0.0)
        max_h = max(max_h, bbox[3] - bbox[1])
    return total_w, max_h


def draw_spaced_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int],
    spacing: float = 0.0,
    anchor: str = "lt",
):
    if not text or fill[3] <= 0:
        return
    w, _ = measure_spaced_text(font, text, spacing)
    x, y = xy
    if anchor.startswith("m"):
        x -= w * 0.5
    elif anchor.startswith("r"):
        x -= w
    cur_x = x
    for ch in text:
        draw.text((cur_x, y), ch, font=font, fill=fill)
        cur_x += font.getlength(ch) + spacing


class OverlayRenderer:
    """Produces 1920x1080 RGBA numpy buffers for HUD + subtitles with smart state caching."""

    def __init__(self):
        self.fonts = {
            "title_cn": load_font(FONT_SERIF, 84, 340),
            "title_en": load_font(FONT_SANS, 21, 300),
            "subtitle": load_font(FONT_SERIF, 38, 420),
            "ending_cn": load_font(FONT_SERIF, 54, 360),
            "credits_cn": load_font(FONT_SERIF, 30, 360),
            "credits_en": load_font(FONT_SANS, 18, 300),
            "chapter_en": load_font(FONT_SANS, 16, 420),
            "chapter_cn": load_font(FONT_SERIF, 24, 380),
            "ratio_big": load_font(FONT_SANS, 108, 220),
            "stage_cn": load_font(FONT_SERIF, 34, 400),
            "stage_en": load_font(FONT_SANS, 17, 360),
            "mono_md": load_font(FONT_MONO, 21),
            "mono_sm": load_font(FONT_MONO, 16),
            "mode_big": load_font(FONT_SANS, 44, 280),
        }
        self._subtitle_cache: Dict[int, np.ndarray] = {}
        self._last_state_key = None
        self._last_rgba = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
        self._prerender_static_subtitles()

    def _prerender_static_subtitles(self):
        for idx, cue in enumerate(SUBTITLES):
            img = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            shadow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            d_sh = ImageDraw.Draw(shadow)
            d_fg = ImageDraw.Draw(img)

            if cue.style == "title":
                y1 = 216
                y2 = 344
                draw_spaced_text(d_sh, (WIDTH * 0.5, y1), cue.line1, self.fonts["title_cn"], (4, 8, 18, 225), 16.0, "mt")
                draw_spaced_text(d_sh, (WIDTH * 0.5, y2), cue.line2, self.fonts["title_en"], (4, 8, 18, 200), 11.0, "mt")
                shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))

                line_y = 322
                for x in range(WIDTH // 2 - 220, WIDTH // 2 + 220):
                    dist = abs(x - WIDTH // 2) / 220.0
                    a = int(175 * (1.0 - dist * dist))
                    d_fg.point((x, line_y), fill=(236, 208, 148, a))

                draw_spaced_text(d_fg, (WIDTH * 0.5, y1), cue.line1, self.fonts["title_cn"], (250, 247, 238, 255), 16.0, "mt")
                draw_spaced_text(d_fg, (WIDTH * 0.5, y2), cue.line2, self.fonts["title_en"], (228, 202, 148, 235), 11.0, "mt")

            elif cue.style == "subtitle":
                y = 946
                draw_spaced_text(d_sh, (WIDTH * 0.5, y + 2), cue.line1, self.fonts["subtitle"], (3, 6, 14, 245), 3.5, "mt")
                shadow = shadow.filter(ImageFilter.GaussianBlur(radius=10))
                draw_spaced_text(d_fg, (WIDTH * 0.5, y), cue.line1, self.fonts["subtitle"], (246, 248, 254, 248), 3.5, "mt")

            elif cue.style == "ending":
                y1 = 388
                y2 = 478
                draw_spaced_text(d_sh, (WIDTH * 0.5, y1), cue.line1, self.fonts["ending_cn"], (4, 8, 18, 230), 10.0, "mt")
                draw_spaced_text(d_sh, (WIDTH * 0.5, y2), cue.line2, self.fonts["ending_cn"], (4, 8, 18, 230), 10.0, "mt")
                shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))

                draw_spaced_text(d_fg, (WIDTH * 0.5, y1), cue.line1, self.fonts["ending_cn"], (250, 246, 236, 252), 10.0, "mt")
                draw_spaced_text(d_fg, (WIDTH * 0.5, y2), cue.line2, self.fonts["ending_cn"], (238, 214, 162, 248), 10.0, "mt")

            elif cue.style == "credits":
                y1 = 480
                y2 = 540
                draw_spaced_text(d_sh, (WIDTH * 0.5, y1), cue.line1, self.fonts["credits_cn"], (4, 8, 18, 210), 6.0, "mt")
                shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))
                draw_spaced_text(d_fg, (WIDTH * 0.5, y1), cue.line1, self.fonts["credits_cn"], (238, 236, 228, 240), 6.0, "mt")
                draw_spaced_text(d_fg, (WIDTH * 0.5, y2), cue.line2, self.fonts["credits_en"], (170, 188, 210, 200), 3.0, "mt")

            combined = Image.alpha_composite(shadow, img)
            self._subtitle_cache[idx] = np.asarray(combined, dtype=np.uint8)

    def _draw_chapter_tag(self, draw: ImageDraw.ImageDraw, en: str, cn: str, alpha: float):
        if alpha <= 0.01:
            return
        a_en = int(180 * alpha)
        a_cn = int(222 * alpha)
        a_line = int(155 * alpha)
        x0, y0 = 76, 58
        draw.rectangle([x0, y0 + 3, x0 + 2, y0 + 52], fill=(228, 200, 142, a_line))
        draw_spaced_text(draw, (x0 + 16, y0), en, self.fonts["chapter_en"], (166, 210, 226, a_en), 3.5, "lt")
        draw_spaced_text(draw, (x0 + 16, y0 + 24), cn, self.fonts["chapter_cn"], (244, 246, 250, a_cn), 3.0, "lt")

    def _compute_state(self, t: float):
        # Quantize alphas to 1/60 steps so steady periods return exact same cache key
        q = lambda v: int(round(max(0.0, min(1.0, v)) * 60))

        hud_state = None
        if t < 18.2:
            a1 = q(smoothstep(0.6, 1.8, t) * (1.0 - smoothstep(17.2, 18.2, t)))
            h_actives = tuple(q(smoothstep(onset_s, onset_s + 0.35, t)) for onset_s, _, _ in HARMONIC_ONSETS)
            hud_state = ("act1", a1, h_actives)
        elif 18.0 <= t < 44.2:
            a2 = q(smoothstep(18.3, 19.3, t) * (1.0 - smoothstep(43.4, 44.2, t)))
            st_idx = len(LISSAJOUS_STAGES) - 1
            for i, s in enumerate(LISSAJOUS_STAGES):
                if s.start <= t < s.end:
                    st_idx = i
                    break
            st = LISSAJOUS_STAGES[st_idx]
            sa = q(smoothstep(st.start, st.start + 0.35, t) * (1.0 - smoothstep(st.end - 0.25, st.end, t)))
            hud_state = ("act2", a2, st_idx, sa)
        elif 44.0 <= t < 68.2:
            a3 = q(smoothstep(44.5, 45.5, t) * (1.0 - smoothstep(67.3, 68.2, t)))
            st_idx = len(CHLADNI_STAGES) - 1
            for i, s in enumerate(CHLADNI_STAGES):
                if s.start <= t < s.end:
                    st_idx = i
                    break
            st = CHLADNI_STAGES[st_idx]
            sa = q(smoothstep(st.start, st.start + 0.3, t) * (1.0 - smoothstep(st.end - 0.2, st.end, t)))
            hud_state = ("act3", a3, st_idx, sa)
        elif 68.0 <= t < 84.5:
            a4 = q(smoothstep(68.5, 69.8, t) * (1.0 - smoothstep(83.2, 84.5, t)))
            hud_state = ("act4", a4)
        else:
            hud_state = ("none",)

        active_subs = []
        for idx, cue in enumerate(SUBTITLES):
            if cue.start <= t <= cue.end:
                fade_in = 0.55 if cue.style in ("title", "ending") else 0.35
                fade_out = 0.65 if cue.style in ("title", "ending") else 0.35
                a = q(smoothstep(cue.start, cue.start + fade_in, t) * (1.0 - smoothstep(cue.end - fade_out, cue.end, t)))
                if a > 0:
                    active_subs.append((idx, a))

        return (hud_state, tuple(active_subs))

    def render_frame(self, t: float) -> Tuple[np.ndarray, bool]:
        """Return (rgba_array, changed_bool). Reuses cached RGBA if visual state is unchanged."""
        state = self._compute_state(t)
        if state == self._last_state_key:
            return self._last_rgba, False

        self._last_state_key = state
        hud_state, active_subs = state

        canvas = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)

        kind = hud_state[0]
        if kind == "act1":
            _, a1_q, h_actives = hud_state
            act1_alpha = a1_q / 60.0
            self._draw_chapter_tag(draw, "ACT I · HARMONIC SERIES", "泛音列与驻波", act1_alpha)
            if act1_alpha > 0.02:
                rx, ry = WIDTH - 76, 60
                draw_spaced_text(
                    draw, (rx, ry), "FUNDAMENTAL  A3 = 220.00 Hz",
                    self.fonts["mono_sm"], (170, 204, 222, int(175 * act1_alpha)), 1.5, "rt"
                )
                bar_y = ry + 32
                for idx, (_, n_h, _) in enumerate(HARMONIC_ONSETS):
                    active = h_actives[idx] / 60.0
                    bx = rx - (5 - idx) * 62
                    col = (
                        int(120 + 132 * active),
                        int(148 + 74 * active),
                        int(168 - 10 * active),
                        int((72 + 178 * active) * act1_alpha),
                    )
                    draw_spaced_text(draw, (bx, bar_y), f"{n_h}f", self.fonts["mono_sm"], col, 0.5, "rt")
                    dot_r = 3 if active > 0.5 else 2
                    draw.ellipse([bx - 12 - dot_r, bar_y + 24 - dot_r, bx - 12 + dot_r, bar_y + 24 + dot_r], fill=col)

        elif kind == "act2":
            _, a2_q, st_idx, sa_q = hud_state
            act2_alpha = a2_q / 60.0
            hud_a = act2_alpha * (sa_q / 60.0)
            self._draw_chapter_tag(draw, "ACT II · LISSAJOUS INTERFERENCE", "协和的几何密码", act2_alpha)
            if hud_a > 0.02:
                st = LISSAJOUS_STAGES[st_idx]
                x_col, y_top = 1245, 314
                if st.dissonance > 0.5:
                    accent, sub_col = (255, 92, 108), (255, 170, 152)
                elif st.color_mode >= 3.5:
                    accent, sub_col = (252, 224, 152), (146, 232, 238)
                elif st.color_mode >= 1.5:
                    accent, sub_col = (246, 194, 156), (232, 212, 192)
                elif st.color_mode >= 0.8:
                    accent, sub_col = (244, 210, 134), (212, 226, 238)
                else:
                    accent, sub_col = (138, 228, 238), (198, 220, 238)

                draw_spaced_text(
                    draw, (x_col, y_top - 34), "FREQUENCY RATIO  f₂ : f₁",
                    self.fonts["mono_sm"], (152, 180, 200, int(178 * hud_a)), 2.0, "lt"
                )
                draw_spaced_text(
                    draw, (x_col - 4, y_top), st.ratio_label,
                    self.fonts["ratio_big"], (*accent, int(250 * hud_a)), 2.0, "lt"
                )
                sep_y = y_top + 132
                draw.rectangle([x_col, sep_y, x_col + 440, sep_y + 1], fill=(*accent, int(120 * hud_a)))
                draw_spaced_text(
                    draw, (x_col, sep_y + 22), st.cn_name,
                    self.fonts["stage_cn"], (248, 248, 252, int(245 * hud_a)), 4.0, "lt"
                )
                draw_spaced_text(
                    draw, (x_col, sep_y + 72), st.en_name,
                    self.fonts["stage_en"], (*sub_col, int(210 * hud_a)), 4.5, "lt"
                )
                freq_y = sep_y + 124
                draw_spaced_text(
                    draw, (x_col, freq_y), f"f₁ = {st.f1:6.2f} Hz    f₂ = {st.f2:6.2f} Hz",
                    self.fonts["mono_md"], (192, 210, 228, int(215 * hud_a)), 0.5, "lt"
                )
                bar_y = freq_y + 46
                draw_spaced_text(
                    draw, (x_col, bar_y), "HARMONIC STABILITY",
                    self.fonts["mono_sm"], (148, 172, 192, int(170 * hud_a)), 2.0, "lt"
                )
                track_y, track_w = bar_y + 26, 360
                draw.rectangle([x_col, track_y, x_col + track_w, track_y + 4], fill=(255, 255, 255, int(40 * hud_a)))
                stability = 0.14 if st.dissonance > 0.5 else (0.98 if st.color_mode >= 3.5 else 0.88)
                draw.rectangle([x_col, track_y, x_col + int(track_w * stability), track_y + 4], fill=(*accent, int(230 * hud_a)))

        elif kind == "act3":
            _, a3_q, st_idx, sa_q = hud_state
            act3_alpha = a3_q / 60.0
            st_a = act3_alpha * (sa_q / 60.0)
            self._draw_chapter_tag(draw, "ACT III · CHLADNI EIGENMODES", "克拉尼共振沙盘", act3_alpha)
            if st_a > 0.02:
                st = CHLADNI_STAGES[st_idx]
                rx, ry = WIDTH - 76, 58
                draw_spaced_text(
                    draw, (rx, ry), st.mode_label,
                    self.fonts["mode_big"], (248, 220, 152, int(244 * st_a)), 1.5, "rt"
                )
                sign_ch = "-" if st.sign < 0 else "+"
                eq = f"cos({int(st.n)}πx)cos({int(st.m)}πy) {sign_ch} cos({int(st.m)}πx)cos({int(st.n)}πy) = 0"
                draw_spaced_text(
                    draw, (rx, ry + 58), eq,
                    self.fonts["mono_sm"], (178, 206, 226, int(190 * st_a)), 0.5, "rt"
                )
                draw_spaced_text(
                    draw, (rx, ry + 84), f"CHORD  {st.chord_label}  ·  {st.freq_label}",
                    self.fonts["mono_sm"], (222, 200, 154, int(195 * st_a)), 1.5, "rt"
                )

        elif kind == "act4":
            _, a4_q = hud_state
            self._draw_chapter_tag(draw, "ACT IV · COSMIC RESONANCE", "万物共振", a4_q / 60.0)

        out_arr = np.asarray(canvas, dtype=np.uint8)

        # Fast numpy alpha compositing for active subtitles
        if active_subs:
            out_f = out_arr.astype(np.float32)
            for idx, a_q in active_subs:
                sub = self._subtitle_cache[idx].astype(np.float32)
                scale = a_q / 60.0
                src_a = (sub[:, :, 3:4] * (scale / 255.0))
                dst_a = out_f[:, :, 3:4] / 255.0
                inv_src = 1.0 - src_a
                new_a = src_a + dst_a * inv_src
                safe_a = np.maximum(new_a, 1e-6)
                out_f[:, :, :3] = (sub[:, :, :3] * src_a + out_f[:, :, :3] * dst_a * inv_src) / safe_a
                out_f[:, :, 3:4] = new_a * 255.0
            out_arr = np.clip(out_f, 0.0, 255.0).astype(np.uint8)

        self._last_rgba = out_arr
        return out_arr, True
