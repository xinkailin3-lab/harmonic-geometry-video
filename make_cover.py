"""Generates a clean, high-CTR 16:9 Bilibili cover (1920x1080) directly from
the pure GPU visual frame (without video subtitles/HUD) plus poster typography.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from overlay_renderer import load_font, draw_spaced_text, FONT_SERIF, FONT_SANS
from render_video import VideoRenderer
from timeline import WIDTH, HEIGHT, FPS


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    feat_path = os.path.join(out_dir, "audio_features.npz")
    cover_path = os.path.join(out_dir, "B站封面_当数学开始唱歌_16x9.png")

    renderer = VideoRenderer(feat_path)
    # Render pure Act 4 climax frame (t = 78.6s) with blank overlay so cover has zero HUD clutter
    blank = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    renderer.overlay_tex.write(blank.tobytes())
    # Temporarily bypass overlay updates
    orig_render_ov = renderer.overlay_renderer.render_frame
    renderer.overlay_renderer.render_frame = lambda _t: (blank, False)

    frame_idx = int(round(78.6 * FPS))
    rgb = renderer.render_frame_rgb(frame_idx)
    renderer.overlay_renderer.render_frame = orig_render_ov
    renderer.close()

    base = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb).convert("RGBA")

    # Subtle bottom-left / bottom cinematic dark vignette gradient for mobile thumbnail readability
    grad = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    g_arr = np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)
    y_norm = np.linspace(0.0, 1.0, HEIGHT)[:, None]
    # Darken lower 34% smoothly so poster text pops even at tiny Bilibili mobile card size
    alpha_mask = np.clip((y_norm - 0.56) / 0.44, 0.0, 1.0) ** 1.45 * 205.0
    g_arr[:, :, 0] = 4
    g_arr[:, :, 1] = 8
    g_arr[:, :, 2] = 18
    g_arr[:, :, 3] = alpha_mask.astype(np.uint8)
    grad = Image.fromarray(g_arr, mode="RGBA")
    base = Image.alpha_composite(base, grad)

    shadow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    fg = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d_sh = ImageDraw.Draw(shadow)
    d_fg = ImageDraw.Draw(fg)

    f_main = load_font(FONT_SERIF, 134, 520)
    f_sub = load_font(FONT_SANS, 38, 420)
    f_badge = load_font(FONT_SANS, 24, 450)

    # Main poster title (bold & crisp for Bilibili feed thumbnail)
    title_y = 755
    sub_y = 928
    draw_spaced_text(d_sh, (WIDTH * 0.5, title_y + 4), "当数学开始唱歌", f_main, (2, 5, 14, 245), 18.0, "mt")
    draw_spaced_text(d_sh, (WIDTH * 0.5, sub_y + 2), "纯代码渲染 · 听见声音的几何形状", f_sub, (2, 5, 14, 235), 8.0, "mt")
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))

    draw_spaced_text(d_fg, (WIDTH * 0.5, title_y), "当数学开始唱歌", f_main, (252, 244, 224, 255), 18.0, "mt")
    draw_spaced_text(d_fg, (WIDTH * 0.5, sub_y), "纯代码渲染 · 听见声音的几何形状", f_sub, (242, 210, 142, 248), 8.0, "mt")

    # Minimal top-right headphone & 60fps pill badge (generous horizontal padding)
    bx1, by1, bx2, by2 = WIDTH - 492, 50, WIDTH - 54, 110
    d_fg.rounded_rectangle([bx1, by1, bx2, by2], radius=30, fill=(8, 14, 28, 185), outline=(232, 202, 142, 175), width=2)
    draw_spaced_text(d_fg, ((bx1 + bx2) * 0.5, by1 + 15), "1080P 60FPS · 建议佩戴耳机", f_badge, (244, 238, 222, 244), 2.0, "mt")

    final = Image.alpha_composite(Image.alpha_composite(base, shadow), fg).convert("RGB")
    final.save(cover_path, quality=96)
    print(f"Saved Bilibili cover: {cover_path}")


if __name__ == "__main__":
    main()
