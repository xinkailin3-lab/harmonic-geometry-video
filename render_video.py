"""GPU-accelerated procedural renderer for 'The Geometry of Harmony' (当数学开始唱歌).

Architecture:
  1. ModernGL 3.3 Core standalone offscreen pipeline (1920x1080 HDR RGBA16F)
  2. Pass 1: Atmospheric cosmic background + live GLSL Chladni standing-wave field
  3. Pass 2: Analytical Gaussian anti-aliased HDR ribbon renderer (single draw call/frame)
             for harmonic strings, Fourier epicycles, 3D layered Lissajous orbits,
             radial FFT spectrum halo, and climax harmonic rose mandala
  4. Pass 3: Physically simulated 22,000-grain Chladni sand particles + bokeh stardust
  5. Pass 4: Dual-pass separable Gaussian optical bloom at quarter resolution
  6. Pass 5: ACES filmic tone mapping, chromatic aberration, subtle vignette,
             crisp un-bloomed typography/HUD compositing, and bottom progress hairline
  7. Streams raw RGB24 frames directly to FFmpeg (libx264 CRF 16 + AAC 320k).
"""

import argparse
import math
import os
import subprocess
import time
from typing import List, Tuple

import imageio_ffmpeg
import moderngl
import numpy as np
from PIL import Image

from overlay_renderer import OverlayRenderer
from timeline import (
    WIDTH,
    HEIGHT,
    FPS,
    DURATION,
    TOTAL_FRAMES,
    HARMONIC_ONSETS,
    LISSAJOUS_STAGES,
    CHLADNI_STAGES,
)

ASPECT = WIDTH / HEIGHT


# =============================================================================
# GLSL 330 CORE SHADERS
# =============================================================================

FULLSCREEN_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BG_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform float u_time;
uniform float u_aspect;
uniform float u_bass;
uniform float u_mid;
uniform float u_beat;
uniform float u_dissonance;
uniform float u_chladni_alpha;
uniform vec3  u_chladni_nm_s;   // (n, m, sign)
uniform float u_climax_alpha;
uniform float u_resolve_flash;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; i++) {
        v += a * noise(p);
        p = rot * p * 2.02;
        a *= 0.5;
    }
    return v;
}

float chladni_val(vec2 p, float n, float m, float s) {
    const float PI = 3.14159265359;
    return cos(n * PI * p.x) * cos(m * PI * p.y) + s * cos(m * PI * p.x) * cos(n * PI * p.y);
}

void main() {
    vec2 p = (v_uv - 0.5) * 2.0;
    p.x *= u_aspect;
    float r = length(p);

    // Deep midnight cinematic cosmos base
    vec3 col_edge = vec3(0.012, 0.017, 0.036);
    vec3 col_mid  = vec3(0.028, 0.044, 0.088);
    vec3 col = mix(col_mid, col_edge, smoothstep(0.0, 1.85, r));

    // Subtle atmospheric nebula clouds
    vec2 np = p * 1.15 + vec2(u_time * 0.018, -u_time * 0.012);
    float neb = fbm(np);
    float neb2 = fbm(np * 1.9 - vec2(u_time * 0.025, u_time * 0.015));
    vec3 neb_tint = mix(vec3(0.05, 0.14, 0.24), vec3(0.18, 0.12, 0.22), neb2);
    // Shift nebula warm crimson during Act 2 Tritone tension
    neb_tint = mix(neb_tint, vec3(0.26, 0.04, 0.07), u_dissonance * 0.85);
    // Warm golden richness during Act 4 climax
    neb_tint = mix(neb_tint, vec3(0.18, 0.15, 0.28), u_climax_alpha * 0.55);
    col += neb_tint * pow(neb, 2.2) * (0.34 + 0.18 * u_bass);

    // Subtle polar reference grid during Act 2 / Act 4
    float radial_rings = smoothstep(0.985, 1.0, cos(r * 18.0));
    col += vec3(0.08, 0.14, 0.22) * radial_rings * 0.06 * (1.0 - smoothstep(0.2, 1.6, r));

    // Cathartic golden shockwave ring on Act 2 resolution (t ~ 39.5s)
    if (u_resolve_flash > 0.001) {
        vec2 rp = p - vec2(-0.45, 0.03);
        float rr = length(rp);
        float wave_r = (1.0 - u_resolve_flash) * 1.65;
        float ring = exp(-pow((rr - wave_r) * 18.0, 2.0)) * u_resolve_flash;
        col += vec3(0.95, 0.78, 0.42) * ring * 0.55;
        col += vec3(0.35, 0.68, 0.80) * exp(-rr * 2.2) * u_resolve_flash * 0.35;
    }

    // Act 3: Chladni acoustic resonance copper/obsidian plate
    if (u_chladni_alpha > 0.001) {
        vec2 plate_c = vec2(0.0, 0.03);
        float half_sz = 0.69;
        vec2 q = (p - plate_c) / half_sz; // in [-1, 1] inside plate
        vec2 aq = abs(q);
        float box_d = max(aq.x, aq.y);

        // Rounded plate mask
        float corner = length(max(aq - vec2(0.96), 0.0)) - 0.04;
        float plate_mask = 1.0 - smoothstep(-0.006, 0.006, max(box_d - 1.0, corner));

        // Plate subtle dark metallic base
        vec3 plate_bg = vec3(0.018, 0.026, 0.048) * (1.0 - 0.25 * dot(q, q));
        float z = chladni_val(q, u_chladni_nm_s.x, u_chladni_nm_s.y, u_chladni_nm_s.z);
        float az = abs(z);

        // Standing-wave antinode acoustic pressure shimmer (indigo/cyan)
        float antinode = smoothstep(0.15, 1.35, az);
        float ripple = 0.5 + 0.5 * sin(az * 9.0 - u_time * 3.8);
        vec3 pressure_col = vec3(0.08, 0.24, 0.42) * antinode * (0.24 + 0.16 * ripple + 0.18 * u_beat);

        // Soft warm golden nodal line glow underneath physical sand particles
        float nodal = exp(-az * az * 52.0);
        vec3 nodal_col = vec3(0.85, 0.66, 0.32) * nodal * (0.38 + 0.22 * u_mid);

        vec3 plate_final = plate_bg + pressure_col + nodal_col;
        col = mix(col, plate_final, plate_mask * u_chladni_alpha * 0.92);

        // Ultra-fine engraved plate border + subtle outer glow
        float edge_line = exp(-pow((box_d - 1.0) * 160.0, 2.0)) * step(corner, 0.02);
        float outer_glow = exp(-max(box_d - 1.0, 0.0) * 14.0) * (1.0 - plate_mask);
        col += vec3(0.75, 0.66, 0.48) * edge_line * 0.38 * u_chladni_alpha;
        col += vec3(0.14, 0.26, 0.42) * outer_glow * 0.22 * u_chladni_alpha;
    }

    // Act 4: Cosmic rotating Chladni cathedral watermark in deep background
    if (u_climax_alpha > 0.001) {
        float ang = u_time * 0.05;
        mat2 rot = mat2(cos(ang), -sin(ang), sin(ang), cos(ang));
        vec2 cp = rot * p * (0.56 - 0.025 * u_beat);
        float z4 = chladni_val(cp, 4.0, 7.0, 1.0);
        float nodal4 = exp(-z4 * z4 * 22.0);
        float mask4 = exp(-r * r * 0.65);
        vec3 wm = mix(vec3(0.14, 0.44, 0.68), vec3(0.86, 0.64, 0.30), 0.5 + 0.5 * sin(u_time * 0.4 + r * 2.0));
        col += wm * nodal4 * mask4 * (0.105 + 0.09 * u_bass) * u_climax_alpha;
    }

    fragColor = vec4(col, 1.0);
}
"""

RIBBON_VERT = """
#version 330 core
in vec2 in_pos;     // world coords (x in [-aspect, aspect], y in [-1, 1])
in float in_u;      // -1.0 .. +1.0 across ribbon width
in vec3 in_color;
in float in_alpha;

uniform float u_aspect;

out float v_u;
out vec3 v_color;
out float v_alpha;

void main() {
    v_u = in_u;
    v_color = in_color;
    v_alpha = in_alpha;
    gl_Position = vec4(in_pos.x / u_aspect, in_pos.y, 0.0, 1.0);
}
"""

RIBBON_FRAG = """
#version 330 core
in float v_u;
in vec3 v_color;
in float v_alpha;

out vec4 fragColor;

void main() {
    float d = abs(v_u);
    if (d > 1.0 || v_alpha <= 0.0005) discard;
    // Rich gemstone optical Gaussian profile: vivid colored halo + crisp luminous core
    float halo = exp(-d * d * 3.8) * 0.68;
    float core = exp(-d * d * 36.0) * 0.92;
    vec3 core_col = mix(v_color, vec3(1.0, 0.98, 0.94), 0.42);
    vec3 out_col = (v_color * halo + core_col * core) * v_alpha;
    fragColor = vec4(out_col, 1.0);
}
"""

PARTICLE_VERT = """
#version 330 core
in vec2 in_pos;
in float in_size;
in vec3 in_color;
in float in_alpha;

uniform float u_aspect;

out vec3 v_color;
out float v_alpha;

void main() {
    v_color = in_color;
    v_alpha = in_alpha;
    gl_Position = vec4(in_pos.x / u_aspect, in_pos.y, 0.0, 1.0);
    gl_PointSize = in_size;
}
"""

PARTICLE_FRAG = """
#version 330 core
in vec3 v_color;
in float v_alpha;

out vec4 fragColor;

void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float falloff = exp(-r2 * 4.2);
    float center = exp(-r2 * 18.0) * 0.75;
    vec3 col = v_color * falloff + mix(v_color, vec3(1.0), 0.7) * center;
    fragColor = vec4(col * v_alpha, 1.0);
}
"""

BRIGHT_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;

void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float soft = smoothstep(0.32, 1.15, lum);
    fragColor = vec4(c * soft, 1.0);
}
"""

BLUR_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform vec2 u_dir;

void main() {
    const float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 res = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        vec2 off = u_dir * float(i) * 1.45;
        res += texture(u_tex, v_uv + off).rgb * w[i];
        res += texture(u_tex, v_uv - off).rgb * w[i];
    }
    fragColor = vec4(res, 1.0);
}
"""

POST_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform sampler2D u_overlay;
uniform float u_time;
uniform float u_progress;
uniform float u_ca_strength;
uniform float u_fade;

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    // Radial chromatic aberration (subtle normally, dramatic during Tritone tension)
    vec2 offset = (v_uv - 0.5) * u_ca_strength;
    vec3 scene;
    scene.r = texture(u_scene, v_uv + offset).r;
    scene.g = texture(u_scene, v_uv).g;
    scene.b = texture(u_scene, v_uv - offset).b;

    vec3 bloom = texture(u_bloom, v_uv).rgb;
    vec3 hdr = scene + bloom * 0.72;

    // ACES Filmic tone mapping + sRGB gamma
    vec3 col = aces_tonemap(hdr * 1.08);
    col = pow(col, vec3(1.0 / 2.2));

    // Gentle cinematic vignette
    vec2 vc = v_uv - 0.5;
    float vig = 1.0 - dot(vc, vc) * 0.52;
    col *= clamp(vig, 0.58, 1.0);

    // Subtle film dither to eliminate 8-bit sky banding
    float grain = (hash12(gl_FragCoord.xy + fract(u_time * 17.3) * 100.0) - 0.5) * 0.011;
    col = clamp(col + grain, 0.0, 1.0);

    // Global intro/outro fade
    col *= u_fade;

    // Composite crisp un-bloomed typography & HUD (note: Pillow top-left -> OpenGL y-flip)
    vec4 ov = texture(u_overlay, vec2(v_uv.x, 1.0 - v_uv.y));
    col = mix(col, ov.rgb, ov.a);

    // Ultra-thin champagne progress line at very bottom (2 px)
    if (gl_FragCoord.y < 2.5 && v_uv.x <= u_progress) {
        col = mix(col, vec3(0.90, 0.78, 0.55), 0.42 * u_fade);
    }

    fragColor = vec4(col, 1.0);
}
"""


# =============================================================================
# MATH & RIBBON GEOMETRY HELPERS
# =============================================================================

def smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def build_ribbon(
    pts: np.ndarray,
    half_width: float,
    color: np.ndarray,
    alpha: np.ndarray | float,
) -> np.ndarray:
    """Extrude a (N, 2) polyline into a (2N, 7) TRIANGLE_STRIP vertex array.

    Vertex layout: [x, y, u, r, g, b, alpha] (7 float32s).
    """
    n = len(pts)
    if n < 2:
        return np.empty((0, 7), dtype=np.float32)

    pts = np.asarray(pts, dtype=np.float32)
    tangents = np.empty_like(pts)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]

    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents /= np.maximum(norms, 1e-6)
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)

    if isinstance(half_width, (int, float)):
        hw = np.full((n, 1), float(half_width), dtype=np.float32)
    else:
        hw = np.asarray(half_width, dtype=np.float32).reshape(n, 1)

    p_left = pts + normals * hw
    p_right = pts - normals * hw

    col = np.asarray(color, dtype=np.float32)
    if col.ndim == 1:
        col = np.broadcast_to(col.reshape(1, 3), (n, 3))

    if isinstance(alpha, (int, float)):
        alp = np.full((n, 1), float(alpha), dtype=np.float32)
    else:
        alp = np.asarray(alpha, dtype=np.float32).reshape(n, 1)

    verts = np.empty((2 * n, 7), dtype=np.float32)
    verts[0::2, 0:2] = p_left
    verts[1::2, 0:2] = p_right
    verts[0::2, 2] = -1.0
    verts[1::2, 2] = 1.0
    verts[0::2, 3:6] = col
    verts[1::2, 3:6] = col
    verts[0::2, 6:7] = alp
    verts[1::2, 6:7] = alp
    return verts


def stitch_ribbons(ribbons: List[np.ndarray]) -> np.ndarray:
    """Pack multiple TRIANGLE_STRIP ribbons into one array via degenerate stitches."""
    valid = [r for r in ribbons if len(r) >= 4]
    if not valid:
        return np.empty((0, 7), dtype=np.float32)
    out = [valid[0]]
    for r in valid[1:]:
        # Zero-alpha degenerate bridge between tail of previous and head of next
        d1 = out[-1][-1:].copy()
        d1[0, 6] = 0.0
        d2 = r[0:1].copy()
        d2[0, 6] = 0.0
        out.append(d1)
        out.append(d2)
        out.append(r)
    return np.concatenate(out, axis=0)


# =============================================================================
# CHLADNI 22,000-GRAIN PHYSICAL PARTICLE SIMULATOR
# =============================================================================

class ChladniSandSim:
    """Vectorized 2D acoustic sand simulation on a vibrating square Chladni plate."""

    def __init__(self, n_grains: int = 22000, seed: int = 2026):
        self.n_grains = n_grains
        self.rng = np.random.default_rng(seed)
        self.x = self.rng.uniform(-0.96, 0.96, n_grains).astype(np.float32)
        self.y = self.rng.uniform(-0.96, 0.96, n_grains).astype(np.float32)
        self.vx = np.zeros(n_grains, dtype=np.float32)
        self.vy = np.zeros(n_grains, dtype=np.float32)
        self.energy = np.zeros(n_grains, dtype=np.float32)
        self.grain_sizes = self.rng.uniform(2.0, 4.3, n_grains).astype(np.float32)
        self.grain_tint = self.rng.uniform(0.0, 1.0, n_grains).astype(np.float32)
        self._last_stage_idx = -1

    def reset_for_stage(self, stage_idx: int):
        self.x = self.rng.uniform(-0.96, 0.96, self.n_grains).astype(np.float32)
        self.y = self.rng.uniform(-0.96, 0.96, self.n_grains).astype(np.float32)
        self.vx.fill(0.0)
        self.vy.fill(0.0)
        self._last_stage_idx = stage_idx

    def kick_scatter(self, strength: float = 0.045):
        ang = self.rng.uniform(0.0, 2.0 * np.pi, self.n_grains).astype(np.float32)
        mag = self.rng.uniform(0.3, 1.0, self.n_grains).astype(np.float32) * strength
        self.vx += np.cos(ang) * mag
        self.vy += np.sin(ang) * mag

    def step(self, n_mode: float, m_mode: float, sign: float, beat_impulse: float, stage_idx: int):
        if stage_idx != self._last_stage_idx:
            if self._last_stage_idx >= 0:
                self.kick_scatter(0.055)
            self._last_stage_idx = stage_idx

        pi = np.float32(np.pi)
        nx = np.float32(n_mode) * pi * self.x
        my = np.float32(m_mode) * pi * self.y
        mx = np.float32(m_mode) * pi * self.x
        ny = np.float32(n_mode) * pi * self.y
        s = np.float32(sign)

        cos_nx, sin_nx = np.cos(nx), np.sin(nx)
        cos_my, sin_my = np.cos(my), np.sin(my)
        cos_mx, sin_mx = np.cos(mx), np.sin(mx)
        cos_ny, sin_ny = np.cos(ny), np.sin(ny)

        z = cos_nx * cos_my + s * cos_mx * cos_ny
        dz_dx = -np.float32(n_mode) * pi * sin_nx * cos_my - s * np.float32(m_mode) * pi * sin_mx * cos_ny
        dz_dy = -np.float32(m_mode) * pi * cos_nx * sin_my - s * np.float32(n_mode) * pi * cos_mx * sin_ny

        # Acoustic radiation force pushes grains down gradient of Z^2 toward nodal lines (Z = 0)
        grad_scale = np.float32(0.0024 / (1.0 + 0.06 * (n_mode * n_mode + m_mode * m_mode)))
        fx = -z * dz_dx * grad_scale
        fy = -z * dz_dy * grad_scale

        # Antinode vibration jitter (grains on vibrating regions bounce energetically)
        vib = np.abs(z) * np.float32(0.011 + 0.016 * beat_impulse)
        jx = self.rng.uniform(-1.0, 1.0, self.n_grains).astype(np.float32) * vib
        jy = self.rng.uniform(-1.0, 1.0, self.n_grains).astype(np.float32) * vib

        self.vx = self.vx * np.float32(0.76) + fx + jx
        self.vy = self.vy * np.float32(0.76) + fy + jy

        self.x += self.vx
        self.y += self.vy

        # Soft reflective boundaries inside plate [-0.97, 0.97]
        mask_xl = self.x < -0.97
        mask_xh = self.x > 0.97
        mask_yl = self.y < -0.97
        mask_yh = self.y > 0.97
        self.x[mask_xl] = -0.97 + self.rng.uniform(0.0, 0.03, int(np.sum(mask_xl))).astype(np.float32)
        self.x[mask_xh] = 0.97 - self.rng.uniform(0.0, 0.03, int(np.sum(mask_xh))).astype(np.float32)
        self.y[mask_yl] = -0.97 + self.rng.uniform(0.0, 0.03, int(np.sum(mask_yl))).astype(np.float32)
        self.y[mask_yh] = 0.97 - self.rng.uniform(0.0, 0.03, int(np.sum(mask_yh))).astype(np.float32)

        speed = np.sqrt(self.vx * self.vx + self.vy * self.vy)
        self.energy = np.clip(speed * 26.0, 0.0, 1.0)

    def get_particle_vertices(self, alpha: float) -> np.ndarray:
        """Return (N, 7) float32 particle array: [x, y, size, r, g, b, alpha]."""
        half_sz = np.float32(0.675)
        cx, cy = np.float32(0.0), np.float32(0.03)
        verts = np.empty((self.n_grains, 7), dtype=np.float32)
        verts[:, 0] = self.x * half_sz + cx
        verts[:, 1] = self.y * half_sz + cy
        verts[:, 2] = self.grain_sizes * (1.0 + 0.35 * self.energy)

        # Settled sand glows rich champagne gold; agitated jumping grains sparkle cool ice-white
        e = self.energy
        t = self.grain_tint
        r_settled = 0.96 + 0.04 * t
        g_settled = 0.78 + 0.14 * t
        b_settled = 0.44 + 0.18 * t

        verts[:, 3] = r_settled * (1.0 - e) + 0.85 * e
        verts[:, 4] = g_settled * (1.0 - e) + 0.95 * e
        verts[:, 5] = b_settled * (1.0 - e) + 1.00 * e
        verts[:, 6] = (0.34 + 0.28 * (1.0 - e) + 0.25 * e) * np.float32(alpha)
        return verts


# =============================================================================
# SCENE GEOMETRY CHOREOGRAPHERS (ACTS 1 - 4 + EPILOGUE)
# =============================================================================

def palette_by_mode(mode: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (primary_rgb, secondary_rgb) for Lissajous interval character."""
    c_cyan = np.array([0.36, 0.88, 0.96], dtype=np.float32)
    c_ice = np.array([0.62, 0.84, 1.00], dtype=np.float32)
    c_gold = np.array([1.00, 0.80, 0.42], dtype=np.float32)
    c_rose = np.array([0.98, 0.66, 0.56], dtype=np.float32)
    c_crim = np.array([1.00, 0.20, 0.28], dtype=np.float32)
    c_oran = np.array([1.00, 0.48, 0.18], dtype=np.float32)

    if mode < 0.5:
        k = mode / 0.5
        return (1 - k) * c_cyan + k * c_ice, (1 - k) * c_ice + k * c_gold
    elif mode < 1.5:
        k = mode - 0.5
        return (1 - k) * c_ice + k * c_gold, (1 - k) * c_cyan + k * c_rose
    elif mode < 2.5:
        k = mode - 1.5
        return (1 - k) * c_gold + k * c_rose, (1 - k) * c_rose + k * c_gold
    elif mode < 3.5:
        k = mode - 2.5
        return (1 - k) * c_rose + k * c_crim, (1 - k) * c_gold + k * c_oran
    else:
        k = min(1.0, mode - 3.5)
        return (1 - k) * c_crim + k * c_gold, (1 - k) * c_oran + k * c_cyan


def build_act1_geometry(t: float, wave: np.ndarray, rms: float, beat: float, fade: float) -> List[np.ndarray]:
    """Act 1: Standing-wave string, 6 harmonic overtone ribbons, and Fourier epicycles."""
    ribbons: List[np.ndarray] = []
    if fade <= 0.002:
        return ribbons

    # Smoothly shift string slightly right when Fourier epicycles emerge after 6.5s
    epi_vis = smoothstep(6.2, 8.2, t) * fade
    x_left = lerp(-1.32, -0.78, epi_vis)
    x_right = 1.46
    y_main = -0.06 if t < 6.5 else lerp(-0.06, 0.14, smoothstep(6.5, 8.8, t))

    # Active weights for each harmonic 1f..6f
    h_weights = []
    for onset_s, n_h, base_amp in HARMONIC_ONSETS:
        w = smoothstep(onset_s, onset_s + 0.55, t)
        h_weights.append((n_h, base_amp * w, w))

    # Main composite standing-wave string
    n_pts = 360
    s = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    xs = x_left + (x_right - x_left) * s
    env = np.sin(np.pi * s)  # fixed string endpoints

    ys = np.zeros(n_pts, dtype=np.float32)
    for n_h, amp, w in h_weights:
        if w > 0.001:
            osc = math.sin(t * (2.6 * n_h) + 0.35 * n_h)
            ys += (amp * 0.21 * osc) * np.sin(n_h * np.pi * s)

    # Subtle live audio micro-ripple on top of clean physical standing wave
    wave_resamp = np.interp(s, np.linspace(0.0, 1.0, len(wave)), wave).astype(np.float32)
    ys += wave_resamp * env * (0.045 + 0.04 * rms)
    pts_main = np.stack([xs, y_main + ys], axis=1)

    # Color gradient along string (aurora cyan -> warm champagne gold)
    c_left = np.array([0.46, 0.88, 0.98], dtype=np.float32)
    c_right = np.array([1.00, 0.82, 0.48], dtype=np.float32)
    col_grad = c_left[None, :] * (1.0 - s[:, None]) + c_right[None, :] * s[:, None]

    # Outer silky aura + crisp bright core (with tapered ends to avoid hard caps)
    end_taper = np.clip(np.sin(np.pi * s) * 6.5, 0.28, 1.0).astype(np.float32)
    ribbons.append(build_ribbon(pts_main, (0.040 + 0.010 * beat) * end_taper, col_grad, 0.44 * fade * end_taper))
    ribbons.append(build_ribbon(pts_main, 0.0115 * end_taper, col_grad, 0.98 * fade))

    # Subtle fixed-endpoint reference hairline
    ref_pts = np.array([[x_left, y_main], [x_right, y_main]], dtype=np.float32)
    ribbons.append(build_ribbon(ref_pts, 0.0038, np.array([0.35, 0.58, 0.78]), 0.18 * fade))

    # Individual harmonic breakdown waves below main string
    if epi_vis > 0.01:
        sub_cols = [
            np.array([0.28, 0.86, 1.00]),
            np.array([0.42, 0.78, 1.00]),
            np.array([0.64, 0.72, 1.00]),
            np.array([0.92, 0.74, 0.62]),
            np.array([1.00, 0.76, 0.42]),
            np.array([1.00, 0.88, 0.52]),
        ]
        for idx, (n_h, amp, w) in enumerate(h_weights):
            if w <= 0.005:
                continue
            row_y = -0.21 - idx * 0.096
            osc = math.sin(t * (2.6 * n_h) + 0.35 * n_h)
            sub_y = row_y + (0.044 * osc) * np.sin(n_h * np.pi * s)
            sub_pts = np.stack([xs, sub_y], axis=1)
            ribbons.append(build_ribbon(sub_pts, 0.0082, sub_cols[idx], 0.68 * w * epi_vis))

        # Left Fourier Epicycle nested circles driving the string!
        cx, cy = -1.24, y_main
        theta_c = np.linspace(0.0, 2.0 * np.pi, 72, dtype=np.float32)
        cur_x, cur_y = cx, cy
        arm_pts = [[cur_x, cur_y]]
        for idx, (n_h, amp, w) in enumerate(h_weights):
            if w <= 0.005:
                continue
            rad = 0.21 * amp
            ang = t * (2.6 * n_h) + 0.35 * n_h
            # Circle ring
            ring_pts = np.stack([cur_x + rad * np.cos(theta_c), cur_y + rad * np.sin(theta_c)], axis=1)
            ribbons.append(build_ribbon(ring_pts, 0.0045, sub_cols[idx], 0.32 * w * epi_vis))
            cur_x += rad * math.cos(ang)
            cur_y += rad * math.sin(ang)
            arm_pts.append([cur_x, cur_y])

        # Bright rotating epicycle vector chain
        if len(arm_pts) >= 2:
            ribbons.append(build_ribbon(np.array(arm_pts, dtype=np.float32), 0.0075, np.array([1.0, 0.90, 0.66]), 0.85 * epi_vis))
            # Horizontal projection guideline to string left anchor
            proj = np.array([[cur_x, cur_y], [x_left, y_main + ys[0]]], dtype=np.float32)
            ribbons.append(build_ribbon(proj, 0.0045, np.array([0.65, 0.92, 1.0]), 0.35 * epi_vis))

    return ribbons


def get_lissajous_state(t: float) -> Tuple[float, float, float, float]:
    """Smoothly interpolate (ratio_a, ratio_b, dissonance, color_mode) for Act 2."""
    idx = len(LISSAJOUS_STAGES) - 1
    for i, st in enumerate(LISSAJOUS_STAGES):
        if st.start <= t < st.end:
            idx = i
            break
    cur = LISSAJOUS_STAGES[idx]
    if idx > 0 and (t - cur.start) < 0.65:
        prev = LISSAJOUS_STAGES[idx - 1]
        k = smoothstep(cur.start, cur.start + 0.65, t)
        a = lerp(prev.ratio_num, cur.ratio_num, k)
        b = lerp(prev.ratio_den, cur.ratio_den, k)
        dis = lerp(prev.dissonance, cur.dissonance, k)
        cm = lerp(prev.color_mode, cur.color_mode, k)
        return a, b, dis, cm
    return cur.ratio_num, cur.ratio_den, cur.dissonance, cur.color_mode


def build_act2_geometry(t: float, rms: float, beat: float, fade: float) -> Tuple[List[np.ndarray], np.ndarray, float]:
    """Act 2: 3D multi-layered silk Lissajous orbit ribbons + glowing phase tracers."""
    ribbons: List[np.ndarray] = []
    if fade <= 0.002:
        return ribbons, np.empty((0, 7), dtype=np.float32), 0.0

    a_num, b_den, dissonance, color_mode = get_lissajous_state(t)
    ratio = a_num / max(b_den, 1e-4)

    # Effective curve parameters: keep low integers crisp; Tritone (45:32) creates dense chaotic web!
    if dissonance > 0.05:
        # Blend toward high-winding 45:32 ratio (normalized to manageable visual speed ~ 7.03 : 5.0)
        freq_x = lerp(b_den, 5.0, dissonance)
        freq_y = lerp(a_num, 5.0 * (45.0 / 32.0), dissonance)
        t_max = lerp(2.0 * np.pi, 10.0 * np.pi, dissonance)
    else:
        freq_x = b_den
        freq_y = a_num
        # Ensure curve closes cleanly for 1:1, 2:1, 3:2, 5:4
        t_max = 2.0 * np.pi * (1.0 if b_den <= 2.01 else 1.0)

    n_pts = 1500
    theta = np.linspace(0.0, t_max, n_pts, dtype=np.float32)

    cx, cy = -0.46, 0.03
    radius = 0.60 * (1.0 + 0.025 * beat)
    c1, c2 = palette_by_mode(color_mode)

    # Gentle 3D orbital rotation
    rot_y = t * 0.42 + 0.25 * math.sin(t * 0.3)
    rot_x = 0.28 * math.sin(t * 0.27)
    cy_r, sy_r = math.cos(rot_y), math.sin(rot_y)
    cx_r, sx_r = math.cos(rot_x), math.sin(rot_x)

    # Shudder jitter during Tritone tension
    jitter_amp = dissonance * 0.018 * (0.7 + 0.5 * math.sin(t * 31.0))

    tracer_list = []

    # 4 layered phase-shifted ribbons for lush volumetric silk appearance
    # Attenuate additive density during Tritone so crimson electric web stays razor-sharp & fiery red!
    dens_att = lerp(1.0, 0.23, dissonance)
    width_att = lerp(1.0, 0.62, dissonance)
    layer_specs = [
        (0.00, 0.032 * width_att, 0.30 * dens_att),  # wide atmospheric aura
        (0.00, 0.010 * width_att, 0.94 * lerp(1.0, 0.42, dissonance)),  # primary luminous filament
        (0.11, 0.0068 * width_att, 0.46 * dens_att),  # ghost silk trail 1
        (-0.11, 0.0068 * width_att, 0.34 * dens_att), # ghost silk trail 2
    ]

    for phase_off, width, l_alpha in layer_specs:
        px = np.sin(freq_x * theta + t * 0.65 + phase_off)
        py = np.sin(freq_y * theta + phase_off * 1.4)
        pz = 0.42 * np.cos((freq_y - freq_x) * theta + t * 0.5 + phase_off)

        if jitter_amp > 0.0005:
            px += jitter_amp * np.sin(theta * 29.0 + t * 24.0)
            py += jitter_amp * np.cos(theta * 37.0 - t * 28.0)

        # 3D perspective projection
        x1 = px * cy_r + pz * sy_r
        z1 = -px * sy_r + pz * cy_r
        y2 = py * cx_r - z1 * sx_r
        z2 = py * sx_r + z1 * cx_r

        persp = 2.6 / (2.6 - z2 * 0.55)
        sx = cx + x1 * radius * persp
        sy = cy + y2 * radius * persp
        pts = np.stack([sx, sy], axis=1)

        # Depth-modulated color gradient along curve
        mix_k = 0.5 + 0.5 * np.sin(theta * 1.0 + t * 0.9)
        cols = c1[None, :] * (1.0 - mix_k[:, None]) + c2[None, :] * mix_k[:, None]
        depth_fade = np.clip(0.58 + 0.42 * ((z2 + 1.0) * 0.5), 0.35, 1.15)
        alps = (depth_fade * l_alpha * fade * (0.85 + 0.25 * rms)).astype(np.float32)

        ribbons.append(build_ribbon(pts, width, cols, alps))

        if phase_off == 0.00 and width < 0.02:
            # Place 2 luminous phase-tracer comets cruising along primary orbit
            for offset_idx in (0, n_pts // 2):
                ti = int((t * 190.0 + offset_idx) % n_pts)
                tracer_list.append([sx[ti], sy[ti], 18.0 + 6.0 * beat, 1.0, 0.97, 0.90, 0.92 * fade])

    # On cathartic resolution (39.5s - 44.0s), add inner golden 5:4 harmonic companion knot!
    if t >= 39.4:
        res_k = smoothstep(39.5, 40.3, t) * fade
        th2 = np.linspace(0.0, 2.0 * np.pi, 900, dtype=np.float32)
        px2 = np.sin(4.0 * th2 - t * 0.55)
        py2 = np.sin(5.0 * th2 + 0.4)
        pz2 = 0.35 * np.cos(th2 + t * 0.4)
        x1 = px2 * cy_r + pz2 * sy_r
        z1 = -px2 * sy_r + pz2 * cy_r
        y2 = py2 * cx_r - z1 * sx_r
        z2 = py2 * sx_r + z1 * cx_r
        persp = 2.6 / (2.6 - z2 * 0.55)
        pts2 = np.stack([cx + x1 * (radius * 0.58) * persp, cy + y2 * (radius * 0.58) * persp], axis=1)
        ribbons.append(build_ribbon(pts2, 0.009, np.array([0.48, 0.92, 0.98]), 0.80 * res_k))

    # Subtle circular orbital reference halo around Lissajous sculpture
    ring_th = np.linspace(0.0, 2.0 * np.pi, 160, dtype=np.float32)
    ring_r = radius * 1.16
    ring_pts = np.stack([cx + ring_r * np.cos(ring_th), cy + ring_r * np.sin(ring_th)], axis=1)
    ring_col = np.array([0.95, 0.32, 0.36]) if dissonance > 0.5 else np.array([0.48, 0.72, 0.88])
    ribbons.append(build_ribbon(ring_pts, 0.004, ring_col, 0.22 * fade))

    tracers = np.array(tracer_list, dtype=np.float32) if tracer_list else np.empty((0, 7), dtype=np.float32)
    return ribbons, tracers, dissonance


def build_act4_geometry(t: float, fft_bins: np.ndarray, rms: float, bass: float, beat: float, fade: float) -> List[np.ndarray]:
    """Act 4 Climax: 360° live audio FFT spectrum halo + 3D harmonic mandala torus."""
    ribbons: List[np.ndarray] = []
    if fade <= 0.002:
        return ribbons

    cx, cy = 0.0, 0.02
    # Shrink smoothly into a gentle core during Epilogue transition (84.0 - 86.5)
    collapse = 1.0 - smoothstep(83.5, 86.2, t)
    scale = (0.94 + 0.06 * beat) * (0.25 + 0.75 * collapse)
    eff_fade = fade * collapse
    if eff_fade <= 0.002:
        return ribbons

    # 1. 360-degree symmetrical radial FFT spectrum halo (128 luminous silk needles)
    n_half = len(fft_bins)  # 64
    full_fft = np.concatenate([fft_bins, fft_bins[::-1]])  # 128 symmetric around top/bottom
    base_r = 0.62 * scale
    c_cyan = np.array([0.32, 0.86, 0.98], dtype=np.float32)
    c_gold = np.array([1.00, 0.80, 0.44], dtype=np.float32)
    c_vio = np.array([0.66, 0.56, 0.98], dtype=np.float32)

    for i in range(128):
        ang = (i / 128.0) * 2.0 * np.pi - np.pi * 0.5 + t * 0.08
        mag = float(full_fft[i])
        r_in = base_r - (0.04 + 0.09 * mag) * scale
        r_out = base_r + (0.04 + 0.30 * (mag ** 1.15)) * scale
        ca, sa = math.cos(ang), math.sin(ang)
        pts = np.array([[cx + ca * r_in, cy + sa * r_in], [cx + ca * r_out, cy + sa * r_out]], dtype=np.float32)

        hue_k = 0.5 + 0.5 * math.sin(ang * 2.0 + t * 0.65)
        col = c_cyan * (1.0 - hue_k) + c_gold * hue_k
        if mag > 0.65:
            col = col * 0.7 + np.array([1.0, 0.96, 0.88], dtype=np.float32) * 0.3
        ribbons.append(build_ribbon(pts, 0.0065 + 0.003 * mag, col, (0.35 + 0.62 * mag) * eff_fade))

    # Glowing base horizon circle connecting spectrum
    th_ring = np.linspace(0.0, 2.0 * np.pi, 180, dtype=np.float32)
    ring_pts = np.stack([cx + base_r * np.cos(th_ring), cy + base_r * np.sin(th_ring)], axis=1)
    ribbons.append(build_ribbon(ring_pts, 0.012, np.array([0.75, 0.88, 1.0]), 0.45 * eff_fade))

    # 2. Central 360° Blooming Harmonic Rose / Spirograph Mandala (always full & symmetrical!)
    n_pts = 1600
    th = np.linspace(0.0, 4.0 * np.pi, n_pts, dtype=np.float32)
    # Gentle orbital breathing tilt (capped so the mandala never collapses edge-on)
    rot_y = 0.38 * math.sin(t * 0.42)
    rot_x = 0.34 * math.cos(t * 0.33)
    cy_r, sy_r = math.cos(rot_y), math.sin(rot_y)
    cx_r, sx_r = math.cos(rot_x), math.sin(rot_x)

    # Interwoven harmonic polar roses (Rhodonea curves + epitrochoid star petals)
    spin = (t - 68.0) * 0.24
    bloom_pulse = 1.0 + 0.06 * beat
    mandala_layers = [
        # (rad, k_petals, inner_ratio, spin_mul, z_amp, width, alpha, col_a, col_b)
        (0.50 * scale * bloom_pulse, 3.5, 0.58,  1.0, 0.22, 0.026, 0.28, c_gold, c_cyan),
        (0.50 * scale * bloom_pulse, 3.5, 0.58,  1.0, 0.22, 0.0085, 0.88, c_gold, c_cyan),
        (0.42 * scale * bloom_pulse, 2.5, 0.52, -1.2, 0.28, 0.0078, 0.76, c_cyan, c_vio),
        (0.30 * scale * bloom_pulse, 4.5, 0.62,  1.6, 0.18, 0.0072, 0.82, c_gold, np.array([1.0, 0.68, 0.58], dtype=np.float32)),
        (0.17 * scale * bloom_pulse, 1.5, 0.72, -2.0, 0.12, 0.0065, 0.78, np.array([1.0, 0.90, 0.62], dtype=np.float32), c_cyan),
    ]

    for rad, kp, inner_r, sp_m, z_amp, wid, alp, col_a, col_b in mandala_layers:
        r_th = inner_r + (1.0 - inner_r) * np.cos(kp * th + t * 0.65)
        ang_th = th + spin * sp_m
        px = r_th * np.cos(ang_th)
        py = r_th * np.sin(ang_th)
        pz = z_amp * np.sin(kp * th - t * 0.8)

        x1 = px * cy_r + pz * sy_r
        z1 = -px * sy_r + pz * cy_r
        y2 = py * cx_r - z1 * sx_r
        z2 = py * sx_r + z1 * cx_r
        persp = 2.8 / (2.8 - z2 * 0.55)
        pts = np.stack([cx + x1 * rad * persp, cy + y2 * rad * persp], axis=1)

        mk = 0.5 + 0.5 * np.cos(kp * th + t * 0.5)
        cols = col_a[None, :] * (1.0 - mk[:, None]) + col_b[None, :] * mk[:, None]
        ribbons.append(build_ribbon(pts, wid, cols, alp * eff_fade * (0.86 + 0.22 * rms)))

    return ribbons


def build_epilogue_string(t: float, wave: np.ndarray, fade: float) -> List[np.ndarray]:
    """Epilogue (84.5 - 96.0s): Graceful return to the lone luminous golden string."""
    ribbons: List[np.ndarray] = []
    if fade <= 0.002:
        return ribbons

    y0 = -0.34
    n_pts = 300
    s = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    half_len = 1.15 * smoothstep(84.5, 87.2, t)
    xs = -half_len + 2.0 * half_len * s
    env = np.sin(np.pi * s)

    decay = math.exp(-max(0.0, t - 86.0) * 0.28)
    ys = y0 + (0.095 * decay * math.sin(t * 2.8)) * env
    wave_resamp = np.interp(s, np.linspace(0.0, 1.0, len(wave)), wave).astype(np.float32)
    ys += wave_resamp * env * 0.04 * decay

    pts = np.stack([xs, ys], axis=1)
    c_gold = np.array([1.00, 0.80, 0.44], dtype=np.float32)
    c_warm = np.array([0.48, 0.86, 0.98], dtype=np.float32)
    cols = c_warm[None, :] * (1.0 - s[:, None]) + c_gold[None, :] * s[:, None]

    taper = np.clip(np.sin(np.pi * s) * 5.0, 0.0, 1.0).astype(np.float32)
    ribbons.append(build_ribbon(pts, 0.036 * taper, cols, 0.44 * fade * taper))
    ribbons.append(build_ribbon(pts, 0.010 * np.maximum(taper, 0.2), cols, 0.96 * fade * taper))
    return ribbons


# =============================================================================
# AMBIENT BOKEH STARDUST FIELD
# =============================================================================

class AmbientStars:
    def __init__(self, count: int = 900, seed: int = 108):
        rng = np.random.default_rng(seed)
        self.count = count
        self.base_x = rng.uniform(-ASPECT * 1.05, ASPECT * 1.05, count).astype(np.float32)
        self.base_y = rng.uniform(-1.05, 1.05, count).astype(np.float32)
        self.vx = rng.uniform(-0.018, 0.018, count).astype(np.float32)
        self.vy = rng.uniform(0.005, 0.028, count).astype(np.float32)
        self.phase = rng.uniform(0.0, 2.0 * np.pi, count).astype(np.float32)
        self.sizes = (rng.power(0.35, count) * 8.5 + 1.8).astype(np.float32)
        tint = rng.uniform(0.0, 1.0, count).astype(np.float32)
        self.colors = np.stack([
            0.65 + 0.35 * tint,
            0.78 + 0.14 * tint,
            1.00 - 0.34 * tint,
        ], axis=1).astype(np.float32)

    def get_vertices(self, t: float, high_energy: float, climax_boost: float) -> np.ndarray:
        x = ((self.base_x + self.vx * t + ASPECT * 1.05) % (2.0 * ASPECT * 1.05)) - ASPECT * 1.05
        y = ((self.base_y + self.vy * (t * (1.0 + 0.45 * climax_boost)) + 1.05) % 2.10) - 1.05
        twinkle = 0.45 + 0.55 * np.sin(t * 1.6 + self.phase)
        alp = (0.14 + 0.24 * twinkle + 0.16 * high_energy + 0.22 * climax_boost)
        verts = np.empty((self.count, 7), dtype=np.float32)
        verts[:, 0] = x
        verts[:, 1] = y
        verts[:, 2] = self.sizes * (1.0 + 0.25 * climax_boost)
        verts[:, 3:6] = self.colors
        verts[:, 6] = alp.astype(np.float32)
        return verts


# =============================================================================
# MAIN GPU RENDERER ENGINE
# =============================================================================

class VideoRenderer:
    def __init__(self, features_path: str):
        self.feats = np.load(features_path)
        self.ctx = moderngl.create_standalone_context()
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)

        # Fullscreen quad
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad_vbo = self.ctx.buffer(quad.tobytes())

        # Programs
        self.bg_prog = self.ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=BG_FRAG)
        self.ribbon_prog = self.ctx.program(vertex_shader=RIBBON_VERT, fragment_shader=RIBBON_FRAG)
        self.particle_prog = self.ctx.program(vertex_shader=PARTICLE_VERT, fragment_shader=PARTICLE_FRAG)
        self.bright_prog = self.ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=BRIGHT_FRAG)
        self.blur_prog = self.ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=BLUR_FRAG)
        self.post_prog = self.ctx.program(vertex_shader=FULLSCREEN_VERT, fragment_shader=POST_FRAG)

        self.bg_vao = self.ctx.simple_vertex_array(self.bg_prog, self.quad_vbo, "in_pos")
        self.bright_vao = self.ctx.simple_vertex_array(self.bright_prog, self.quad_vbo, "in_pos")
        self.blur_vao = self.ctx.simple_vertex_array(self.blur_prog, self.quad_vbo, "in_pos")
        self.post_vao = self.ctx.simple_vertex_array(self.post_prog, self.quad_vbo, "in_pos")

        # Dynamic GPU buffers (pre-allocated generously)
        self.ribbon_vbo = self.ctx.buffer(reserve=400000 * 7 * 4)
        self.ribbon_vao = self.ctx.vertex_array(
            self.ribbon_prog, [(self.ribbon_vbo, "2f 1f 3f 1f", "in_pos", "in_u", "in_color", "in_alpha")]
        )
        self.particle_vbo = self.ctx.buffer(reserve=30000 * 7 * 4)
        self.particle_vao = self.ctx.vertex_array(
            self.particle_prog, [(self.particle_vbo, "2f 1f 3f 1f", "in_pos", "in_size", "in_color", "in_alpha")]
        )

        # Framebuffers: HDR scene + Quarter-res Bloom ping-pong + Final 8-bit output
        self.hdr_tex = self.ctx.texture((WIDTH, HEIGHT), 4, dtype="f2")
        self.hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr_tex.repeat_x = self.hdr_tex.repeat_y = False
        self.hdr_fbo = self.ctx.framebuffer([self.hdr_tex])

        bw, bh = WIDTH // 4, HEIGHT // 4
        self.bloom_w, self.bloom_h = bw, bh
        self.bloom_a = self.ctx.texture((bw, bh), 4, dtype="f2")
        self.bloom_b = self.ctx.texture((bw, bh), 4, dtype="f2")
        for bt in (self.bloom_a, self.bloom_b):
            bt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            bt.repeat_x = bt.repeat_y = False
        self.bloom_fbo_a = self.ctx.framebuffer([self.bloom_a])
        self.bloom_fbo_b = self.ctx.framebuffer([self.bloom_b])

        self.out_tex = self.ctx.texture((WIDTH, HEIGHT), 4, dtype="f1")
        self.out_fbo = self.ctx.framebuffer([self.out_tex])

        # Typography/HUD overlay texture
        self.overlay_tex = self.ctx.texture((WIDTH, HEIGHT), 4, dtype="f1")
        self.overlay_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.overlay_renderer = OverlayRenderer()

        # Simulators
        self.chladni_sim = ChladniSandSim(n_grains=22000)
        self.stars = AmbientStars(count=950)

        # Constant uniforms
        self.bg_prog["u_aspect"].value = ASPECT
        self.ribbon_prog["u_aspect"].value = ASPECT
        self.particle_prog["u_aspect"].value = ASPECT
        self.post_prog["u_scene"].value = 0
        self.post_prog["u_bloom"].value = 1
        self.post_prog["u_overlay"].value = 2

    def _chladni_params(self, t: float) -> Tuple[float, float, float, int]:
        idx = len(CHLADNI_STAGES) - 1
        for i, st in enumerate(CHLADNI_STAGES):
            if st.start <= t < st.end:
                idx = i
                break
        st = CHLADNI_STAGES[idx]
        return st.n, st.m, st.sign, idx

    def pre_settle_chladni_for_preview(self, t: float):
        """Fast-forward sand physics when jumping directly to a single preview timestamp."""
        n, m, s, idx = self._chladni_params(t)
        self.chladni_sim.reset_for_stage(idx)
        for _ in range(95):
            self.chladni_sim.step(n, m, s, 0.15, idx)

    def render_frame_rgb(self, frame_idx: int) -> bytes:
        t = frame_idx / float(FPS)
        rms = float(self.feats["rms"][frame_idx])
        bass = float(self.feats["bass"][frame_idx])
        mid = float(self.feats["mid"][frame_idx])
        high = float(self.feats["high"][frame_idx])
        beat = float(self.feats["beat"][frame_idx])
        fft_bins = self.feats["fft"][frame_idx]
        wave = self.feats["waveform"][frame_idx]

        # Act crossfade weights
        act1_a = 1.0 - smoothstep(17.2, 18.6, t)
        act2_a = smoothstep(17.8, 19.0, t) * (1.0 - smoothstep(43.4, 44.6, t))
        act3_a = smoothstep(43.8, 45.0, t) * (1.0 - smoothstep(67.2, 68.5, t))
        act4_a = smoothstep(67.6, 69.0, t) * (1.0 - smoothstep(84.5, 86.2, t))
        epil_a = smoothstep(84.5, 86.4, t) * (1.0 - smoothstep(93.8, 95.6, t))

        # Global intro/outro fade
        global_fade = smoothstep(0.0, 0.85, t) * (1.0 - smoothstep(94.8, 96.0, t))

        # Assemble ribbon geometry & extra particles
        ribbons: List[np.ndarray] = []
        extra_particles: List[np.ndarray] = []
        dissonance = 0.0

        if act1_a > 0.002:
            ribbons.extend(build_act1_geometry(t, wave, rms, beat, act1_a))
            epi_vis = smoothstep(6.2, 8.2, t) * act1_a
            xl = lerp(-1.32, -0.78, epi_vis)
            ym = -0.06 if t < 6.5 else lerp(-0.06, 0.14, smoothstep(6.5, 8.8, t))
            anchors = np.array([
                [xl, ym, 15.0, 0.52, 0.90, 1.00, 0.85 * act1_a],
                [1.46, ym, 15.0, 1.00, 0.84, 0.52, 0.85 * act1_a],
            ], dtype=np.float32)
            extra_particles.append(anchors)
        if act2_a > 0.002:
            r2, tracers, dissonance = build_act2_geometry(t, rms, beat, act2_a)
            ribbons.extend(r2)
            if len(tracers) > 0:
                extra_particles.append(tracers)
        if act4_a > 0.002:
            ribbons.extend(build_act4_geometry(t, fft_bins, rms, bass, beat, act4_a))
        if epil_a > 0.002:
            ribbons.extend(build_epilogue_string(t, wave, epil_a))

        # Step Chladni sand simulation while Act 3 is visible (or warming up 0.8s prior)
        n_m, m_m, s_m, c_idx = self._chladni_params(t)
        if 43.2 <= t <= 68.6:
            self.chladni_sim.step(n_m, m_m, s_m, beat, c_idx)
            if act3_a > 0.002:
                extra_particles.append(self.chladni_sim.get_particle_vertices(act3_a))

        # Ambient bokeh stardust
        extra_particles.append(self.stars.get_vertices(t, high, act4_a))

        # Resolution shockwave flash right at t = 39.5s
        resolve_flash = 0.0
        if 39.5 <= t <= 41.2:
            resolve_flash = 1.0 - smoothstep(39.5, 41.2, t)

        # ---- PASS 1: HDR Background + Chladni Field ----
        self.hdr_fbo.use()
        self.ctx.viewport = (0, 0, WIDTH, HEIGHT)
        self.ctx.disable(moderngl.BLEND)
        self.bg_prog["u_time"].value = t
        self.bg_prog["u_bass"].value = bass
        self.bg_prog["u_mid"].value = mid
        self.bg_prog["u_beat"].value = beat
        self.bg_prog["u_dissonance"].value = dissonance * act2_a
        self.bg_prog["u_chladni_alpha"].value = act3_a
        self.bg_prog["u_chladni_nm_s"].value = (n_m, m_m, s_m)
        self.bg_prog["u_climax_alpha"].value = act4_a
        self.bg_prog["u_resolve_flash"].value = resolve_flash
        self.bg_vao.render(moderngl.TRIANGLE_STRIP)

        # ---- PASS 2 & 3: Additive HDR Ribbons & Particles ----
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE

        ribbon_arr = stitch_ribbons(ribbons)
        if len(ribbon_arr) >= 4:
            self.ribbon_vbo.write(ribbon_arr.tobytes())
            self.ribbon_vao.render(moderngl.TRIANGLE_STRIP, vertices=len(ribbon_arr))

        if extra_particles:
            p_arr = np.concatenate(extra_particles, axis=0)
            self.particle_vbo.write(p_arr.tobytes())
            self.particle_vao.render(moderngl.POINTS, vertices=len(p_arr))

        # ---- PASS 4: Quarter-Resolution Separable Optical Bloom ----
        self.ctx.disable(moderngl.BLEND)
        self.ctx.viewport = (0, 0, self.bloom_w, self.bloom_h)
        self.bloom_fbo_a.use()
        self.hdr_tex.use(0)
        self.bright_prog["u_tex"].value = 0
        self.bright_vao.render(moderngl.TRIANGLE_STRIP)

        # Two separable Gaussian passes for creamy optical lens bloom
        for spread in (1.0, 2.2):
            self.bloom_fbo_b.use()
            self.bloom_a.use(0)
            self.blur_prog["u_tex"].value = 0
            self.blur_prog["u_dir"].value = (spread / self.bloom_w, 0.0)
            self.blur_vao.render(moderngl.TRIANGLE_STRIP)

            self.bloom_fbo_a.use()
            self.bloom_b.use(0)
            self.blur_prog["u_dir"].value = (0.0, spread / self.bloom_h)
            self.blur_vao.render(moderngl.TRIANGLE_STRIP)

        # ---- PASS 5: Tone Mapping + Overlay Composite ----
        ov_rgba, changed = self.overlay_renderer.render_frame(t)
        if changed:
            self.overlay_tex.write(ov_rgba.tobytes())

        self.out_fbo.use()
        self.ctx.viewport = (0, 0, WIDTH, HEIGHT)
        self.hdr_tex.use(0)
        self.bloom_a.use(1)
        self.overlay_tex.use(2)

        self.post_prog["u_time"].value = t
        self.post_prog["u_progress"].value = t / DURATION
        self.post_prog["u_ca_strength"].value = 0.0008 + 0.0046 * dissonance * act2_a + 0.0012 * beat * act4_a
        self.post_prog["u_fade"].value = global_fade
        self.post_vao.render(moderngl.TRIANGLE_STRIP)

        # Read back RGB24 flipped vertically (OpenGL bottom-up -> video top-down)
        raw = self.out_fbo.read(components=3, alignment=1)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
        return arr[::-1].tobytes()

    def close(self):
        self.ctx.release()


def render_previews(out_dir: str):
    feat_path = os.path.join(out_dir, "audio_features.npz")
    prev_dir = os.path.join(out_dir, "previews")
    os.makedirs(prev_dir, exist_ok=True)

    renderer = VideoRenderer(feat_path)
    timestamps = [
        ("01_title_act1.png", 3.0),
        ("02_harmonics_epicycles.png", 15.6),
        ("03_lissajous_fifth.png", 29.0),
        ("04_lissajous_tritone.png", 37.2),
        ("05_lissajous_resolve.png", 40.2),
        ("06_chladni_mode25.png", 52.6),
        ("07_chladni_mode47.png", 62.2),
        ("08_climax_mandala.png", 78.6),
        ("09_ending_poem.png", 88.5),
    ]

    for fname, ts in timestamps:
        if 44.0 <= ts <= 68.0:
            renderer.pre_settle_chladni_for_preview(ts)
        frame_idx = min(TOTAL_FRAMES - 1, int(round(ts * FPS)))
        rgb_bytes = renderer.render_frame_rgb(frame_idx)
        img = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb_bytes)
        save_path = os.path.join(prev_dir, fname)
        img.save(save_path)
        print(f"Saved preview: {save_path} (t={ts:.1f}s)")

    renderer.close()


def render_full_video(out_dir: str, output_name: str = "当数学开始唱歌_1080p60.mp4"):
    feat_path = os.path.join(out_dir, "audio_features.npz")
    wav_path = os.path.join(out_dir, "soundtrack.wav")
    out_mp4 = os.path.join(out_dir, output_name)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    renderer = VideoRenderer(feat_path)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-c:a", "aac",
        "-b:a", "320k",
        "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        out_mp4,
    ]

    print(f"Launching FFmpeg encode -> {out_mp4}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()

    try:
        for f in range(TOTAL_FRAMES):
            rgb = renderer.render_frame_rgb(f)
            proc.stdin.write(rgb)
            if (f + 1) % 360 == 0 or f == TOTAL_FRAMES - 1:
                elapsed = time.time() - t0
                fps_eff = (f + 1) / max(elapsed, 1e-3)
                eta = (TOTAL_FRAMES - (f + 1)) / max(fps_eff, 1e-3)
                print(
                    f"Rendered {f + 1}/{TOTAL_FRAMES} ({100.0 * (f + 1) / TOTAL_FRAMES:5.1f}%) "
                    f"| {fps_eff:5.1f} fps | Elapsed {elapsed:5.1f}s | ETA {eta:5.1f}s",
                    flush=True,
                )
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}:\n{stderr_out[-1500:]}")
    finally:
        renderer.close()

    size_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"SUCCESS! Rendered {out_mp4} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Render 9 keyframe previews instead of full video")
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(__file__))
    if args.preview:
        render_previews(out_dir)
    else:
        render_full_video(out_dir)


if __name__ == "__main__":
    main()
