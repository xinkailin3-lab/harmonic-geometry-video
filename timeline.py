"""Shared timeline, music theory, and choreography definitions for
'The Geometry of Harmony' (当数学开始唱歌).

Both audio_engine.py and render_video.py read from this module so that
every musical interval, Chladni eigenmode, beat impulse, and subtitle
remains 100% locked to the exact same physical parameters.
"""

from dataclasses import dataclass
from typing import List, Tuple

FPS = 60
DURATION = 96.0
TOTAL_FRAMES = int(FPS * DURATION)
SAMPLE_RATE = 48000
WIDTH = 1920
HEIGHT = 1080

# Concert pitch reference (A3 = 220 Hz, warm & rich on headphones and speakers)
BASE_FREQ = 220.0


@dataclass(frozen=True)
class SubtitleCue:
    start: float
    end: float
    line1: str
    line2: str = ""
    style: str = "subtitle"  # "title", "subtitle", "ending", "credits"


@dataclass(frozen=True)
class LissajousStage:
    start: float
    end: float
    ratio_num: float
    ratio_den: float
    ratio_label: str
    cn_name: str
    en_name: str
    f1: float
    f2: float
    dissonance: float  # 0.0 = pure consonance, 1.0 = maximum tension
    color_mode: float  # 0=cyan, 1=gold, 2=rose, 3=crimson-tension, 4=aurora-resolve


@dataclass(frozen=True)
class ChladniStage:
    start: float
    end: float
    n: float
    m: float
    sign: float  # -1.0 or +1.0 for symmetric/antisymmetric mode
    chord_label: str
    mode_label: str
    freq_label: str


# Act 1: Harmonic series activation times (1f through 6f)
HARMONIC_ONSETS: List[Tuple[float, int, float]] = [
    (0.0, 1, 1.00),
    (7.5, 2, 0.58),
    (9.3, 3, 0.42),
    (11.1, 4, 0.30),
    (12.9, 5, 0.24),
    (14.7, 6, 0.18),
]

# Act 2: Lissajous interval progression (Just Intonation ratios)
LISSAJOUS_STAGES: List[LissajousStage] = [
    LissajousStage(
        18.0, 23.0, 1.0, 1.0, "1 : 1", "纯一度 · 同度", "UNISON",
        220.00, 220.00, 0.0, 0.0,
    ),
    LissajousStage(
        23.0, 27.0, 2.0, 1.0, "2 : 1", "纯八度", "PERFECT OCTAVE",
        220.00, 440.00, 0.0, 0.35,
    ),
    LissajousStage(
        27.0, 31.0, 3.0, 2.0, "3 : 2", "纯五度", "PERFECT FIFTH",
        220.00, 330.00, 0.0, 1.0,
    ),
    LissajousStage(
        31.0, 34.5, 5.0, 4.0, "5 : 4", "大三度", "MAJOR THIRD",
        220.00, 275.00, 0.0, 2.0,
    ),
    LissajousStage(
        34.5, 39.5, 45.0, 32.0, "45 : 32", "增四度 · 三全音", "TRITONE · TENSION",
        220.00, 309.38, 1.0, 3.0,
    ),
    LissajousStage(
        39.5, 44.0, 3.0, 2.0, "4 : 5 : 6", "大三和弦 · 解决", "MAJOR TRIAD · RESOLUTION",
        220.00, 330.00, 0.0, 4.0,
    ),
]

# Act 3: Chladni eigenmode stages
CHLADNI_STAGES: List[ChladniStage] = [
    ChladniStage(44.0, 49.0, 1.0, 3.0, -1.0, "Aadd9", "Mode (1, 3)", "220 Hz"),
    ChladniStage(49.0, 53.8, 2.0, 5.0,  1.0, "F#m7",  "Mode (2, 5)", "370 Hz"),
    ChladniStage(53.8, 58.6, 3.0, 5.0, -1.0, "Dmaj9", "Mode (3, 5)", "587 Hz"),
    ChladniStage(58.6, 63.4, 4.0, 7.0,  1.0, "E6/9",  "Mode (4, 7)", "659 Hz"),
    ChladniStage(63.4, 68.0, 5.0, 8.0, -1.0, "A → E7sus4", "Mode (5, 8)", "880 Hz"),
]

# All subtitle & title cues
SUBTITLES: List[SubtitleCue] = [
    # Act 1
    SubtitleCue(1.2, 5.2, "当数学开始唱歌", "THE GEOMETRY OF HARMONY", style="title"),
    SubtitleCue(5.4, 8.6, "声音，是看不见的几何。", "", style="subtitle"),
    SubtitleCue(9.2, 13.0, "一根弦震动时，从不只有一种频率。", "", style="subtitle"),
    SubtitleCue(13.5, 17.5, "整数倍的泛音层层叠加，赋予了乐器灵魂。", "", style="subtitle"),

    # Act 2
    SubtitleCue(19.0, 22.8, "当两道声波在空间中正交相遇——", "", style="subtitle"),
    SubtitleCue(23.3, 26.8, "简单的整数比，编织出绝对稳定的轨迹。", "", style="subtitle"),
    SubtitleCue(27.3, 30.8, "3 : 2，人类跨越千年依然沉醉的纯五度。", "", style="subtitle"),
    SubtitleCue(31.2, 34.2, "5 : 4，如晨光般温暖明亮的大三度。", "", style="subtitle"),
    SubtitleCue(35.0, 39.2, "而当比例失序——线条撕裂，听觉随之战栗。", "", style="subtitle"),
    SubtitleCue(40.0, 43.6, "回归整数的瞬间，万物重归秩序。", "", style="subtitle"),

    # Act 3
    SubtitleCue(45.5, 50.5, "1787年，物理学家克拉尼用琴弓拉响铜板。", "", style="subtitle"),
    SubtitleCue(51.5, 57.5, "细沙逃离剧烈震动的波腹，在静止的节点上显形。", "", style="subtitle"),
    SubtitleCue(58.8, 65.5, "频率越高，声音刻画出的宇宙图案就越发精密。", "", style="subtitle"),

    # Act 4
    SubtitleCue(69.5, 75.5, "从琴弦的微震，到星系的旋臂——", "", style="subtitle"),
    SubtitleCue(76.5, 82.8, "所有的共振，都遵循同一套数学诗篇。", "", style="subtitle"),

    # Ending
    SubtitleCue(85.2, 91.5, "每一段打动你的旋律", "都是宇宙写给耳朵的数学情书", style="ending"),
    SubtitleCue(92.0, 95.6, "当数学开始唱歌 · THE GEOMETRY OF HARMONY",
                "100% Pure Code · Python + GLSL + Physical Audio Synthesis · 1080p 60fps",
                style="credits"),
]
