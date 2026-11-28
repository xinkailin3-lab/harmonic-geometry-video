# 当数学开始唱歌（The Geometry of Harmony）

![当数学开始唱歌 封面](./B站封面_当数学开始唱歌_16x9.png)

一个 **100% 纯代码生成** 的 1080p 60fps 数学与声学可视化科普短片：使用 Python、ModernGL 3.3 Core GLSL 着色器与物理音频合成引擎，将泛音列、傅里叶本轮、纯律利萨茹轨道、22,000 粒物理克拉尼沙粒图样以及谐波玫瑰曼陀罗编织成 96 秒音画绝对同步的视听作品。

> 📥 **高清成片下载（1080p 60fps · 112.6 MB）**：由于成品 `.mp4` 超过 GitHub 单文件 100 MB 限制，已直接托管于 [**GitHub Releases**](https://github.com/xinkailin3-lab/harmonic-geometry-video/releases/latest)（建议佩戴耳机观看）。

---

## 精选画面预览

| Act 1 · 泛音列与傅里叶本轮 | Act 2 · 纯五度利萨茹轨道 (`3 : 2`) | Act 2 · 三全音张力 (`45 : 32`) |
| :---: | :---: | :---: |
| ![泛音列与傅里叶本轮](./assets/01_harmonics_epicycles.jpg) | ![纯五度利萨茹轨道](./assets/02_lissajous_fifth.jpg) | ![三全音张力](./assets/03_lissajous_tritone.jpg) |
| **Act 3 · 克拉尼本征模态 `(2, 5)`** | **Act 3 · 克拉尼本征模态 `(4, 7)`** | **Act 4 · 谐波玫瑰曼陀罗高潮** |
| ![克拉尼本征模态 2,5](./assets/04_chladni_mode25.jpg) | ![克拉尼本征模态 4,7](./assets/05_chladni_mode47.jpg) | ![谐波玫瑰曼陀罗](./assets/06_climax_mandala.jpg) |

---

## 视频结构与数学物理内容

全片时长 **96.0 秒**（5,760 帧，1920×1080 @ 60 fps，基频 $A_3 = 220\text{ Hz}$），所有声波参数与视觉几何由 [`timeline.py`](./timeline.py) 统一驱动：

| 篇章 | 时间区间 | 数学 / 声学主题 | 视觉与声音实现 |
| :--- | :--- | :--- | :--- |
| **Act 1** | `0:00 – 0:18` | 泛音列与傅里叶级数 (`1f`–`6f`) | 叠加振动弦波形与逐级旋转的傅里叶本轮，对应 1–6 倍整数谐波依次入场 |
| **Act 2** | `0:18 – 0:44` | 纯律音程与 3D 利萨茹轨道 | 依次演绎 `1:1` 同度、`2:1` 纯八度、`3:2` 纯五度、`5:4` 大三度、`45:32` 三全音张力与 `4:5:6` 大三和弦解决 |
| **Act 3** | `0:44 – 1:08` | 二维克拉尼（Chladni）驻波图样 | 实时 GLSL 驻波场驱动 22,000 粒物理沙粒向节线聚集，依次切换 `(1,3)`、`(2,5)`、`(3,5)`、`(4,7)`、`(5,8)` 本征模态 |
| **Act 4** | `1:08 – 1:36` | 谐波玫瑰曼陀罗与尾声 | 径向 FFT 频谱光环 + 多层谐波玫瑰几何高潮，随乐句淡出收束 |

---

## 渲染管线与目录说明

```text
harmonic-geometry-video/
├── timeline.py                   # 共享时间轴、纯律音程、克拉尼模态与字幕定义
├── audio_engine.py               # 48 kHz 24-bit 物理合成音轨 + 60 fps 音频特征提取
├── overlay_renderer.py           # 状态缓存式高清字幕与科学 HUD 叠加层渲染器
├── render_video.py               # ModernGL 3.3 HDR 离线渲染管线 + FFmpeg 管道编码
├── make_cover.py                 # 纯净无 HUD 高潮帧 + 海报级排版 B 站 16:9 封面生成
├── B站封面_当数学开始唱歌_16x9.png  # 成品 16:9 B 站封面（1920×1080）
├── assets/                       # README 展示用精选 1080p 预览图
└── requirements.txt              # Python 依赖清单
```

### 技术亮点
- **多通道 GPU HDR 管线**：ModernGL 3.3 Core 离线 `RGBA16F` 渲染，包含解析高斯抗锯齿发光丝带、22,000 粒物理粒子系统、四分之一分辨率双通可分离高斯 Bloom、ACES 电影级色调映射与张力联动色差。
- **亚毫秒级音画锁定**：`audio_engine.py` 直接由数学公式合成 48 kHz 24-bit 立体声原声与算法大厅混响，同时导出逐帧 60 fps FFT 频谱、频段能量、实时波形切片与节拍包络到 `audio_features.npz`。
- **零外部视频软件依赖**：RGB24 原始帧直接通过管道送入 FFmpeg 编码为 `libx264 (CRF 16, BT.709)` + `AAC 320 kbps` 成片。

---

## 本地复现指南

### 环境要求
- Python 3.10+ 与支持 OpenGL 3.3+ 的显卡（推荐独立 GPU）
- 字体依赖（`overlay_renderer.py` 默认读取 Windows 字体路径，非 Windows 系统可修改文件顶部的 `FONT_SERIF` / `FONT_SANS` / `FONT_MONO` 常量）：
  - `NotoSerifSC-VF.ttf`（思源宋体可变字体）
  - `NotoSansSC-VF.ttf`（思源黑体可变字体）
  - `consola.ttf`（Consolas 等宽字体）

### 运行步骤

```bash
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
# Windows PowerShell 激活：
.\.venv\Scripts\Activate.ps1
# Linux / macOS 激活：
# source .venv/bin/activate
pip install -r requirements.txt

# 2. 合成 96 秒立体声原声带与 60 fps 音频特征（生成 soundtrack.wav & audio_features.npz）
python audio_engine.py

# 3. （可选）快速渲染 9 张关键帧预览图至 previews/
python render_video.py --preview

# 4. 渲染完整 1080p 60fps 成片（输出 当数学开始唱歌_1080p60.mp4）
python render_video.py

# 5. （可选）重新生成 16:9 B 站封面
python make_cover.py
```

---

## 成片技术参数

- **分辨率 / 帧率**：1920 × 1080 · 60 fps
- **时长**：01:36（96.0 s / 5,760 帧）
- **视频编码**：H.264 (`libx264`, `-crf 16`, `yuv420p`, BT.709, `+faststart`)
- **音频编码**：AAC-LC 320 kbps · 48 kHz 立体声
