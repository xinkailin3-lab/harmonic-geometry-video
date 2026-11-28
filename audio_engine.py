"""Physical & cinematic audio synthesis engine for 'The Geometry of Harmony'.

Synthesizes a 96-second, 48 kHz 24-bit stereo soundtrack directly from
mathematical waveforms, Just Intonation intervals, Chladni chord progressions,
and algorithmic hall reverb. Also exports frame-accurate 60 fps audio features
(FFT spectrum, band energies, real waveform slices, beat/onset impulses) so the
GPU shader stays locked to the audio at sub-millisecond precision.
"""

import os
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
import soundfile as sf

from timeline import (
    FPS,
    DURATION,
    TOTAL_FRAMES,
    SAMPLE_RATE,
    BASE_FREQ,
    HARMONIC_ONSETS,
    LISSAJOUS_STAGES,
    CHLADNI_STAGES,
)

N_SAMPLES = int(SAMPLE_RATE * DURATION)


def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def add_stereo(buf: np.ndarray, start_s: float, signal: np.ndarray, pan: float = 0.0, gain: float = 1.0):
    """Mix mono or stereo signal into master stereo buffer with equal-power panning."""
    i0 = int(round(start_s * SAMPLE_RATE))
    if i0 >= N_SAMPLES:
        return
    if signal.ndim == 1:
        n = min(len(signal), N_SAMPLES - max(i0, 0))
        src_offset = max(0, -i0)
        dst_start = max(0, i0)
        if n <= 0:
            return
        seg = signal[src_offset:src_offset + n] * gain
        angle = (pan + 1.0) * 0.25 * np.pi
        buf[dst_start:dst_start + n, 0] += seg * np.cos(angle)
        buf[dst_start:dst_start + n, 1] += seg * np.sin(angle)
    else:
        n = min(signal.shape[0], N_SAMPLES - max(i0, 0))
        src_offset = max(0, -i0)
        dst_start = max(0, i0)
        if n <= 0:
            return
        buf[dst_start:dst_start + n] += signal[src_offset:src_offset + n] * gain


def smooth_envelope(n: int, attack_s: float, release_s: float) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    a = min(int(attack_s * SAMPLE_RATE), n // 2)
    r = min(int(release_s * SAMPLE_RATE), n // 2)
    if a > 1:
        env[:a] = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, a))
    if r > 1:
        env[-r:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, r))
    return env


def synth_bell_pluck(freq: float, dur: float, brightness: float = 0.7, stereo_width: float = 0.0018) -> np.ndarray:
    """Crystalline glass-harp / electric piano harmonic pluck with stereo shimmer."""
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    out = np.zeros((n, 2), dtype=np.float64)

    # Slight stereo detune for lush space
    detunes = [1.0 - stereo_width, 1.0 + stereo_width]
    partials = [
        (1.0, 1.00, 1.8),
        (2.0, 0.36 * brightness, 3.2),
        (3.0, 0.16 * brightness, 5.0),
        (4.0, 0.08 * brightness, 7.5),
        (5.0, 0.04 * brightness, 10.0),
        (2.756, 0.09 * brightness, 26.0),  # tiny metallic hammer transient
    ]

    attack = 1.0 - np.exp(-t / 0.006)
    tail_fade = smooth_envelope(n, 0.004, min(0.25, dur * 0.25))

    for ch in range(2):
        sig = np.zeros(n, dtype=np.float64)
        d = detunes[ch]
        for mult, amp, decay in partials:
            f = freq * mult * d
            if f < SAMPLE_RATE * 0.42:
                phase = 2.0 * np.pi * f * t + (0.37 * ch * mult)
                sig += amp * np.sin(phase) * np.exp(-t * decay)
        out[:, ch] = sig * attack * tail_fade

    return out


def synth_warm_pad(freqs: list, dur: float, attack_s: float = 0.8, release_s: float = 1.2,
                   cutoff_hz: float = 1800.0) -> np.ndarray:
    """Velvety cinematic string/analog pad with slow breathing modulation."""
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    out = np.zeros((n, 2), dtype=np.float64)

    for idx, f0 in enumerate(freqs):
        pan = -0.45 + 0.9 * (idx / max(1, len(freqs) - 1))
        angle = (pan + 1.0) * 0.25 * np.pi
        l_gain, r_gain = np.cos(angle), np.sin(angle)

        # 3 detuned voices per note
        voice_l = np.zeros(n, dtype=np.float64)
        voice_r = np.zeros(n, dtype=np.float64)
        for v_idx, cents in enumerate((-6.5, 0.0, 6.5)):
            f = f0 * (2.0 ** (cents / 1200.0))
            vibrato = 1.0 + 0.0012 * np.sin(2.0 * np.pi * (0.28 + 0.07 * idx) * t + v_idx)
            phase = 2.0 * np.pi * np.cumsum(f * vibrato) / SAMPLE_RATE
            w = (
                1.00 * np.sin(phase)
                + 0.34 * np.sin(2.0 * phase + 0.4)
                + 0.14 * np.sin(3.0 * phase + 0.9)
                + 0.06 * np.sin(4.0 * phase + 1.3)
            )
            if v_idx == 0:
                voice_l += w * 0.45
                voice_r += w * 0.25
            elif v_idx == 1:
                voice_l += w * 0.35
                voice_r += w * 0.35
            else:
                voice_l += w * 0.25
                voice_r += w * 0.45

        out[:, 0] += voice_l * l_gain
        out[:, 1] += voice_r * r_gain

    out /= max(1.0, len(freqs) * 0.65)
    sos = butter(2, min(cutoff_hz, SAMPLE_RATE * 0.4) / (SAMPLE_RATE * 0.5), btype="low", output="sos")
    out[:, 0] = sosfilt(sos, out[:, 0])
    out[:, 1] = sosfilt(sos, out[:, 1])

    env = smooth_envelope(n, attack_s, release_s)
    out *= env[:, None]
    return out


def synth_pure_tone(freq: float, dur: float, attack_s: float = 0.25, release_s: float = 0.35,
                    warmth: float = 0.12) -> np.ndarray:
    """Clean, transparent tone for demonstrating harmonics & intervals clearly."""
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    env = smooth_envelope(n, attack_s, release_s)
    # Gentle slow amplitude breath
    breath = 1.0 + 0.03 * np.sin(2.0 * np.pi * 0.4 * t)
    sig_l = np.sin(2.0 * np.pi * freq * t) + warmth * np.sin(2.0 * np.pi * freq * 2.0 * t + 0.15)
    sig_r = np.sin(2.0 * np.pi * (freq * 1.0004) * t + 0.2) + warmth * np.sin(2.0 * np.pi * freq * 2.0 * t + 0.35)
    out = np.stack([sig_l, sig_r], axis=1) * (env * breath)[:, None]
    return out


def synth_soft_kick(dur: float = 0.42) -> np.ndarray:
    """Deep, round, cinematic pulse kick (never harsh)."""
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    f_t = 44.0 + 68.0 * np.exp(-t * 28.0)
    phase = 2.0 * np.pi * np.cumsum(f_t) / SAMPLE_RATE
    amp = np.exp(-t * 8.5) * (1.0 - np.exp(-t / 0.004))
    sig = np.tanh(1.35 * np.sin(phase) * amp)
    return sig


def synth_shimmer_hat(dur: float = 0.09, rng: np.random.Generator = None) -> np.ndarray:
    """Delicate high-frequency stardust percussion."""
    if rng is None:
        rng = np.random.default_rng(42)
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    noise = rng.standard_normal(n)
    sos = butter(3, [6500.0 / (SAMPLE_RATE * 0.5), 13500.0 / (SAMPLE_RATE * 0.5)], btype="band", output="sos")
    sig = sosfilt(sos, noise) * np.exp(-t * 42.0) * (1.0 - np.exp(-t / 0.002))
    return sig


def synth_celesta_lead(freq: float, dur: float) -> np.ndarray:
    """Expressive glowing bell/flute lead for the Act 4 climax melody."""
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    vib = 1.0 + 0.0022 * np.sin(2.0 * np.pi * 4.8 * t) * (1.0 - np.exp(-t * 3.0))
    phase = 2.0 * np.pi * np.cumsum(freq * vib) / SAMPLE_RATE

    body = (
        1.00 * np.sin(phase) * np.exp(-t * 0.9)
        + 0.35 * np.sin(2.0 * phase + 0.2) * np.exp(-t * 2.2)
        + 0.14 * np.sin(3.0 * phase + 0.5) * np.exp(-t * 4.2)
        + 0.08 * np.sin(4.0 * phase) * np.exp(-t * 8.0)
    )
    env = smooth_envelope(n, 0.025, min(0.35, dur * 0.3))
    sig = body * env
    return np.stack([sig, np.roll(sig, 14)], axis=1)


def apply_hall_reverb(dry: np.ndarray, wet_mix: float = 0.28, decay_s: float = 2.6) -> np.ndarray:
    """Stereo algorithmic hall reverb via FFT convolution with frequency damping."""
    rng = np.random.default_rng(20261124)
    ir_len = int(decay_s * SAMPLE_RATE)
    t = np.arange(ir_len, dtype=np.float64) / SAMPLE_RATE

    # Pre-delay (18 ms) + smooth velvet density buildup
    pre_delay = int(0.018 * SAMPLE_RATE)
    ir = np.zeros((ir_len, 2), dtype=np.float64)

    for ch in range(2):
        noise = rng.standard_normal(ir_len - pre_delay)
        # Split into warm low-mid tail and faster-decaying bright tail
        sos_low = butter(2, 2400.0 / (SAMPLE_RATE * 0.5), btype="low", output="sos")
        sos_high = butter(2, [2400.0 / (SAMPLE_RATE * 0.5), 7500.0 / (SAMPLE_RATE * 0.5)], btype="band", output="sos")
        t_tail = t[:ir_len - pre_delay]
        buildup = 1.0 - np.exp(-t_tail * 28.0)
        low_tail = sosfilt(sos_low, noise) * np.exp(-t_tail * 2.1) * buildup
        high_tail = sosfilt(sos_high, noise) * np.exp(-t_tail * 4.8) * buildup * 0.45
        tail = low_tail + high_tail

        # Add a few crisp early reflections
        for ref_ms, ref_g in ((22, 0.24), (37, 0.18), (53, 0.14), (71, 0.10)):
            idx = int((ref_ms + ch * 3.5) * 0.001 * SAMPLE_RATE)
            if idx < len(tail):
                tail[idx] += ref_g * (1.0 if ch == 0 else -1.0)

        ir[pre_delay:, ch] = tail

    # Normalize IR energy
    ir /= np.sqrt(np.mean(ir ** 2) * ir_len) * 2.8

    wet = np.zeros_like(dry)
    for ch in range(2):
        conv = fftconvolve(dry[:, ch], ir[:, ch], mode="full")[:N_SAMPLES]
        wet[:, ch] = conv

    # High-pass the wet reverb slightly to keep sub-bass clean and tight
    sos_hp = butter(2, 95.0 / (SAMPLE_RATE * 0.5), btype="high", output="sos")
    wet[:, 0] = sosfilt(sos_hp, wet[:, 0])
    wet[:, 1] = sosfilt(sos_hp, wet[:, 1])

    return dry * (1.0 - wet_mix * 0.25) + wet * wet_mix


def compose_soundtrack() -> tuple[np.ndarray, np.ndarray]:
    """Compose the complete 96-second soundtrack and beat-impulse timeline."""
    dry_reverb_send = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    dry_direct = np.zeros((N_SAMPLES, 2), dtype=np.float64)
    beat_impulses = np.zeros(TOTAL_FRAMES, dtype=np.float32)

    def mark_impulse(time_s: float, strength: float = 1.0):
        f = int(round(time_s * FPS))
        if 0 <= f < TOTAL_FRAMES:
            beat_impulses[f] = max(beat_impulses[f], strength)

    rng = np.random.default_rng(777)

    # =========================================================================
    # ACT 1 (0.0s - 18.0s): Fundamental A3 = 220 Hz + Harmonic Series 1f..6f
    # =========================================================================
    # Subtle cosmic sub-drone (A1 = 55 Hz + A2 = 110 Hz)
    sub_act1 = synth_warm_pad([55.0, 110.0], 18.6, attack_s=2.0, release_s=1.8, cutoff_hz=320.0)
    add_stereo(dry_direct, 0.0, sub_act1, gain=0.16)

    # Gentle shimmer bell at title appearance
    add_stereo(dry_reverb_send, 1.2, synth_bell_pluck(880.0, 4.5, brightness=0.55), gain=0.12)
    mark_impulse(1.2, 0.55)

    # Add each harmonic partial exactly on HARMONIC_ONSETS
    for onset_s, n_harm, amp in HARMONIC_ONSETS:
        freq = BASE_FREQ * n_harm
        dur = 18.4 - onset_s
        if dur <= 0.2:
            continue
        # Sustained pure partial
        tone = synth_pure_tone(freq, dur, attack_s=0.45 if n_harm == 1 else 0.18, release_s=1.2, warmth=0.04)
        add_stereo(dry_reverb_send, onset_s, tone, gain=0.18 * amp)

        # Crystalline pluck accent when each overtone lights up
        if n_harm >= 2:
            pluck = synth_bell_pluck(freq, 3.6, brightness=0.8)
            add_stereo(dry_reverb_send, onset_s, pluck, gain=0.16 * (0.65 + 0.35 * amp))
            mark_impulse(onset_s, 0.72)

    # Warm blooming swell right before Act 2
    swell1 = synth_warm_pad([220.0, 330.0, 440.0, 550.0], 5.0, attack_s=2.2, release_s=1.8, cutoff_hz=1500.0)
    add_stereo(dry_reverb_send, 14.2, swell1, gain=0.22)

    # =========================================================================
    # ACT 2 (18.0s - 44.0s): Lissajous Consonance, Tritone Tension & Resolution
    # =========================================================================
    for idx, st in enumerate(LISSAJOUS_STAGES):
        dur = st.end - st.start
        mark_impulse(st.start, 0.85 if st.dissonance < 0.5 else 1.0)

        if st.dissonance < 0.5 and idx < 5:
            # Pure interval presentation: clear sustained dyad + crystalline bell strike
            t1 = synth_pure_tone(st.f1, dur + 0.5, attack_s=0.28, release_s=0.65, warmth=0.09)
            t2 = synth_pure_tone(st.f2, dur + 0.5, attack_s=0.28, release_s=0.65, warmth=0.09)
            add_stereo(dry_reverb_send, st.start, t1, gain=0.18)
            add_stereo(dry_reverb_send, st.start, t2, gain=0.17)

            # Pluck highlight on both notes (slightly arpeggiated by 60ms for musical grace)
            add_stereo(dry_reverb_send, st.start, synth_bell_pluck(st.f1 * 2.0, 3.2, 0.75), gain=0.14)
            add_stereo(dry_reverb_send, st.start + 0.08, synth_bell_pluck(st.f2 * 2.0, 3.2, 0.8), gain=0.14)

            # Warm supporting bass pad
            pad = synth_warm_pad([110.0, st.f1, st.f2], dur + 0.6, attack_s=0.6, release_s=0.8, cutoff_hz=1100.0)
            add_stereo(dry_reverb_send, st.start, pad, gain=0.16)

        elif st.dissonance >= 0.5:
            # TRITONE (45:32) TENSION: eerie beating + suspenseful sub pulse
            t1 = synth_pure_tone(st.f1, dur + 0.15, attack_s=0.15, release_s=0.35, warmth=0.22)
            t2 = synth_pure_tone(st.f2, dur + 0.15, attack_s=0.15, release_s=0.35, warmth=0.24)
            # Subtle beating detuned twin creates unmistakable audible shudder
            t2_beat = synth_pure_tone(st.f2 + 2.8, dur + 0.1, attack_s=0.25, release_s=0.35, warmth=0.18)
            add_stereo(dry_reverb_send, st.start, t1, gain=0.19)
            add_stereo(dry_reverb_send, st.start, t2, gain=0.18)
            add_stereo(dry_reverb_send, st.start, t2_beat, gain=0.09)

            # Dark tense low drone (A1 + D#2 tritone bass)
            dark_pad = synth_warm_pad([55.0, 77.78, 220.0, 309.38], dur + 0.1, attack_s=0.35, release_s=0.35, cutoff_hz=900.0)
            add_stereo(dry_reverb_send, st.start, dark_pad, gain=0.22)

            # Tense heartbeat sub-pulses
            for b in range(6):
                bt = st.start + b * 0.82
                if bt < st.end - 0.3:
                    add_stereo(dry_direct, bt, synth_soft_kick(0.35), pan=0.0, gain=0.22 + 0.03 * b)
                    mark_impulse(bt, 0.55)
        else:
            # 39.5s - 44.0s: CATHARTIC RESOLUTION into luminous A Major (4:5:6)
            res_pad = synth_warm_pad(
                [110.0, 165.0, 220.0, 275.0, 330.0, 440.0],
                dur + 1.4, attack_s=0.18, release_s=1.4, cutoff_hz=2600.0
            )
            add_stereo(dry_reverb_send, st.start, res_pad, gain=0.34)
            # Shimmering ascending A-major harp cascade
            cascade = [220.0, 275.0, 330.0, 440.0, 550.0, 660.0, 880.0]
            for i, f in enumerate(cascade):
                add_stereo(dry_reverb_send, st.start + i * 0.065, synth_bell_pluck(f, 3.8, 0.85), gain=0.14)
            add_stereo(dry_direct, st.start, synth_soft_kick(0.45), gain=0.32)

    # =========================================================================
    # ACT 3 (44.0s - 68.0s): Chladni Resonance Plate — Arpeggiated Wonder
    # =========================================================================
    # 5 chord blocks aligned exactly with CHLADNI_STAGES
    chladni_chords = [
        # (bass, pad_notes, arp_notes)
        (110.0, [220.0, 277.18, 329.63, 493.88], [220.0, 329.63, 440.0, 493.88, 554.37, 659.25]),  # Aadd9
        (92.50, [185.00, 277.18, 329.63, 440.0], [185.00, 277.18, 329.63, 440.0, 554.37, 659.25]),  # F#m7
        (73.42, [146.83, 220.0, 277.18, 369.99], [293.66, 369.99, 440.0, 554.37, 659.25, 739.99]),  # Dmaj9
        (82.41, [164.81, 246.94, 329.63, 415.30], [329.63, 415.30, 493.88, 659.25, 739.99, 830.61]),  # E6/9
        (110.0, [220.0, 293.66, 329.63, 493.88], [220.0, 329.63, 440.0, 493.88, 587.33, 659.25, 880.0]),  # A -> E7sus4 lift
    ]

    step_s = 0.30  # crisp flowing 8th-note motion (100 BPM = 0.60s per beat)
    for st_idx, st in enumerate(CHLADNI_STAGES):
        dur = st.end - st.start
        bass_f, pad_notes, arp_notes = chladni_chords[st_idx]

        # Strong visual+sonic transient on each eigenmode switch
        mark_impulse(st.start, 0.95)
        add_stereo(dry_direct, st.start, synth_soft_kick(0.42), gain=0.30)

        # Warm evolving pad
        pad = synth_warm_pad([bass_f] + pad_notes, dur + 0.8, attack_s=0.35, release_s=0.9, cutoff_hz=2000.0 + 250.0 * st_idx)
        add_stereo(dry_reverb_send, st.start, pad, gain=0.26)

        # Sparkling glass-harp arpeggio
        t_cur = st.start
        n_idx = 0
        while t_cur < st.end - 0.05:
            note_f = arp_notes[n_idx % len(arp_notes)]
            # Occasional octave sparkle on higher stages
            if st_idx >= 3 and (n_idx % 4 == 3):
                note_f *= 2.0
            pan = 0.45 * np.sin(n_idx * 0.9)
            pluck = synth_bell_pluck(note_f, 2.2, brightness=0.72 + 0.05 * st_idx)
            # Apply slight panning by scaling L/R
            pluck[:, 0] *= np.cos((pan + 1.0) * 0.25 * np.pi)
            pluck[:, 1] *= np.sin((pan + 1.0) * 0.25 * np.pi)
            add_stereo(dry_reverb_send, t_cur, pluck, gain=0.145)

            # Gentle heartbeat pulse on beats (every 2 steps = 0.6s) from stage 1 onward
            if st_idx >= 1 and (n_idx % 2 == 0):
                add_stereo(dry_direct, t_cur, synth_soft_kick(0.36), gain=0.22 + 0.02 * st_idx)
                mark_impulse(t_cur, 0.55)
            # Subtle stardust hi-hat on off-beats from stage 2 onward
            if st_idx >= 2 and (n_idx % 2 == 1):
                add_stereo(dry_reverb_send, t_cur, synth_shimmer_hat(0.08, rng), pan=0.25 * ((n_idx % 4) - 1.5), gain=0.055)

            t_cur += step_s
            n_idx += 1

    # =========================================================================
    # ACT 4 (68.0s - 84.5s): Cosmic Resonance Finale — Full Polyphonic Climax
    # =========================================================================
    beat_s = 0.60  # 100 BPM
    # 7 two-bar / one-bar sweeping harmonic progression:
    # Dmaj7 -> E -> C#m7 -> F#m7 -> Dmaj7 -> E -> Amaj9 (resolves at 84.0s)
    climax_chords = [
        (68.0, 70.4, 73.42, [146.83, 220.0, 277.18, 369.99, 440.0], [293.66, 369.99, 440.0, 554.37, 659.25, 739.99]),
        (70.4, 72.8, 82.41, [164.81, 246.94, 329.63, 415.30, 493.88], [329.63, 415.30, 493.88, 659.25, 739.99, 830.61]),
        (72.8, 75.2, 69.30, [138.59, 207.65, 246.94, 329.63, 415.30], [277.18, 329.63, 415.30, 493.88, 659.25, 830.61]),
        (75.2, 77.6, 92.50, [185.00, 220.0, 277.18, 329.63, 440.0], [369.99, 440.0, 554.37, 659.25, 739.99, 880.0]),
        (77.6, 80.0, 73.42, [146.83, 220.0, 277.18, 369.99, 554.37], [293.66, 440.0, 554.37, 659.25, 739.99, 880.0]),
        (80.0, 82.4, 82.41, [164.81, 246.94, 329.63, 415.30, 493.88], [329.63, 415.30, 493.88, 659.25, 830.61, 987.77]),
        (82.4, 84.4, 110.0, [220.0, 277.18, 329.63, 415.30, 493.88], [440.0, 554.37, 659.25, 830.61, 987.77, 1108.73]),
    ]

    for c_idx, (c_start, c_end, bass_f, pad_notes, arp_notes) in enumerate(climax_chords):
        dur = c_end - c_start
        mark_impulse(c_start, 1.0)
        # Lush wide orchestral pad + deep warm sub-bass
        pad = synth_warm_pad([bass_f, bass_f * 2.0] + pad_notes, dur + 0.9, attack_s=0.18, release_s=0.9, cutoff_hz=3200.0)
        add_stereo(dry_reverb_send, c_start, pad, gain=0.32)

        # Flowing 16th-note starlight arpeggios (0.15s)
        t_cur = c_start
        step16 = 0.15
        k = 0
        while t_cur < c_end - 0.03:
            f_note = arp_notes[k % len(arp_notes)]
            pan = 0.62 * np.sin(k * 0.72 + c_idx)
            pluck = synth_bell_pluck(f_note, 1.8, brightness=0.85)
            pluck[:, 0] *= np.cos((pan + 1.0) * 0.25 * np.pi)
            pluck[:, 1] *= np.sin((pan + 1.0) * 0.25 * np.pi)
            add_stereo(dry_reverb_send, t_cur, pluck, gain=0.125)

            # Kick on every beat (every 4 sixteenth notes = 0.6s)
            if k % 4 == 0:
                add_stereo(dry_direct, t_cur, synth_soft_kick(0.42), gain=0.33)
                mark_impulse(t_cur, 0.85 if k == 0 else 0.62)
            # Crisp stardust shimmer on 8th off-beats
            if k % 2 == 1:
                add_stereo(dry_reverb_send, t_cur, synth_shimmer_hat(0.075, rng), pan=0.35 * ((k % 4) - 1.5), gain=0.065)

            t_cur += step16
            k += 1

    # Soaring emotional Celesta/Flute melody over Act 4 (A major pentatonic/lyrical motif)
    melody = [
        # (start_s, freq_hz, dur_s, gain)
        (68.0, 880.00, 1.15, 0.20),   # A5
        (69.2, 987.77, 0.58, 0.18),   # B5
        (69.8, 1108.73, 0.60, 0.21),  # C#6
        (70.4, 987.77, 1.15, 0.20),   # B5
        (71.6, 830.61, 1.15, 0.19),   # G#5
        (72.8, 880.00, 1.15, 0.20),   # A5
        (74.0, 659.25, 1.15, 0.18),   # E5
        (75.2, 739.99, 1.70, 0.21),   # F#5
        (77.0, 880.00, 0.60, 0.19),   # A5
        (77.6, 1108.73, 1.15, 0.23),  # C#6
        (78.8, 1318.51, 1.15, 0.24),  # E6 (peak!)
        (80.0, 1174.66, 0.60, 0.21),  # D6
        (80.6, 1108.73, 0.60, 0.21),  # C#6
        (81.2, 987.77, 1.15, 0.21),   # B5
        (82.4, 880.00, 2.20, 0.22),   # A5 (graceful landing)
    ]
    for m_start, m_freq, m_dur, m_gain in melody:
        lead = synth_celesta_lead(m_freq, m_dur)
        add_stereo(dry_reverb_send, m_start, lead, gain=m_gain)

    # =========================================================================
    # EPILOGUE (84.0s - 96.0s): Luminous Amaj9 Resolution fading into Starlight
    # =========================================================================
    mark_impulse(84.4, 0.75)
    final_pad = synth_warm_pad(
        [55.0, 110.0, 220.0, 277.18, 329.63, 415.30, 493.88],
        11.2, attack_s=0.4, release_s=5.5, cutoff_hz=1800.0
    )
    add_stereo(dry_reverb_send, 84.4, final_pad, gain=0.30)

    # Final delicate harp notes returning to pure A3 = 220 Hz
    epilogue_notes = [
        (84.4, 659.25, 4.5, 0.14),
        (85.0, 554.37, 4.5, 0.13),
        (85.8, 493.88, 4.5, 0.12),
        (86.8, 440.00, 5.2, 0.13),
        (88.2, 220.00, 6.2, 0.15),
    ]
    for nt, nf, nd, ng in epilogue_notes:
        add_stereo(dry_reverb_send, nt, synth_bell_pluck(nf, nd, brightness=0.55), gain=ng)

    # Lone fading fundamental string tone mirroring Act 1
    lone_end = synth_pure_tone(220.0, 7.2, attack_s=1.2, release_s=4.2, warmth=0.05)
    add_stereo(dry_reverb_send, 88.0, lone_end, gain=0.14)

    # =========================================================================
    # MASTERING: Hall Reverb + Gentle Warm Saturation + Loudness Normalization
    # =========================================================================
    print("Applying stereo hall reverb...")
    reverbed = apply_hall_reverb(dry_reverb_send, wet_mix=0.34, decay_s=2.8)
    master = reverbed + dry_direct

    # Clean fade-in (0.4s) & fade-out (2.2s)
    master *= smooth_envelope(N_SAMPLES, 0.4, 2.2)[:, None]

    # Gentle soft-knee mastering limiter & peak normalize to -1.0 dBFS (~0.891)
    peak = np.max(np.abs(master))
    if peak > 1e-6:
        master = master / peak * 0.96
    master = np.tanh(master * 1.12) / np.tanh(1.12) * 0.891

    # Smooth beat impulses into natural decay envelopes
    smooth_imp = np.zeros(TOTAL_FRAMES, dtype=np.float32)
    val = 0.0
    for f in range(TOTAL_FRAMES):
        val = max(val * 0.86, float(beat_impulses[f]))
        smooth_imp[f] = val

    return master.astype(np.float32), smooth_imp


def extract_frame_features(stereo: np.ndarray, beat_env: np.ndarray) -> dict:
    """Compute 60 fps audio-reactive features directly from the rendered soundtrack."""
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    spf = SAMPLE_RATE / FPS  # 800 samples per frame
    fft_size = 2048
    window = np.hanning(fft_size)
    freqs = np.fft.rfftfreq(fft_size, 1.0 / SAMPLE_RATE)

    # 64 log-spaced spectral bins from 40 Hz to 10 kHz
    n_bins = 64
    edges = np.geomspace(40.0, 10000.0, n_bins + 1)
    bin_masks = []
    for b in range(n_bins):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not np.any(mask):
            idx = int(np.argmin(np.abs(freqs - 0.5 * (edges[b] + edges[b + 1]))))
            mask[idx] = True
        bin_masks.append(mask)

    rms = np.zeros(TOTAL_FRAMES, dtype=np.float32)
    bass = np.zeros(TOTAL_FRAMES, dtype=np.float32)
    mid = np.zeros(TOTAL_FRAMES, dtype=np.float32)
    high = np.zeros(TOTAL_FRAMES, dtype=np.float32)
    fft_bins = np.zeros((TOTAL_FRAMES, n_bins), dtype=np.float32)
    waveforms = np.zeros((TOTAL_FRAMES, 256), dtype=np.float32)

    bass_mask = (freqs >= 35.0) & (freqs < 200.0)
    mid_mask = (freqs >= 200.0) & (freqs < 1600.0)
    high_mask = (freqs >= 1600.0) & (freqs < 9000.0)

    for f in range(TOTAL_FRAMES):
        center = int(round((f + 0.5) * spf))
        i0 = center - fft_size // 2
        i1 = i0 + fft_size
        seg = np.zeros(fft_size, dtype=np.float32)
        s0 = max(0, i0)
        s1 = min(N_SAMPLES, i1)
        if s1 > s0:
            seg[s0 - i0:s1 - i0] = mono[s0:s1]

        rms[f] = np.sqrt(np.mean(seg ** 2))
        spec = np.abs(np.fft.rfft(seg * window)) / (fft_size * 0.25)

        bass[f] = np.mean(spec[bass_mask])
        mid[f] = np.mean(spec[mid_mask])
        high[f] = np.mean(spec[high_mask])

        for b in range(n_bins):
            fft_bins[f, b] = np.mean(spec[bin_masks[b]])

        # Capture a phase-stable 256-sample waveform slice (~5.3 ms) for scope rendering
        w0 = max(0, min(N_SAMPLES - 512, center - 256))
        wseg = mono[w0:w0 + 512]
        # Zero-crossing lock (rising edge) for smooth visual wave stability
        zc = np.where((wseg[:-1] <= 0.0) & (wseg[1:] > 0.0))[0]
        start_zc = int(zc[0]) if len(zc) > 0 and zc[0] < 256 else 0
        waveforms[f] = wseg[start_zc:start_zc + 256]

    # Normalize & apply temporal smoothing so visuals feel silky rather than jittery
    def smooth_norm(arr: np.ndarray, alpha: float = 0.28) -> np.ndarray:
        mx = np.percentile(arr, 99.2) + 1e-6
        normed = np.clip(arr / mx, 0.0, 1.35)
        out = np.zeros_like(normed)
        cur = 0.0
        for i in range(len(normed)):
            cur = cur * (1.0 - alpha) + normed[i] * alpha
            out[i] = cur
        return out

    rms_s = smooth_norm(rms, 0.30)
    bass_s = smooth_norm(bass, 0.36)
    mid_s = smooth_norm(mid, 0.28)
    high_s = smooth_norm(high, 0.32)

    # Log-compress and smooth FFT bins
    fft_log = np.log1p(fft_bins * 18.0)
    fft_log /= (np.percentile(fft_log, 99.5) + 1e-6)
    fft_log = np.clip(fft_log, 0.0, 1.2)
    for f in range(1, TOTAL_FRAMES):
        fft_log[f] = fft_log[f - 1] * 0.68 + fft_log[f] * 0.32

    return {
        "rms": rms_s.astype(np.float32),
        "bass": bass_s.astype(np.float32),
        "mid": mid_s.astype(np.float32),
        "high": high_s.astype(np.float32),
        "beat": beat_env.astype(np.float32),
        "fft": fft_log.astype(np.float32),
        "waveform": waveforms.astype(np.float32),
    }


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    wav_path = os.path.join(out_dir, "soundtrack.wav")
    feat_path = os.path.join(out_dir, "audio_features.npz")

    print("Synthesizing 96-second soundtrack...")
    stereo, beat_env = compose_soundtrack()
    sf.write(wav_path, stereo, SAMPLE_RATE, subtype="PCM_24")

    rms_db = 20.0 * np.log10(np.sqrt(np.mean(stereo ** 2)) + 1e-9)
    peak_db = 20.0 * np.log10(np.max(np.abs(stereo)) + 1e-9)
    print(f"Saved {wav_path} | Peak: {peak_db:.2f} dBFS | Integrated RMS: {rms_db:.2f} dBFS")

    print("Extracting 60fps audio-reactive features...")
    feats = extract_frame_features(stereo, beat_env)
    np.savez_compressed(feat_path, **feats)
    print(f"Saved {feat_path} | Frames: {TOTAL_FRAMES}")


if __name__ == "__main__":
    main()
