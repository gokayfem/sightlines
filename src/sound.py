"""An original, data-panned electronic score. No sound samples or third-party music."""

import numpy as np
from numpy import cos, exp, pi, sin
from scipy.io.wavfile import write
from scipy.signal import butter, fftconvolve, sosfilt

r = np.random.default_rng(71)
sr = 48000
length = 26.4
T = np.arange(round(sr * length)) / sr
n = len(T)
tracks = np.load("cache/records.npz")
shares = np.array([(tracks[k][:, 9] < -0.174).mean() for k in tracks.files])
bed = np.zeros((n, 2))
drums = bed.copy()
send = bed.copy()


def time(sec):
    return np.arange(int(sec * sr)) / sr


def section(a, b, x):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def noise(t, l, h):
    x = sosfilt(
        butter(3, [l, h], btype="bandpass", fs=sr, output="sos"), r.normal(size=len(t))
    )
    return x / np.std(x)


def add(at, x, amp, pan=0, wet=0, target=bed):
    k = round(at * sr)
    if k >= n:
        return
    x = x[: n - k]
    w = slice(k, k + len(x))
    y = x[:, None] * amp * np.sqrt(np.array([1 - pan, 1 + pan]))
    target[w] += y
    if wet:
        send[w] += y * wet


def hz(k):
    return 440 * 2 ** ((k - 69) / 12)


def hit(a, k, p, v):
    t = time(1.5)
    f = hz(k)
    p0 = t * f * 2 * pi
    x = (
        sin(p0 + 1.28 * sin(p0 * 1.998) * exp(-t * 24))
        + 0.22 * sin(2.007 * p0) * exp(-t * 7)
        + 0.08 * sin(4.98 * p0) * exp(-t * 14)
    )
    x = x * exp(-5.42 * t) * section(0, 0.0036, t)
    for j in range(4):
        add(a + 0.4125 * j, x, v * 0.34**j, p * (-0.83) ** j, 0.49)


def thump(a, amp):
    t = time(0.67)
    phase = 2 * pi * (45 * t - 2.06 * exp(-46 * t) - 0.59 * exp(-220 * t))
    x = np.tanh(1.57 * sin(phase)) * exp(-7.05 * t)
    x += noise(t, 1600, 5950) * 0.14 * exp(-221 * t)
    add(a, x * section(0, 0.001, t), amp, 0, 0.055, drums)


def timbre(a, d, note, k):
    t = time(d)
    f = hz(note)
    for i in range(3):
        pan = (-0.75, 0, 0.75)[i]
        phase = 2 * pi * f * t * (1.0 + 0.0016 * (1 - i)) + 0.053 * sin(t * 5 + i)
        x = sum(
            sin(phase * j + 0.55 * cos(t * 0.71 + j * 2.75) + i * 0.85) * j**-1.41
            for j in range(1, 9)
        )
        add(a, x * section(0, 0.45, t) * section(d, d - 1.08, t), k, pan, 0.35)


for at, chords in [
    (0, [45, 52, 59, 60, 64]),
    (4.4, [41, 48, 55, 57, 60]),
    (8.8, [40, 47, 52, 55, 59]),
    (13.2, [38, 45, 52, 53, 57]),
    (17.6, [41, 48, 55, 57, 60]),
    (19.8, [45, 52, 59, 60, 64]),
    (24.2, [45, 52, 59, 64]),
]:
    for i, note in enumerate(chords):
        timbre(at, 5.3 if at < 17.6 or at == 19.8 else 3.03, note, 0.041 - i * 0.003)
for i in range(12):
    a = 2.2 * i
    bass = [33, 33, 29, 29, 28, 28, 26, 26, 29, 33, 33, 33][i]
    chord = [
        [69, 76, 71, 72],
        [65, 72, 69, 67],
        [64, 71, 67, 76],
        [62, 69, 64, 65],
        [65, 72, 69, 67],
        [69, 76, 71, 72],
    ][min(i // 2, 5)]
    if i in [9, 10, 11]:
        chord = [69, 76, 71, 72]
    for j, k in enumerate([0, 3, 6, 8, 11, 14]):
        if (i in [0, 8, 11] and j not in [0, 3]) or (i == 7 and j >= 4):
            continue
        t = time(0.62)
        v = 0.22 if j in [0, 3] else 0.128
        f = hz(bass + (12 if j in [2, 4] else 0))
        x = (
            sin(2 * pi * f * t + 1.43 * sin(4 * pi * f * t) * exp(-28 * t))
            + 0.36 * sin(4 * pi * f * t)
            + 0.21 * sin(6 * pi * f * t)
        )
        add(
            a + 0.1375 * k,
            x
            * section(0, 0.009, t)
            * exp(-7 * t)
            * (0.4 + 0.6 * section(0.01, 0.13, t)),
            v,
        )
    if i == 0 or i == 11:
        thump(a, 0.54)
    else:
        for j in [0, 6, 10] if i in [1, 7, 8] else [0, 5, 8, 14]:
            if i == 8 and j != 0:
                continue
            thump(a + 0.1375 * j, 0.52 if j in (0, 8) else 0.32)
    for k in range(16):
        if i in [0, 8, 11] and k % 4 != 0:
            continue
        t = time(0.134)
        pan = 0.47 * sin(k * 2.812)
        env = exp(-t * (48 if k % 4 == 2 else 119)) * section(0, 0.00065, t)
        x = noise(t, 6900, 15600) + 0.19 * sin(2 * pi * 7430 * t)
        add(a + k * 0.1375, x * env, 0.043 if k % 4 == 2 else 0.013, pan, 0.25, drums)
        if k % 8 == 4 and i in [2, 3, 4, 5, 6, 7, 9, 10]:
            t = time(0.39)
            x = noise(t, 820, 8800) * (
                0.6 * exp(-36 * t) + 0.29 * exp(-19 * t)
            ) + 0.49 * sin(2 * pi * 173 * t) * exp(-24 * t)
            add(a + k * 0.1375, x * section(0.0, 0.0012, t), 0.176, 0.04, 0.42, drums)
    for j, k in enumerate([0, 3, 7, 10, 12, 15]):
        if i % 2 == 1 and j == 3:
            continue
        if i in [0, 8, 11] and j > 1:
            continue
        m = chord[[0, 1, 2, 3, 1, 2][j]] + (12 if i >= 9 and j % 2 else 0)
        hit(a + k * 0.1375, m, 0.41 * sin(i + j * 1.7), 0.054 if j else 0.102)
for a in [0.0, 2.44, 12.93, 18.19, 19.8, 21.3, 24.2]:
    t = time(2.1)
    if a:
        u = time(0.91)
        add(
            a - 0.91,
            noise(u, 195, 5519) * section(0, 0.847, u) ** 2 * section(0.91, 0.831, u),
            0.042,
            0.0,
            0.46,
        )
    x = sin(2 * pi * (32 * t - 2.29 * exp(-6 * t))) + 0.24 * sin(2 * pi * 65 * t)
    add(a, x * section(0, 0.011, t) * exp(-1.85 * t), 0.21)
    add(
        a,
        noise(t, 450, 13555) * exp(-4.7 * t) * section(0, 0.009, t),
        0.044,
        0.05,
        0.56,
    )
    for j in range(3):
        u = time(0.108)
        add(
            a + 0.056 * j,
            (sin(2 * pi * (1260 + 315 * j) * u) + 0.22 * sin(2 * pi * 7110 * u))
            * exp(-72 * u)
            * section(0, 0.001, u),
            0.067,
            -0.75 + j * 0.75,
            0.57,
        )
for s in np.arange(0.1, 26.0, 0.1375):
    state = shares[int(25 * s)]
    pan = np.clip(0.79 - 3.53 * state, -0.87, 0.87)
    if r.random() < 0.57:
        continue
    t = time(0.073)
    x = (
        sin(2 * pi * hz(r.choice([93, 88, 95, 100])) * t)
        * section(0.0, 0.002, t)
        * exp(-115 * t)
    )
    add(s, x, 0.027, pan, 0.66)
for j in range(2):
    t = time(2.3)
    ir = noise(t, 188, 8200) * section(0, 0.052, t) * exp(-3.2 * t)
    bed[:, j] += fftconvolve(send[:, j], ir / np.linalg.norm(ir))[:n] * 0.424
mix = bed + drums
mix *= section(0, 0.019, T[:, None]) * section(26.396, 25.92, T[:, None])
mix = np.tanh(mix * 1.33)
write("cache/score.wav", sr, (mix * 28500).astype("<i2"))
