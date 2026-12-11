"""Audio helpers: file I/O, resampling, level handling and room simulation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

FS = 48_000


def load(path: str | Path, fs: int = FS, mono: bool = True) -> np.ndarray:
    """Read an audio file as float64 at `fs` (first channel when `mono`)."""
    x, in_fs = sf.read(str(path), dtype="float64", always_2d=True)
    x = x[:, 0] if mono else x
    return resample(x, in_fs, fs)


def save(path: str | Path, x: np.ndarray, fs: int = FS) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), fs, subtype="FLOAT")


def resample(x: np.ndarray, in_fs: int, out_fs: int) -> np.ndarray:
    if in_fs == out_fs:
        return x
    g = math.gcd(in_fs, out_fs)
    return signal.resample_poly(x, out_fs // g, in_fs // g, axis=0)


def highpass(x: np.ndarray, cutoff_hz: float, fs: int = FS, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth high-pass."""
    sos = signal.butter(order, cutoff_hz / (fs / 2), "highpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-20))


def db(x: float) -> float:
    return 20.0 * math.log10(max(x, 1e-10))


def active_rms(x: np.ndarray, fs: int = FS, frame_ms: float = 20.0, floor_db: float = -40.0) -> float:
    """RMS over the frames that are within `floor_db` of the loudest frame (speech level)."""
    n = int(fs * frame_ms / 1000)
    frames = x[: len(x) // n * n].reshape(-1, n)
    if len(frames) == 0:
        return rms(x)
    p = np.mean(frames**2, axis=1)
    keep = p > p.max() * 10 ** (floor_db / 10)
    return float(np.sqrt(np.mean(p[keep]) + 1e-20))


def set_level(x: np.ndarray, target_db: float, fs: int = FS) -> np.ndarray:
    """Scale so the active speech level is `target_db` dBFS."""
    return x * (10 ** (target_db / 20) / active_rms(x, fs))


def scale_to_ratio(ref: np.ndarray, other: np.ndarray, ratio_db: float, active: bool = True) -> np.ndarray:
    """Scale `other` so that level(ref) / level(other) equals `ratio_db`."""
    lr = active_rms(ref) if active else rms(ref)
    lo = rms(other)
    return other * (lr / lo / 10 ** (ratio_db / 20))


def fit_length(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Loop or crop (at a random offset) to exactly `n` samples."""
    if len(x) < n:
        reps = int(np.ceil(n / len(x)))
        x = np.tile(x, reps)
    start = int(rng.integers(0, len(x) - n + 1))
    return x[start : start + n]


def shoebox_rir(
    room: tuple[float, float, float],
    src: tuple[float, float, float],
    mic: tuple[float, float, float],
    rt60: float,
    fs: int = FS,
    c: float = 343.0,
    seed: int = 0,
) -> np.ndarray:
    """Room impulse response of a rectangular room (image-source method, Allen & Berkley).

    All walls share one reflection coefficient chosen with Eyring's formula so the decay
    time is approximately `rt60`. Image positions are jittered by a few centimetres to break
    up the perfectly regular echo pattern of an ideal shoebox.
    """
    rng = np.random.default_rng(seed)
    lx, ly, lz = room
    vol = lx * ly * lz
    surf = 2 * (lx * ly + ly * lz + lx * lz)
    alpha = 1.0 - math.exp(-0.161 * vol / (surf * rt60))
    beta = math.sqrt(max(1.0 - alpha, 1e-6))
    length = int(fs * min(rt60 * 1.3, 2.5))
    max_dist = c * length / fs
    h = np.zeros(length + 64)

    def axis_terms(L: float, s: float, m: float):
        n_max = int(math.ceil(max_dist / (2 * L))) + 1
        n = np.arange(-n_max, n_max + 1)
        q = np.array([0, 1])
        # image coordinate minus mic coordinate, and number of wall reflections
        d = (1 - 2 * q[None, :]) * s + 2 * n[:, None] * L - m
        refl = np.abs(n[:, None] - q[None, :]) + np.abs(n[:, None])
        return d.ravel(), refl.ravel()

    dx, rx = axis_terms(lx, src[0], mic[0])
    dy, ry = axis_terms(ly, src[1], mic[1])
    dz, rz = axis_terms(lz, src[2], mic[2])
    # Process slab by slab along x to bound memory.
    yy, zz = np.meshgrid(dy, dz, indexing="ij")
    ryz = (ry[:, None] + rz[None, :]).ravel()
    d2yz = (yy**2 + zz**2).ravel()
    half = 16
    k = np.arange(-half, half + 1)
    win = np.hanning(2 * half + 3)[1:-1]
    for dxi, rxi in zip(dx, rx):
        dist = np.sqrt(dxi**2 + d2yz)
        keep = dist < max_dist
        if not keep.any():
            continue
        dist = dist[keep]
        refl = rxi + ryz[keep]
        if rxi + 0 > 0:
            dist = dist + rng.uniform(-0.04, 0.04, size=dist.shape) * np.minimum(refl, 3) / 3
        amp = beta**refl / (4 * math.pi * np.maximum(dist, 0.05))
        t = dist / c * fs
        early = t < 0.05 * fs
        # Early part: band-limited fractional delays. Late part: nearest sample.
        for ti, ai in zip(t[early], amp[early]):
            n0 = int(math.floor(ti))
            frac = ti - n0
            idx = n0 + k
            ok = (idx >= 0) & (idx < len(h))
            h[idx[ok]] += ai * (np.sinc(k - frac) * win)[ok]
        late_idx = np.rint(t[~early]).astype(int)
        ok = late_idx < len(h)
        np.add.at(h, late_idx[ok], amp[~early][ok])
    h = h[:length]
    # Remove the DC component the idealised walls introduce.
    b, a = signal.butter(2, 20 / (fs / 2), "highpass")
    return signal.lfilter(b, a, h)


def split_rir(h: np.ndarray, fs: int = FS, early_ms: float = 50.0) -> np.ndarray:
    """The direct sound plus early reflections of `h` (the usual de-reverberation target)."""
    peak = int(np.argmax(np.abs(h)))
    n = peak + int(fs * early_ms / 1000)
    out = np.zeros_like(h)
    fade = int(fs * 0.005)
    out[:n] = h[:n]
    if n + fade <= len(h):
        out[n : n + fade] = h[n : n + fade] * np.linspace(1, 0, fade)
    return out


def convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return signal.fftconvolve(x, h)[: len(x)]
