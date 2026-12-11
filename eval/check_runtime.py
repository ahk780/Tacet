#!/usr/bin/env python3
"""Cross-check Tacet's Rust DeepFilterNet runtime against an independent reference.

The reference runs the same three ONNX graphs with ONNX Runtime on the whole utterance at
once (no streaming conversion, no frame histories), with the features recomputed here in
NumPy. If the two implementations agree, the Rust runtime's streaming conversion, frame
alignment and feature extraction are right.

    python -I eval/check_runtime.py <model dir> <wav> [--tacet target/release/tacet.exe]
"""
from __future__ import annotations

import argparse
import configparser
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tacet_eval import audio as A  # noqa: E402
from tacet_eval import metrics as M  # noqa: E402


def erb_widths(sr: int, fft: int, nb: int, min_nb: int) -> list[int]:
    f2e = lambda f: 9.265 * np.log1p(f / (24.7 * 9.265))
    e2f = lambda e: 24.7 * 9.265 * (np.exp(e / 9.265) - 1.0)
    nyq = sr // 2
    width = sr / fft
    lo, hi = f2e(0.0), f2e(float(nyq))
    step = (hi - lo) / nb
    out, prev, over = [], 0, 0
    for i in range(1, nb + 1):
        fb = int(round(float(e2f(lo + i * step)) / width))
        n = fb - prev - over
        if n < min_nb:
            over = min_nb - n
            n = min_nb
        else:
            over = 0
        out.append(n)
        prev = fb
    out[-1] += 1
    total = sum(out)
    if total > fft // 2 + 1:
        out[-1] -= total - (fft // 2 + 1)
    return out


def norm_alpha(sr: int, hop: int, tau: float) -> float:
    a = float(np.exp(-(hop / sr) / tau))
    prec = 3
    r = 1.0
    while r >= 1.0:
        r = round(a, prec)
        prec += 1
    return r


def reference(model_dir: Path, x: np.ndarray) -> tuple[np.ndarray, int, int]:
    cp = configparser.ConfigParser()
    cp.read(model_dir / "config.ini")
    df = cp["df"]
    net = cp["deepfilternet"]
    sr, fft, hop = int(df["sr"]), int(df["fft_size"]), int(df["hop_size"])
    nb_erb, nb_df = int(df["nb_erb"]), int(df["nb_df"])
    order = int(df.get("df_order", net.get("df_order", "5")))
    look = max(int(net.get("conv_lookahead", "0")), int(df.get("df_lookahead", net.get("df_lookahead", "0"))))
    alpha = norm_alpha(sr, hop, float(df.get("norm_tau", "1.0")))
    widths = erb_widths(sr, fft, nb_erb, int(df["min_nb_erb_freqs"]))

    n_frames = len(x) // hop
    win = np.sin(0.5 * np.pi * np.sin(np.pi * (np.arange(fft) + 0.5) / fft) ** 2)
    wnorm = 1.0 / (fft**2 / (2 * hop))
    padded = np.concatenate([np.zeros(fft - hop), x[: n_frames * hop]])
    frames = np.stack([padded[i * hop : i * hop + fft] for i in range(n_frames)])
    spec = np.fft.rfft(frames * win, axis=1) * wnorm  # [T, F]

    # Features, exactly as the Rust runtime computes them.
    feat_erb = np.zeros((n_frames, nb_erb), np.float32)
    feat_spec = np.zeros((n_frames, 2, nb_df), np.float32)
    mean = np.linspace(-60.0, -90.0, nb_erb)
    unit = np.linspace(0.001, 0.0001, nb_df)
    edges = np.concatenate([[0], np.cumsum(widths)])
    power = np.abs(spec) ** 2
    for t in range(n_frames):
        band = np.array([power[t, edges[b] : edges[b + 1]].mean() for b in range(nb_erb)])
        db = 10 * np.log10(band + 1e-10)
        mean = db * (1 - alpha) + mean * alpha
        feat_erb[t] = (db - mean) / 40.0
        mag = np.abs(spec[t, :nb_df])
        unit = mag * (1 - alpha) + unit * alpha
        s = spec[t, :nb_df] / np.sqrt(unit)
        feat_spec[t, 0] = s.real
        feat_spec[t, 1] = s.imag

    so = ort.SessionOptions()
    so.log_severity_level = 3
    mk = lambda n: ort.InferenceSession(str(model_dir / n), so, providers=["CPUExecutionProvider"])
    enc, erb_dec, df_dec = mk("enc.onnx"), mk("erb_dec.onnx"), mk("df_dec.onnx")
    e0, e1, e2, e3, emb, c0, lsnr = enc.run(
        ["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"],
        {"feat_erb": feat_erb[None, None], "feat_spec": feat_spec.transpose(1, 0, 2)[None]},
    )
    m = erb_dec.run(["m"], {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})[0][0, 0]  # [T, nb_erb]
    coefs = df_dec.run(["coefs"], {"emb": emb, "c0": c0})[0][0]  # [T, nb_df, order*2]
    coefs = coefs.reshape(n_frames, nb_df, order, 2)
    coefs = coefs[..., 0] + 1j * coefs[..., 1]

    # Network outputs at step t belong to the frame `look` hops earlier.
    out = np.zeros_like(spec)
    gains = np.repeat(m, widths, axis=1)  # [T, F]
    spec_pad = np.concatenate([np.zeros((order - 1, spec.shape[1]), spec.dtype), spec])
    for t in range(look, n_frames):
        target = t - look
        frame = spec[target] * gains[t]
        acc = np.zeros(nb_df, np.complex128)
        for i in range(order):
            # history frame t - order + 1 + i
            acc += spec_pad[t + i, :nb_df] * coefs[t, :, i]
        frame[:nb_df] = acc
        out[target] = frame

    # Inverse STFT (same windows, overlap-add).
    y = np.zeros(n_frames * hop + fft)
    for t in range(n_frames):
        y[t * hop : t * hop + fft] += np.fft.irfft(out[t], fft) * win * fft
    return y[fft - hop : fft - hop + n_frames * hop], sr, look


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("wav")
    ap.add_argument("--tacet", default=str(HERE.parent / "target" / "release" / "tacet.exe"))
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    cp = configparser.ConfigParser()
    cp.read(model_dir / "config.ini")
    sr = int(cp["df"]["sr"])
    x = A.load(args.wav, fs=sr)
    ref, sr, look = reference(model_dir, x)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.wav")
        dst = os.path.join(tmp, "out.wav")
        A.save(src, x, sr)
        subprocess.run([args.tacet, "denoise", src, dst, "--model-dir", str(model_dir)], check=True, capture_output=True)
        rust = A.load(dst, fs=sr)
    n = min(len(ref), len(rust), len(x))
    r, e, lag = M.align(ref[:n], rust[:n], 2 * sr // 100)
    print(f"input level        {M.level_db(x):7.2f} dB")
    print(f"reference level    {M.level_db(ref[:n]):7.2f} dB")
    print(f"rust level         {M.level_db(rust[:n]):7.2f} dB")
    print(f"lag between them   {lag} samples")
    print(f"agreement (SI-SDR of rust vs reference) {M.si_sdr(r, e):7.2f} dB")
    print(f"reference vs input SI-SDR               {M.si_sdr(x[:n], ref[:n]):7.2f} dB")


if __name__ == "__main__":
    main()
