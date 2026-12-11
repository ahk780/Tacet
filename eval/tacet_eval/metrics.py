"""Objective speech metrics.

* SI-SDR     scale-invariant signal-to-distortion ratio against the clean target (dB)
* PESQ       ITU-T P.862.2 wide-band (1.0 .. 4.64)
* ESTOI      extended short-time objective intelligibility (0 .. 1)
* DNSMOS     Microsoft's non-intrusive P.835 predictor: SIG (speech), BAK (background),
             OVRL (overall), plus the P.808 MOS predictor. The "personalized" variant also
             penalises leaked neighbouring talkers, which is what background-voice
             cancellation is judged by.
* ERLE       echo-return-loss enhancement over far-end single-talk regions (dB)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import FS, resample

DNSMOS_FS = 16_000
DNSMOS_LEN = 9.01


def align(ref: np.ndarray, est: np.ndarray, max_shift: int = 4800) -> tuple[np.ndarray, np.ndarray, int]:
    """Remove a residual delay of up to `max_shift` samples between `ref` and `est`."""
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    m = min(n, FS * 20)
    a = ref[:m] - ref[:m].mean()
    b = est[:m] - est[:m].mean()
    size = 1 << int(np.ceil(np.log2(2 * m)))
    xc = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    lags = np.concatenate([np.arange(0, max_shift + 1), np.arange(-max_shift, 0)])
    vals = np.concatenate([xc[: max_shift + 1], xc[-max_shift:]])
    lag = int(lags[int(np.argmax(vals))])
    if lag > 0:
        ref, est = ref[: n - lag], est[lag:]
    elif lag < 0:
        ref, est = ref[-lag:], est[: n + lag]
    return ref, est, lag


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref - ref.mean()
    est = est - est.mean()
    scale = np.dot(est, ref) / (np.dot(ref, ref) + 1e-20)
    target = scale * ref
    noise = est - target
    return float(10 * np.log10((np.dot(target, target) + 1e-20) / (np.dot(noise, noise) + 1e-20)))


def pesq_wb(ref: np.ndarray, est: np.ndarray, fs: int = FS) -> float:
    from pesq import pesq

    r = resample(ref, fs, 16_000)
    e = resample(est, fs, 16_000)
    try:
        return float(pesq(16_000, r, e, "wb"))
    except Exception:
        return float("nan")


def estoi(ref: np.ndarray, est: np.ndarray, fs: int = FS) -> float:
    from pystoi import stoi

    r = resample(ref, fs, 16_000)
    e = resample(est, fs, 16_000)
    return float(stoi(r, e, 16_000, extended=True))


def level_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x)) + 1e-20))


def erle(mic: np.ndarray, out: np.ndarray, start: float, end: float, fs: int = FS) -> float:
    """Echo attenuation over `[start, end)` seconds, where only the far end is talking."""
    a, b = int(start * fs), int(end * fs)
    return level_db(mic[a:b]) - level_db(out[a:b])


class Dnsmos:
    """DNSMOS P.835 (+ P.808) as in microsoft/DNS-Challenge `dnsmos_local.py`."""

    def __init__(self, model_dir: str | Path, personalized: bool = False):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        primary = "p_sig_bak_ovr.onnx" if personalized else "sig_bak_ovr.onnx"
        self.personalized = personalized
        self.sess = ort.InferenceSession(str(model_dir / primary), opts, providers=["CPUExecutionProvider"])
        self.p808 = ort.InferenceSession(str(model_dir / "model_v8.onnx"), opts, providers=["CPUExecutionProvider"])

    @staticmethod
    def _melspec(audio: np.ndarray) -> np.ndarray:
        import librosa

        mel = librosa.feature.melspectrogram(y=audio, sr=DNSMOS_FS, n_fft=321, hop_length=160, n_mels=120)
        return ((librosa.power_to_db(mel, ref=np.max) + 40) / 40).T

    def _polyfit(self, sig: float, bak: float, ovr: float) -> tuple[float, float, float]:
        if self.personalized:
            p_ovr = np.poly1d([-0.00533021, 0.005101, 1.18058466, -0.11236046])
            p_sig = np.poly1d([-0.01019296, 0.02751166, 1.19576786, -0.24348726])
            p_bak = np.poly1d([-0.04976499, 0.44276479, -0.1644611, 0.96883132])
        else:
            p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
            p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
            p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
        return float(p_sig(sig)), float(p_bak(bak)), float(p_ovr(ovr))

    def __call__(self, x: np.ndarray, fs: int = FS) -> dict[str, float]:
        audio = resample(np.asarray(x, dtype=np.float64), fs, DNSMOS_FS)
        n = int(DNSMOS_LEN * DNSMOS_FS)
        while len(audio) < n:
            audio = np.append(audio, audio)
        hops = int(np.floor(len(audio) / DNSMOS_FS) - DNSMOS_LEN) + 1
        sig, bak, ovr, p808 = [], [], [], []
        for i in range(hops):
            seg = audio[i * DNSMOS_FS : int((i + DNSMOS_LEN) * DNSMOS_FS)]
            if len(seg) < n:
                continue
            feats = seg.astype(np.float32)[np.newaxis, :]
            s, b, o = self.sess.run(None, {"input_1": feats})[0][0]
            s, b, o = self._polyfit(s, b, o)
            mel = self._melspec(seg[:-160].astype(np.float32)).astype(np.float32)[np.newaxis, :, :]
            p808.append(float(self.p808.run(None, {"input_1": mel})[0][0][0]))
            sig.append(s)
            bak.append(b)
            ovr.append(o)
        return {
            "SIG": float(np.mean(sig)),
            "BAK": float(np.mean(bak)),
            "OVRL": float(np.mean(ovr)),
            "P808": float(np.mean(p808)),
        }
