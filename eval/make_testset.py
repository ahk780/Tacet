#!/usr/bin/env python3
"""Build Tacet's multi-condition test set from the corpora fetched by fetch_data.sh.

Every item is a directory with 48 kHz mono float WAVs:

    mic.wav      what the microphone (or, for the inbound direction, the far side) delivers
    target.wav   what an ideal processor would output for that suite
    far.wav      loudspeaker reference signal (echo suite only)
    meta.json    how the item was made

Suites
    noise    speech + everyday noises at -5..20 dB SNR         -> noise cancellation
    voices   speech + quieter neighbouring talkers             -> background-voice cancellation
    reverb   speech in reverberant rooms                       -> room-echo removal
    echo     far-end speech leaking from loudspeaker to mic    -> acoustic echo cancellation
    clean    clean speech in several speaking styles           -> transparency
    wer      LibriSpeech utterances with transcripts           -> recognition accuracy

The set is fully determined by --seed, so numbers are comparable between runs.

Usage:  python -I eval/make_testset.py [--out eval/out/testset] [--seed 1] [--suites noise,voices,...]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tacet_eval import audio as A  # noqa: E402

DATA = HERE / "data"
FS = A.FS
EARS_SPEAKERS = ["p001", "p002", "p003", "p004"]
ESC_CATEGORIES = [
    "dog", "keyboard_typing", "vacuum_cleaner", "crying_baby", "door_wood_knock", "clock_alarm",
    "siren", "car_horn", "engine", "rain", "wind", "washing_machine", "mouse_click", "footsteps",
    "pouring_water", "clapping", "airplane", "train", "glass_breaking", "coughing",
]


class Corpora:
    def __init__(self) -> None:
        self._cache: dict[str, np.ndarray] = {}
        self.esc: dict[str, list[Path]] = {}
        meta = DATA / "ESC-50-master" / "meta" / "esc50.csv"
        if meta.exists():
            with open(meta, newline="") as f:
                for row in csv.DictReader(f):
                    self.esc.setdefault(row["category"], []).append(DATA / "ESC-50-master" / "audio" / row["filename"])
        self.demand = sorted((DATA / "demand").glob("*/ch01.wav")) if (DATA / "demand").exists() else []
        self.libri: dict[str, list[Path]] = {}
        root = DATA / "LibriSpeech" / "dev-clean"
        if root.exists():
            for spk in sorted(p.name for p in root.iterdir() if p.is_dir()):
                self.libri[spk] = sorted((root / spk).rglob("*.flac"))
        self.transcripts: dict[str, str] = {}

    def load(self, path: Path) -> np.ndarray:
        key = str(path)
        if key not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = A.load(path)
        return self._cache[key]

    def ears(self, speaker: str, name: str) -> np.ndarray:
        # The EARS studio recordings carry strong infrasonic rumble (below 30 Hz it can
        # exceed the speech itself). It is not speech, any voice chain removes it, and it
        # would otherwise dominate level and distortion measurements.
        key = f"ears-hp/{speaker}/{name}"
        if key not in self._cache:
            self._cache[key] = A.highpass(self.load(DATA / "ears" / speaker / f"{name}.wav"), 70.0)
        return self._cache[key]

    def transcript(self, flac: Path) -> str:
        if not self.transcripts.get(flac.stem):
            for trans in flac.parent.glob("*.trans.txt"):
                for line in trans.read_text(encoding="utf-8").splitlines():
                    key, _, text = line.partition(" ")
                    self.transcripts[key] = text
        return self.transcripts[flac.stem]

    def noise(self, kind: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
        if kind.startswith("demand"):
            path = self.demand[int(kind[-1]) % len(self.demand)]
            return A.fit_length(self.load(path), n, rng), f"demand/{path.parent.name}"
        files = self.esc[kind]
        path = files[int(rng.integers(0, len(files)))]
        x = self.load(path)
        # ESC-50 pads short events with digital silence; keep the part that has signal.
        nz = np.flatnonzero(np.abs(x) > 1e-4)
        if len(nz) > FS // 2:
            x = x[nz[0] : nz[-1] + 1]
        return A.fit_length(x, n, rng), f"esc50/{kind}/{path.name}"


def trim_leading_silence(x: np.ndarray, thresh_db: float = -45.0) -> np.ndarray:
    n = FS // 100
    frames = x[: len(x) // n * n].reshape(-1, n)
    p = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    loud = np.flatnonzero(p > p.max() + thresh_db)
    start = max(int(loud[0]) - 10, 0) * n if len(loud) else 0
    return x[start:]


def speech_clip(c: Corpora, speaker: str, name: str, seconds: float, rng: np.random.Generator) -> np.ndarray:
    x = trim_leading_silence(c.ears(speaker, name))
    n = int(seconds * FS)
    if len(x) < n:
        x = np.concatenate([x, np.zeros(FS // 4), x])
    return x[:n].copy()


def libri_clip(c: Corpora, speaker: str, seconds: float, rng: np.random.Generator) -> np.ndarray:
    files = c.libri[speaker]
    n = int(seconds * FS)
    parts: list[np.ndarray] = []
    total = 0
    order = rng.permutation(len(files))
    for i in order:
        x = c.load(files[int(i)])
        parts.append(x)
        total += len(x)
        if total >= n:
            break
    return np.concatenate(parts)[:n] if total >= n else A.fit_length(np.concatenate(parts), n, rng)


def room_setup(rng: np.random.Generator, distance: float):
    room = (float(rng.uniform(3.5, 7.0)), float(rng.uniform(3.0, 5.5)), float(rng.uniform(2.4, 3.2)))
    mic = (room[0] * rng.uniform(0.3, 0.7), room[1] * rng.uniform(0.3, 0.7), float(rng.uniform(1.0, 1.4)))
    ang = rng.uniform(0, 2 * np.pi)
    src = (
        float(np.clip(mic[0] + distance * np.cos(ang), 0.3, room[0] - 0.3)),
        float(np.clip(mic[1] + distance * np.sin(ang), 0.3, room[1] - 0.3)),
        float(np.clip(mic[2] + rng.uniform(-0.2, 0.3), 0.5, room[2] - 0.3)),
    )
    return room, src, mic


def finish(out: Path, stems: dict[str, np.ndarray], meta: dict) -> None:
    """Write an item, scaling all stems together if the microphone signal would clip."""
    peak = float(np.max(np.abs(stems["mic"])))
    scale = 0.98 / peak if peak > 0.98 else 1.0
    for name, x in stems.items():
        A.save(out / f"{name}.wav", x * scale)
    meta["scale"] = scale
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def suite_noise(c: Corpora, out: Path, seed: int) -> None:
    kinds = ESC_CATEGORIES + ["demand0", "demand1"]
    names = ["sentences_15_regular", "sentences_16_regular", "sentences_17_regular", "rainbow_01_regular",
             "rainbow_02_regular", "sentences_18_regular"]
    i = 0
    for snr in [-5, 0, 5, 10, 20]:
        for k in range(12):
            rng = np.random.default_rng([seed, 1, i])
            spk = EARS_SPEAKERS[i % 4]
            name = names[(i // 4) % len(names)]
            speech = A.set_level(speech_clip(c, spk, name, 10.0, rng), float(rng.uniform(-30, -22)))
            kind = kinds[(i * 7 + k) % len(kinds)]
            noise, src = c.noise(kind, len(speech), rng)
            noise = A.scale_to_ratio(speech, noise, snr)
            finish(out / f"noise_{i:03d}_snr{snr:+d}", {"mic": speech + noise, "target": speech},
                   {"suite": "noise", "snr_db": snr, "speaker": spk, "utterance": name, "noise": src})
            i += 1


def suite_voices(c: Corpora, out: Path, seed: int) -> None:
    names = ["sentences_19_regular", "sentences_20_regular", "sentences_21_regular", "rainbow_03_regular"]
    libri_speakers = sorted(c.libri)
    i = 0
    for sir in [5, 10, 15, 20, 25]:
        for k in range(8):
            rng = np.random.default_rng([seed, 2, i])
            spk = EARS_SPEAKERS[i % 4]
            speech = A.set_level(speech_clip(c, spk, names[(i // 4) % len(names)], 10.0, rng), float(rng.uniform(-30, -22)))
            n_talkers = 2 if k % 4 == 3 else 1
            interferers = []
            sources = []
            for t in range(n_talkers):
                if (k + t) % 5 < 3:
                    other = EARS_SPEAKERS[(i + 1 + t) % 4]
                    name = ["freeform_speech_01", "freeform_speech_02", "sentences_22_regular", "rainbow_05_regular"][(i + t) % 4]
                    x = speech_clip(c, other, name, 10.0, rng)
                    sources.append(f"ears/{other}/{name}")
                else:
                    other = libri_speakers[(i * 3 + t) % len(libri_speakers)]
                    x = libri_clip(c, other, 10.0, rng)
                    sources.append(f"librispeech/{other}")
                if k % 2 == 0:
                    # A talker elsewhere in the room: reverberant.
                    room, src, mic = room_setup(rng, float(rng.uniform(1.5, 3.0)))
                    x = A.convolve(x, A.shoebox_rir(room, src, mic, float(rng.uniform(0.3, 0.6)), seed=seed + i))
                interferers.append(x)
            interferer = np.sum(interferers, axis=0)
            # The ratio is defined between the active speech levels of the two talkers.
            interferer *= A.active_rms(speech) / 10 ** (sir / 20) / A.active_rms(interferer)
            mic_sig = speech + interferer
            meta = {"suite": "voices", "sir_db": sir, "speaker": spk, "interferers": sources, "reverberant": k % 2 == 0}
            if k % 4 >= 2:
                noise, src = c.noise("demand0" if c.demand else "rain", len(speech), rng)
                noise = A.scale_to_ratio(speech, noise, 15)
                mic_sig = mic_sig + noise
                meta["noise"] = src
                meta["snr_db"] = 15
            finish(out / f"voices_{i:03d}_sir{sir:+d}", {"mic": mic_sig, "target": speech, "interferer": interferer}, meta)
            i += 1


def suite_reverb(c: Corpora, out: Path, seed: int) -> None:
    names = ["sentences_23_regular", "sentences_24_regular"]
    i = 0
    for rt60 in [0.3, 0.5, 0.8, 1.2]:
        for dist in [0.5, 1.0, 2.0]:
            for k in range(2):
                rng = np.random.default_rng([seed, 3, i])
                spk = EARS_SPEAKERS[i % 4]
                dry = A.set_level(speech_clip(c, spk, names[k], 10.0, rng), -26.0)
                room, src, mic = room_setup(rng, dist)
                h = A.shoebox_rir(room, src, mic, rt60, seed=seed + 100 + i)
                h = h / np.max(np.abs(h))
                early = A.split_rir(h)
                wet = A.convolve(dry, h)
                target = A.convolve(dry, early)
                gain = 10 ** (-26 / 20) / A.active_rms(wet)
                finish(out / f"reverb_{i:03d}_rt{int(rt60 * 1000)}_d{int(dist * 100)}",
                       {"mic": wet * gain, "target": target * gain},
                       {"suite": "reverb", "rt60": rt60, "distance_m": dist, "speaker": spk, "room": room})
                i += 1


def suite_echo(c: Corpora, out: Path, seed: int) -> None:
    libri_speakers = sorted(c.libri)
    seg = {"far_only_1": [0.0, 6.0], "double_talk": [6.0, 12.0], "near_only": [12.0, 16.0], "far_only_2": [16.0, 20.0]}
    total = int(20.0 * FS)
    i = 0
    for ser in [-10, 0, 10]:
        for delay_ms in [10, 60, 120]:
            for nonlinear in [False, True]:
                rng = np.random.default_rng([seed, 4, i])
                spk = EARS_SPEAKERS[i % 4]
                near_src = A.set_level(speech_clip(c, spk, "sentences_15_regular", 10.0, rng), -26.0)
                near = np.zeros(total)
                near[6 * FS : 16 * FS] = near_src
                far_spk = libri_speakers[(i * 5 + 3) % len(libri_speakers)] if i % 2 == 0 else None
                if far_spk:
                    far_src = libri_clip(c, far_spk, 20.0, rng)
                    far_name = f"librispeech/{far_spk}"
                else:
                    other = EARS_SPEAKERS[(i + 2) % 4]
                    far_src = np.concatenate([speech_clip(c, other, "freeform_speech_03", 10.0, rng),
                                              speech_clip(c, other, "freeform_speech_04", 10.0, rng)])
                    far_name = f"ears/{other}/freeform"
                far = A.set_level(far_src, -24.0)
                far[12 * FS : 16 * FS] = 0.0
                fade = FS // 100
                far[12 * FS - fade : 12 * FS] *= np.linspace(1, 0, fade)
                far[16 * FS : 16 * FS + fade] *= np.linspace(0, 1, fade)
                # Loudspeaker -> room -> microphone.
                played = np.tanh(far * 4.0) / 4.0 * 1.2 if nonlinear else far
                room, src, mic = room_setup(rng, float(rng.uniform(0.3, 0.8)))
                h = A.shoebox_rir(room, src, mic, float(rng.uniform(0.25, 0.55)), seed=seed + 200 + i)
                echo = A.convolve(played, h)
                d = int(delay_ms * FS / 1000)
                echo = np.concatenate([np.zeros(d), echo])[:total]
                ref_level = A.active_rms(near_src)
                echo *= ref_level / 10 ** (ser / 20) / A.active_rms(echo)
                mic_sig = near + echo
                finish(out / f"echo_{i:03d}_ser{ser:+d}_d{delay_ms}{'_nl' if nonlinear else ''}",
                       {"mic": mic_sig, "target": near, "far": far, "echo": echo},
                       {"suite": "echo", "ser_db": ser, "delay_ms": delay_ms, "nonlinear": nonlinear,
                        "speaker": spk, "far": far_name, "segments": seg})
                i += 1


def suite_clean(c: Corpora, out: Path, seed: int) -> None:
    items = [("p001", "sentences_15_regular"), ("p002", "sentences_16_regular"), ("p003", "sentences_17_regular"),
             ("p004", "sentences_18_regular"), ("p001", "sentences_03_whisper"), ("p002", "sentences_05_loud"),
             ("p003", "sentences_11_highpitch"), ("p004", "sentences_13_lowpitch"), ("p001", "sentences_09_fast"),
             ("p002", "freeform_speech_01")]
    for i, (spk, name) in enumerate(items):
        rng = np.random.default_rng([seed, 5, i])
        level = -36.0 if "whisper" in name else float(rng.uniform(-30, -20))
        speech = A.set_level(speech_clip(c, spk, name, 10.0, rng), level)
        finish(out / f"clean_{i:03d}_{name.split('_')[-1]}", {"mic": speech, "target": speech},
               {"suite": "clean", "speaker": spk, "utterance": name})


def suite_wer(c: Corpora, out: Path, seed: int) -> None:
    speakers = sorted(c.libri)
    i = 0
    for s_idx, spk in enumerate(speakers[:20]):
        rng = np.random.default_rng([seed, 6, s_idx])
        long_enough = [f for f in c.libri[spk] if 6.0 <= len(c.load(f)) / FS <= 16.0][:8]
        if not long_enough:
            continue
        flac = long_enough[int(rng.integers(0, len(long_enough)))]
        speech = A.set_level(c.load(flac), -26.0)
        text = c.transcript(flac)
        for cond in ["clean", "noise0", "noise10", "voice10"]:
            meta = {"suite": "wer", "condition": cond, "speaker": spk, "utterance": flac.stem, "text": text}
            mic_sig = speech
            if cond.startswith("noise"):
                kind = (ESC_CATEGORIES + ["demand0", "demand1"])[(s_idx * 3) % (len(ESC_CATEGORIES) + 2)]
                noise, src = c.noise(kind, len(speech), rng)
                mic_sig = speech + A.scale_to_ratio(speech, noise, float(cond[5:]))
                meta["noise"] = src
            elif cond == "voice10":
                other = speakers[(s_idx + 7) % len(speakers)]
                x = A.fit_length(libri_clip(c, other, len(speech) / FS + 0.1, rng), len(speech), rng)
                x *= A.active_rms(speech) / 10 ** (10 / 20) / A.active_rms(x)
                mic_sig = speech + x
                meta["interferer"] = f"librispeech/{other}"
            finish(out / f"wer_{i:03d}_{cond}", {"mic": mic_sig, "target": speech}, meta)
            i += 1


SUITES = {"noise": suite_noise, "voices": suite_voices, "reverb": suite_reverb, "echo": suite_echo,
          "clean": suite_clean, "wer": suite_wer}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "out" / "testset"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--suites", default=",".join(SUITES))
    args = ap.parse_args()
    c = Corpora()
    for name in args.suites.split(","):
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        print(f"building suite '{name}' ...", flush=True)
        SUITES[name](c, out, args.seed)
        print(f"  {len(list(out.iterdir()))} items", flush=True)


if __name__ == "__main__":
    main()
