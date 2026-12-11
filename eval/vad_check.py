"""Compare the engine's per-frame speech decisions with ground truth.

Ground truth comes from the clean target of each test item: a 10 ms frame is speech when its
level is within 35 dB of the loudest frames, with the same hangover the detector uses.

    python -I eval/vad_check.py --run eval/out/runs/<name> [--suites noise,clean]
"""
import argparse, csv, json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tacet_eval import audio as A

HOP = 480
HANG = 25


def truth(target: np.ndarray) -> np.ndarray:
    n = len(target) // HOP
    p = (target[: n * HOP].reshape(n, HOP) ** 2).mean(1)
    db = 10 * np.log10(p + 1e-20)
    ref = np.percentile(db, 95)
    raw = db > max(ref - 35.0, -60.0)
    out = np.zeros(n, bool)
    hang = 0
    for i, r in enumerate(raw):
        if r:
            hang = HANG
            out[i] = True
        elif hang > 0:
            hang -= 1
            out[i] = True
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--testset", default="eval/out/testset")
    ap.add_argument("--suites", default="noise,clean,voices,reverb")
    ap.add_argument("--latency", type=int, default=1440, help="pipeline latency in samples")
    args = ap.parse_args()
    for suite in args.suites.split(","):
        rows = []
        for frames_csv in sorted(Path(args.run, suite).glob("*.frames.csv")):
            item = frames_csv.name[: -len(".frames.csv")]
            target = A.load(Path(args.testset, suite, item, "target.wav"))
            t = truth(target)
            with open(frames_csv) as f:
                est = np.array([int(r["speech"]) for r in csv.DictReader(f)], bool)
            # Row n of the CSV describes the input `latency` samples earlier.
            shift = round(args.latency / HOP)
            est = est[shift:]
            n = min(len(t), len(est))
            t, est = t[:n], est[:n]
            hit = (t & est).sum() / max(t.sum(), 1)
            fa = (~t & est).sum() / max((~t).sum(), 1)
            rows.append((item, hit, fa, est.sum() / max(t.sum(), 1), t.mean()))
        if not rows:
            continue
        hit = np.mean([r[1] for r in rows]); fa = np.mean([r[2] for r in rows]); ratio = np.mean([r[3] for r in rows])
        worst = min(rows, key=lambda r: r[1]); worst_fa = max(rows, key=lambda r: r[2])
        print(f"{suite:8s} items {len(rows):3d} | speech detected {hit*100:5.1f}% | false alarms {fa*100:5.1f}% of non-speech | talk-time ratio {ratio:.3f}"
              f" | worst miss {worst[0]} ({worst[1]*100:.0f}%) | worst false alarm {worst_fa[0]} ({worst_fa[2]*100:.0f}%)")


if __name__ == "__main__":
    main()
