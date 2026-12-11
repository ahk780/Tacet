#!/usr/bin/env python3
"""Score a processed copy of the test set against its targets.

    python -I eval/score.py --run eval/out/runs/<name> [--testset eval/out/testset]
                            [--suites noise,voices] [--jobs 12] [--fast]

`<run>/<suite>/<item>.wav` must hold the processor's output for `<testset>/<suite>/<item>/mic.wav`.
The special run name `unprocessed` scores the microphone signals themselves (the baseline).
Per-item results go to `<run>/scores.json`; a summary table is printed.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tacet_eval import audio as A  # noqa: E402
from tacet_eval import metrics as M  # noqa: E402

_dnsmos: dict[bool, M.Dnsmos] = {}


def dnsmos(personalized: bool) -> M.Dnsmos:
    if personalized not in _dnsmos:
        _dnsmos[personalized] = M.Dnsmos(HERE / "data" / "dnsmos", personalized)
    return _dnsmos[personalized]


def score_item(args: tuple[str, str, bool]) -> dict:
    item_dir, out_path, fast = Path(args[0]), Path(args[1]), args[2]
    meta = json.loads((item_dir / "meta.json").read_text())
    suite = meta["suite"]
    mic = A.load(item_dir / "mic.wav")
    target = A.load(item_dir / "target.wav")
    out = A.load(out_path)
    n = min(len(mic), len(out), len(target))
    mic, target, out = mic[:n], target[:n], out[:n]
    res: dict = {"item": item_dir.name, "suite": suite}
    for key in ("snr_db", "sir_db", "rt60", "distance_m", "ser_db", "delay_ms", "nonlinear", "condition"):
        if key in meta:
            res[key] = meta[key]

    if suite == "echo":
        seg = meta["segments"]
        fs = A.FS
        res["erle_converged_db"] = M.erle(mic, out, seg["far_only_2"][0] + 0.5, seg["far_only_2"][1])
        res["erle_initial_db"] = M.erle(mic, out, seg["far_only_1"][0], seg["far_only_1"][1])
        res["erle_after_1s_db"] = M.erle(mic, out, seg["far_only_1"][0] + 1.0, seg["far_only_1"][1])
        for name in ("double_talk", "near_only"):
            a, b = int(seg[name][0] * fs), int(seg[name][1] * fs)
            t, o, lag = M.align(target[a:b], out[a:b])
            res[f"{name}_si_sdr"] = M.si_sdr(t, o)
            res[f"{name}_si_sdr_in"] = M.si_sdr(target[a:b], mic[a:b])
            if not fast:
                res[f"{name}_pesq"] = M.pesq_wb(t, o)
                res[f"{name}_pesq_in"] = M.pesq_wb(target[a:b], mic[a:b])
        res["lag"] = lag
        return res

    t, o, lag = M.align(target, out)
    res["lag"] = lag
    res["si_sdr"] = M.si_sdr(t, o)
    res["si_sdr_in"] = M.si_sdr(target, mic)
    res["level_change_db"] = M.level_db(o) - M.level_db(t)
    if suite == "voices":
        # Leak of the neighbouring talker while the main talker pauses.
        interferer = A.load(item_dir / "interferer.wav")[:n]
        frame = A.FS // 50
        k = n // frame
        tp = np.mean(target[: k * frame].reshape(k, frame) ** 2, axis=1)
        ip = np.mean(interferer[: k * frame].reshape(k, frame) ** 2, axis=1)
        pause = (tp < tp.max() * 1e-5) & (ip > ip.max() * 1e-3)
        if pause.sum() >= 10:
            mp = np.mean(mic[: k * frame].reshape(k, frame) ** 2, axis=1)[pause].mean()
            op = np.mean(out[: k * frame].reshape(k, frame) ** 2, axis=1)[pause].mean()
            res["pause_atten_db"] = float(10 * np.log10((mp + 1e-20) / (op + 1e-20)))
    if not fast:
        res["pesq"] = M.pesq_wb(t, o)
        res["estoi"] = M.estoi(t, o)
        d = dnsmos(False)(out)
        res.update({f"dnsmos_{k.lower()}": v for k, v in d.items()})
        if suite in ("voices", "wer"):
            d = dnsmos(True)(out)
            res.update({f"pdnsmos_{k.lower()}": v for k, v in d.items() if k != "P808"})
    return res


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, float)})
    for k in keys:
        vals = [r[k] for r in rows if k in r and np.isfinite(r[k])]
        if vals:
            out[k] = float(np.mean(vals))
    out["n"] = len(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--testset", default=str(HERE / "out" / "testset"))
    ap.add_argument("--suites", default="")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--fast", action="store_true", help="only the cheap metrics (no PESQ / STOI / DNSMOS)")
    ap.add_argument("--by", default="", help="also break the summary down by this meta key (e.g. snr_db)")
    args = ap.parse_args()
    testset = Path(args.testset)
    run = Path(args.run)
    unprocessed = run.name == "unprocessed"
    suites = [s for s in args.suites.split(",") if s] or sorted(p.name for p in testset.iterdir() if p.is_dir())
    jobs = []
    for suite in suites:
        for item in sorted((testset / suite).iterdir()):
            out = item / "mic.wav" if unprocessed else run / suite / f"{item.name}.wav"
            if out.exists():
                jobs.append((str(item), str(out), args.fast))
    if not jobs:
        sys.exit(f"nothing to score under {run}")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(score_item, jobs, chunksize=2))
    run.mkdir(parents=True, exist_ok=True)
    summary = {s: summarise([r for r in rows if r["suite"] == s]) for s in suites}
    (run / ("scores_fast.json" if args.fast else "scores.json")).write_text(
        json.dumps({"summary": summary, "items": rows}, indent=1))
    for suite in suites:
        s = summary[suite]
        print(f"\n== {suite} ({s.get('n', 0)} items) ==")
        for k, v in s.items():
            if k != "n":
                print(f"  {k:24s} {v:8.3f}")
        if args.by:
            groups: dict = {}
            for r in rows:
                if r["suite"] == suite and args.by in r:
                    groups.setdefault(r[args.by], []).append(r)
            for g in sorted(groups):
                gs = summarise(groups[g])
                cols = "  ".join(f"{k}={v:.2f}" for k, v in gs.items() if k != "n")
                print(f"  [{args.by}={g}] {cols}")


if __name__ == "__main__":
    main()
