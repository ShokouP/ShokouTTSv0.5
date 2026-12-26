# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Optional, signal-based test for 170 pitch plans. No neural inference or ASR."""

import hashlib, json, re, sys, wave
from pathlib import Path
import numpy as np
import parselmouth as pm

HERE = Path(__file__).resolve().parent


def track(curve, progress):
    """Convert a Chao target to this voice's range. Endpoints plateau for ~11%."""
    if not isinstance(curve, str) or not re.fullmatch("[1-5]{1,3}", curve):
        raise ValueError("need explicit 1-3 Chao digits")
    points = np.array([int(c) for c in curve] + ([int(curve[0])] if len(curve) == 1 else []))
    p = np.clip((np.asarray(progress, dtype=float) - 0.11) / 0.78, 0, 1) * (len(points) - 1)
    if curve == "215":
        p = np.interp(p, [0.0, 0.70, 2.0], [0.0, 1.0, 2.0])
    idx = np.minimum(p.astype(int), len(points) - 2)
    q = p - idx
    h = q * q * (3.0 - 2.0 * q)
    level = points[idx] + h * (points[idx + 1] - points[idx])
    return 145.0 * 2 ** ((level - 3.0) * 2.7 / 12.0)


def test_shape(curve, a):
    start, early, mid, late, stop = a
    diff = 12 * np.log2(stop / start)
    # A step occupies 2.7 semitones. At least half the designed separation must remain audible in F0.
    if curve in ("3", "4", "2", "22", "33"):
        return abs(diff) <= 1.25
    if curve in ("35", "45", "24"):
        return diff >= 1.35 * (int(curve[-1]) - int(curve[0]))
    if curve in ("51", "42", "21"):
        return -diff >= 1.35 * (int(curve[0]) - int(curve[-1]))
    if curve in ("215", "324"):
        low = min(early, mid)
        return 12 * np.log2(start / low) >= 1.1 and 12 * np.log2(stop / low) >= 1.35 * (
            int(curve[-1]) - int(curve[1])
        )
    if curve == "224":
        return abs(12 * np.log2(early / start)) < 1.25 and diff >= 2.7
    raise ValueError("unexpected contour " + curve)


def center(group):
    return {"male": 124.0, "female": 211.0}[group]


def voiced(y):
    p = pm.Sound(y, 24000).to_pitch_ac(
        time_step=0.005,
        pitch_floor=68,
        pitch_ceiling=440,
        voicing_threshold=0.48,
        silence_threshold=0.06,
    )
    t = p.xs()
    hz = p.selected_array["frequency"]
    ok = hz > 0
    return t[ok], hz[ok]


def analysis(y, span, curve, pivot):
    t, hz = voiced(y)
    ret = dict(issue="", trace=[], vms=int(5 * len(hz)), hz=[], rms_st=None)
    if len(hz) < 7:
        return dict(ret, issue="signal")
    if span is None:
        span = [float(t.min()), float(t.max())]
    lo, hi = span
    p = (t - lo) / max(hi - lo, 0.001)
    sel = (p >= 0) & (p <= 1)
    if sel.sum() < 6:
        return dict(ret, issue="tracking")
    p = p[sel]
    h = hz[sel]
    line = np.linspace(0, 1, 41)
    v = np.interp(line, p, h)
    gap = np.min(abs(line[:, None] - p[None, :]), axis=1)
    ret["trace"] = [round(float(b), 1) if a < 0.095 else None for a, b in zip(gap, v)]
    measures = [np.median(v[i - 2 : i + 3]) for i in (4, 12, 20, 28, 36)]
    ret["hz"] = np.round(measures, 1).tolist()
    ret["support"] = round(float(gap.max()), 4)
    ret["span"] = [round(float(x), 5) for x in span]
    if curve:
        error = 12 * np.log2(h / (track(curve, p) * pivot / 145))
        ret["rms_st"] = round(float(np.mean(error**2) ** 0.5), 4)
        ret["shape"] = bool(test_shape(curve, measures))
        if gap.max() > 0.17:
            ret["issue"] = "coverage"
        elif ret["rms_st"] > 1.25:
            ret["issue"] = "deviation"
        elif not ret["shape"]:
            ret["issue"] = "shape"
    return ret


def check(folder):
    panel = json.loads((HERE / "data/panel.json").read_bytes())
    report = json.loads((folder / "run.json").read_bytes())
    if [r["number"] for r in report] != list(range(1, 301)):
        raise ValueError("requires all 300 clips in order")
    err = []
    tested = 0
    issues = []
    for r, meta in zip(panel, report):
        i = r["number"]
        path = folder / f"{i:03d}.wav"
        if meta["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("changed WAV " + str(i))
        with wave.open(str(path), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (24000, 1, 2):
                raise ValueError("expected 24 kHz mono 16-bit")
            y = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float) / 32768.0
        if not 0.003 < float(np.std(y)) < 0.5 or abs(y).max() >= 0.999:
            raise ValueError("signal " + str(i))
        if not r["tone"]:
            continue
        tested += 1
        d = analysis(y, meta["span"], r["tone"], center(r["voice"]))
        if d["rms_st"] is not None:
            err.append(d["rms_st"])
        if d["issue"]:
            issues.append((i, r["char"], d["issue"]))
    if tested != 170:
        raise ValueError("unexpected number of pitch targets")
    print("300 waveforms inspected. Pitch targets:", tested, "passed:", tested - len(issues))
    if err:
        print("RMS semitones, p50 and p95:", np.round(np.quantile(err, [0.5, 0.95]), 3))
    if issues:
        print(issues)
        sys.exit(2)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
