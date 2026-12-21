"""v0.7 plan renderer. Separate reference, assisted rime and rule-conditioned paths.
See SOURCES.md for upstream attributions. Original contributions LicenseRef-MITNC-1.0.
"""

from __future__ import annotations

import io
import json
import struct
import subprocess
from functools import lru_cache

import numpy as np
import pyworld as pw
from scipy.ndimage import gaussian_filter1d

from . import vocoder as v
from .model import LAB
from .synthesis import HERE, HOP, REFERENCE, SR, Speaker, pcm

NUCLEUS = {
    "a": "aa",
    "i": "i",
    "u": "u",
    "o": "o",
    "ɐ": "a",
    "ɛ": "e",
    "y": "yu",
    "œ": "oe",
}
END = {"p": "p", "t": "t", "k": "k", "m": "m", "n": "n", "ŋ": "ng"}
INITIAL = {
    "": "",
    "p": "b",
    "pʰ": "p",
    "t": "d",
    "tʰ": "t",
    "k": "g",
    "kʰ": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "ŋ": "ng",
    "s": "s",
    "w": "w",
    "f": "f",
    "h": "h",
    "j": "j",
    "ts": "z",
    "tsʰ": "c",
    "kʷ": "gw",
    "kʷʰ": "kw",
}
MELS = 700 * np.expm1(np.linspace(0, np.log1p(SR / 1400), 102))[1:-1]
GRID = np.linspace(0, SR / 2, v.FFT // 2 + 1)


def pronounce(plans):
    """Use deterministic in-memory PCM and pitch values from the bundled Node phonology front end."""
    data = subprocess.check_output(
        ["node", str(HERE / "frontend.js")],
        input=json.dumps(plans, ensure_ascii=False).encode(),
    )
    buf = io.BytesIO(data)
    for _ in plans:
        n, m = struct.unpack("<II", buf.read(8))
        details = json.loads(buf.read(n))
        signal = np.frombuffer(buf.read(m), dtype="<i2").astype(np.float64) / 32767
        if not (SR / 12 < len(signal) <= 8 * SR) or len(signal) * 2 != m:
            raise ValueError("PCM boundary")
        yield signal, details
    if buf.read():
        raise ValueError("Extra front-end output")


def route(score):
    plan = score["plan"]
    parts = plan["parts"]
    letters = "".join(x["c"] for x in parts)
    if (
        not score["tone"]
        and letters in REFERENCE["forms"]
        and len(parts) == 3
        and plan["first"] == 1
        and not any(x.get(k) for x in parts for k in ("mods", "aff", "weak", "sep"))
    ):
        return "direct", tuple(REFERENCE["forms"][letters])
    if (
        len(parts) >= 2
        and parts[-2]["v"]
        and not parts[-2].get("weak")
        and not parts[-1]["mods"]
    ):
        nuc = NUCLEUS.get(parts[-2]["c"])
        end = END.get(parts[-1]["c"])
        onset = "".join(p["c"] + p["mods"] for p in parts[:-2])
        if nuc and end:
            return "candidate", (INITIAL.get(onset, "n"), nuc, end)
    return "rule", None


def rule_features(signal, details):
    """WORLD analysis uses the known pulse trajectory; unvoiced frames stay unvoiced."""
    n = (len(signal) + HOP - 1) // HOP
    x = np.pad(signal, (0, n * HOP - len(signal)))
    x *= min(0.90 / np.max(abs(x)), 0.16 / np.sqrt(np.mean(x * x) + 1e-12))
    t = np.arange(n) * HOP / SR
    hz = np.asarray(details["f0"], dtype=float)
    f0 = hz[np.minimum(len(hz) - 1, np.rint(t * 1000).astype(int))]
    good = f0 > 0
    if not good.any():
        raise ValueError("No voiced frames")
    sp = pw.cheaptrick(x, f0, t, SR, f0_floor=72, fft_size=v.FFT)
    ap = pw.d4c(x, f0, t, SR, fft_size=v.FFT)
    z = np.zeros((n, 205))
    z[:, 100:200] = [
        np.interp(MELS, GRID, r) for r in 0.5 * np.log(np.maximum(1e-12, sp))
    ]
    z[:, 200:203] = pw.code_aperiodicity(ap, SR).clip(-60.0, 0.0)
    z[good, 200] = np.minimum(z[good, 200], -12.0)
    z[:, 203] = np.interp(t, t[good], np.log(f0[good] / 150.0))
    z[:, 204] = good.astype(float)
    return x, z, t


class Renderer(Speaker):
    @lru_cache(maxsize=192)
    def reference(self, fields):
        return self.synthesize(*fields)

    @lru_cache(maxsize=512)
    def guide(self, fields):
        _, vowel, coda = fields
        from .model import NUC

        idx = NUC.index(vowel) * 6 + LAB.index(coda)
        if int(self.nets[0].head.support[idx]) < 24:
            return None
        z, start, length = self.parameters(*fields)
        return z[start : start + length, 100:200].copy()

    def render_plan(self, score, front):
        method, fields = route(score)
        if method == "direct":
            return method, self.reference(fields)
        x, z, t = rule_features(*front)
        if method == "candidate":
            spec = self.guide(fields)
            if spec is None:
                method = "rule"
            else:
                method = "assisted"
                a, b = front[1]["spans"][-2:]
                end = (b["end"] if fields[-1] in LAB[:3] else a["end"]) / 1000.0
                start = a["start"] / 1000.0
                u = np.clip((t - start) / (end - start), 0.0, 1.0)
                loc = u * (len(spec) - 1)
                j = np.minimum(loc.astype(int), len(spec) - 2)
                target = spec[j] + (loc - j)[:, None] * (spec[j + 1] - spec[j])
                # Bounded relative spectral correction, never substitute a donor waveform.
                before = z[:, 100:200]
                delta = target - before
                delta -= np.mean(delta[:, 3:64], 1, keepdims=True)
                correction = gaussian_filter1d(delta, 1.45, axis=1).clip(-2.0, 2.0)
                gate = (
                    v.soft(u, 0.10, 0.69)
                    * (1.0 - v.soft(t, end - 0.007, end + 0.008))
                    * z[:, 204]
                )
                z[:, 100:200] = before + 0.48 * gate[:, None] * correction
        y = v.render(self.filter, z, seed=241085)
        y = v.apply(z, y, self.cal, self.alpha).astype(float)
        # Preserve weak frication and releases; smooth the join across voiced/unvoiced boundaries.
        pos = np.arange(len(y)) / HOP
        voiced = np.interp(pos, np.arange(len(z)), gaussian_filter1d(z[:, 204], 0.82))
        original = np.interp(pos, np.arange(len(z)), v.local_rms(x))
        rms = np.interp(pos, np.arange(len(z)), v.local_rms(y))
        y *= np.clip((original + 0.003) / (rms + 0.003), 0.45, 1.65)
        neural = 0.27 + 0.69 * voiced
        out = (y * neural + x * (1.0 - neural)) * (
            1.0 - v.soft((np.arange(len(y)) - len(y) + 1) / SR, -0.019, 0.0)
        )
        if not np.isfinite(out).all() or np.std(out) < 0.001:
            raise ValueError("Silent or invalid hybrid")
        out = v.shared_level(out)
        return method, out

    def batch(self, plans):
        for s, b in zip(plans, pronounce(plans), strict=True):
            path, audio = self.render_plan(s, b)
            yield path, pcm(audio)
