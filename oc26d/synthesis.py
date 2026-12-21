"""Fixed OC26D implementation for isolated syllables at 24 kHz. No reference recordings."""

# Original contributions by ShokouP, LicenseRef-MITNC-1.0; see SOURCES.md.
import hashlib
import io
import json
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from . import vocoder as v
from .model import LAB, NUC, ONSET, Closure, Composite, PhoneModel
from .vocoder import HOP, SR

HERE = Path(__file__).resolve().parent
REFERENCE = json.loads((HERE / "fixtures.json").read_bytes())


def load_model(net, path):
    net.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return net.eval().requires_grad_(False)


def restore(folder):
    spec = json.loads((HERE / "manifest.json").read_bytes())
    if spec["architecture"] != "OC26D" or len(spec["files"]) != 10:
        raise ValueError("Unexpected manifest")
    for name, wanted in spec["files"].items():
        path = folder / name
        if (
            name != Path(name).name
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != wanted
        ):
            raise ValueError("Missing or different weight: " + name)
    nets = []
    for seed in spec["seeds"]:
        front = load_model(PhoneModel("pair"), folder / f"acoustic-{seed}.safetensors")
        post = load_model(Closure("registered"), folder / f"adapter-{seed}.safetensors")
        nets.append(Composite(front, post).eval().requires_grad_(False))
    wave_model = load_model(v.Wider(), folder / "filter.safetensors")
    level = v.Calibrator([folder / p for p in spec["level"]])
    return nets, wave_model, level, spec["alpha"]


def warp(z, t, grid):
    idx = np.concatenate(
        [np.linspace(a, b, n, endpoint=False) for a, b, n in zip(t[:-1], t[1:], grid)]
    )
    i = idx.astype("int32").clip(0, len(z) - 1)
    w = (idx - i).clip(0, 1).astype("float32")[:, None]
    return z[i] + w * (z[np.minimum(i + 1, len(z) - 1)] - z[i])


def pcm(waveform):
    a = np.asarray(waveform, dtype=np.float64)
    if a.ndim != 1 or not np.isfinite(a).all() or not len(a) or abs(a).max() > 1:
        raise ValueError("Invalid audio")
    return np.rint(a * 32767).astype("<i2").tobytes()


def wav(waveform):
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setparams((1, 2, SR, 0, "NONE", "not compressed"))
        w.writeframes(pcm(waveform))
    return f.getvalue()


class Speaker:
    """Median of modern carrier conditions 1/3/6. No speaker conditioning or lookup."""

    def __init__(self, folder=None):
        self.nets, self.filter, self.cal, self.alpha = restore(
            Path(folder) if folder else HERE / "weights"
        )

    @torch.inference_mode()
    def predict(self, onset, vowel, coda):
        x = torch.tensor(
            [
                [ONSET.index(onset), NUC.index(vowel), LAB.index(coda), i]
                for i in (0, 2, 5)
            ]
        )
        pairs = [net(x) for net in self.nets]
        z, lg = [torch.stack([q[j] for q in pairs]).mean(0) for j in (0, 1)]
        z = self.nets[0].physical(z).double().numpy()
        return np.median(z, axis=0), np.median(lg.exp().double().numpy(), axis=0)

    def parameters(self, onset, vowel, coda):
        features, d = self.predict(onset, vowel, coda)
        first = int(np.clip(np.rint(d[0]), 4, 54))
        total = int(np.clip(np.rint(d[1] + d[2]), 15, 128))
        tail = int(np.clip(np.rint(d[3]), 4, 28))
        left = int(np.clip(round(total * 36 / 66), 3, total - 3))
        raw = warp(features, [0, 20, 56, 86, 96], [first, left, total - left, tail])
        z = np.zeros((len(raw), 205))
        z[:, 100:] = raw
        z[:, 100:200] = np.clip(raw[:, :100], -13.82, 1.4)
        z[:, 200:203] = np.clip(z[:, 200:203], -60.0, 0.0)
        z[:, 204] = (z[:, 204] > 0.52).astype(float)
        z[first + total :, 204] = 0.0
        if LAB.index(coda) < 3:
            z[first + total :, 100:200] = -13.82
        t = np.clip((np.arange(len(z)) - first) / total, 0, 1)
        z[:, 203] = np.log(
            (150.0 + 5.5 * np.sin(np.pi * (1.12 * t + 0.018)) - 19.0 * t**1.45) / 150.0
        )
        return z, first, total

    def synthesize(self, onset, vowel, coda):
        z, first, total = self.parameters(onset, vowel, coda)
        x = v.render(self.filter, z, seed=241085)
        x = v.apply(z, x, self.cal, self.alpha).astype(float)
        if LAB.index(coda) < 3:
            t = (np.arange(len(x)) - (first + total) * HOP) / SR
            x *= 1.0 - v.soft(t, -0.034, 0.003)
        else:
            x *= 1.0 - v.soft((np.arange(len(x)) - len(x) + 1) / SR, -0.018, 0.0)
        y = np.frombuffer(pcm(v.shared_level(x)), dtype="<i2").astype(float) / 32767
        if len(y) != len(z) * HOP or np.std(y) < 0.010 or abs(y).max() > 0.871:
            raise ValueError("Unusable waveform")
        return y

    def word(self, form):
        try:
            fields = REFERENCE["forms"][form]
        except KeyError as err:
            raise ValueError("Outside the 101 supported reference forms") from err
        return self.synthesize(*fields)

    def verify(self, folder=None):
        fields = {"".join(f): f for f in REFERENCE["forms"].values()}
        fields["laat"] = ["l", "aa", "t"]
        if set(fields) != set(REFERENCE["sha256"]) or len(fields) != 102:
            raise ValueError("Fixture inventory")
        if folder:
            Path(folder).mkdir(exist_ok=True, parents=True)
        for key in sorted(fields):
            audio = wav(self.synthesize(*fields[key]))
            if hashlib.sha256(audio).hexdigest() != REFERENCE["sha256"][key]:
                raise ValueError("PCM mismatch: " + key)
            if folder:
                with (Path(folder) / (key + ".wav")).open("xb") as f:
                    f.write(audio)
        return len(fields)
