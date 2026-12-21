# ShokouP · SkTTS v0.7 · original contributions LicenseRef-MITNC-1.0
# See ../LICENSE, ../LICENSE-MIT.txt and SOURCES.md for separate rights and provenance.
"""OC13 source-filter vocoder. Stage 04 uses three level estimators."""

import math

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from torch.nn import functional as F

SR = 24000
HOP = 256
FFT = 1024
FLOOR = 1.0e-5


def weights(anchors, dest):
    j = np.searchsorted(anchors, dest, side="right").clip(1, len(anchors) - 1)
    s = ((dest - anchors[j - 1]) / (anchors[j] - anchors[j - 1])).clip(0, 1)
    w = np.zeros((len(anchors), len(dest)), np.float32)
    for i in range(len(j)):
        w[j[i] - 1, i] = 1 - s[i]
        w[j[i], i] = s[i]
    return torch.from_numpy(w)


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.ln = nn.LayerNorm(c)
        self.conv = nn.Conv1d(c, 2 * c, 3, padding=d, dilation=d)
        self.mix = nn.Linear(c, c)
        self.sc = nn.Parameter(torch.full((c,), 0.28))

    def forward(self, x):
        z = self.conv(self.ln(x).transpose(1, 2)).transpose(1, 2)
        a, b = z.chunk(2, -1)
        return x + self.sc * self.mix(F.silu(a) * torch.sigmoid(b))


class Filter(nn.Module):
    def __init__(self, width=144):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(105, width), nn.LayerNorm(width))
        self.body = nn.Sequential(*(Block(width, d) for d in [1, 2, 4, 2, 1]))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 300))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        grid = np.linspace(0.0, SR / 2, FFT // 2 + 1)
        mel = 700 * np.expm1(np.linspace(0, np.log1p(SR / 1400), 102))[1:-1]
        self.register_buffer("hz", weights(mel, grid))
        self.register_buffer("noise", weights(np.linspace(0, SR / 2, 5), grid))
        self.register_buffer("window", torch.hann_window(FFT))
        self.register_buffer(
            "causal",
            torch.cat(
                [
                    torch.ones(1),
                    torch.ones(FFT // 2 - 1) * 2,
                    torch.ones(1),
                    torch.zeros(FFT // 2 - 1),
                ]
            ),
        )
        self.register_buffer("time", torch.arange(HOP) / HOP)
        self.register_buffer(
            "bias", torch.tensor([4.5] * 100 + [18.0, 10.0, 4.0, 0.0, -0.5])
        )
        self.register_buffer(
            "scale", torch.tensor([0.26] * 100 + [0.052, 0.076, 0.13, 2.6, 2.0])
        )

    @torch.no_grad()
    def source(self, z, noise=None, phase=None):
        B, T, _ = z.shape
        if noise is None:
            noise = torch.randn(B, T * HOP, device=z.device)
        if phase is None:
            phase = torch.rand(B, 1, device=z.device)
        f0 = (z[:, :, 103].clamp(-0.85, 0.84).exp() * 150).unsqueeze(-1)
        nxt = torch.cat((f0[:, 1:], f0[:, -1:]), 1)
        f = (f0 + (nxt - f0) * self.time).flatten(1)
        # Interpolate between adjacent bandlimited impulse trains at the varying F0.
        p = torch.frac((torch.cumsum(f / SR, 1) + phase) + 0.5) - 0.5
        width = 11100 / f

        def comb(n):
            a = 2 * n + 1
            return a * torch.sinc(a * p) / torch.sinc(p) - 1

        n = torch.floor(width)
        h = torch.lerp(comb(n), comb(n + 1), width - n) * torch.sqrt(f / SR)
        waves = torch.cat((h, noise), 0)
        frames = (
            F.pad(waves, (FFT // 2, FFT // 2 - HOP)).unfold(1, FFT, HOP) * self.window
        )
        a, b = torch.fft.rfft(frames).chunk(2, 0)
        return a, b

    def forward(self, z, noise=None, phase=None):
        B, T, D = z.shape
        if D != 105:
            raise ValueError(
                "Expected 100 WORLD bands plus AP, pitch and voiced indicator"
            )
        harm, rnd = self.source(z, noise, phase)
        u = (z + self.bias) * self.scale
        e = self.head(self.body(self.encoder(u)))
        color, aspir, offset = e.chunk(3, -1)
        # Minimum-phase envelope from the real cepstrum with bounded learned phase correction.
        log_filter = (z[:, :, :100] + 2.1 * torch.tanh(color)) @ self.hz
        cep = torch.fft.irfft(log_filter, n=FFT)
        resp = torch.fft.rfft(self.causal * cep)
        mag = torch.exp(resp.real.clamp(-13.0, 2.0))
        rot = resp.imag + 1.35 * (torch.tanh(offset) @ self.hz)
        tf = torch.complex(mag * torch.cos(rot), mag * torch.sin(rot))
        ap = z[:, :, 100:103].clamp(-60.0, 0.0)
        curve = (
            torch.cat((ap[:, :, :1] * 0 - 50.0, ap, ap[:, :, :1] * 0), 2) @ self.noise
        )
        ratio = (
            curve * (math.log(10.0) / 20.0) + 2.5 * (torch.tanh(aspir) @ self.hz)
        ).clamp(-6.0, 0.0)
        v = z[:, :, 104:105].clamp(0, 1)
        mix = (1.0 - v) + v * torch.exp(ratio * 2)
        X = (
            harm * torch.sqrt((1.0 - mix).clamp(min=1.0e-7))
            + rnd * torch.sqrt(mix.clamp(min=1.0e-7))
        ) * tf
        frames = torch.fft.irfft(X, n=FFT) * self.window

        # Overlap-add. Foreground alignment is centered; the final half-window fades into padding.
        def fold(q):
            return F.fold(
                q.transpose(1, 2),
                output_size=(1, (T - 1) * HOP + FFT),
                kernel_size=(1, FFT),
                stride=(1, HOP),
            ).flatten(1)[:, FFT // 2 : FFT // 2 + T * HOP]

        out = fold(frames) / fold(
            self.window.square()[None, None, :].expand(1, T, -1)
        ).clamp(min=0.7)
        return out


@torch.inference_mode()
def render(net, x, seed=241085):
    src = np.asarray(x, dtype=np.float32)
    z = torch.from_numpy(src[:, 100:205].copy()).unsqueeze(0)
    z[:, :, 104] = (z[:, :, 104] > 0.52).float()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n = torch.randn(1, len(x) * HOP, generator=rng)
    p = torch.rand(1, 1, generator=rng)
    dev = next(net.parameters()).device
    y = net(z.to(dev), n.to(dev), p.to(dev))
    return normalize(y[0].cpu().numpy())


def normalize(y):
    y = np.asarray(y).astype("float64")
    if not np.isfinite(y).all() or np.std(y) < 1e-5:
        raise ValueError("Invalid audio")
    y = signal.sosfiltfilt(
        signal.butter(2, 65, btype="highpass", fs=SR, output="sos"), y
    )
    y *= min(0.164 / (np.mean(y * y) ** 0.5), 0.936 / abs(y).max())
    y[:192] *= np.linspace(0, 1, 192)
    y[-408:] *= np.linspace(1, 0, 408)
    return y.astype(np.float32)


class Wider(Filter):
    @torch.no_grad()
    def source(self, z, noise=None, phase=None):
        B, T, _ = z.shape
        if noise is None:
            noise = torch.randn(B, T * HOP, device=z.device)
        if phase is None:
            phase = torch.rand(B, 1, device=z.device)
        f0 = (z[:, :, 103].clamp(-0.85, math.log(465 / 150)).exp() * 150).unsqueeze(-1)
        nxt = torch.cat((f0[:, 1:], f0[:, -1:]), 1)
        f = (f0 + (nxt - f0) * self.time).flatten(1)
        p = torch.frac(torch.cumsum(f / SR, 1) + phase + 0.5) - 0.5
        width = 11100 / f

        def comb(n):
            a = 2 * n + 1
            return a * torch.sinc(a * p) / torch.sinc(p) - 1

        n = torch.floor(width)
        h = torch.lerp(comb(n), comb(n + 1), width - n) * torch.sqrt(f / SR)
        waves = torch.cat((h, noise), 0)
        frames = (
            F.pad(waves, (FFT // 2, FFT // 2 - HOP)).unfold(1, FFT, HOP) * self.window
        )
        return torch.fft.rfft(frames).chunk(2, 0)


def norm_input(z):
    a = z[:, :, 100:103].clamp(-60.0, 0.0)
    return torch.cat(
        [
            z[:, :, :100].clamp(-13.82, 4.0),
            a,
            z[:, :, 103:104].clamp(-0.85, 1.14),
            z[:, :, 104:105].gt(0.52).float(),
        ],
        -1,
    )


def smooth(x):
    return 0.5 * x + 0.25 * F.pad(x[:, :-1], (1, 0)) + 0.25 * F.pad(x[:, 1:], (0, 1))


def envelope(frame_mean_square):
    return (smooth(frame_mean_square) + FLOOR**2).sqrt()


class Level(nn.Module):
    def __init__(self, w=48):
        super().__init__()
        mel = 700 * np.expm1(np.linspace(0, np.log1p(SR / 1400), 102))[1:-1]
        bands = np.gradient(mel)
        bands = bands / bands.sum()
        self.register_buffer("weights", torch.as_tensor(bands, dtype=torch.float32))
        self.register_buffer(
            "bias", torch.tensor([4.5] * 100 + [18.0, 10.0, 4.0, 0.0, -0.5, 3.0])
        )
        self.register_buffer(
            "scale", torch.tensor([0.26] * 100 + [0.052, 0.076, 0.13, 2.6, 2.0, 0.50])
        )
        self.encoder = nn.Sequential(nn.Linear(106, w), nn.LayerNorm(w))
        self.body = nn.ModuleList([Block(w, k) for k in (1, 2, 4, 1)])
        self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, z, valid):
        z = norm_input(z)
        power = (torch.exp(2 * z[:, :, :100]) * self.weights).sum(2) * valid
        # Power at the synthesis window centers approximates local energy. Align to half-hop.
        middle = 0.5 * power + 0.5 * F.pad(power[:, 1:], (0, 1))
        guess = envelope(middle * valid).log()
        v = valid.unsqueeze(2)
        x = (
            self.encoder(
                (torch.cat([z, guess.unsqueeze(-1)], -1) + self.bias) * self.scale
            )
            * v
        )
        for block in self.body:
            x = block(x) * v
        out = (guess - 0.19 + self.head(x).squeeze(2)).clamp(-11.51, -0.15)
        return torch.where(valid, out, -11.51)


def get_model(p, dev="cpu"):
    net = Level()
    net.load_state_dict(load_file(str(p), device="cpu"), strict=True)
    return net.to(dev).eval().requires_grad_(False)


class Calibrator:
    def __init__(self, paths):
        self.nets = [get_model(p) for p in paths]
        if len(self.nets) != 3:
            raise ValueError("Expected three calibration models")

    @torch.inference_mode()
    def predict(self, z):
        assert z.ndim == 2 and z.shape[1] == 205 and np.isfinite(z[:, 100:205]).all()
        t = torch.as_tensor(z[:, 100:205].astype(np.float32)).unsqueeze(0)
        mask = torch.ones(t.shape[:2], dtype=torch.bool)
        val = (
            torch.stack([net(t, mask)[0] for net in self.nets])
            .mean(0)
            .exp()
            .numpy()
            .astype("float64")
        )
        assert np.isfinite(val).all()
        return val


def local_rms(y):
    v = np.mean(y.reshape(-1, HOP) ** 2, 1)
    return np.sqrt(np.convolve(v, [0.25, 0.5, 0.25], mode="same") + FLOOR**2)


def control(y, estimated):
    # Only predicted levels and the current generated signal are used.
    s = np.array(y, dtype="float64")
    r = local_rms(s)
    target = np.clip(np.sqrt(np.mean(estimated**2)), 0.024, 0.164)
    amp = np.log((estimated + 0.001) / (r + 0.001))
    active = np.minimum(1.0, np.sqrt(estimated * r) / 0.018)
    amp = gaussian_filter1d(amp, 1.15, mode="nearest")
    amp -= np.average(amp, weights=r * r + 1e-8)
    amp = np.clip(amp, -0.35, 0.35) * active
    line = np.interp(np.arange(len(y)) / HOP - 0.5, np.arange(len(r)), amp)
    return s, line, target


def apply_control(bundle, alpha, detail=False):
    y, line, target = bundle
    assert 0 <= alpha <= 1
    a = y * np.exp(line * alpha)
    g = np.clip(target / (np.mean(a * a) ** 0.5 + 1.0e-10), 0.65, 1.45)
    a *= g
    mask = abs(a) > 0.86
    if np.any(mask):
        a[mask] = np.sign(a[mask]) * (
            0.86 + 0.076 * np.tanh((np.abs(a[mask]) - 0.86) / 0.076)
        )
    assert np.isfinite(a).all() and abs(a).max() < 0.937
    ret = a.astype("float32")
    return (
        (ret, dict(knee=float(mask.mean()), gain=float(g), target=float(target)))
        if detail
        else ret
    )


def apply(z, waveform, cal, alpha):
    return apply_control(control(waveform, cal.predict(z)), alpha)


def shared_level(y):
    y = y.astype("float64")
    level = np.sqrt(np.mean(y * y))
    peak = np.max(abs(y))
    assert level > 0.002 and np.isfinite(y).all()
    return y * min(0.128 / level, 0.87 / peak)


def smoothstep(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def soft(t, a, b):
    return smoothstep((t - a) / (b - a))
