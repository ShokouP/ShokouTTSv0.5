# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Five-syllable Middle Chinese pilot. The neural decoder resynthesizes each line."""

import argparse, math
import wave, json, torch, numpy as np
from torch import nn
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from pathlib import Path
from safetensors.torch import load_file
from synthesis import (
    Bank116,
    DATA,
    DEVICE,
    SR,
    labels,
    make110,
    make116,
    sequence,
    sha,
    steady63,
    style37,
    timed,
    tokenize,
)
from phase122 import Meter122
from grid122 import descriptor122, line122

D114 = DATA / "rhythm114"


def voiced111(x):
    z = x[: len(x) // 72 * 72].reshape(-1, 72)
    a = np.sqrt(np.mean(z * z, 1))
    i = np.flatnonzero(a > max(1.0e-5, a.max() * 0.019))
    return (i[0] * 72 / 300, (i[-1] + 1) * 72 / 300)


@torch.inference_mode()
def trace111(bank, r, fn=make110):
    gen = bank.net.decoder.generator
    states = []
    acoustic = []
    out = []

    def save(mod, input, output):
        states.append(tuple(x.detach().clone() for x in input))
        out.append(output.detach().clone())

    def base(mod, input, output):
        acoustic.append(tuple(x.detach().clone() for x in input))

    g = gen.register_forward_hook(save)
    h = bank.net.decoder.register_forward_hook(base)
    try:
        y, span, route = fn(bank, r)
    finally:
        g.remove()
        h.remove()
    x, style, f = states[-1]
    wave = out[-1].reshape(-1).cpu().numpy().astype(float)
    a, b = voiced111(wave)
    ac, fr, n, vo = acoustic[-1]
    assert (
        len(f[0]) == x.shape[-1] == len(fr[0]) and torch.allclose(style, vo) and torch.allclose(f, fr)
    )
    clock = steady63(bank, r)[-1]
    start, end = map(float, clock)
    return (
        {k: v.cpu().contiguous().clone() for k, v in dict(x=x, f=f, ref=style, n=n, ac=ac).items()},
        dict(raw=[float(a), float(b)], clock=[start, end], solo=span, route=route, states=len(states)),
        y,
    )


def ease112(t):
    p = np.clip(t, 0.0, 1.0)
    return p * p * (3.0 - 2.0 * p)


def scale112(x):
    y = x - np.mean(x)
    absref = np.sqrt(np.percentile(uniform_filter1d(y * y, 481), 85).clip(1.0e-9))
    y *= min(0.138 / absref, 0.841 / np.max(abs(y)))
    return y


def assemble112(rows, line, rate=1.0, var=1.0, air=1.0, jitter=1.0):
    L = len(rows)
    knots = []
    refs = []
    cursor = 0
    assert L in (5, 7)
    contour = (
        [0.31, 0.86, 0.19, -0.03, -0.41] if L == 5 else [0.31, 0.48, 0.12, 0.73, 0.08, -0.14, -0.41]
    )
    length = [0.86, 1.03, 0.78, 0.88, 1.18] if L == 5 else [0.85, 0.92, 0.82, 0.99, 0.77, 0.86, 1.12]
    loud = [0.2, 0.3, -0.16, 0.02, -0.37] if L == 5 else [0.15, 0.1, -0.16, 0.25, -0.06, 0.07, -0.33]
    gate = [1] if L == 5 else [1, 3]
    for i, z in enumerate(rows):
        r = z["row"]
        aa, bb = z["clock"]["clock"]
        u, w = z["clock"]["raw"]
        fast = r["coda"] in ("p", "t", "k")
        # Closure after a checked rime is kept short. Full vowel offsets may
        # contain carrier padding that should not become a voiced appendage.
        last = min(bb + (4.35 if fast else 7.65 if r["coda"] in ("n", "m", "ŋ") else 6.9), w + 0.2)
        first = min(u - 0.35, aa - 1.6)
        left = first - (6.0 if i == 0 else 0.7)
        after = 4.0 if i in gate else 1.0 if fast else 0.15
        right = last + (7.2 if i + 1 == L else after)
        # A common time warp, applied to acoustic parameters before waveform generation.
        span = bb - aa
        dur = max(8.9 if fast else 11.35, span * length[i] / rate)
        if fast:
            dur = max(8.7, min(dur, 14.4))
        c = cursor
        v0 = round(c + (aa - left) * (0.93 if i else 0.96))
        v1 = v0 + round(dur)
        stop = round(v1 + (right - bb) * (0.95 if fast else 0.87))
        if i == L - 1:
            stop += stop % 2
        j = np.arange(c, stop)
        loc = np.interp(j, [c, v0, v1, stop], [left, aa, bb, right])
        f = np.interp(loc, np.arange(len(z["f"])), z["f"])
        n = np.interp(loc, np.arange(len(z["n"])), z["n"])
        phase = np.clip((j - v0) / max(1, v1 - v0), 0.0, 1.0)
        amp = contour[i] + [0.1, -0.33, 0.49, -0.27][line]
        bias = amp + 0.23 * np.sin(np.pi * phase) - (0.24 + (0.35 if i + 1 == L else 0.0)) * phase
        if r["tone"] == "33" and line % 2 and i == L - 1:
            bias -= 0.58 * phase**2
        # Constrain large solo glides without flattening lexical tone.
        centre = 124.0 if r["voice"] == "male" else 211.0
        controlled = centre * np.exp2(0.85 * np.log2(f.clip(60.0, 470.0) / centre) + var * bias / 12.0)
        f = f + ease112((f - 0.46 * centre) / (0.34 * centre)) * (controlled - f)
        level = loud[i] - 0.24 * phase
        n = n + 0.33 * air * level
        target = np.arange(z["x"].shape[-1])

        def at(values, src):
            h = np.interp(loc, target, src).clip(0, values.shape[-1] - 1.0)
            a = h.astype(int)
            p = h - a
            return values[:, a] * (1.0 - p) + values[:, (a + 1).clip(max=values.shape[1] - 1)] * p

        x = at(z["x"], target)
        ac = at(z["ac"], (target - 0.5) / 2.0)
        knots.append(
            dict(
                char=r["char"],
                ipa=r["ipa"],
                tone=r["tone"],
                category=r["category"],
                coda=r["coda"],
                i=i,
                a=v0,
                b=v1,
                left=c,
                right=stop,
                level=float(loud[i]),
                shift=float(amp),
                start=float(c / 80.0),
                end=float(stop / 80.0),
            )
        )
        refs.append((x, ac, f, n))
        cursor = stop
    x, ac, f, n = [np.concatenate(k, axis=-1) for k in zip(*refs)]
    ac = 0.5 * (ac[:, 0::2] + ac[:, 1::2])
    # Anticipatory changes across short boundaries, without a global low-pass of the score.
    for q in knots[1:]:
        k = q["left"]
        x[:, k - 1 : k + 1] = (
            0.83 * x[:, k - 1 : k + 1]
            + 0.17 * gaussian_filter1d(x[:, k - 4 : k + 4], 1.06, axis=-1)[:, 3:5]
        )
    return x, ac, f, n, knots


def polish112(y, knots, rate=1.0):
    y = sosfiltfilt(butter(3, [51.0, 9000.0], fs=SR, output="sos", btype="bandpass"), y)
    tm = np.arange(len(y)) / 300.0
    lev = uniform_filter1d(y * y, 333)
    # Loudness is adjusted by a single continuous curve, not one peak normalizer per word.
    aims = []
    at = []
    for q in knots:
        a, b = q["a"], q["b"]
        u = np.sqrt(np.percentile(lev[(tm >= a) & (tm <= b)], 72).clip(1.0e-10))
        aims.append(np.clip(20 * np.log10(0.127 / u) + q["level"], -7.0, 9.0))
        at.append(0.5 * (a + b))
    gain = np.interp(tm, at, aims)
    y *= 10.0 ** (gain / 20.0)
    # Prevent unwanted post-release voicing in checked syllables.
    for q in knots:
        if q["coda"] not in ("p", "t", "k"):
            continue
        a = q["b"] + 0.35
        b = q["right"]
        wet = ease112((tm - a) / 2.35) * (1.0 - ease112((tm - b + 0.64) / 1.38))
        y *= 1.0 - wet * 0.998
    y *= ease112(tm / 2.4) * ease112((len(y) / 300.0 - tm) / 3.5)
    return scale112(y)


def write112(path, root, lines, spec, g, variant):
    d = []
    st = 0
    timeline = []
    clips = []
    for i, (y, k, notes) in enumerate(lines):
        fp = path / (variant + "-" + str(i + 1) + ".wav")
        sound(fp, y)
        d.append(y)
        timeline.append(
            dict(
                line=spec["lines"][i],
                start=st / SR,
                end=(st + len(y)) / SR,
                frames=len(y),
                points=k,
                settings=notes,
                sha=sha(fp.read_bytes()),
            )
        )
        st += len(y)
        if i + 1 < len(lines):
            pause = round(SR * (0.246 if i % 2 == 0 else 0.425))
            d.append(np.zeros(pause))
            st += pause
    allwave = np.concatenate(d)
    fp = path / (variant + ".wav")
    sound(fp, allwave)
    out = dict(
        sha=sha(fp.read_bytes()),
        sr=SR,
        voice=g,
        method=variant,
        lines=timeline,
        seconds=len(allwave) / SR,
    )
    fp.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")
    print(spec["slug"], g, variant, round(out["seconds"], 3), round(np.std(allwave), 3))


def pack113(rows, space="foot"):
    seq = ""
    pos = []
    for i, z in enumerate(rows):
        r = z["row"]
        t = tokenize(r)
        silent = r["ipa"].startswith("ʔ")
        ini = t["ini"]
        body = t["body"]
        tail = t["coda"]
        if i and (space == "all" or space == "foot" and (i == 2 or i == 4 and len(rows) == 7)):
            seq += " "
        left = len(seq) + 1
        seq += ini + body + t["tag"] + tail
        pos.append([left, left + len(ini), left + len(ini + body) + 1, len(seq) + 1])
    return seq + ".", pos


def state113(net, rows, space="foot", pitchref=1.0):
    text, pos = pack113(rows, space)
    ref = style37(rows[0]["row"]["voice"]).to(net.device)
    ref[:, :128] = torch.tensor(rows[0]["ref"], device=net.device, dtype=torch.float)[None]
    states = sequence(net, labels(net, text), ref)
    dur = states[-1].round().clip(1.0, 22.0).cpu().numpy().astype(int)
    ac, f, n = timed(net, states, ref, dur)
    clock = 2 * np.r_[0, np.cumsum(dur)]
    return (
        ac[0].cpu().numpy().astype(float),
        f[0].cpu().numpy().astype(float),
        n[0].cpu().numpy().astype(float),
        clock[np.asarray(pos)],
        text,
        dur,
    )


class Arc114(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.local = nn.Sequential(
            nn.Conv1d(width, 2 * width, 3, padding=1), nn.GLU(1), nn.Conv1d(width, width, 1)
        )
        self.context = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.gate = nn.Sequential(nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width))

    def forward(self, z, cond):
        x = self.norm(z)
        F0 = self.local(x.transpose(1, 2)).transpose(1, 2)
        q, k, v = self.context(x).chunk(3, -1)
        att = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(q.shape[-1]), dim=-1) @ v
        return z + 0.42 * F0 + 0.40 * self.mix(att) + 0.29 * self.gate(x + cond)


class Line114(nn.Module):
    def __init__(self, width=96, layers=4):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(12, width), nn.SiLU(), nn.Linear(width, width))
        self.noise = nn.Linear(31, width)
        self.time = nn.Sequential(nn.Linear(14, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Arc114(width) for _ in range(layers))
        self.end = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 31)
        )
        self.mean = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 31))

    def forward(self, z, t, cond):
        freq = torch.arange(1, 8, device=t.device, dtype=t.dtype) * math.pi
        p = t[:, None] * freq[None]
        e = self.stem(cond)
        u = self.time(torch.cat([p.cos(), p.sin()], 1))[:, None] + e
        z = self.noise(z) + u
        for b in self.blocks:
            z = b(z, u)
        return self.end(z), self.mean(e)

    def predict(self, cond, noise, temp=0.57, n=14):
        x = noise * temp
        for i in range(n):
            t = x.new_full((len(x),), i / n)
            a, m = self.forward(x, t, cond)
            b, _ = self.forward(x + a / n, t + 1.0 / n, cond)
            x = x + 0.5 * (a + b) / n
        return x * 0.74 + m * 0.26


@lru_cache(None)
def model115():
    f = D114 / "model.safetensors"
    q = json.loads(f.with_name("done.json").read_bytes())
    if q["checksum"] != sha(f.read_bytes()) or q["step"] <= 0:
        raise ValueError("rhythm weights")
    model = Line114()
    model.load_state_dict(load_file(str(f)))
    return model.eval().requires_grad_(False)


def curve115(rows, knots, f, line, seed, temp):
    n = len(rows)

    def pick(r):
        return 2.7 * (np.array([int(r["row"]["tone"][0]), int(r["row"]["tone"][-1])]) - 3.0)

    a, b = map(np.asarray, zip(*(pick(r) for r in rows)))
    width = np.array([(t["b"] - t["a"]) / 80.0 for t in knots])
    pk = np.array([0.5 * (t["a"] + t["b"]) for t in knots])
    step = np.diff(pk) / 80.0
    med = np.median(step)
    strength = np.array([t["level"] for t in knots])
    level = 2.35 * (strength - strength.mean())
    breath = np.r_[step, med] / med
    pos = np.arange(n)
    x = np.stack(
        [
            2.0 * pos / (n - 1) - 1.0,
            (pos == 0) * 1.0,
            (pos == n - 1) * 1.0,
            (a - a.mean()) * 0.24,
            (b - b.mean()) * 0.24,
            (b - a) * 0.21,
            (width / 0.147 - 1.0).clip(-0.6, 1.4),
            np.r_[0.0, breath[:-1] - 1.0],
            breath - 1.0,
            np.clip(level / 6.0, -1.4, 1.4),
            np.full(n, float(rows[0]["row"]["voice"] == "female")),
            np.full(n, med / 0.23 - 1.0).clip(-0.3, 0.76),
        ],
        1,
    )
    rng = np.random.default_rng(seed + 57115)
    cast = lambda a: torch.as_tensor(a, dtype=torch.float)[None]
    y = model115().predict(cast(x), cast(rng.normal(size=(n, 31))), temp)[0].numpy().astype(float)
    return y


def shared115(
    net,
    rows,
    line,
    rate=1.09,
    local=0.34,
    body=0.21,
    bridge=0.8,
    arc=1.0,
    temp=0.62,
    express=1.0,
    space="all",
):
    l = len(rows)
    joint, fc, nc, clock, text, dur = state113(net, rows, space)
    # Final punctuation is often assigned a long silence in the carrier.
    # Clip the duration prior, and defer rime length to the tonal plan.
    plans = []
    for row, window in zip(rows, clock):
        z = dict(row)
        t = dict(z["clock"])
        a, b = t["clock"]
        on, v, tail, end = window
        raw = np.clip(tail - v, 4, 16)
        goal = 13.0 if z["row"]["coda"] in ("p", "t", "k") else 19.5
        scale = np.clip((raw - 8) * 0.013 + 1.0, 0.94, 1.08)
        t["clock"] = [a, a + (0.74 * (b - a) + 0.26 * goal) * scale]
        z["clock"] = t
        plans.append(z)
    _, ac, f, n, knots = assemble112(plans, line, rate=rate, var=express)
    seed = int(
        sha((str(line) + rows[0]["row"]["voice"] + "".join(r["row"]["char"] for r in rows)).encode())[
            :7
        ],
        16,
    )
    phrase = curve115(rows, knots, f, line, seed, temp)
    T = len(f)
    idx = np.arange(T)
    axis = np.zeros_like(f)
    mask = np.zeros_like(f)
    amp = np.zeros_like(f)
    shifts = np.zeros_like(f)
    # Whole line context across neighbouring phones, preserving the transcription.
    for i, (r, k, w, node) in enumerate(zip(rows, knots, clock, phrase)):
        a, b, left, right = [k[u] for u in ("a", "b", "left", "right")]
        ini, start, tail, end = map(float, w)
        checked = k["coda"] in ("t", "p", "k")
        head = max(ini - 1, start - 12)
        p = idx[left:right]
        stop = min(tail + 6, end)
        if i + 1 == l and tail - start > 20:
            tail = start + 15
            stop = max(tail + 4, min(end, tail + 8))
        axis[p] = np.interp(p, [left, a, b, right], [head, start, tail - 0.85, max(tail, stop) - 0.35])
        phase = (p - a) / (b - a)
        mid = ease112((phase + 0.21) / 0.46) * (1.0 - ease112((phase - 0.82) / 0.31))
        guard = ease112((p - left) / 4.6) if i == 0 else np.ones(len(p))
        if i == l - 1:
            guard *= 1.0 - ease112((p - b - 1) / 6.0)
        # ɤ, ɨ, and the checking gesture are not robust Mandarin model phones.
        depth = body * (0.68 if "ɨ" in k["ipa"] or "ɤ" in k["ipa"] else 1.0)
        mask[p] = guard * (depth * mid + local * (1.0 - mid))
        if checked:
            mask[p] *= 1.0 - 0.65 * ease112((phase - 0.70) / 0.33)
        u = np.clip(phase, 0.0, 1.0)
        gate = np.sin(np.pi * u) ** 0.61
        fdev = np.interp(u, np.linspace(0.0, 1.0, 15), node[:15] * 1.6)
        achange = np.interp(u, np.linspace(0.0, 1.0, 15), node[15:30] * 8.0)
        deviation = gaussian_filter1d(fdev, 0.92)
        shifts[p] = arc * gate * np.clip(deviation, -1.38, 1.38)
        amp[p] = arc * gate * np.clip(achange, -4.4, 3.7)
        k.update(rhythm=round(float(node[-1]), 4), natural_f0=round(float(np.std(shifts[p])), 4))
        # Aspirated sounds and glottal stop closures retain a voicing break.
        if i and not (rows[i - 1]["row"]["coda"] in ("p", "t", "k")):
            pre = knots[i - 1]
            first = r["row"]["ipa"][0]
            son = first in "ɲɡɦbdljmzŋɣ"
            gap = 1.0 - 0.74 * float(i == 2 or i == 4 and l == 7)
            u0 = max(left - 5, pre["b"] + 1)
            u1 = min(a - 1, left + 4)
            if u0 < u1:
                js = np.arange(u0, u1)
                fraction = (js - u0) / (u1 - u0)
                link = (
                    bridge
                    * gap
                    * (1.0 - np.clip(pre["rhythm"], 0.0, 1.0) * 0.37)
                    * np.sin(np.pi * fraction)
                )
                if son:
                    f[js] += link * (np.interp(js, [u0, u1], [f[pre["b"]], f[a]]) - f[js])
                    n[js] += link * (np.maximum(n[js], 4.6) - n[js])
                else:
                    n[js] += 0.38 * link
                mask[js] = np.maximum(mask[js], local * 1.35 * link)
    pos = ((0.5 * (axis[::2] + axis[1::2]) - 0.5) / 2.0).clip(0, joint.shape[1] - 1.0)
    j = pos.astype(int)
    q = pos - j
    full = joint[:, j] * (1.0 - q) + joint[:, np.minimum(j + 1, joint.shape[1] - 1)] * q
    gate = 0.5 * (mask[::2] + mask[1::2])
    ac = ac + gate * (full - ac)
    # Nucleus vitality comes from ordinary continuous utterances. The underlying
    # tone and the vocal tract are shared for the entire line.
    f = f * np.exp2(shifts / 12.0)
    n = n + 0.144 * amp
    return ac, f, n, knots, text, seed


def continuous117(ac, f, n, knots, rows, tight=1.0, support=0.8, breath=1.0, shape=1.0):
    anchors = []
    bound = []
    tgt = 0
    segments = []
    ref = 124.0 if rows[0]["row"]["voice"] == "male" else 211.0
    for i, (k, r) in enumerate(zip(knots, rows)):
        a, b, lo, hi = [k[q] for q in ("a", "b", "left", "right")]
        checked = k["coda"] in ("p", "t", "k")
        nasal = k["coda"] in ("n", "m", "ŋ")
        prev = knots[i - 1] if i else None
        pause = i == 1 or i == 3 and len(rows) == 7
        end = i == len(rows) - 1
        phone = k["ipa"]
        oral = phone[0] in "ptkqʔʂʈɕ"
        sonic = phone[0] in "ɲŋʐɦmljzdɡb"
        hiss = phone.startswith(("tɕ", "ts", "ɕ", "ʂ", "ɦ", "h"))
        trimlead = (
            0.0
            if not i
            else min(max(0.0, a - lo - 4.4), tight * (0.75 if hiss else 1.6 if oral else 2.15))
        )
        trimtail = (
            0.0
            if end
            else (
                min(hi - b - 2.0, tight * (1.2 if nasal else 1.7))
                if pause
                else min(hi - b - 2.0, tight * (1.4 if checked else 3.35 if nasal else 4.65))
            )
        )
        beg = lo + trimlead
        stop = hi - trimtail
        # Give the two-syllable opening a clear caesura; preserve final nasals
        # by interpolating their acoustic states, rather than deleting the coda token.
        head = max(2, int(round(a - beg)))
        core = max(
            8, round((b - a) * (1.0 if checked else (1.0 + 0.065 * shape if end or pause else 0.976)))
        )
        tail = max(2, int(round(stop - b)))
        if end and (tgt + head + core + tail) % 2:
            tail += 1
        cursor = np.arange(head + core + tail)
        axis = np.interp(
            cursor,
            [0, head, head + core, head + core + tail],
            [lo + 0.76 * trimlead, a, b, hi - trimtail * (0.38 if nasal else 0.67)],
        )
        j0, j1 = tgt + head, tgt + head + core
        k.update(
            a=j0,
            b=j1,
            left=tgt,
            right=tgt + len(cursor),
            start=tgt / 80.0,
            end=(tgt + len(cursor)) / 80.0,
        )
        tgt += len(cursor)
        segments.append(axis)
    axis = np.concatenate(segments)
    s = np.arange(len(axis))
    f = np.interp(axis, np.arange(len(f)), f)
    n = np.interp(axis, np.arange(len(n)), n)
    j = ((axis[::2] + axis[1::2] - 1.0) / 4.0).clip(0, ac.shape[-1] - 1.0)
    p = j.astype(int)
    q = j - p
    ab = ac[:, p] * (1.0 - q) + ac[:, np.minimum(p + 1, ac.shape[-1] - 1)] * q
    scalar = np.arange(ab.shape[1]) * 2.0 + 0.5
    for i, k in enumerate(knots):
        a, b, lo, hi = [k[q] for q in ("a", "b", "left", "right")]
        checked = k["coda"] in ("p", "t", "k")
        if not i:
            continue
        prev = knots[i - 1]
        hit = prev["coda"] in ("t", "p", "k")
        soft = k["ipa"][0] in "ɲŋɦmljzdɡb"
        # Preserve a genuine voiceless occlusion even between two moving vowels.
        stop = k["ipa"].startswith(("p", "t", "k", "ʔ", "ʈ"))
        foot = i == 2 or i == 4 and len(rows) == 7
        if not hit:
            pre = int(prev["b"])
            left = max(prev["a"] + 1, pre - 4)
            right = min(a + 3, b - 1)
            z = np.arange(left, right)
            w = ease112((z - left) / max(2, lo - left - 1)) * (
                1.0 - ease112((z - lo - 1) / max(2, right - lo - 1))
            )
            power = support * (0.23 if foot else 1.0)
            h0 = f[pre - 3]
            h1 = f[a + 2]
            base = np.interp(z, [pre - 3, a + 2], [h0, h1])
            link = power * w * (0.98 if soft else 0.49 if not stop else 0.12)
            if stop:
                link[z >= lo - 1] = 0.0
            f[z] += link * (base - f[z])
            floor = (6.15 if soft else 4.65 if not stop else 3.65) * breath
            n[z] += power * w * np.maximum(0.0, floor - n[z]) * (0.46 if stop else 1.0)
            motion = scalar - lo
            ease = np.exp(-0.5 * ((motion + 0.34) / 2.7) ** 2)
            sm = gaussian_filter1d(ab, 1.35, axis=1)
            ab += power * (0.27 if stop else 0.47) * ease[None, :] * (sm - ab)
        if hit:
            # The following syllable cannot inherit an oral burst from the coda.
            i0 = prev["b"]
            f[i0 + 2 : lo] = 0.0
            n[i0 + 2 : lo] = np.minimum(n[i0 + 2 : lo], 0.58)
        if k["ipa"].startswith("ʔ"):
            f[lo : max(lo + 1, a - 1)] = 0.0
    return ab, f, n


def pad118(rows, ac, f, n, padding):
    def guard(z, size, post=False):
        start, end = z["clock"]["raw"]
        lo, hi = (math.ceil(end + 5.0), len(z["n"]) - 1) if post else (0, math.floor(start - 6.0))
        if hi - lo < 3:
            raise ValueError("silence")
        t = np.linspace(lo, hi, size)
        full = np.arange(len(z["n"]))
        v = np.interp(t, full, z["f"]).clip(0.0, 23.0)
        env = np.interp(t, full, z["n"])
        j = ((0.5 * (t[::2] + t[1::2]) - 0.5) / 2.0).clip(0, z["ac"].shape[-1] - 1)
        a = j.astype(int)
        g = j - a
        x = z["ac"][:, a] * (1.0 - g) + z["ac"][:, np.minimum(a + 1, z["ac"].shape[-1] - 1)] * g
        return x, v, env

    size = int(2 * round(padding * len(f) / 4))
    if size < 6:
        return ac, f, n, 0
    left = guard(rows[0], size)
    right = guard(rows[-1], size, True)
    a, u, v = [np.concatenate(q, axis=-1) for q in zip(left, (ac, f, n), right)]
    return a, u, v, size


def closure118(y, knots, depth):
    out = y.copy()
    t = np.arange(len(y)) / 300.0
    for j, r in enumerate(knots):
        if r["coda"] not in ("p", "t", "k"):
            continue
        if j + 1 >= len(knots):
            continue
        q = knots[j + 1]
        # Keep the oral closure quiet. Followed by a fricative, avoid discharging a
        # plosive at its onset. Preserve the spectral shape of the next sustained noise.
        b = r["b"]
        edge = q["left"]
        if q["ipa"].startswith(("h", "ɦ", "ɕ", "ʂ")):
            ids = (t >= b + 0.88) & (t < q["a"] + 0.21)
            cut = int(np.argmin(abs(t - (edge - 0.32))))
            up = int(np.argmin(abs(t - (q["a"] - 0.49))))
            if up < cut + 320:
                continue
            buf = y[cut:up]
            energy = np.sqrt(uniform_filter1d(buf**2, 79).clip(1.0e-12))
            smoothed = gaussian_filter1d(energy, 124.0)
            gain = (smoothed / energy.clip(0.001)).clip(0.16, 1.37)
            ramp = ease112((np.arange(len(buf)) - 21.0) / (0.34 * len(buf)))
            # Smooth high crest factor spikes that resemble another word-initial plosive.
            blend = ease112((np.arange(len(buf))[-1] - np.arange(len(buf))) / 133.0)
            out[cut:up] += depth * blend * (gain * ramp - 1.0) * buf
            if cut > round((b + 0.86) * 300):
                j0 = round((b + 0.86) * 300)
                op = np.arange(cut - j0)
                out[j0:cut] *= 1.0 - depth * ease112(op / np.clip(len(op) * 0.6, 18.0, 157.0))
    return out


@torch.inference_mode()
def natural118(net, rows, line, options):
    from device123 import guard as check_gpu

    check_gpu(DEVICE)
    controls = options.copy()
    aligned = controls.pop("aligned", False)
    change = controls.pop("blend", {})
    padding = controls.pop("padding", 0.58)
    clear = controls.pop("clear", 0.96)
    ac, f, n, knots, text, seed = shared115(net, rows, line, **controls)
    ac, f, n = continuous117(ac, f, n, knots, rows, **change)
    if aligned:
        ac, f, n = retime122(rows, knots, ac, f, n)
    full = len(f)
    ac, f, n, guard = pad118(rows, ac, f, n, padding)
    style = rows[0]["ref"]
    assert all(np.array_equal(style, t["ref"]) for t in rows)
    torch.manual_seed(seed)
    cast = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float, device=net.device)[None]
    y = net.decoder(cast(ac), cast(f), cast(n), cast(style)).reshape(-1).cpu().numpy().astype(float)
    y = y[guard * 300 : (guard + full) * 300]
    if not np.isfinite(y).all() or len(y) != full * 300:
        raise ValueError("render failed")
    y = closure118(polish112(y, knots), knots, clear)
    return (
        y,
        knots,
        dict(
            generator="phrase-pad",
            phones=text,
            seed=seed,
            guard=guard,
            frames=full,
            calls=1,
            controls=options,
        ),
    )


# The lexical contour remains attached to the vowel when its timing changes.
@lru_cache(None)
def meter122():
    path = DATA / "meter122/model.safetensors"
    meta = json.loads(path.with_name("done.json").read_bytes())
    if sha(path.read_bytes()) != meta["sha256"]:
        raise ValueError("meter weights")
    net = Meter122()
    net.load_state_dict(load_file(str(path)))
    return net.eval().requires_grad_(False)


def retime122(rows, knots, ac, f, n):
    feat = []
    for z in rows:
        r = z["row"]
        parts = r["plan"]["parts"]
        i = r["plan"]["first"]
        initial = "".join(x["c"] + x.get("mods", "") for x in parts[:i])
        feat.append(descriptor122(initial, parts[i]["c"], r["coda"], r["tone"], r["voice"] == "female"))
    cond = line122(feat, [False, True, False, False, True])
    pred = meter122()(torch.from_numpy(cond[None]))[0].numpy().astype(float)
    # Constrain spacing to the scale of the existing metre, protecting initial closures.
    rel = pred - pred.mean(axis=0, keepdims=True)
    old = [0]
    new = [0]
    for i, q in enumerate(knots):
        a, b = q["a"], q["b"]
        relspace = 0.0 if i == 4 else rel[i, 0]
        dw = np.clip(0.123 * rel[i, 1] + 0.106 * relspace, -0.105, 0.125)
        if q["coda"] in ("p", "t", "k"):
            dw *= 0.44
        delta = int(round((b - a) * dw))
        old.extend([a, b, q["right"]])
        new.extend(
            [
                new[-1] + a - q["left"],
                new[-1] + b - q["left"] + delta,
                new[-1] + q["right"] - q["left"] + delta,
            ]
        )
        if i < 4 and q["coda"] not in ("p", "t", "k"):
            extra = int(np.clip(round(relspace * 2.0 + rel[i, 4] * 0.95), -1.0, 2.0))
            new[-1] = max(new[-2] + 1, new[-1] + extra)
        q["level"] += float(np.clip(rel[i, 2] * 1.85, -0.78, 0.82))
        q["prediction"] = [round(float(t), 4) for t in pred[i]]
    new[-1] += new[-1] % 2
    if np.min(np.diff(old)) < 1 or np.min(np.diff(new)) < 1:
        raise ValueError("invalid timing")
    loc = np.interp(np.arange(new[-1]), new, old)
    f1 = np.interp(loc, np.arange(len(f)), f)
    n1 = np.interp(loc, np.arange(len(n)), n)
    j = (np.interp(0.5 + 2 * np.arange(new[-1] // 2), new, old) - 0.5) / 2
    j = j.clip(0, ac.shape[-1] - 1)
    k = j.astype(int)
    u = j - k
    ac1 = ac[:, k] * (1 - u) + ac[:, np.minimum(k + 1, ac.shape[-1] - 1)] * u
    for i, q in enumerate(knots):
        left, a, b, right = new[i * 3 : i * 3 + 4]
        q.update(left=left, a=a, b=b, right=right, start=left / 80.0, end=right / 80.0)
        gate = np.sin(np.linspace(0.0, np.pi, b - a))
        f1[a:b] *= np.exp2(np.clip(rel[i, 3] * 0.68, -0.46, 0.46) * gate / 12.0)
        n1[a:b] += np.clip(rel[i, 2] * 0.43, -0.24, 0.24) * gate
    return ac1, f1, n1


def clip_unit(x):
    p = x[: len(x) // 120 * 120].reshape(-1, 120)
    a = np.sqrt(np.mean(p**2, axis=1))
    i = np.flatnonzero(a > np.max(a) * 0.013)
    if not len(i):
        raise ValueError("empty unit")
    y = x[max(0, (i[0] - 9) * 120) : min(len(x), (i[-1] + 17) * 120)].copy()
    y *= min(0.84 / (abs(y).max() + 1e-9), 0.151 / np.sqrt(np.mean(a[a > np.max(a) * 0.08] ** 2)))
    y[:48] *= np.linspace(0, 1, 48)
    y[-72:] *= np.linspace(1, 0, 72)
    return y


def sound(s, x):
    if not np.isfinite(x).all() or np.max(abs(x)) >= 1 or np.std(x) < 0.003:
        raise ValueError("invalid audio")
    with wave.open(str(s), "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        f.writeframes(np.rint(x * 32767).astype("<i2").tobytes())


OPTIONS = dict(
    rate=1.16,
    local=0.21,
    body=0.12,
    bridge=0.6,
    arc=1.16,
    temp=0.6,
    express=1.83,
    blend=dict(tight=1.28, support=0.93, breath=0.96),
    padding=0.98,
)


def score(name, path):
    if path:
        if path.stat().st_size > 256000:
            raise ValueError("score too large")
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        doc = json.loads((DATA / "poems.json").read_bytes())[name]
    spec = doc["info"]
    items = doc["rows"]
    if len(spec["lines"]) != 4 or any(len(s) != 5 for s in spec["lines"]) or len(items) != 20:
        raise ValueError("expected four lines, five syllables per line")
    for r, ch in zip(items, "".join(spec["lines"])):
        if (
            ch != r["char"]
            or r["scheme"] != "m2"
            or r["tone"] not in ("33", "35", "51", "3")
            or not r["plan"]["ok"]
            or r["plan"]["partial"]
            or r["plan"]["uncertain"]
            or r["ipa"] != r["plan"]["ipa"]
            or not 1 <= len(r["ipa"]) <= 20
            or not 1 <= len(r["plan"]["parts"]) <= 16
        ):
            raise ValueError("invalid syllable " + ch)
    return spec, items


@torch.inference_mode()
def perform(bank, spec, items, voice, method, path):
    rows = []
    if method == "solo":
        path.mkdir(exist_ok=True, parents=True)
        lines = []
        for line in range(4):
            segments = []
            knots = []
            cursor = 0
            for j in range(5):
                index = line * 5 + j
                r = dict(items[index], voice=voice)
                x, span, label = make116(bank, r)
                piece = clip_unit(x)
                sound(path / f"unit-{index + 1:02d}.wav", piece)
                start = cursor
                cursor += len(piece)
                knots.append(dict(char=r["char"], i=j, start=start / SR, end=cursor / SR))
                segments.append(piece)
                if j != 4:
                    gap = 3240 if j == 1 else 1200
                    segments.append(np.zeros(gap))
                    cursor += gap
            lines.append((np.concatenate(segments), knots, dict(generator="solo", calls=5)))
        return write112(path, None, lines, spec, voice, "solo")
    for item in items:
        r = dict(item, voice=voice)
        tensors, clock, _ = trace111(bank, r, make116)
        rows.append(
            dict(row=r, clock=clock, **{k: v[0].numpy().astype(float) for k, v in tensors.items()})
        )
    for variant in ["classic", "aligned"] if method == "both" else [method]:
        opts = dict(OPTIONS, aligned=variant == "aligned")
        lines = [natural118(bank.net, rows[i * 5 : i * 5 + 5], i, opts) for i in range(4)]
        path.mkdir(exist_ok=True, parents=True)
        write112(path, None, lines, spec, voice, variant)


def main():
    parser = argparse.ArgumentParser(description="SkTTS 1.0 Beta · Middle Chinese verse")
    q = parser.add_mutually_exclusive_group()
    q.add_argument("--poem", choices=["tower", "spring", "snow", "all"], default="tower")
    q.add_argument("--score", type=Path, help='one score in the format of data/poems.json["tower"]')
    parser.add_argument("--voice", choices=["male", "female", "both"], default="male")
    parser.add_argument("--timing", choices=["classic", "aligned", "both", "solo"], default="classic")
    parser.add_argument("--save", type=Path, required=True, help="a new directory")
    args = parser.parse_args()
    names = (
        ["custom"] if args.score else ["tower", "spring", "snow"] if args.poem == "all" else [args.poem]
    )
    voices = ["male", "female"] if args.voice == "both" else [args.voice]
    scores = {k: score(k, args.score) for k in names}
    if args.save.exists():
        parser.error("choose a new output directory")
    args.save.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    for gender in voices:
        bank = Bank116(gender)
        for name in names:
            perform(bank, *scores[name], gender, args.timing, args.save / name / gender)


if __name__ == "__main__":
    main()
