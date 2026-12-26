# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""SkTTS 1.0 Beta · local fixed-panel renderer. Generated from the tested synthesis path.
No ASR, MOS, original speaker recordings, or comparison-system audio is loaded.
Copyright (c) 2026 一安 (ShokouP).
"""

from pathlib import Path

import os, sys, json, hashlib, re

from types import SimpleNamespace


from copy import deepcopy

from functools import lru_cache

import numpy as np

import pyworld as pw

from scipy.signal import butter, sosfiltfilt

from scipy.ndimage import gaussian_filter1d, gaussian_filter, uniform_filter1d, map_coordinates

from scipy.interpolate import CubicSpline

from scipy.fft import rfft, irfft, idct

from safetensors.torch import load_file

import torch

import torch.nn as nn

import torch.nn.functional as F

NF = F

HERE = Path(__file__).resolve().parent

ROOT = Path(os.environ.get("SKTTS_BACKBONE", HERE / "vendor")).resolve()

DATA = HERE / "data"

A58 = DATA / "air58"

TR49 = DATA / "profile49.json"

from device123 import choose, guard

DEVICE = choose(os.environ.get("SKTTS_DEVICE", "cpu"))

if not (ROOT / "v1/config.json").is_file():
    raise FileNotFoundError("Missing separate Kokoro assets. See README.md and prepare.py.")

sys.path.insert(0, str(ROOT / "pkg"))

os.environ["HF_HUB_OFFLINE"] = "1"

os.environ["TRANSFORMERS_OFFLINE"] = "1"

os.environ["TOKENIZERS_PARALLELISM"] = "false"

os.environ["LOGURU_LEVEL"] = "ERROR"

from kokoro.model import KModel

TOK = json.loads((ROOT / "v1/config.json").read_bytes())["vocab"]

CAND57 = [
    "tˈuː%",
    "tˈu%",
    "tu%",
    "tu→%",
    "tu%→",
    "tu↘%",
    "tu↗%",
    "tuː%",
    "tˈʊ%",
    "tʊ%",
    "tʊ→%",
    "tʊː%",
    "tˈo%",
    "to→%",
    "tˈoː%",
    "to%",
    "dˈu%",
    "du%",
    "du→%",
    "du%→",
    "dʊ%",
    "dˈʊ%",
    "dˈo%",
    "duː%",
]

MERGE = (("tɕ", "ʨ"), ("dʑ", "ʥ"), ("tʂ", "ꭧ"), ("ts", "ʦ"), ("dz", "ʣ"))

SUB = {"ɡ": "ɡ", "g": "ɡ", "ɦ": "h", "ʑ": "ʒ", "ʐ": "ɻ", "q": "k", "ɱ": "m", "ʉ": "u"}

TAGS = {
    "": "→",
    "33": "→",
    "22": "→",
    "3": "→",
    "4": "→",
    "2": "→",
    "35": "↗",
    "45": "↗",
    "24": "↗",
    "51": "↘",
    "42": "↘",
    "21": "↘",
    "215": "↓",
    "224": "↗",
    "324": "↓",
}

SR = 24000

L2 = {
    "a": 1420,
    "e": 2130,
    "i": 2290,
    "u": 980,
    "o": 970,
    "ə": 1480,
    "ɛ": 1840,
    "ɨ": 1580,
    "ɑ": 1190,
    "ɐ": 1440,
    "ɔ": 990,
    "ɒ": 980,
    "ɤ": 1450,
    "ʊ": 1130,
    "w": 1220,
}

VS = {
    "ɐ": (0.7, 0.52, 0),
    "a": (1, 0.45, 0),
    "ɑ": (0.98, 0.08, 0),
    "æ": (0.87, 0.88, 0),
    "ɒ": (0.9, 0.05, 1),
    "ɛ": (0.63, 0.93, 0),
    "ɔ": (0.63, 0.12, 1),
    "œ": (0.63, 0.88, 1),
    "ɤ": (0.4, 0.18, 0),
    "o": (0.37, 0.08, 1),
    "e": (0.36, 0.91, 0),
    "ə": (0.5, 0.5, 0),
    "ɨ": (0.14, 0.42, 0),
    "ɯ": (0.1, 0.08, 0),
    "ʉ": (0.12, 0.43, 1),
    "ɵ": (0.4, 0.48, 1),
    "i": (0.07, 0.97, 0),
    "j": (0.08, 0.97, 0),
    "w": (0.08, 0.08, 1),
    "y": (0.09, 0.92, 1),
    "u": (0.11, 0.11, 1),
    "ʊ": (0.27, 0.21, 1),
    "ɥ": (0.08, 0.92, 1),
}

MS = np.array(
    [
        -106.0,
        -105.0,
        -104.0,
        -103.0,
        -102.0,
        -101.0,
        -100.0,
        -99.0,
        -98.0,
        -97.0,
        -96.0,
        -95.0,
        -94.0,
        -93.0,
        -92.0,
        -91.0,
        -90.0,
        -89.0,
        -88.0,
        -87.0,
        -86.0,
        -85.0,
        -84.0,
        -83.0,
        -82.0,
        -81.0,
        -80.0,
        -79.0,
        -78.0,
        -77.0,
        -76.0,
        -75.0,
        -74.0,
        -73.0,
        -72.0,
        -71.0,
        -70.0,
        -69.0,
        -68.0,
        -67.0,
        -66.0,
        -65.0,
        -64.0,
        -63.0,
        -62.0,
        -61.0,
        -60.0,
        -59.0,
        -58.0,
        -57.0,
        -56.0,
        -55.0,
        -54.0,
        -53.0,
        -52.0,
        -51.0,
        -50.0,
        -49.0,
        -48.0,
        -47.0,
        -46.0,
        -45.0,
        -44.0,
        -43.0,
        -42.0,
        -41.0,
        -40.0,
        -39.0,
        -38.0,
        -37.0,
        -36.0,
        -35.0,
        -34.0,
        -33.0,
        -32.0,
        -31.0,
        -30.0,
        -29.0,
        -28.0,
        -27.0,
        -26.0,
        -25.0,
        -24.0,
        -23.0,
        -22.0,
        -21.0,
        -20.0,
        -19.0,
        -18.0,
        -17.0,
        -16.0,
        -15.0,
        -14.0,
        -13.0,
        -12.0,
        -11.0,
        -10.0,
        -9.0,
        -8.0,
        -7.0,
        -6.0,
        -5.0,
        -4.0,
        -3.0,
        -2.0,
        -1.0,
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        11.0,
        12.0,
        13.0,
        14.0,
        15.0,
        16.0,
        17.0,
        18.0,
        19.0,
        20.0,
        21.0,
        22.0,
        23.0,
        24.0,
        25.0,
        26.0,
        27.0,
        28.0,
        29.0,
        30.0,
        31.0,
        32.0,
        33.0,
        34.0,
        35.0,
        36.0,
        37.0,
        38.0,
        39.0,
        40.0,
        41.0,
        42.0,
        43.0,
        44.0,
        45.0,
        46.0,
        47.0,
        48.0,
        49.0,
        50.0,
        51.0,
        52.0,
        53.0,
        54.0,
        55.0,
        56.0,
        57.0,
        58.0,
        59.0,
        60.0,
        61.0,
        62.0,
        63.0,
        64.0,
        65.0,
        66.0,
    ],
    dtype="float64",
)

FREQS = (1020, 2380, 3990)

T = 300

CTX67 = [".", "ə.", "ˈa.", "i.", " a.", "%.", "ʰ.", " a→."]

RANGE = np.array(
    [
        -0.11,
        -0.1075,
        -0.105,
        -0.1025,
        -0.09999999999999999,
        -0.09749999999999999,
        -0.09499999999999999,
        -0.09249999999999999,
        -0.08999999999999998,
        -0.08749999999999998,
        -0.08499999999999998,
        -0.08249999999999998,
        -0.07999999999999997,
        -0.07749999999999997,
        -0.07499999999999997,
        -0.07249999999999997,
        -0.06999999999999997,
        -0.06749999999999996,
        -0.06499999999999996,
        -0.06249999999999996,
        -0.059999999999999956,
        -0.057499999999999954,
        -0.05499999999999995,
        -0.05249999999999995,
        -0.04999999999999995,
        -0.047499999999999945,
        -0.04499999999999994,
        -0.04249999999999994,
        -0.03999999999999994,
        -0.037499999999999936,
        -0.034999999999999934,
        -0.03249999999999993,
        -0.02999999999999993,
        -0.027499999999999927,
        -0.024999999999999925,
        -0.022499999999999923,
        -0.01999999999999992,
        -0.01749999999999992,
        -0.014999999999999916,
        -0.012499999999999914,
        -0.009999999999999912,
        -0.0074999999999999095,
        -0.004999999999999907,
        -0.002499999999999905,
        9.71445146547012e-17,
        0.0025000000000000994,
        0.005000000000000102,
        0.007500000000000104,
        0.010000000000000106,
        0.012500000000000108,
        0.01500000000000011,
        0.017500000000000113,
        0.020000000000000115,
        0.022500000000000117,
        0.02500000000000012,
        0.02750000000000012,
        0.030000000000000124,
        0.032500000000000126,
        0.03500000000000013,
        0.03750000000000013,
        0.04000000000000013,
        0.042500000000000135,
        0.04500000000000014,
        0.04750000000000014,
        0.05000000000000014,
        0.052500000000000144,
        0.055000000000000146,
        0.05750000000000015,
        0.06000000000000015,
        0.06250000000000015,
        0.06500000000000015,
        0.06750000000000016,
        0.07000000000000016,
    ],
    dtype="float64",
)

PACK76 = DATA / "place76/clipped"

C = ["p", "t", "k", "m", "n", "ŋ", ""]

PACK78 = DATA / "vocal78"

PACK86 = DATA / "schwa86"

PACK88 = DATA / "closure88"

PACK91 = DATA / "anchor91"

PACK92 = DATA / "onset92"

PACK103 = DATA / "edge101"

PACK106 = DATA / "reed106"

MODELS = {
    "v1": (
        "hexgrad/Kokoro-82M",
        "f3ff3571791e39611d31c381e3a41a3af07b4987",
        "kokoro-v1_0.pth",
        ["zm_yunxi", "zf_xiaobei", "zm_yunjian", "zf_xiaoxiao", "am_michael", "af_heart"],
    )
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


@lru_cache(maxsize=2)
def reader(tag="v1", device=DEVICE):
    repo, rev, wt, _ = MODELS[tag]
    root = ROOT / tag
    manifest = json.loads((root / "source.json").read_bytes())
    if manifest["rev"] != rev:
        raise ValueError("backbone revision mismatch")
    if sha((root / wt).read_bytes()) != manifest["files"][wt]["lfs"]["sha256"]:
        raise ValueError("weight")
    m = KModel(repo_id=repo, config=str(root / "config.json"), model=str(root / wt))
    states = torch.load(root / wt, map_location="cpu", weights_only=True)
    for module, st in states.items():
        part = getattr(m, module)
        if all(k.startswith("module.") for k in st):
            st = {k[7:]: v for k, v in st.items()}
        free, extra = part.load_state_dict(st, strict=False)
        if free or extra:
            for k in free:
                layer, name = k.rsplit(".", 1)
                norm = part.get_submodule(layer)
                if (
                    not isinstance(norm, torch.nn.InstanceNorm1d)
                    or name not in ("weight", "bias")
                    or not torch.all(getattr(norm, name) == int(name == "weight"))
                ):
                    raise ValueError("unexpected absent parameter " + k)
            if extra:
                raise ValueError("unmapped keys " + str(extra[:4]))
            print("verified neutral instance norm parameters", module, len(free))
    del states
    print(tag, "frozen", sum(p.numel() for p in m.parameters()))
    return m.to(device).eval().requires_grad_(False)


@lru_cache(maxsize=32)
def voice(name, tag="v1"):
    if name not in MODELS[tag][3]:
        raise ValueError("voice")
    root = ROOT / tag
    key = "voices/" + name + ".pt"
    manifest = json.loads((root / "source.json").read_bytes())
    if sha((root / key).read_bytes()) != manifest["files"][key]["lfs"]["sha256"]:
        raise ValueError("voice integrity")
    return torch.load(root / key, map_location="cpu", weights_only=True).float()


def style(name, idx=12):
    return voice(name)[idx].reshape(1, -1)


def style37(g):
    if g == "male":
        return 0.88 * style("zm_yunxi", 11) + 0.12 * style("zm_yunjian", 15)
    return 0.76 * style("zf_xiaobei", 18) + 0.24 * style("zf_xiaoxiao", 16)


class Voice:
    def __init__(self, g):
        self.g = g
        self.net = reader()
        self.ref = style37(g).to(self.net.device)


class English(Voice):
    def __init__(self, g):
        super().__init__(g)
        n = "af_heart" if g == "female" else "am_michael"
        self.ref = style(n, 15).to(self.net.device)


class Universal(Voice):
    def __init__(self, g):
        super().__init__(g)
        en = English(g).ref
        self.ref = torch.cat(
            [
                0.57 * en[:, :128] + 0.43 * self.ref[:, :128],
                0.9 * en[:, 128:] + 0.10 * self.ref[:, 128:],
            ],
            dim=-1,
        )


class Air58(nn.Module):
    def __init__(self):
        super().__init__()
        self.timbre = nn.Parameter(torch.zeros(128))
        self.pressure = nn.Sequential(
            nn.Conv1d(8, 26, 3, padding=1), nn.Tanh(), nn.Conv1d(26, 14, 3, padding=1), nn.Tanh()
        )
        self.level = nn.Conv1d(14, 1, 1, bias=False)
        self.air = nn.Conv1d(14, 512, 1, bias=False)
        nn.init.normal_(self.air.weight, std=0.008)
        nn.init.normal_(self.level.weight, std=0.025)

    def forward(self, ac, f, n, s, bounds, move, scale=1.0, body=1.0):
        # Noise movement passes through a smooth gate on the periodic portion only.
        t = torch.arange(f.shape[1], device=n.device)[None].to(n)
        start, end = bounds[:, 0:1], bounds[:, 1:2]
        phase = ((t - start) / (end - start)).clip(-0.5, 1.45)
        q = torch.sigmoid((t - start + 0.10) / 1.86) * torch.sigmoid((end - t + 1.1) / 1.92)
        strength = torch.sigmoid((n - 2.2) * 0.82)
        q = q * (0.35 + 0.65 * strength)
        f_cond = (f / 174.0 - 1.0).clip(-0.63, 0.68)
        history = F.avg_pool1d(move, 3, 1, 1)
        slow = F.avg_pool1d(move, 7, 1, 3)
        signals = torch.cat((move[:, :2] * 0.71, history[:, 2:4] * 1.12, slow[:, 4:] * 1.62), 1)
        cond = torch.stack((f_cond, phase - 0.5, strength - 0.5), 1)
        flow = self.pressure(torch.cat((signals, cond), 1))
        # Bound control of the carrier. Retain absolute times, F0 and speaker correspondence.
        l = torch.tanh(self.level(flow).squeeze(1)) * 0.82 * q * scale
        motion = torch.tanh(self.air(F.avg_pool1d(flow * q[:, None], 2))) * 0.067 * scale
        style_delta = torch.tanh(self.timbre) * 0.076 * body
        return ac + motion, n + l, s + style_delta, (l, motion, style_delta)


class AirVoice(Universal):
    def __init__(self, g):
        super().__init__(g)
        p = A58 / g
        manifest = json.loads((p / "done.json").read_bytes())
        weights = p / "model.safetensors"
        if manifest["speaker"] != g or manifest["checksum"] != sha(weights.read_bytes()):
            raise ValueError("air weights")
        self.air = Air58()
        self.air.load_state_dict(load_file(str(weights)))
        self.air.to(self.net.device).eval().requires_grad_(False)


class Pressure58(AirVoice):
    def __init__(self, g):
        super().__init__(g)
        with torch.no_grad():
            self.air.air.weight.zero_()


def checked65(r):
    return r["coda"] in ("p", "t", "k")


def tokenize(r):
    p = r["plan"]
    i = p["first"]
    seg = p["parts"]
    audit = []
    while i < len(seg) and seg[i].get("weak"):
        i += 1

    def encode(t, at_start):
        c, m = t["c"], t["mods"]
        if t.get("weak"):
            audit.append("弱 ʉ 以圆唇介音近似")
            return "ɥ"
        if c == "ʔ":
            audit.append("声门动作另由起止包络近似")
            return ""
        out = SUB.get(c, c)
        if out != c and c != "g":
            audit.append(c + " 借用 " + out + " 的音色")
        if "̥" in m:
            out = "h" + out
            audit.append("清化用气流和清浊控制近似")
        if "ˤ" in m:
            audit.append("咽化用邻近元音频谱近似")
        if "ʱ" in m:
            out += "h"
            audit.append("浊送气由有声段与气流近似")
        if "ʰ" in m:
            out += "ʰ"
        if "ʷ" in m:
            out += "w"
        return out

    left = "".join(encode(t, True) for t in seg[:i])
    for k, v in MERGE:
        left = left.replace(k, v)
    coda = r["coda"]
    checked = coda in ("m", "n", "ŋ", "k", "t", "p", "h", "s", "ʔ")
    second = seg[i : len(seg) - int(checked)]
    main = "".join(encode(t, False) for t in second)
    if not main:
        raise ValueError("vowel " + r["ipa"])
    end = encode(seg[-1], False) if checked else ""
    if main.endswith("w") and main != "w":
        main = main[:-1] + "u"
    if main.endswith("j") and main != "j":
        main = main[:-1] + "i"
    tag = TAGS[r["tone"]]
    text = left + main + tag + end + "."
    proxy = text
    if main == "u" and coda in ("ŋ", "k"):
        proxy = left + "ʊ" + tag + end + "."
        audit.append("借用近音 /ʊ/ 的辅音过渡")
    if any(c not in TOK for c in text + proxy):
        raise ValueError((r["ipa"], text, proxy))
    return dict(text=text, proxy=proxy, ini=left, body=main, coda=end, tag=tag, notes=audit)


def stable(r):
    t = tokenize({**r, "tone": ""})
    if t["ini"] == "t" and t["body"][0] in "uɨʉy":
        # Avoid an affricated allophone in the carrier by conditioning the burst on a round back vocoid.
        t["onset"] = "to→ŋ."
        t["notes"].append("齿龈塞音的爆破段另用圆唇环境")
    return t


def phonetic(r):
    t = stable(r)
    body = t["body"]
    # eSpeak-style stress on the nuclear vowel, not on any consonant.
    pattern = t["ini"] + "ˈ" + body + t["coda"] + "."
    return dict(t, proxy=pattern, text=pattern, tag="ˈ")


def universal(r):
    t = phonetic(r)
    t["notes"] = [
        x.replace("咽化用邻近元音频谱近似", "该轮尚未区分咽化")
        for x in t["notes"]
        if "/ʊ/" not in x and "圆唇环境" not in x
    ]
    t["notes"].append("采用含重音标记的跨语言音素条件，韵尾可能出现释放")
    return t


def phon40(r):
    t = universal(r)
    if t["ini"] == "t" and t["body"][0] in "ɨu":
        t["dental"] = "tˈoŋ."
        t["notes"].append("前段的 /t/ 采用圆唇后元音环境")
    return t


def plan26(r):
    tok = phon40(r)
    ini, t, c = tok["ini"], tok["body"], tok["coda"]
    audit = tok["notes"]
    if ini == "t" and t == "u":
        tok.pop("dental", None)
        audit[:] = [s for s in audit if "前段" not in s]
        tok.update(proxy="dˈuː" + c + ".", text="tˈuː" + c + ".", plain=True)
        audit.append("短送气间隔的齿龈塞音借用 /d/ 起始条件，再限制起声前的声带振动")
    elif t == "ɨ":
        tok.update(proxy=ini + "ˈi" + c + ".", text=ini + "ˈɯ" + c + ".", central=True)
        audit.append("高央元音 /ɨ/ 以高元音的两种声学条件插值近似")
    return tok


def remove47(r):
    w = deepcopy(r)
    parts = w["plan"]["parts"]
    for t in parts:
        t["mods"] = t["mods"].replace("̥", "")
    if w["coda"] in ("h", "ʔ"):
        part = parts.pop()
        assert part["c"] == w["coda"]
        w["coda"] = "∅"
    return w


def plan47(r):
    w = remove47(r)
    t = plan26(w)
    ipa = r["ipa"]
    notes = t["notes"]
    notes[:] = [s for s in notes if not ("咽化" in s or "声门" in s)]
    if "̥" in ipa:
        if t["ini"] == "n" and t["body"] == "u" and not t["coda"]:
            t["text"] = t["proxy"] = "nuw."
            notes.append("以圆唇过渡维持高后元音")
        notes.append("清响音保留原发音部位，声带振动稍后进入。前段用本音节的频谱生成气流")
    if "ˤ" in ipa:
        notes.append("咽化试验采用邻接元音前段 F1 略升、F2 略降的声学线索，幅度没有直接史料")
    if "q" in ipa:
        notes.append("在软腭起音基础上降低过渡共振峰，近似小舌音")
    if ipa.startswith("ʔ"):
        notes.append("较急的声门起音近似")
    if r["coda"] == "ʔ":
        notes.append("不规则脉冲后急收，近似喉塞尾")
    elif r["coda"] == "h":
        notes.append("从韵腹向气流过渡，近似喉擦尾")
    return t


def plan43(r):
    tok = plan47(r)
    if tok.get("plain"):
        tok["notes"] = [s for s in tok["notes"] if "/d/" not in s] + [
            "齿龈塞音先取 /d/ 的圆唇过渡，分离爆破与低频起声以近似清不送气 /t/"
        ]
    return tok


def plan57(r, text):
    t = plan43(r)
    if t.get("plain"):
        t["notes"] = [s for s in t["notes"] if "/d/" not in s]
        t["notes"].append("分开控制清塞音和圆唇高后元音。韵腹可能有轻微前移。")
        t["alt"] = text.replace("%", t["coda"]) + "."
    return t


def trigger57(r):
    return plan47(r).get("plain", False)


def explain57(r):
    if not trigger57(r):
        return plan47(r)
    spec = plan57(r, CAND57[0 if r["voice"] == "male" else 7])
    spec["notes"] = [
        s for s in spec["notes"] if "分开控制清" in s or ("圆唇" not in s and "/d/" not in s)
    ]
    spec["notes"].append("起声在圆唇后元音环境中单独形成，随后切回 /u/ 的舌位和实际韵尾")
    spec["proxy"] = spec["text"] = spec["alt"]
    return spec


def plan63(r):
    t = explain57(r)
    if trigger57(r):
        t["notes"].append("韵腹改用持续圆唇条件，在口腔闭合前逐步恢复韵尾动作")
    return t


def step(x, lo=0, hi=1):
    q = np.clip((np.asarray(x) - lo) / (hi - lo), 0, 1)
    return q * q * (3 - 2 * q)


def calibrate(r, y, span):
    ini, fin = np.array(span)
    checked = r["coda"] in ("p", "t", "k", "ʔ")
    h = int(
        min(
            len(y),
            round((fin + (0.070 if checked else 0.135 if r["coda"] not in ("s", "h") else 0.200)) * SR),
        )
    )
    end = y[:h]
    frame = np.sqrt(np.mean(end[: len(end) // 120 * 120].reshape(-1, 120) ** 2, axis=1) + 1.0e-15)
    o = np.flatnonzero(frame > frame.max() * 0.018)
    if not len(o) or frame.max() < 0.002:
        raise ValueError("weak acoustic voice")
    a = max(0, min(round(ini * SR) - 650, int(o[0]) * 120 - 850))
    x = end[a:]
    x = sosfiltfilt(butter(3, [53.0, 9150.0], fs=SR, btype="bandpass", output="sos"), x)
    slope = abs(np.diff(x, prepend=0))
    x *= min(0.111 / (np.std(x) + 1e-7), 0.79 / (np.max(abs(x)) + 1e-7), 0.469 / (np.max(slope) + 1e-8))
    x *= step(np.arange(len(x)), 0, 107) * step(np.arange(len(x))[::-1], 0, 394)
    if not np.isfinite(x).all() or abs(x).max() > 0.82 or np.std(x) < 0.01:
        raise ValueError("invalid signal")
    return x, [ini - a / SR, fin - a / SR]


def balance(x):
    return x * min(
        0.79 / max(1e-6, abs(x).max()),
        0.112 / max(1e-6, np.std(x)),
        0.465 / max(1e-6, abs(np.diff(x)).max()),
    )


def center(group):
    return {"male": 124.0, "female": 211.0}[group]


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


def microtime(r, x, span):
    tone = r["tone"]
    if r["coda"] not in ("t", "k", "p") or not tone or len(set(tone)) != 1:
        return x
    a, b = span
    z, t = pw.harvest(x, SR, f0_floor=70, f0_ceil=442, frame_period=2.5)
    hz = pw.stonemask(x, z, t, SR)
    goal = track(tone, t * 0) * center(r["voice"]) / 145.0
    err = 12 * np.log2(np.maximum(1.0, hz) / goal)
    reliable = (hz > 70) & (abs(err) < 2.8)
    use = step(t, a - 0.004, a + 0.009) * (1 - step(t, b - 0.002, b + 0.006))
    if np.sum(reliable * use) < 12:
        return x
    # Only damp large, temporally local perturbations. Leave quiet variation.
    motion = np.sign(err) * np.clip(abs(err) - 0.24, 0, 1.12) * step(abs(err), 0.43, 0.85)
    move = gaussian_filter1d(motion * reliable * use, 1.32) * 0.94
    if np.max(abs(move)) < 0.085:
        return x
    shift = np.cumsum(np.exp2(move / 12) - 1.0) * 0.0025
    shift -= shift[-1] * step(t, b + 0.008, min(t[-1], b + 0.058))
    axis = np.arange(len(x)) / SR
    stretched = axis + np.interp(axis, t + 0.00125, shift, left=0.0, right=0.0)
    if np.min(np.diff(stretched)) < 0.75 / SR:
        raise ValueError("nonmonotone map")
    out = CubicSpline(stretched, x, extrapolate=False)(axis)
    return balance(out)


def code(r):
    return int(r["id"][:8], 16) + 350003


def drive58(size, frames, device, seed=None):
    if seed is None:
        return torch.randn(size, 5, frames, device=device)
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    return torch.randn(size, 5, frames, generator=rng, device=device)


def move58(bank, r, st, k=1.0, col=1.0):
    ac, f, n, src, ab = st
    make = lambda x: torch.as_tensor(x, device=ac.device, dtype=ac.dtype)[None]
    rnd = drive58(1, len(f), ac.device, seed=code(r) + 58117)
    a, l, t, _ = bank.air(ac, make(f), make(n), bank.ref[:, :128], make(ab), rnd, k, col)
    proxy = SimpleNamespace(g=bank.g, net=bank.net, ref=torch.cat((t, bank.ref[:, 128:]), 1))
    return proxy, (a, f, l[0].cpu().numpy().astype(float), src, ab)


def needed47(r):
    return any(c in r["ipa"] for c in "̥ˤʔq") or r["coda"] == "h"


def amp(y):
    return np.sqrt(np.maximum(1e-10, gaussian_filter1d(y**2, 130.0)))


def frames(y, n=1024, hop=96):
    z = np.pad(y, (n // 2, n // 2 + hop), mode="reflect")
    return np.lib.stride_tricks.sliding_window_view(z, n)[::hop]


def key(r):
    p = r["plan"]["parts"]
    k = r["plan"]["first"]
    onset = "".join(t["c"] + t["mods"] for t in p[:k])
    taps = [t["c"] for t in p[k:] if t["v"] or t["c"] in "wjɥ"]
    q = [letter for letter in taps if letter in VS]
    if not q:
        raise ValueError("unrecognized vowel " + r["ipa"])
    return onset, q


def scaleform(r, y, span, force=1.0):
    c = r["coda"]
    if c not in ("t", "k", "p"):
        return y
    q = key(r)[1][-1]
    base = L2.get(q, 1580)
    factor = 1.0 if r["voice"] == "male" else 1.133
    H = 80
    N = 1024
    win = np.hanning(N + 1)[:-1]
    z = rfft(frames(y, N, H) * win)
    spec = np.log(np.maximum(1.0e-9, gaussian_filter(np.abs(z) ** 1.55, (1.65, 5.35 * factor)))) / 1.55
    times = np.arange(len(z)) * H
    hz = np.arange(N // 2 + 1) * SR / N / factor
    a, b = np.array(span) * SR
    active = step(times, b - min((b - a) * 0.69, 0.101 * SR), b - 0.011 * SR) * (
        1 - step(times, b + 0.02 * SR, b + 0.057 * SR)
    )
    # Estimate the vowel's own F2 within its articulatory region.
    body = spec[(times >= a + 0.17 * (b - a)) & (times < a + 0.58 * (b - a))].mean(0)
    residual = body - gaussian_filter1d(body, 16.0)
    select = residual - 1.73 * ((hz - base) / 441.0) ** 2
    suited = np.flatnonzero((hz > max(701.0, base - 563.0)) & (hz < min(2620.0, base + 526.0)))
    peak = hz[suited[np.argmax(select[suited])]]
    f2 = 0.53 * base + 0.47 * peak

    def gauss(f, w):
        return np.exp(-0.5 * ((hz - f) / w) ** 2)

    if c == "t":
        delta = np.clip(284 + 0.30 * (1500.0 - f2), 67.0, 432.0)
        de3 = 117.0
        focus = np.clip(f2 + delta, 1690.0, 2470.0)
        tilt = 0.90 * gauss(focus, 233) + 0.38 * gauss(3100.0, 319) - 0.64 * gauss(874.0, 226.0)
    elif c == "p":
        delta = np.clip(-285.0 + 0.2 * (1500.0 - f2), -414.0, -123.0)
        de3 = -104.0
        tilt = 0.51 * gauss(975.0, 192) - 0.62 * gauss(1924.0, 342.0) - 0.34 * gauss(2993.0, 367.0)
    else:
        delta = np.clip((1775.0 - f2) * 0.28, -155.0, 156.0)
        de3 = -244.0
        tilt = 0.59 * gauss(2380.0, 222.0) - 0.31 * gauss(3305.0, 321.0)
    shift = (
        (delta * gauss(f2, 423.0) + de3 * gauss(2900, 383))
        * step(hz, 498, 905)
        * (1 - step(hz, 3510, 4270))
    )
    ij = np.arange(len(hz))
    dis = np.broadcast_to(ij, spec.shape).astype(float).copy()
    for i, v in enumerate(active):
        if v > 1.0e-5:
            xi = hz + shift * v
            xi = np.maximum.accumulate(xi - ij * 0.12) + ij * 0.12
            dis[i] = np.interp(hz, xi, ij)
    wish = map_coordinates(
        spec, (np.broadcast_to(np.arange(len(z))[:, None], dis.shape), dis), order=1, mode="nearest"
    )
    mult = (
        gaussian_filter(
            (wish - spec + 0.84 * tilt[None] * active[:, None]).clip(-1.8, 2.3), (0.72, 1.3)
        )
        * force
    )
    work = irfft(z * np.exp(mult), n=N) * win
    out = np.zeros((len(z) - 1) * H + N)
    width = np.zeros_like(out)
    for i, w in enumerate(work):
        out[i * H : i * H + N] += w
        width[i * H : i * H + N] += win * win
    x = (out / np.maximum(width, 0.05))[N // 2 : N // 2 + len(y)]
    x *= np.clip(amp(y) / (amp(x) + 1.0e-7), 0.21, 2.3) ** 0.85
    u = np.arange(len(y))
    # Preserve a brief transition, stop voicing at closure and avoid a second syllable.
    x *= 1.0 - step(u, b + 0.012 * SR, b + 0.043 * SR) * 0.995
    return balance(x)


def seal(r, y, span):
    c = r["coda"]
    if c not in ("n", "m", "ŋ"):
        return y
    # Estimate oral reopening from relative band energy past the vowel center.
    # The filter attenuates only a reopening or a separately excited segment.
    a, b = np.array(span) * SR
    lo = sosfiltfilt(butter(4, 571.0 if r["voice"] == "male" else 687.0, fs=SR, output="sos"), y)
    hi = y - lo
    z = np.arange(len(y))
    h = np.arange(0, len(y), 96)

    def band(x):
        return 10 * np.log10(np.maximum(1.0e-10, uniform_filter1d(x * x, size=498)[h]))

    low = band(lo)
    high = band(hi)
    ratio = gaussian_filter1d(high - low, 1.6)
    start = np.searchsorted(h, a + 0.53 * (b - a))
    good = (h >= h[start]) & (h <= b + 0.07 * SR) & (low > low.max() - 34)
    close = np.flatnonzero(good & (ratio < -12.5))
    if len(close) >= 3:
        i = close[0]
        mini = np.minimum.accumulate(np.where(np.arange(len(h)) >= i, ratio, 0.0))
        needed = (ratio - mini - 1.15).clip(0, 37)
        mute = 10 ** (-gaussian_filter1d(needed, 1.4) / 20.0)
        taper = step(h, h[i] + 210, h[i] + 610)
        rise = np.flatnonzero((needed > 5) & (np.arange(len(h)) > i + 5))
        if len(rise):
            stop = np.clip(h[rise[0]], b - (b - a) * 0.125, b + 0.022 * SR)
        else:
            stop = b + 0.016 * SR
        amount = np.interp(z, h, 1 + (mute - 1) * taper)
        y = lo + hi * amount
        window = 1.0 - step(z, stop - 0.018 * SR, stop + 0.063 * SR)
        y *= window
    else:
        y = y * (1.0 - step(z, b - 0.015 * SR, b + 0.077 * SR))
    return balance(y)


def polish41(r, x, span):
    c = r["coda"]
    g = r["voice"]
    x = seal(r, x, span)
    if c == "k":
        x = scaleform(r, x, span, 0.86)
    return x


def level49(y, L=249):
    return 10 * np.log10(uniform_filter1d(y**2, size=L, axis=-1).clip(1.0e-12))


def position50(y, s):
    a, b = s
    t = np.arange(len(y)) / SR
    lo = sosfiltfilt(butter(3, 1570.0, fs=SR, output="sos"), y)
    hi = y - lo
    hf = sosfiltfilt(butter(3, [2970, 7610], fs=SR, btype="bandpass", output="sos"), y)
    high = level49(hf, 111)
    low = level49(lo, 197)
    before = (t > a - 0.066) & (t <= a + 0.048)
    peak = np.percentile(low[(t >= a + 0.047) & (t < b)], 80)
    center = np.flatnonzero(before & (low > peak - 5))
    late = t[center[0]] if len(center) else a + 0.046
    candidate = before & (t < late + 0.001)
    if not np.any(candidate):
        return a, lo, hi
    gate = np.flatnonzero(candidate & (high > high[candidate].max() - 7.8))
    return t[gate[0]] if len(gate) else late - 0.012, lo, hi


def release50(y, s):
    a, b = s
    time, lo, hi = position50(y, s)
    r = np.clip(time, a - 0.042, a + 0.011)
    t = np.arange(len(y)) / SR
    strength = np.quantile(level49(lo, 180)[(t > a + 0.028) & (t < b)], 0.83)
    attack = np.max(level49(hi, 120)[(t >= r - 0.003) & (t <= r + 0.014)])
    diff = np.clip(strength - 18.0 - attack, -12.0, 0.5)
    ramp = step(t, r - 0.005, r + 0.002)
    gain = 10.0 ** ((1.0 - step(t, r + 0.009, r + 0.047)) * diff / 20.0)
    pulse = step(t, r - 0.002, r + 0.012)
    return balance(lo * pulse + hi * ramp * gain)


def bands49(y, ratio):
    q = (
        [np.zeros_like(y)]
        + [sosfiltfilt(butter(4, f * ratio, fs=SR, output="sos"), y) for f in FREQS]
        + [y.copy()]
    )
    return np.diff(np.stack(q), axis=0)


def position49(y, span):
    a, b = span
    env = level49(y)
    time = np.arange(len(y)) / SR
    peak = np.quantile(env[(time >= a + 0.15 * (b - a)) & (time <= a + 0.68 * (b - a))], 0.83)
    k = np.flatnonzero((env > peak - 10.0) & (time >= a + 0.55 * (b - a)) & (time <= b + 0.036))
    return np.clip(time[k[-1]] if len(k) else b, b - 0.006, b + 0.019)


@lru_cache(1)
def profiles49():
    return {k: np.array(v["track"]) for k, v in json.loads(TR49.read_bytes()).items()}


def shut49(r, x, span, depth=0.92, level=0.90, offset=0.0):
    c = r["coda"]
    if c not in ("p", "t", "k"):
        return x
    a, b = span
    at = position49(x, span) + offset
    t = np.arange(len(x)) / SR
    u = (t - at) * 1000.0
    d = profiles49()[c]
    z = bands49(x, 1 if r["voice"] == "male" else 1.115)
    env = level49(np.vstack([x[None], z]))
    pivot = np.median(env[:, (u >= -96) & (u <= -53)], axis=1, keepdims=True)
    g = step(t, max(a + 0.17 * (b - a), at - 0.088), at - 0.034)

    def gains(E, T, strength):
        A = E - np.median(E[:, (u >= -96) & (u <= -53)], axis=1, keepdims=True)
        target = np.stack([np.interp(u, MS, v) for v in T])
        diff = np.minimum((target - A) * strength, 7.2 - 7.2 * step(u, -1.0, 20.0))
        return 10.0 ** (gaussian_filter1d(diff.clip(-21.0, 7.2) * g, 57.0, axis=-1) / 20.0)

    # Relative trajectory in each band and a separate, weaker, full-band stabilizer.
    y = (z * gains(env[1:], d[1:], depth)).sum(0)
    y *= gains(level49(y)[None], d[:1], level)[0]
    y *= 1.0 - step(u, 31.0, 64.0)
    return balance(y)


def broad46(x, N=1024, H=80):
    win = np.hanning(N + 1)[:-1]
    raw = rfft(frames(x, N, H) * win)
    m = np.sqrt(gaussian_filter((abs(raw) ** 2), (1.2, 5.62)).clip(1.0e-10))
    lvl = np.sqrt((m * m).sum(axis=1)).clip(1.0e-6)
    return raw, np.log(m), np.log(lvl[:, None])


def overlap46(spec, L, H=80, N=1024):
    win = np.hanning(N + 1)[:-1]
    dx = irfft(spec, n=N) * win
    y = np.zeros((len(dx) - 1) * H + N)
    g = np.zeros_like(y)
    for i, z in enumerate(dx):
        y[i * H : i * H + N] += z
        g[i * H : i * H + N] += win**2
    return (y / g.clip(0.001))[N // 2 : N // 2 + L]


def rms47(y, ms=15.0):
    return np.sqrt(uniform_filter1d(y * y, max(48, round(SR * 0.001 * ms))).clip(1.0e-12))


def shape47(x, ref, actor, scale=1.0):
    # actor [frame, bin] supplies the frequency displacement in normalized Hz.
    z, q, level = broad46(x)
    N, H = 1024, 80
    hz = np.arange(N // 2 + 1) * SR / N / scale
    t = np.arange(len(z)) * H / SR
    delta, bias = actor(t, hz, q - level)
    frame_id, bin_id = np.indices(q.shape)
    inv = bin_id.astype(float)
    for k, dist in enumerate(delta):
        if np.any(abs(dist) > 0.02):
            # A monotone transport prevents sign reversal / harmonic folding.
            move = hz + dist
            mono = np.maximum.accumulate(move - 0.23 * hz) + 0.23 * hz
            inv[k] = np.interp(hz, mono, bin_id[k])
    target = map_coordinates(q, (frame_id, inv), order=1, mode="nearest")
    change = gaussian_filter(np.clip(target - q + bias, -1.55, 1.59), (0.6, 0.8))
    y = overlap46(z * np.exp(change), len(x))
    y *= np.clip(rms47(x, 29.0) / rms47(y, 29.0), 0.45, 1.92) ** 0.87
    return balance(y)


def focus47(r, y, s, kind="pharyngeal", strength=1.0):
    a, b = s
    span = b - a
    v = key(r)[1][0]
    scale = 1.0 if r["voice"] == "male" else 1.137

    def actor(t, hz, spec):
        b2 = L2.get(v, 1620)
        mid = spec[(t >= a + 0.14 * span) & (t <= a + 0.52 * span)].mean(0)
        res = mid - gaussian_filter1d(mid, 14)
        h2 = hz[np.argmax(res - 2.47 * ((hz - b2) / 493.0) ** 2)]
        f2 = 0.55 * b2 + 0.45 * h2
        h1 = hz[np.argmax(mid - 2.15 * ((hz - (380 if v in "uiywɨ" else 568)) / 364.0) ** 2)]
        f1 = np.clip(h1, 295, 765)

        def gauss(f, w):
            return np.exp(-0.5 * ((hz - f) / w) ** 2)

        if kind == "pharyngeal":
            amount = np.clip(0.182 * (f2 - 490), 81.0, 235.0)
            move = (
                (83.0 * gauss(f1 + 53, 189.0) - amount * gauss(f2, 311.0))
                * step(hz, 124, 331)
                * (1.0 - step(hz, 2380, 3380))
            )
            bias = (
                0.19 * gauss(f1 + 95, 118)
                - 0.16 * gauss(f2 + 150, 267)
                + 0.095 * gauss(f2 - amount, 183)
            )
            g = step(t, a - 0.090, a + 0.004) * (1.0 - step(t, a + 0.27 * span, b + 0.003))
        elif kind == "uvular":
            move = (
                65.0 * gauss(f1 + 90, 238.0) - 184.0 * gauss(f2, 372.0) - 121.0 * gauss(2880.0, 389.0)
            ) * step(hz, 143, 335)
            bias = 0.55 * gauss(1280.0, 441.0) - 0.43 * gauss(3580.0, 885.0)
            g = step(t, a - 0.121, a - 0.042) * (1.0 - step(t, a + 0.09 * span, a + 0.54 * span))
        elif kind == "central":
            # Use bounded centralization on an unrounded high front carrier vowel.
            move = -420.0 * gauss(2130.0, 510.0) * step(hz, 750.0, 1290.0)
            bias = 0.38 * gauss(1640, 182) - 0.27 * gauss(2250, 224.0)
            g = step(t, a - 0.019, a + 0.17 * span) * (1.0 - step(t, a + 0.75 * span, b + 0.042))
        else:
            raise ValueError(kind)
        return np.outer(g, move) * strength, np.outer(g, bias) * strength

    return shape47(y, s, actor, scale)


def active47(x):
    rms = rms47(x, 12.0)
    k = np.flatnonzero(rms > rms.max() * 0.078)
    if not len(k):
        raise ValueError("no onset")
    return k[0] / SR, k[-1] / SR


def texture47(r, y, at, kind, seed=0):
    # Re-excite a broad, local filter. Discard the original harmonic fine structure.
    rng = np.random.default_rng(code(r) + 98261 + seed)
    z, w, level = broad46(y)
    ts = np.arange(len(z)) * 80 / SR
    hz = np.arange(513) * SR / 1024
    idx = (ts > at - 0.029) & (ts < at + 0.029)
    if not idx.any():
        raise ValueError("no anchor for breath")
    avg = (w[idx] - level[idx]).mean(0)
    avg = gaussian_filter1d(avg, 3.5)
    if kind == "nasal":
        shape = np.interp(
            hz,
            [0, 162, 362, 950, 1900, 3360, 5400, 7650, 9400, 12000],
            [-8.0, -1.0, 0.21, 0.65, 1.03, 1.07, 0.65, 0.22, -3.0, -9.0],
        )
        c = 0.67
    elif kind == "breath":
        shape = np.interp(
            hz,
            [0, 190, 341, 740, 1500, 3030, 5050, 7250, 9510, 12000],
            [-7.0, -1.6, -0.42, 0.18, 0.84, 1.23, 0.95, 0.61, -3.0, -9.0],
        )
        c = 0.79
    elif kind == "lateral":
        shape = np.interp(
            hz,
            [0, 320, 730, 1300, 2150, 3300, 6000, 8200, 12000],
            [-9.0, -2.0, -0.35, 0.19, 0.84, 1.02, 0.78, -2.0, -9.0],
        )
        c = 0.78
    else:
        raise ValueError(kind)
    n = rng.normal(size=len(y))
    transfer = rfft(frames(n, 1024, 80) * np.hanning(1025)[:-1]) * np.exp(c * avg + shape)[None, :]
    x = overlap46(transfer, len(y))
    x /= np.std(x) + 1.0e-9
    return x


def checked47(r, y, s):
    a, b = s
    duration = b - a
    final = r["coda"]
    t = np.arange(len(y)) / SR
    if r["ipa"].startswith("ʔ"):
        l, _ = active47(y)
        k = min(a - 0.008, l + 0.022)
        y = y * step(t, k - 0.0033, k + 0.0018)
    if final not in ("h", "ʔ"):
        return y
    env = rms47(y, 18.0)
    body = (t > a + 0.15 * duration) & (t < a + 0.65 * duration)
    peak = np.quantile(env[body], 0.86)
    late = (t >= a + 0.46 * duration) & (t <= b + 0.025) & (env >= peak * 0.32)
    cut = t[np.flatnonzero(late)[-1]] if late.any() else b
    if final == "ʔ":
        end = np.clip(cut - 0.007, b - 0.039, b - 0.002)
        # Rapid closure with 2-4 irregular creaky pulses before it.
        gate = step(t, end - 0.062, end - 0.006)
        base = center(r["voice"])
        irregular = 0.5 + 0.5 * np.sin(
            np.pi * base * (t - end) + 0.55 * np.sin(2 * np.pi * 42.0 * (t - end))
        )
        x = y * (1.0 - 0.71 * irregular * gate) * (1.0 - step(t, end - 0.0037, end + 0.0025))
    else:
        end = np.clip(cut - 0.011, b - 0.065, b - 0.004)
        n = texture47(r, y, end - 0.029, "breath")
        w = step(t, end - 0.048, end + 0.006)
        amp = step(t, end - 0.057, end - 0.003) * (1.0 - step(t, end + 0.009, end + 0.098))
        x = y * (1.0 - w) + n * (0.204 * peak * amp)
    return balance(x)


def softer47(r, y, s):
    if r["ipa"].startswith("ʔ"):
        u, v = active47(y)
        # Short increase in slope and irregular amplitude, with no extra vowel.
        t = np.arange(len(y)) / SR
        g = step(t, u - 0.006, u + 0.013)
        y = (
            y
            * g
            * (
                1.0
                - 0.32
                * (0.5 + 0.5 * np.cos(np.pi * center(r["voice"]) * (t - u)))
                * (1 - step(t, u, u + 0.036))
            )
        )
        return balance(y)
    if r["coda"] in ("h", "ʔ"):
        z = checked47(r, y, s)
        if r["coda"] == "h":
            t = np.arange(len(z)) / SR
            z *= 1.0 - 0.315 * step(t, s[1] - 0.033, s[1] + 0.007)
        return balance(z)
    return y


def unvoiced_bridge(r, y, s):
    u, v = active47(y)
    a, b = s
    t = np.arange(len(y)) / SR
    nasal = r["ipa"][0] in "mn"
    dur = np.clip((a - u) * 0.615, 0.032, 0.064)
    at = np.clip(u + dur, u + 0.034, a + 0.011)
    begin = max(0.002, u - 0.028)
    env = rms47(y, 24)
    lim = np.quantile(env[(t >= a) & (t < a + 0.062)], 0.79)
    base = np.clip(env, 0.095 * lim, 0.58 * lim)
    g = step(t, at - 0.025, at + 0.031)
    noise = texture47(r, y, u + 0.028, "nasal" if nasal else "lateral")
    gate = step(t, begin, u + 0.021) * (1.0 - step(t, at - 0.007, at + 0.034))
    noise = noise * gate * (0.48 * base + 0.065 * lim) * (0.89 if nasal else 0.93)
    return balance(y * step(t, begin, u + 0.018) * (0.08 + 0.92 * g) + noise)


def stages48(r, y, s):
    if "ˤ" in r["ipa"]:
        y = focus47(r, y, s, "pharyngeal", 1.23)
    if "q" in r["ipa"]:
        y = focus47(r, y, s, "uvular", 0.71)
    if "̥" in r["ipa"]:
        y = unvoiced_bridge(r, y, s)
    return softer47(r, y, s)


def decode(m, aligned, ref):
    t, f, n = aligned
    return m.decoder(t, f, n, ref[:, :128])[0].reshape(-1)


def synthesis(bank, r, stim):
    ac, f0, n, (v, i, j), (a, b) = stim
    torch.manual_seed(code(r))
    t = lambda u: torch.as_tensor(u[None], device=ac.device, dtype=ac.dtype)
    y = decode(bank.net, (ac, t(f0), t(n)), bank.ref).cpu().numpy().astype(float)
    y = sosfiltfilt(butter(6, 7920.0, fs=SR, output="sos"), y)
    return y, [(a + 0.5) * T / SR, (b + 0.5) * T / SR]


def render58(bank, r, st, k=1.0, col=1.0, stop=0.92, attack=False):
    proxy, cond = move58(bank, r, st, k, col)
    y, span = synthesis(proxy, r, cond)
    x, s = calibrate(r, y, span)
    x = microtime(r, np.ascontiguousarray(polish41(r, x, s)), s)
    if needed47(r):
        x = stages48(r, x, s)
    if stop:
        x = shut49(r, x, s, stop, 0.90 * stop / 0.92)
    if attack:
        x = release50(x, s)
    return x, s


def interpolate(a, f, n, axis):
    q = np.arange(len(f))
    fi = np.interp(axis, q, f)
    ni = np.interp(axis, q, n)
    idx = np.interp(np.arange(len(axis) // 2) * 2 + 0.5, np.arange(len(axis)), axis)
    idx = ((idx - 0.5) / 2).clip(0, a.shape[-1] - 1)
    ix = torch.as_tensor(idx, device=a.device, dtype=a.dtype)
    lo = ix.long()
    hi = (lo + 1).clamp_max(a.shape[-1] - 1)
    ac = a.index_select(2, lo) * (1 - (ix - lo)) + a.index_select(2, hi) * (ix - lo)
    return ac, fi, ni


def timing(r, tok, bounds, f, n):
    v, i, j = bounds
    c = r["coda"]
    stop = c in ("p", "t", "k")
    size = j - i + 1
    if stop:
        dest = int(np.clip(size, 12, 16))
    elif c in ("m", "n", "ŋ"):
        dest = int(np.clip(size, 21, 29))
    else:
        dest = int(np.clip(size, 19, 28))
    if len(r["tone"]) > 2:
        dest = max(25, dest)
    if dest % 2 != size % 2:
        dest += 1
    axis = np.r_[np.arange(i), np.linspace(i, j, dest), np.arange(j + 1, len(f))]
    return axis, (v, i, i + dest - 1)


def voicing(r, tok, f, n, d):
    # Detect the pitched nucleus in a learned contour, not in final recorded audio.
    g = r["voice"]
    gate = 78 if g == "male" else 113
    active = (f >= gate) & (n > max(1.10, n.max() - 5.9))
    stop = r["coda"] in ("p", "t", "k")
    groups = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    if not len(groups):
        return None
    a, b = max(groups, key=lambda q: float((np.maximum(0, n[q[0] : q[1]] - 1.2) ** 1.36).sum()))
    if b - a < 4:
        return None
    # The nasal may continue after the energy peak. Weak stray vowel releases are excluded.
    while (
        b < len(f) - 2
        and f[b] > 0.81 * gate
        and n[b] > (2.4 if stop else 0.32)
        and n[b + 1] < n[b] + 1.55
    ):
        b += 1
    while a > 0 and f[a - 1] > 0.93 * gate and n[a - 1] > 1.13:
        a -= 1
    init = tok["ini"]
    loud = init.startswith(("ɲ", "n", "m", "ŋ", "l", "ɳ", "j", "w", "r", "ɴ", "ɻ", "ʁ", "ɣ", "v", "ʋ"))
    start = a + int(round(np.clip((b - a) * 0.21, 2, 6))) if loud and b - a >= 9 else a
    return int(a), int(start), int(b - 1)


def align38(bank, r, tok, source, control):
    ac, f, n, d = source(bank, tok)
    anchor = voicing(r, tok, f, n, d)
    if anchor is None:
        return None
    axis, span = timing(r, tok, anchor, f, n)
    ac, f, n = interpolate(ac, f, n, axis)
    f0, n, ab = control(r, tok, span, f, n)
    return ac, f0, n, span, ab


def labels(m, s):
    missing = [ch for ch in s if ch not in m.vocab]
    if missing:
        raise ValueError("unsupported " + str(missing))
    return torch.tensor([[0] + [m.vocab[ch] for ch in s] + [0]], device=m.device)


def sequence(m, ids, ref):
    n = ids.shape[1]
    lengths = torch.tensor([n], device=m.device)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    latent = m.bert(ids, attention_mask=(~mask).int())
    text = m.text_encoder(ids, lengths, mask)
    code = m.bert_encoder(latent).transpose(-1, -2)
    prosody = m.predictor.text_encoder(code, ref[:, 128:], lengths, mask)
    unit = m.predictor.lstm(prosody)[0]
    length = m.predictor.duration_proj(unit).sigmoid().sum(-1)[0]
    return text, prosody, length


def timed(m, features, ref, timing):
    text, pred, _ = features
    ix = torch.as_tensor(np.repeat(np.arange(len(timing)), timing), device=m.device)
    f, n = m.predictor.F0Ntrain(pred.transpose(1, 2).index_select(2, ix), ref[:, 128:])
    return text.index_select(2, ix), f, n


def raw40(bank, tok):
    m = bank.net
    ref = bank.ref
    s = sequence(m, labels(m, tok["proxy"]), ref)
    d = s[-1].round().clip(1, 24).to("cpu").numpy().astype(int)
    if "dental" in tok:
        target = sequence(m, labels(m, tok["dental"]), ref)[0]
        x = s[0].clone()
        x[:, :, 0:2] = target[:, :, 0:2]
        x[:, :, 2] = 0.78 * target[:, :, 2] + 0.22 * x[:, :, 2]
        x[:, :, 3] = 0.09 * target[:, :, 3] + 0.91 * x[:, :, 3]
        s = (x, *s[1:])
    a, f, n = timed(m, s, ref, d)
    return a, f[0].cpu().numpy().astype(float), n[0].cpu().numpy().astype(float), d


def raw41(bank, tok):
    if not (tok.get("plain") or tok.get("central")):
        return raw40(bank, tok)
    m = bank.net
    ref = bank.ref
    e, p, h = sequence(m, labels(m, tok["proxy"]), ref)
    e2 = sequence(m, labels(m, tok["text"]), ref)[0]
    e = e.clone()
    dur = h.round().clip(1, 24).to("cpu").numpy().astype(int)
    if tok.get("plain"):
        e[:, :, :2] = 0.85 * e[:, :, :2] + 0.15 * e2[:, :, :2]
        e[:, :, 2:] = 0.46 * e[:, :, 2:] + 0.54 * e2[:, :, 2:]
    else:
        i = len(tok["ini"]) + 2
        e[:, :, i] = 0.64 * e[:, :, i] + 0.36 * e2[:, :, i]
    ac, f, n = timed(m, (e, p, h), ref, dur)
    return ac, f[0].cpu().numpy().astype(float), n[0].cpu().numpy().astype(float), dur


def stretch57(st, ax):
    ac, f, n, src, ab = st
    u = 2.0 * np.arange(len(ax) // 2) + 0.5
    x = (np.interp(u, np.arange(len(ax)), ax) - 0.5) / 2.0
    ix = torch.as_tensor(x.clip(0.0, ac.shape[-1] - 1.0), dtype=ac.dtype, device=ac.device)
    lo = ix.long()
    hi = (lo + 1).clip(0, ac.shape[-1] - 1)
    z = ac.index_select(2, lo) * (1 - (ix - lo)) + ac.index_select(2, hi) * (ix - lo)
    N = np.interp(ax, np.arange(len(n)), n)
    return z, N


def compose57(sta, stb, advance, depth=1.0, speed=1.0, finish=3.4, loud=0.76):
    ac, f, n, src, (a, b) = stb
    u, v = sta[-1]
    t = np.arange(len(f))
    ax = u + (t - a) * speed + advance
    z, N = stretch57(sta, ax)
    g = (1.0 - step(t, a - 2.7, a + finish)) * depth
    gate = torch.as_tensor(0.5 * (g[::2] + g[1::2]), device=ac.device, dtype=ac.dtype)
    return ac * (1.0 - gate) + z * gate, f, n + loud * g * (N - n), src, (a, b)


def raw57(bank, tok):
    if "alt" not in tok:
        return raw41(bank, tok)
    m = bank.net
    ref = bank.ref
    q = sequence(m, labels(m, tok["alt"]), ref)
    d = q[-1].round().clip(1, 24).to("cpu").numpy().astype(int)
    a, f, n = timed(m, q, ref, d)
    return a, f[0].cpu().numpy().astype(float), n[0].cpu().numpy().astype(float), d


def active_window(r, tok, src, f, n):
    v, i, j = src
    checked = r["coda"] in ("p", "t", "k", "ʔ")
    male = r["voice"] == "male"
    # N is a log amplitude estimate, with different tail statistics on these two styles.
    gate = n[i : j + 1].max() - (4.55 if male else 5.35)
    ok = np.flatnonzero(n[i : j + 1] > gate) + i
    if not len(ok):
        return i, j
    if v == i:
        delay = 1.1 if checked else 1.85
        delay += (
            0.85
            if tok["ini"].endswith(("ʰ", "h", "s", "ʂ", "ɕ", "x", "ʦ", "ʨ", "ꭧ", "ʣ", "ʥ", "ʒ", "f"))
            else 0.0
        )
        a = max(i + delay, min(ok[0] + 0.55, i + 3.5))
    else:
        a = max(i, min(ok[0] + 0.4, i + 2.0))
    b = min(j - (0.55 if checked else 1.15), max(j - 7.5, ok[-1] - 0.15))
    if j > i + 11:
        b = max(b, a + (j - i) * 0.68)
    if b - a < 8:
        b = min(j, a + 8)
        a = max(i, b - 8)
    return a, b


def prosody(group, curve, p):
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    if curve:
        drift = 0.21 * np.sin(np.pi * (p + 0.04)) - 0.47 * p**4 + 0.08 * (1 - p)
        return center(group) * track(curve, p) / 145.0 * 2 ** (drift / 12.0)
    # A small phrase-final fall; no lexical tone assigned.
    return center(group) * 2 ** ((0.33 + 0.64 * np.sin(np.pi * p) - 1.25 * p**1.45) / 12.0)


def controller(r, tok, src, f, n):
    v, i, j = src
    checked = r["coda"] in ("p", "t", "k", "ʔ")
    a, b = active_window(r, tok, src, f, n)
    x = np.arange(len(f))
    p = np.clip((x - a) / max(1.0, b - a), 0.0, 1.0)
    gate = step(x, v - 0.5, v + 3) * (1 - step(x, j - 3, j + 0.5))
    local = np.log(f.clip(65.0, 435.0))
    deviation = local - gaussian_filter1d(local, 1.9)
    jitter = gaussian_filter1d(np.random.default_rng(code(r)).normal(size=len(x)), 0.53)
    if r["tone"]:
        tune = -0.12 * (1 - p) ** 3 + 0.17 * np.sin(np.pi * p) + 0.065 * p**3
        baseline = track(r["tone"], p) * center(r["voice"]) / 145.0 * np.exp2(tune / 12.0)
    else:
        # Untoned material has phrase-level motion only.
        baseline = prosody(r["voice"], "", p)
        trend = gaussian_filter1d(local, 1.42)
        baseline *= np.exp(0.4 * (trend - trend[i : j + 1].mean()).clip(-0.17, 0.17) * gate)
    pitch = baseline * np.exp(gate * (0.26 * deviation.clip(-0.045, 0.045) + 0.0044 * jitter))
    offset = 1.70 if checked else 1.9
    extend = step(x, v - 2.8, v) * (1.0 - step(x, j + offset, j + offset + 2.3))
    base = f.clip(0.0, 1.2 * baseline)
    if checked:
        base[x > j + 1] = 0.0
    f0 = pitch * extend + base * (1 - extend)
    if r["ipa"].startswith("ʔ"):
        f0[:v] = np.minimum(f0[:v], 5.0)
    if checked:
        n = n - 3.6 * step(x, j + 0.65, j + 4.3)
    return f0, n, (a, b)


def gesture(r, tok, src, f, n):
    v, i, j = src
    a, b = active_window(r, tok, src, f, n)
    c = r["coda"]
    stop = c in ("p", "k", "t", "ʔ")
    noisy = tok["ini"].endswith(("ʰ", "h", "s", "ʂ", "ɕ", "x", "ʦ", "ʨ", "ꭧ", "ʣ", "ʥ", "ʒ", "f", "ʰw"))
    if noisy:
        a += 0.75 if v == i else 0.4
    if not stop:
        b -= 0.52 if r["voice"] == "male" else 0.15
    a = min(a, b - 8.6)
    ac = controller(r, tok, src, f, n)
    x = np.arange(len(f))
    p = np.clip((x - a) / (b - a), 0, 1.0)
    if not r["tone"]:
        return ac
    # Adjust the realized F0 near frication. Keep the voiced gesture and the onset phones separate.
    tone = r["tone"]
    q = (x - ac[-1][0]) / (ac[-1][1] - ac[-1][0])
    f0 = ac[0] * track(tone, p) / track(tone, q)
    bias = (-0.43 if noisy else -0.115) * np.exp(-0.5 * ((p - 0.075) / 0.097) ** 2)
    if tone == "215":
        bias += 0.55 * np.exp(-0.5 * ((p - 0.088) / 0.09) ** 2) - 0.58 * np.exp(
            -0.5 * ((p - 0.35) / 0.088) ** 2
        )
    if tone in ("324", "224"):
        bias -= 0.17 * np.exp(-0.5 * ((p - 0.45) / 0.082) ** 2)
    f0 *= np.exp2(bias / 12.0)
    return f0, ac[1], (a, b)


def tune40(r, tok, src, f, n):
    v, i, j = src
    c = r["coda"]
    male = r["voice"] == "male"
    checked = c in ("p", "t", "k", "ʔ")
    nasal = c in ("m", "n", "ŋ")
    noisy = tok["ini"].startswith(
        ("ʰ", "h", "s", "ʂ", "ɕ", "x", "ʦ", "ʨ", "ꭧ", "ʣ", "ʥ", "ʒ", "f", "ʰw", "dʒ")
    )
    breath = "ʰ" in tok["ini"]
    a, b = active_window(r, tok, src, f, n)
    if i == v:
        if noisy:
            a = max(a, i + min(7.3, (j - i) * (0.275 if breath else 0.215)))
        elif tok["ini"]:
            a = max(a, i + min(3.2, (j - i) * 0.16))
        else:
            a = max(a, i + 1.4)
    if nasal:
        b -= 1.8 if c == "ŋ" else 3.7
    elif checked:
        b -= 0.93
    else:
        b -= 1.6 if male else 1.95
    a = min(a, b - (8.55 if checked else 11.0))
    b = max(b, a + 8.55)
    x = np.arange(len(n))
    p = np.clip((x - a) / (b - a), 0, 1.0)
    f0, n1, old = gesture(r, tok, src, f, n)
    shape = r["tone"]
    if shape:
        q = (x - old[0]) / (old[1] - old[0])
        f0 = f0 * track(shape, p) / track(shape, q)
        correction = 0.0
        if noisy:
            correction = -0.29 * np.exp(-0.5 * ((p - 0.105) / 0.1) ** 2)
        if checked:
            correction = correction + 0.26 * step(p, 0.47, 0.91)
        if shape in ("215", "324"):
            correction = correction + 0.17 * np.exp(-0.5 * ((p - 0.082) / 0.061) ** 2)
        f0 *= np.exp2(correction / 12.0)
    if nasal:
        n1 = n1 - 2.5 * step(x, b - 0.3, b + 5)
    return f0, n1, (a, b)


def tune41(r, tok, src, f, n):
    v, i, j = src
    f0, n1, (a0, b0) = tune40(r, tok, src, f, n)
    x = np.arange(len(f0))
    a = a0
    b = b0
    tone = r["tone"]
    checked = r["coda"] in ("p", "t", "k", "ʔ")
    if tok.get("plain"):
        f0[x < v] = 0.0
        a = max(a, v + 2.5)
    if tone == "51" and not checked and r["coda"] not in ("m", "n", "ŋ"):
        if v < i:
            b -= min(3.1, 0.135 * (b - a))
        else:
            b -= 0.55
        k = step(x, b - 3, b + 0.8) * (1 - step(x, b + 1.1, b + 4.0))
        n1 = n1 + (0.58 * k).clip(0.0, 0.58)
    if tone:
        p = np.clip((x - a) / (b - a), 0.0, 1.0)
        f0 *= track(tone, p) / track(tone, (x - a0) / (b0 - a0))
        if checked and tone == "2":
            f0 *= np.exp2(-0.26 * np.exp(-0.5 * ((p - 0.075) / 0.106) ** 2) / 12.0)
    return f0, n1, (a, b)


def native57(bank, r, mode):
    t = plan57(r, CAND57[mode])
    return align38(bank, r, t, raw57, tune41)


def state57(bank, r):
    assert trigger57(r)
    art = dict(
        r,
        coda="ŋ",
        tone="",
        ipa="tuŋ",
        plan={"first": 1, "parts": [{"v": k == 1, "c": x, "mods": ""} for k, x in enumerate("tuŋ")]},
    )
    direct = native57(bank, art, 13)
    male = r["voice"] == "male"
    middle = native57(bank, r, 0 if male else 7)
    if direct is None or middle is None:
        raise ValueError("missing motion")
    if male:
        return compose57(direct, middle, 0.0, 0.98, 1.0, 4.3)
    return compose57(direct, middle, -0.96, 0.91, 1.0, 5.2)


def articulated61(bank, r):
    if trigger57(r):
        return state57(bank, r)
    return align38(bank, r, plan47(r), raw41, tune41)


def infuse63(r, st, nuc, amount=0.89, rise=0.13, fall=0.46):
    ac, f, n, src, (a, b) = st
    t = 2 * np.arange(ac.shape[-1]) + 0.5
    p = (t - a) / (b - a)
    # keep an oral release for the onset, return to the actual coda before closure
    nasal = r["coda"] in "mnŋ"
    opened = r["coda"] == "∅"
    g = step(p, -0.08, rise) * amount
    if not opened:
        g *= 1.0 - step(p, fall if nasal else 0.53, 0.73 if nasal else 0.96)
    else:
        g *= 1.0 - step(p, 1.07, 1.32)
    gate = torch.as_tensor(g, device=ac.device, dtype=ac.dtype)
    return ac * (1 - gate) + nuc * gate, f, n, src, (a, b)


def nucleus63(bank, word):
    tag = next((k for k, x in enumerate(word) if x in "uɨɯɪiɤ"), None)
    if tag == None:
        tag = word.index("ɻ")
    q = sequence(bank.net, labels(bank.net, word), bank.ref)
    return q[0][:, :, 1 + tag : 2 + tag]


def steady63(bank, r):
    st = articulated61(bank, r)
    if not trigger57(r):
        return st
    return infuse63(r, st, nucleus63(bank, "wu→." if r["voice"] == "male" else "tu→."))


@torch.inference_mode()
def make64(bank, r):
    st = steady63(bank, r)
    x, s = render58(bank, r, st, k=1.0, col=0.46, stop=0.92, attack=trigger57(r))
    return x, s, "pressure-rounded-" + r["voice"]


def encodes(m, batch):
    ids = torch.cat([labels(m, x) for x in batch])
    mask = torch.zeros_like(ids, dtype=torch.bool)
    sz = torch.full((len(batch),), ids.shape[-1], device=m.device, dtype=torch.long)
    return m.text_encoder(ids, sz, mask)


def change67(bank, r, st, last, depth=0.79):
    if not checked65(r) or last == ".":
        return st
    tok = plan63(r)
    # Use the original token lengths to compute the conditioning offsets.
    if trigger57(r):
        ac, f, n, d = raw57(bank, tok)
    else:
        ac, f, n, d = raw41(bank, tok)
    src = voicing(r, tok, f, n, d)
    axis, span = timing(r, tok, src, f, n)
    x, z, l, s, (a, b) = st
    assert len(axis) == len(z)
    model = bank.net
    text = tok["proxy"]
    c = r["coda"]
    assert text.endswith(c + ".")

    def encode67(text):
        add = last.replace("%", c)
        ph = text[:-1] + add
        x = encodes(model, [ph])
        y = encodes(model, [text])
        dx = x[:, :, : len(d)] - y
        return dx

    h = encode67(text)
    if tok.get("central"):
        h2 = encode67(tok["text"])
        idx = len(tok["ini"]) + 2
        h[:, :, idx] = 0.64 * h[:, :, idx] + 0.36 * h2[:, :, idx]
    ix = torch.as_tensor(np.repeat(np.arange(len(d)), d), device=ac.device)
    dc = h.index_select(2, ix)
    aligned, _, _ = interpolate(dc, f, n, axis)
    t = 2 * np.arange(x.shape[-1]) + 0.5
    gate = step(t, a + 0.04 * (b - a), a + 0.75 * (b - a)) * (1.0 - step(t, b + 9.0, b + 18.0))
    gain = torch.as_tensor(gate, device=ac.device, dtype=ac.dtype)
    return x + aligned * (depth * gain), z, l, s, (a, b)


def levels(x):
    return 10 * np.log10(uniform_filter1d(x * x, int(0.017 * SR)).clip(1.0e-12))


@lru_cache(maxsize=1)
def targets_closure():
    return json.loads((DATA / "closure.json").read_bytes())


def conclose(r, y, span, strength=1.0):
    c = r["coda"]
    if c not in ("p", "t", "k"):
        return y
    t = np.arange(len(y)) / SR
    a, b = span
    db = levels(y)
    base = np.percentile(db[(t >= a + 0.12 * (b - a)) & (t <= a + 0.70 * (b - a))], 72)
    ok = np.flatnonzero((t >= a + (b - a) * 0.55) & (t < b + 0.044) & (db > base - 9.7))
    mark = np.clip(t[ok[-1]] if len(ok) else b, b - 0.006, b + 0.018)
    # Maintain a vowel up to the oral closure. No added burst or vowel on release.
    s = mark + 0.001
    goal_db = base + np.interp(t - s, RANGE, targets_closure()[c]["db"])
    gate = step(t, max(a + 0.16 * (b - a), s - 0.095), s - 0.035)
    gain = gaussian_filter1d((goal_db - db).clip(-27.0, 6.9) * gate, 51.0)
    gain = np.minimum(gain, 6.9 - 6.9 * step(t, s + 0.004, s + 0.013))
    x = y * 10.0 ** (strength * gain / 20.0)
    low = sosfiltfilt(butter(3, 980 if r["voice"] == "male" else 1180, fs=SR, output="sos"), x)
    close = step(t, s - 0.006, s + 0.013)
    x = x + 0.82 * strength * close * (low - x)
    x *= 1.0 - step(t, s + 0.031, s + 0.064)
    return balance(x)


def coda68(bank, r, depth=0.79, generic=1.0, boost=0.0):
    if not checked65(r):
        return make64(bank, r)
    next_ph = CTX67[1 if r["voice"] == "male" else 6]
    st = change67(bank, r, steady63(bank, r), next_ph, depth)
    y, s = render58(bank, r, st, k=1.0, col=0.46, stop=boost, attack=trigger57(r))
    y = conclose(r, y, s, strength=generic)
    return y, s, "context-single-seal"


@torch.inference_mode()
def make69(bank, r):
    return coda68(bank, r, depth=0.79, generic=0.78, boost=0.53)


class Shape76(nn.Module):
    def __init__(self):
        super().__init__()
        self.oral = nn.Sequential(nn.Conv1d(512, 36, 1), nn.Tanh())
        self.motor = nn.Sequential(
            nn.Conv1d(57, 56, 1),
            nn.SiLU(),
            nn.Conv1d(56, 60, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(60, 40, 3, padding=1),
            nn.Tanh(),
        )
        self.change = nn.Conv1d(61, 512, 1, bias=False)
        self.loudness = nn.Sequential(
            nn.Conv1d(61, 23, 3, padding=1), nn.SiLU(), nn.Conv1d(23, 1, 1, bias=False)
        )
        nn.init.zeros_(self.change.weight)
        nn.init.zeros_(self.loudness[-1].weight)

    def forward(self, ac, c, mask):
        coords = NF.avg_pool1d(c, 2)
        first = self.oral(ac)
        h = self.motor(torch.cat([coords, first * 0.36], 1))
        slow = torch.cat([coords, h], 1)
        fast = torch.cat(
            [c, NF.interpolate(h, size=mask.size(-1), mode="linear", align_corners=False)], 1
        )
        d = 0.095 * torch.tanh(self.change(slow)) * NF.avg_pool1d(mask[:, None], 2)
        n = 0.88 * torch.tanh(self.loudness(fast)[:, 0]) * mask
        return d, n


class Bank76(Pressure58):
    def __init__(self, g):
        super().__init__(g)
        weights = PACK76 / "model.safetensors"
        if sha(weights.read_bytes()) != json.loads((PACK76 / "done.json").read_bytes())["checksum"]:
            raise ValueError("closing integrity")
        self.target = Shape76()
        self.target.load_state_dict(load_file(str(weights)))
        self.target.to(self.net.device).requires_grad_(False).eval()


def params(r, stim):
    _, f, n, (v, i, j), (a, b) = stim
    x = np.arange(len(f))
    p = (x - a) / max(b - a, 1)
    c = r["coda"]
    near = step(p, 0.21, 0.85)
    weight = step(p, 0.01, 0.45) * (1.0 - step(x, b + 2, b + 7.0))
    # Low basis dimension. No orthographic identifier, no reference sound.
    vowel0 = VS[key(r)[1][-1]]
    codes = [np.full_like(p, float(c == ph)) for ph in C]
    codes.extend([np.full_like(p, float(cc)) for cc in vowel0])
    codes.extend(
        [
            np.ones(len(f)) * float(r["voice"] == "female"),
            (n.clip(-1, 10) - 5.0) * 0.16,
            p.clip(-0.2, 1.3),
            np.tanh((x - b + 2.0) / 3.0),
            (x >= v) * 1.0,
            near,
        ]
    )
    for ctr in (-6, -3, -0.75, 1.5, 4):
        codes.append(np.exp(-0.5 * ((x - b - ctr) / 1.79) ** 2))
    return np.array(codes, "f"), weight.astype("f")


def steer46(bank, r, st, level=1.0, depth=1.0):
    ac, f, n, bounds, ab = st
    a, b = ab
    x = np.arange(len(f))
    gate = step(x, a + 0.18 * (b - a), a + 0.64 * (b - a)) * (1 - step(x, b + 1.2, b + 5.8))
    eq = lambda m: torch.as_tensor(m[None], device=ac.device, dtype=ac.dtype)
    code, _ = params(r, st)
    d, q = bank.target(ac, eq(code), eq(gate))
    return ac + depth * d, f, n + q[0].cpu().numpy().astype(float) * level, bounds, ab


class Lift78(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.Sequential(nn.Linear(53, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU())
        self.middle = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 192)
        )
        self.out = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 36))
        self.register_buffer("mean", torch.zeros(36))
        self.register_buffer("scale", torch.ones(36))

    def forward(self, x, t, u):
        angle = t * 3.14159265
        h = self.core(
            torch.cat([x, u, t, angle.sin(), angle.cos(), (angle * 2).sin(), (angle * 2).cos()], 1)
        )
        return self.out(h + self.middle(h))

    def motion(self, noise, condition, steps=16):
        z = noise
        h = 1.0 / steps
        ts = torch.ones_like(z[:, :1])
        for i in range(steps):
            t = i * h
            v = self.forward(z, ts * t, condition)
            z = z + h * self.forward(z + 0.5 * h * v, ts * (t + 0.5 * h), condition)
        return z * self.scale + self.mean


def c78(origin, sex, pitch, trend, duration, initial, coda, open_vowel):
    # HK is a fragment of running speech. Segmental conditioning is intentionally masked.
    continuous = origin == "HK"
    first = initial[:1]
    detail = [
        float("ʰ" in initial),
        float(first in ("s", "ʂ", "ɕ", "ʃ", "h", "x", "f", "z", "ʁ", "ɣ")),
        float(first in ("m", "n", "ŋ", "ɲ", "r", "l", "j", "w")),
        float(first in ("p", "t", "k", "b", "d", "ɡ", "g", "q", "ʔ")),
        float(coda in ("p", "t", "k", "ʔ")),
        float(coda in ("m", "n", "ŋ")),
        float(open_vowel),
    ]
    if continuous:
        detail = [0.0] * 7
    return np.array(
        [
            float(continuous),
            float(sex == "female"),
            np.clip(pitch / 5.0, -1.45, 1.45),
            np.clip(trend / 5.0, -1.3, 1.3),
            np.clip(np.log(max(0.05, duration) / (0.18 if continuous else 0.36)), -1.1, 1.0),
        ]
        + detail,
        dtype="f",
    )


def decode78(z):
    return idct(z.reshape(-1, 3, 12), n=32, norm="ortho", axis=-1)


def untwist78(z):
    # Remove only register and broad endpoint direction. Preserve short onset perturbations.
    u = np.clip((np.linspace(0, 1, z.shape[-1]) - 0.06) / 0.88, 0.0, 1.0)
    u = u * u * (3.0 - 2.0 * u) - 0.5
    idx = slice(2, -2)
    diff = z - z[..., idx].mean(-1, keepdims=True)
    rate = (diff[..., idx] * u[idx]).sum(-1, keepdims=True) / (u[idx] @ u[idx])
    return diff - rate * u


def dyn78(bank, r, st, k=1.0, vol=1.0):
    ac, f, n, src, (a, b) = st
    initial, vowels = key(r)
    op = VS[vowels[0]][0]
    sex = r["voice"]
    c = r["coda"]
    tone = r["tone"]
    central = np.interp(np.linspace(a, b, 17), np.arange(len(f)), f).clip(64.0)
    register = 12 * np.log2(central.mean() / (124 if sex == "male" else 211))
    direction = 12 * np.log2(central[-3] / central[2])
    sources = [
        c78("KT", "male", register, direction, (b - a) * 1.51 / 80.0, initial, c, op),
        c78("HK", sex, register, direction, (b - a) * 0.82 / 80.0, initial, c, op),
    ]
    noise = np.random.default_rng(code(r) + 107867).standard_normal((1, 36)).astype("f")
    asac = lambda x: torch.as_tensor(x, device=ac.device, dtype=ac.dtype)
    latent = bank.fluct.motion(asac(noise).repeat(2, 1), asac(np.stack(sources)), steps=11)
    ref = decode78(latent.cpu().numpy().astype(float))
    movement = ref[0] * 0.61 + ref[1] * 0.39
    hz = untwist78(movement[0])
    db = movement[1] - movement[1, 8:19].mean()
    qual = movement[2]
    x = np.arange(len(f))
    axis = np.linspace(a, b, len(hz))
    at = lambda v: np.interp(x, axis, v)
    gate = step(x, a - 1.8, a + 0.8) * (1.0 - step(x, b - 0.7, b + 1.5))
    base = 0.61 if not tone else 0.38 if c in ("p", "t", "k", "ʔ") else 0.43
    h = np.tanh(at(hz) * 1.32) * base
    # Preserve the mean semitone register across the measured span.
    h -= np.average(h, weights=gate)
    gain = at((db * 0.094 + qual * 0.72).clip(-0.52, 0.46))
    return ac, f * np.exp2(h * gate * k / 12.0), n + gain * gate * vol, src, (a, b)


def voice78(bank, r, k=1.0, vol=1.0):
    st = change67(bank, r, steady63(bank, r), CTX67[1 if r["voice"] == "male" else 6], 0.79)
    st = dyn78(bank, r, st, k, vol)
    oral = checked65(r)
    y, s = render58(bank, r, st, k=1.0, col=0.46, stop=0.53 if oral else 0.92, attack=trigger57(r))
    if oral:
        y = conclose(r, y, s, 0.78)
    return y, s, "conditioned-flow"


@torch.inference_mode()
def make78(bank, r):
    return voice78(bank, r)


class Bank79(Bank76):
    def __init__(self, g):
        super().__init__(g)
        weights = PACK78 / "model.safetensors"
        if sha(weights.read_bytes()) != json.loads((PACK78 / "done.json").read_bytes())["checksum"]:
            raise ValueError("flow check")
        self.fluct = Lift78()
        self.fluct.load_state_dict(load_file(str(weights)))
        self.fluct.to(self.net.device).requires_grad_(False).eval()


def draw79(bank, r, st, place=True):
    proxy, st = move58(bank, r, st, 1.0, 0.46)
    c = r["coda"]
    oral = checked65(r)
    if place and c in ("t", "ŋ"):
        depth = 0.57 if c == "t" else 0.33
        a, f, n, src, (l, h) = st
        d = steer46(bank, r, st, 0.33 * depth, depth)
        # The early vowel is protected. Do not modify the score boundaries.
        gate = step(np.arange(len(f)), l + 0.24 * (h - l), l + 0.67 * (h - l))
        u = torch.as_tensor(0.5 * (gate[::2] + gate[1::2]), dtype=a.dtype, device=a.device)
        st = (a + u * (d[0] - a), f, n + gate * (d[2] - n), src, (l, h))
    y, span = synthesis(proxy, r, st)
    x, s = calibrate(r, y, span)
    x = microtime(r, np.ascontiguousarray(polish41(r, x, s)), s)
    if needed47(r):
        x = stages48(r, x, s)
    stop = 0.53 if oral else 0.92
    x = shut49(r, x, s, stop, 0.90 * stop / 0.92)
    if trigger57(r):
        x = release50(x, s)
    if oral:
        x = conclose(r, x, s, 0.78)
    return x, s


def motion79(bank, r, st):
    if len(r["tone"]) >= 3:
        return st
    if not r["tone"]:
        return dyn78(bank, r, st, 1.16, 0.76)
    return dyn78(bank, r, st, 0.87, 0.64)


@torch.inference_mode()
def make79(bank, r):
    st = change67(bank, r, steady63(bank, r), CTX67[1 if r["voice"] == "male" else 6], 0.79)
    y, s = draw79(bank, r, motion79(bank, r, st))
    return y, s, "guarded-flow"


class Schwa86(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(512, 92, 1), nn.SiLU(), nn.Conv1d(92, 52, 3, padding=1), nn.SiLU()
        )
        self.context = nn.Sequential(
            nn.Conv1d(60, 86, 3, padding=1), nn.SiLU(), nn.Conv1d(86, 46, 1), nn.Tanh()
        )
        self.motion = nn.Conv1d(54, 512, 1)
        nn.init.zeros_(self.motion.weight)
        nn.init.zeros_(self.motion.bias)

    def forward(self, x, z, w):
        h = self.features((x + 1.7) * 0.31)
        g = self.context(torch.cat([h, z], 1))
        delta = self.motion(torch.cat([g, z], 1)).tanh() * 0.79
        return w[:, None] * delta


def condition86(r, ab, n):
    a, b = ab
    p = (np.arange(n) - a) / max(1, b - a)
    nose = r["coda"] in ("m", "n", "ŋ")
    oral = r["coda"] in ("p", "t", "k", "ʔ")
    q = r["ipa"].split("ə", 1)
    early = q[0].endswith(("i", "j", "u", "w", "ɥ"))
    late = q[1].startswith(("i", "u", "j", "w"))
    onset = -0.105 if not early else 0.15
    closure = 0.76 if nose else 0.91 if oral else 1.08
    if late:
        closure -= 0.175

    def sm(x):
        u = x.clip(0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    w = sm((p - onset) / 0.31) * (1.0 - sm((p - closure + 0.19) / 0.34))
    vals = [float(r["voice"] == "female"), nose, oral, float("ʰ" in q[0]), float(early)]
    z = np.stack(
        [np.full(n, v) for v in vals] + [p.clip(-0.2, 1.2), w, np.tanh((p - 0.44) * 3.0)]
    ).astype("f")
    return z, w.astype("f")


def coords88(ab, n, hz):
    t = (torch.arange(n, device=ab.device)[None, :] + 0.5) / hz
    p = (t - ab[:, 0:1]) / (ab[:, 1:] - ab[:, :1]).clamp_min(0.06)
    ms = (t - ab[:, 1:]) * 1000.0
    return p, ms


def smooth88(z):
    z = z.clamp(0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


class Closure88(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Sequential(
            nn.Conv1d(512, 56, 1), nn.SiLU(), nn.Conv1d(56, 46, 3, padding=1), nn.SiLU()
        )
        self.motion = nn.Sequential(
            nn.Conv1d(63, 88, 3, padding=1), nn.SiLU(), nn.Conv1d(88, 57, 3, padding=1), nn.Tanh()
        )
        self.head = nn.ModuleList([nn.Conv1d(74, 512, 1) for _ in range(2)])
        for layer in self.head:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, sex, place, ab):
        p, ms = coords88(ab, x.size(-1), 80.0)
        surface = smooth88((p - 0.285) / 0.422) * (1.0 - smooth88((ms - 11.0) / 61.0))
        gesture = F.one_hot(place, 3).to(x.dtype)[:, :, None].expand(-1, -1, x.shape[-1])
        cues = torch.stack(
            [
                p.clip(-0.2, 1.3),
                surface,
                (ms * 0.028).tanh(),
                ((ms + 48.0) * 0.022).tanh(),
                ((ms + 87.0) * 0.017).tanh(),
            ],
            1,
        )
        z = torch.cat(
            [gesture, gesture * surface[:, None], gesture * cues[:, 2:3], gesture * cues[:, 3:4], cues],
            1,
        )
        h = self.motion(torch.cat([self.base((x + 1.5) * 0.31), z], 1))
        ctx = torch.cat([h, z], 1)
        both = torch.stack([layer(ctx) for layer in self.head], dim=1)
        move = both[torch.arange(len(x), device=sex.device), sex]
        return move.tanh() * 0.68 * surface[:, None], surface


def branch88(net, gen, x, s, f, sex, place, ab, strength=1.0):
    dx, mask = net(x, sex, place, ab)
    with torch.no_grad(), torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
        base = gen(x, s, f)[:, 0]
    y = gen(x + dx * strength, s, f)[:, 0]
    p, ms = coords88(ab, y.shape[-1], 24000.0)
    w = smooth88((p - 0.37) / 0.40)
    mix = base + (y - base) * w
    return mix, base, dx, mask


def gesture88(bank, r, st, strength):
    proxy, st = move58(bank, r, st, 1.0, 0.46)
    ac, f, n, _, ab = st
    t = lambda x: torch.as_tensor(x, device=ac.device, dtype=ac.dtype)[None]
    sex = t(int(r["voice"] == "female")).long()
    target = t("ptk".index(r["coda"])).long()
    seconds = (np.asarray(ab) + 0.5) / 80.0
    e = t(seconds)
    saved = []

    def hook(mod, args):
        saved.append(args)

    dec = bank.net.decoder
    reg = dec.generator.register_forward_pre_hook(hook)
    torch.manual_seed(code(r))
    try:
        with torch.random.fork_rng(devices=[ac.device.index] if ac.is_cuda else []):
            dec(ac, t(f), t(n), proxy.ref[:, :128])
    finally:
        reg.remove()
    y = branch88(bank.seal, dec.generator, *saved[0], sex, target, e, strength)[0]
    y = sosfiltfilt(butter(6, 7920.0, fs=24000, output="sos"), y[0].cpu().numpy().astype(float))
    x, s = calibrate(r, y, list(seconds))
    x = microtime(r, np.ascontiguousarray(polish41(r, x, s)), s)
    if needed47(r):
        x = stages48(r, x, s)
    x = shut49(r, x, s, 0.53, 0.90 * 0.53 / 0.92)
    if trigger57(r):
        x = release50(x, s)
    x = conclose(r, x, s, 0.78)
    return x, s, "homorganic-pairs"


@torch.inference_mode()
def make88(bank, r):
    if r["coda"] not in ("p", "t", "k"):
        return make69(bank, r)
    st = change67(bank, r, steady63(bank, r), CTX67[1 if r["voice"] == "male" else 6], 0.79)
    return gesture88(bank, r, st, 1.0)


class Dual90(Bank79):
    def __init__(self, g):
        super().__init__(g)
        if g == "male":
            f = PACK88 / "model.safetensors"
            meta = json.loads((PACK88 / "done.json").read_bytes())
            if sha(f.read_bytes()) != meta["checksum"] or not meta["step"]:
                raise ValueError("stop integrity")
            self.seal = Closure88()
            self.seal.load_state_dict(load_file(str(f)))
            self.seal.to(self.net.device).requires_grad_(False).eval()


def policy90(r):
    if len(r["tone"]) >= 3:
        return "contour"
    if r["coda"] == "t":
        return "male-contact" if r["voice"] == "male" else "short-flow"
    if r["coda"] == "ŋ":
        return "nasal-course"
    if r["voice"] == "female" and r["coda"] not in ("p", "k"):
        return "speech-flow"
    return "pressure"


@torch.inference_mode()
def make90(bank, r):
    key = policy90(r)
    if key == "male-contact":
        x, s, _ = make88(bank, r)
    elif key == "short-flow":
        x, s, _ = make78(bank, r)
    elif key in ("nasal-course", "speech-flow"):
        x, s, _ = make79(bank, r)
    else:
        x, s, _ = make69(bank, r)
    return x, s, key


class Anchor91(nn.Module):
    def __init__(self, k=12):
        super().__init__()
        self.select = nn.Parameter(torch.zeros(2, k))
        self.motion = nn.Parameter(torch.zeros(2, 4, 512))
        self.context = nn.Sequential(nn.Conv1d(512, 32, 1), nn.Tanh(), nn.Conv1d(32, 512, 1))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, x, candidates, sex, phase):
        # Candidate vectors are reconstructed from the underlying model, never stored.
        alpha = self.select[sex].softmax(1)
        centre = alpha[:, None].bmm(candidates)[:, 0]
        field = phase[:, :4, :]
        delta = self.motion[sex].transpose(1, 2).bmm(field)
        correction = self.context(x)
        voice = centre[:, :, None] + 0.159 * torch.tanh(delta + 0.56 * correction)
        depart = voice - x
        return depart * phase[:, 4:5, :]


def candidates91(bank):
    choices = [
        "ʂɨ→.",
        "ɨ→.",
        "ɤ→.",
        "sɨ→.",
        "kɯ.",
        "ɯ→.",
        "ʂɯ→.",
        "ɻ→.",
        "ʂi→.",
        "si→.",
        "wu→.",
        "ku→.",
    ]
    return torch.cat([nucleus63(bank, t) for t in choices], 2).transpose(1, 2)


def high91(r):
    return "ɨ" in r["ipa"] and len(key(r)[1]) == 1


def gates91(r, ab, n):
    a, b = ab
    p = (2.0 * np.arange(n) + 0.5 - a) / (b - a)
    nose = r["coda"] in ("n", "m", "ŋ")
    oral = r["coda"] in ("p", "t", "k")
    smooth = lambda v: v.clip(0.0, 1.0) ** 2 * (3.0 - 2.0 * v.clip(0.0, 1.0))
    start = smooth((p + 0.11) / 0.33)
    release = 0.79 if nose else 0.92 if oral else 1.25
    stop = 1.0 - smooth((p - release + 0.22) / 0.34)
    amt = start * stop
    return np.stack(
        [
            np.ones_like(p),
            np.tanh((p - 0.45) * 3.0),
            np.full_like(p, nose),
            np.full_like(p, oral),
            amt * 0.88,
        ]
    ).astype("f")


class Larynx92(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion = nn.Sequential(nn.Linear(9, 36), nn.SiLU(), nn.Linear(36, 28), nn.SiLU())
        self.head = nn.Linear(28, 8)
        nn.init.normal_(self.head.weight, std=0.018)
        nn.init.zeros_(self.head.bias)

    def forward(self, condition):
        z = self.head(self.motion(condition))
        plain = (z[:, 0] - 0.51).sigmoid() * 128.0 + 2.0
        extra = (z[:, 1] - 0.14).sigmoid() * 146.0 + 14.0
        timing = torch.stack([plain, plain + extra], 1)
        air = torch.sigmoid(z[:, 2:4] - 1.0) * timing
        level = -17.0 + torch.tanh(z[:, 4:6]) * 12.0
        centroid = torch.tanh(z[:, 6:]) * 26.0
        return torch.stack([timing, air, level, centroid], 2)


class Bank92(Dual90):
    def __init__(self, g):
        super().__init__(g)
        path = PACK92 / "model.safetensors"
        data = json.loads((PACK92 / "done.json").read_bytes())
        if sha(path.read_bytes()) != data["checksum"] or not data["step"]:
            raise ValueError("laryngeal head integrity")
        self.timing = Larynx92()
        self.timing.load_state_dict(load_file(str(path)))
        self.timing.eval().requires_grad_(False)


def air92(r, y, start, n):
    # Generate unvoiced air whose spectral envelope follows the beginning of this vowel.
    seed = code(r) + 40092
    z = np.random.default_rng(seed)
    i = np.arange(1104) + start + 24
    x = y[i.clip(0, len(y) - 1)] * np.hanning(len(i))
    f = np.fft.rfftfreq(4096, 1.0 / 24000.0)
    env = np.sqrt(gaussian_filter1d(np.abs(np.fft.rfft(x, 4096)) ** 2, 36.0) + 1.0e-12)
    shape = np.interp(
        f,
        [0, 200, 420, 1000, 2300, 5350, 6850, 8000, 12000],
        [0, 0.02, 0.22, 0.94, 1.24, 1.64, 1.14, 0, 0],
    )
    spec = (env / max(env.max(), 1e-7) + 0.008) ** 0.50 * shape
    noise = np.fft.irfft(np.fft.rfft(z.standard_normal(4096)) * spec)
    if n > len(noise):
        raise ValueError("air length")
    x = noise[:n]
    level = np.sqrt(np.mean(y[i.clip(0, len(y) - 1)] ** 2) + 1.0e-9)
    return x / np.sqrt(np.mean(x * x) + 1e-9) * level


def analyze92(y):
    # 1 ms hop, energy and voicing measured independently.
    x = np.pad(np.asarray(y[:16080], dtype=float), (1440, 1440))
    x -= x.mean()
    x /= max(abs(x).max(), 1e-6)

    def sig(lo, hi):
        return sosfiltfilt(butter(3, [lo, hi], fs=24000, btype="bandpass", output="sos"), x)

    low = sig(75, 1070)
    mid = sig(1100, 3580)
    top = sig(3750, 9210)

    def db(x, n=95):
        return 10 * np.log10(uniform_filter1d(x * x, n).clip(1e-12))[::24]

    b = db(x)
    v = db(low)
    h = db(top)
    m = db(mid)
    T = np.arange(len(b)) - 60.0
    high = np.maximum(h, m)
    # Consider both the broadband release and aspiration in a vowel-like band.
    ref = np.max(db(x, 241))
    early = max(0.0, T[np.flatnonzero(db(x, 217) > ref - 10.0)[0]])
    sound = (b >= ref - 32.0) | ((high >= ref - 37.0) & (b >= ref - 38.0))
    ok = (T >= -2) & (uniform_filter1d(sound.astype(float), 5) >= 0.59) & sound
    if not ok.any():
        raise ValueError("silent")
    begin = T[np.flatnonzero(ok)[0]]
    # Use normalized lag correlation over the *following* cycles. Estimate the
    # first cycle through repetition over 18 ms, gated by band energy.
    length = 420
    lags = np.arange(59, 309, 3)
    at = np.flatnonzero((T >= begin - 2) & (T <= min(T[-1] - 35.0, begin + 360)))
    l = at * 24
    raw = sig(75, 3480)
    blocks = np.lib.stride_tricks.sliding_window_view(raw, length)
    y0 = blocks[l]
    # FFT correlation, plus lag-dependent energy normalization.
    p = np.lib.stride_tricks.sliding_window_view(raw, length + 312)[l]
    fg = np.fft.rfft(p, 1024)
    cross = np.fft.irfft(fg * np.conj(np.fft.rfft(y0, 1024)), 1024)[:, lags]
    cum = np.c_[np.zeros(len(l)), np.cumsum(p * p, axis=1)]
    corr = cross / np.sqrt(cum[:, length, None] * (cum[:, lags + length] - cum[:, lags]) + 1e-8)
    per = corr.max(1)
    stable = uniform_filter1d(per, 7)
    voiced = (stable > 0.70) & (v[at] > ref - 22.0) & (db(low, 211)[at] > ref - 20.0) & (T[at] >= begin)
    likely = voiced & (uniform_filter1d(voiced.astype(float), 9, origin=-4) > 0.60)
    reliable = (stable > 0.615) & (v[at] > ref - 24.0) & (T[at] >= begin)
    if len(at) >= 36:
        sustain = np.convolve(reliable.astype(float), np.ones(35) / 35.0, mode="full")[
            34 : 34 + len(at)
        ]
        following = np.convolve((stable > 0.72).astype(float), np.ones(32) / 32.0, mode="full")[
            31 : 31 + len(at)
        ]
        good = likely & (sustain > 0.77) & (following > 0.61)
        if good.any():
            likely = good
    if not likely.any():
        likely = (stable > 0.58) & (v[at] > ref - 20.0) & (T[at] >= begin)
    if not likely.any():
        return None
    i = np.flatnonzero(likely)[0]
    # Window energy starts to reveal the future vowel early. Refine against the low-band rise.
    tt = T[at[i]]
    idx = (T >= tt - 1) & (T <= tt + 17) & (v >= ref - 15.0)
    onset = T[np.flatnonzero(idx)[0]] if idx.any() else tt
    wavelet = (T >= begin) & (T < onset - 1.0)
    gap = max(0.0, onset - begin)

    def count(q):
        return int((wavelet & q).sum())

    noise = count((high > ref - 43.0) | (b > ref - 30.0))
    # Frication vs aspiration: estimate time after the steepest sibilant
    # decay while the overall aperiodic sound remains audible.
    zone = (T >= begin - 2) & (T < max(onset - 3, begin + 3))
    peak = float(np.max(h[zone]))
    intense = np.flatnonzero(zone & (h >= max(peak - 12.0, ref - 37.0)))
    cut = T[intense[-1]] if len(intense) else begin
    quiet = max(0.0, onset - cut)

    def avg(z):
        return (
            round(float(10.0 * np.log10(np.mean(10.0 ** (0.1 * (z[wavelet] - ref))) + 1.0e-10)), 2)
            if wavelet.any()
            else -80.0
        )

    return dict(
        release=float(begin),
        voice=float(onset),
        lag=float(gap),
        supported=noise,
        high=round(peak - ref, 1),
        h=avg(h),
        m=avg(m),
        lo=avg(v),
        air=float(quiet),
        power=avg(b),
        strong=float(early),
    )


def condition92(phone, traits, coda):
    place = "k" if phone == "q" else "ts" if phone in ("tɕ", "tʂ") else phone
    stop = float(coda in ("p", "k", "t", "ʔ"))
    nasal = float(coda in ("m", "n", "ŋ", "ng"))
    return np.asarray(
        [float(place == x) for x in ("p", "t", "k", "ts")] + list(traits) + [stop, nasal], dtype="f"
    )


def initial92(r):
    return "".join(q["c"] + q["mods"] for q in r["plan"]["parts"][: r["plan"]["first"]])


def type92(r):
    a = initial92(r)
    m = re.fullmatch("(tɕ|tʂ|ts|p|t|k|q)(ʰ?)[ˤʷ]?[wjɣɥ]?", a)
    if m:
        return m.group(1), bool(m.group(2))
    return None


def schedule92(bank, r, raw, policy=1.0):
    phone, asp = type92(r)
    head = key(r)[1][0]
    code0 = condition92(phone, VS[head], r["coda"])
    item = bank.timing(torch.tensor(code0[None]))[0, int(asp)].cpu().numpy()
    lag, air, power, delta = map(float, item)
    # KT has longer enunciation of both frication and aspiration than in running speech.
    # Preserve phonological class while allowing some of the carrier's timing variation.
    if len(phone) > 1:
        want = lag * 0.596 + (6.0 if phone != "ts" else 0.0)
        lo, hi = (90.0, 141.0) if asp else (45.0, 76.0)
    elif asp:
        want = lag * 0.612
        lo, hi = 65.0, 109.0
    else:
        want = lag * (0.84 if phone in ("t", "p") else 1.04)
        lo, hi = (6.0, 21.0) if phone in ("p", "t") else (14.0, 33.0)
    suggestion = float(np.clip(0.84 * want + 0.16 * raw["lag"], lo, hi))
    if lo <= raw["lag"] <= hi and len(phone) == 1:
        suggestion = raw["lag"]
    n = raw["lag"] + policy * (suggestion - raw["lag"])
    return max(5.0, n), air, power, delta


def schedule93(bank, r, raw, policy=1.0):
    phone, asp = type92(r)
    head = key(r)[1][0]
    code0 = condition92(phone, VS[head], r["coda"])
    item = bank.timing(torch.tensor(code0[None]))[0, int(asp)].cpu().numpy()
    lag, air, power, delta = map(float, item)
    # KT has longer enunciation of both frication and aspiration than in running speech.
    # Preserve phonological class while allowing some of the carrier's timing variation.
    if len(phone) > 1:
        want = lag * 0.545 + (6.0 if phone != "ts" else 0.0)
        lo, hi = (86.0, 125.0) if asp else (39.0, 63.0)
    elif asp:
        want = lag * 0.612
        lo, hi = 57.0, 112.0
    else:
        want = lag * (0.66 if phone in ("t", "p") else 0.87)
        lo, hi = (6.0, 15.0) if phone in ("p", "t") else (12.0, 24.0)
    suggestion = float(np.clip(0.93 * want + 0.07 * raw["lag"], lo, hi))
    if lo <= raw["lag"] <= hi and len(phone) == 1:
        suggestion = raw["lag"]
    n = raw["lag"] + policy * (suggestion - raw["lag"])
    return max(5.0, n), air, power, delta


def frame93(bank, r, y, span):
    c, asp = type92(r)
    p = analyze92(y)
    if p is None or p["lag"] > 255:
        raise ValueError("uncertain onset")
    edge = round(span[0] * 1000) - 5
    if p["voice"] > edge and p["voice"] - edge > 36 and asp:
        return y, span
    end = max(int(p["release"]) + 2, min(int(p["voice"]), edge))
    p.update(voice=end, lag=int(end - p["release"]))
    D, air, db, tilt = schedule93(bank, r, p)
    old = int(p["lag"] * 24)
    new = round(D * 24)
    frac = len(c) > 1
    if not asp and new >= old:
        return y, span
    if frac and asp and old >= 88 * 24 and old <= 139 * 24:
        new = old
    if (not frac and not asp and old < 6 * 24) or abs(old - new) < 48 and not (frac and asp):
        return y, span
    first = int(p["release"] * 24)
    a = int(p["voice"] * 24)
    # Delay or advance the release only. For long aspiration, add leading room without
    # changing the analysis interval relative to the original vowel.
    lead = max(0, new + 24 * 13 - a)
    if lead:
        y = np.pad(y, (lead, 0))
        span = [z + lead / 24000.0 for z in span]
        first += lead
        a += lead
    b = a - new
    x = y.copy()
    # Crossfade at the same physical sampling rate. This avoids transposing the release.
    if new == old:
        pass
    elif new < old:
        t = np.arange(len(y))
        pos = t - b
        pivot = int(new * (0.75 if frac else 0.55))
        radius = int(min(max(23, new * 0.185), 178, pivot * 0.84, (new - pivot) * 0.79))
        alpha = step(pos, pivot - radius, pivot + radius)
        stretch = np.interp(t + (first - b), t, y, left=0.0, right=0.0)
        x = stretch * np.sqrt(1.0 - alpha) + y * np.sqrt(alpha)
    else:
        # Extend the naturally generated noise with a shaped local aperiodic component.
        # Reuse the release at its original rate. Stop before the first voiced cycle.
        t = np.arange(len(y))
        moved = np.interp(t + (first - b), t, y, left=0.0, right=0.0)
        onset = b + round(old * (0.68 if frac else 0.48))
        fin = a - min(240, max(78, round(old * 0.20)))
        mix = step(t, onset - 90, min(onset + 150, fin)) * (
            1.0 - step(t, fin - 64, min(a - 2, fin + 64))
        )
        use = step(t, fin - 96, min(a - 2, fin + 48))
        x = moved * np.sqrt(1.0 - use) + y * np.sqrt(use)
        if frac:
            atom = y[first + round(old * 0.12) : first + round(old * 0.80)]
            if len(atom) > 28:
                # Noise only. Mirroring retains the actual place of frication.
                k = (np.arange(new) - round(0.12 * old)) % (2 * len(atom))
                clouds = atom[np.minimum(k, 2 * len(atom) - k - 1)]
                x[b:a] = x[b:a] * (1.0 - mix[b:a]) + clouds * mix[b:a]
        else:
            goal = 10.0 ** (np.clip(db - 4.0, -20.0, -10.0) / 20.0)
            x[b:a] = x[b:a] * (1.0 - mix[b:a]) + air92(r, y, a, new) * goal * mix[b:a]
    if frac and asp:
        # A mild non-sibilant taper separates the aspirated portion from oral frication.
        l = min(new * 0.48, max(464.0, air * 24 * 0.55))
        pos = np.arange(new) - new
        alpha = step(pos, -l - 170.0, -l + 145.0) * (1.0 - step(pos, -148.0, -5.0))
        hiss = air92(r, y, a, new) * 10.0 ** (np.clip(db - 6.0, -23.0, -12.0) / 20.0)
        x[b:a] = x[b:a] * (1.0 - 0.70 * alpha) + hiss * 0.71 * alpha
    x[:a] *= step(np.arange(a), b - 148.0, b - 12.0)
    x[:a] = np.clip(x[:a], -0.802, 0.802)
    if not np.array_equal(x[a:], y[a:]):
        raise ValueError("voiced data changed")
    return x, span


@torch.inference_mode()
def make93(bank, r):
    y, s, route = make90(bank, r)
    if type92(r) is None:
        return y, s, route
    y, s = frame93(bank, r, y, s)
    return y, s, "controlled-release"


def aff96(bank, r, y, s, extension=0.0):
    c, asp = type92(r)
    p = analyze92(y)
    if p is None:
        return y, s
    release = int(p["release"])
    voice = int(min(p["voice"], round(s[0] * 1000) - 3))
    if voice - release < 34 or voice - release > 173:
        return y, s
    D, air, db, tilt = schedule92(bank, r, p)
    # Glottal friction fills the *end* of the onset. Slow, variable word-final
    # voicing can bias the acoustic estimate; never follow it past our prescribed vowel.
    old = (voice - release) * 24
    air = int(24 * np.clip(0.61 * air + 0.096 * D + extension, 39.0 + extension, 62.0 + extension))
    oral = int(24 * np.clip(0.52 * D + 0.17 * (voice - release) - 6.0, 52.0, 84.0))
    new = oral + air
    lead = max(0, new + 24 * 21 - 24 * voice)
    if lead:
        s = [z + lead / 24000.0 for z in s]
        y = np.pad(y, (lead, 0))
    a = voice * 24 + lead
    f = a - old
    b = a - new
    x = y.copy()
    # Use a contiguous copy of the network's own original release and frication.
    # Short, nonvoiced coverage is continued by a decorrelated overlap below.
    j = np.arange(a) - b
    n = np.arange(new)
    u = f + j
    change = step(j, min(0.54 * old, 0.69 * oral), min(0.80 * old, 0.98 * oral))
    v1 = np.interp(u, np.arange(a), y[:a], left=0.0, right=0.0)
    # Take a nearby slice of the same unvoiced interval, at original sample rate.
    v2 = y[np.clip(f + j - max(124, oral - round(old * 0.70)), 0, a - 1)]
    src = (v1 * np.sqrt(1.0 - change) + v2 * np.sqrt(change)) if old < oral * 1.12 else v1
    src *= step(j, -173.0, -14.0)
    wind = air92(r, y, a, new)
    wind *= 10.0 ** (np.clip(db - 3.0, -17.0, -10.0) / 20.0)
    # Approximate a gently increasing glottal leak before the periodic onset.
    h = step(n, oral - 222.0, oral + 170.0)
    ramp = 0.67 + 0.33 * step(n, oral - 155.0, new - 120.0)
    reset = step(n, new - 120.0, new - 6.0)
    x[:b] = src[:b]
    u = src[b:] * (1.0 - 0.971 * h) + ramp * wind * h
    x[b:a] = u * (1.0 - reset) + y[b:a] * reset
    x[:a] = np.clip(x[:a], -0.797, 0.797)
    return x, s


@torch.inference_mode()
def make96(bank, r):
    if (t := type92(r)) is None or not t[1] or len(t[0]) == 1:
        return make93(bank, r)
    y, s, _ = make90(bank, r)
    y, s = aff96(bank, r, y, s)
    return y, s, "two-phase-affricate"


def cond98(phone, asp, v, coda, gender, rounded):
    place = ["p", "t", "k", "ts", "tɕ", "tʂ"]
    p = "k" if phone == "q" else phone
    return np.array(
        [int(k == p) for k in place]
        + [float(asp), float(gender == "female"), float(len(p) > 1)]
        + list(VS[v])
        + [float(coda in ("p", "k", "t", "ʔ")), float(coda in ("n", "m", "ŋ")), float(rounded)],
        dtype="f",
    )


class Bank102(Bank92):
    def __init__(self, g):
        super().__init__(g)
        self.native = style37(g).to(self.net.device)


def plain102(r):
    t = type92(r)
    return bool(t and len(t[0]) == 1 and not t[1])


def native102(r):
    t = tokenize(r)
    ini = t["ini"]
    if "ʰ" in ini or ini[:1] not in "ptk":
        raise ValueError((ini, r["ipa"]))
    # For the onset only. Keep the place of oral occlusion. Use a simple vowel
    # when there are unsupported glides or a compound nucleus.
    main = t["body"]
    head = main[0]
    if head in "ɨɯɤɘ":
        head = "ə"
    if head in "ɛæ":
        head = "e"
    if head in "ɔ":
        head = "o"
    if head in "ɑ":
        head = "a"
    if head in "ʊ":
        head = "u"
    if ini.endswith("ɣ"):
        ini = ini[:-1]
    ph = ini + head + "→."
    if "ˈ" in ph or "ʰ" in ph:
        raise ValueError("wrong cue")
    return ph


class Spectra101(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(240))
        self.register_buffer("clock", (torch.arange(180) * 60.0 - 6528.0) / 24.0)
        self.register_buffer("freq", torch.fft.rfftfreq(240, 1.0 / 24000.0))
        self.register_buffer("bound", torch.linspace(0.0, 1.0, 121))

    def pack(self, w):
        return torch.stft(
            w, n_fft=240, hop_length=60, window=self.window, return_complex=True, pad_mode="constant"
        )

    def wave(self, z):
        return torch.istft(z, n_fft=240, hop_length=60, window=self.window, length=10740)

    def trace(self, code, ms):
        t = self.clock[None, :].expand(len(ms), -1)
        p = t + ms[:, None]
        dt = p / ms[:, None].clip(7.0, 265.0)
        return torch.stack(
            [
                p.clip(-9.0, 220.0) / 100.0,
                t.clip(-256.0, 60.0) / 100.0,
                (p / 16.0).tanh(),
                (t / 13.0).tanh(),
                (-0.5 * (p / 5.5) ** 2).exp(),
                (-0.5 * (t / 10.0) ** 2).exp(),
                dt.clip(-0.3, 1.3),
                (-0.5 * ((dt - 0.81) / 0.21) ** 2).exp(),
            ],
            1,
        )

    def gate(self, ms, tail=31.0):
        t = (torch.arange(10740, device=ms.device)[None] - 6528.0) / 24.0
        p = t + ms[:, None]
        a = ((p + 8.0) / 8.0).clip(0.0, 1.0)
        b = ((tail - t) / max(tail + 2.0, 9.0)).clip(0.0, 1.0)
        return a * a * (3.0 - 2.0 * a) * b * b * (3.0 - 2.0 * b)


class Block101(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.norm = nn.GroupNorm(8, d)
        self.lin = nn.Conv1d(d, 2 * d, 3, padding=k, dilation=k)
        self.mix = nn.Conv1d(d, d, 1)
        self.cond = nn.Conv1d(23, 2 * d, 1)

    def forward(self, x, c):
        u, v = (self.lin(F.silu(self.norm(x))) + self.cond(c)).chunk(2, 1)
        return x + 0.52 * self.mix(torch.tanh(u) * v.sigmoid())


class Restore101(Spectra101):
    def __init__(self, d=112):
        super().__init__()
        self.pre = nn.Conv1d(121 * 2 + 23, d, 1)
        self.blocks = nn.ModuleList(Block101(d, i) for i in (1, 2, 5, 11, 6, 3, 1))
        self.project = nn.Sequential(
            nn.GroupNorm(8, d), nn.SiLU(), nn.Conv1d(d, d, 1), nn.SiLU(), nn.Conv1d(d, 363, 1)
        )
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)
        self.register_buffer("roll", ((9490.0 - self.freq) / 1800.0).clip(0.0, 1.0)[None, :, None])

    def forward(self, y, code, ms, noise, power=1.0, tail=31.0):
        raw = self.pack(y)
        a = raw.abs()
        db = (a + 0.00043).log()
        vel = F.pad(db[:, :, 2:] - db[:, :, :-2], (1, 1))
        cond = torch.cat([self.trace(code, ms), code[:, :, None].expand(-1, -1, db.shape[-1])], 1)
        x = self.pre(torch.cat([(db + 3.0) * 0.41, vel.tanh(), cond], 1))
        for blk in self.blocks:
            x = blk(x, cond)
        gain, phase, air = self.project(x).chunk(3, 1)
        g = (1.67 * gain.tanh()).exp()
        rot = 0.54 * phase.tanh()
        u = raw * torch.complex(rot.cos(), rot.sin()) * g
        base = F.avg_pool2d(a[:, None], (7, 5), stride=1, padding=(3, 2))[:, 0]
        pres = (self.pack(noise) / 9.49) * (0.89 * air.tanh()) * (base + 0.0008)
        z = self.wave((u + pres - raw) * self.roll)
        return y + z * self.gate(ms, tail) * power


class Bank103(Bank102):
    def __init__(self, g):
        super().__init__(g)
        f = PACK103 / "model.safetensors"
        meta = json.loads((PACK103 / "done.json").read_bytes())
        if not meta["step"] or sha(f.read_bytes()) != meta["checksum"]:
            raise ValueError("release repair integrity")
        self.repair = Restore101()
        self.repair.load_state_dict(load_file(str(f)))
        self.repair.eval().requires_grad_(False)


def pulse103(alt, d, ph, n):
    # At low-level, weak releases, a first low-band rise can come before the oral
    # opening. Locate the spectral transient, not the low-energy lead.
    src = sosfiltfilt(
        butter(3, [900.0 if ph == "p" else 1270.0, 7900.0], btype="bandpass", fs=24000, output="sos"),
        alt,
    )
    v = round(d["voice"] * 24)
    a = round(d["release"] * 24)
    e = uniform_filter1d(src * src, 44)
    db = 10 * np.log10(e.clip(1.0e-13))
    rise = db - np.roll(db, 74)
    lo = max(80, a - 48)
    hi = min(v + 873, len(src) - n - 3)
    valid = np.arange(lo, hi)
    rank = (
        0.53 * rise[valid].clip(-16.0, 33.0)
        + 0.47 * db[valid]
        + np.maximum(-9.0, -(valid - a) * 0.0052)
    )
    peak = valid[int(np.argmax(rank))]
    beg = peak - 22
    raw = src[beg : beg + n]
    # Short, compact burst with a steep natural decay and an opening transition.
    envelope = step(np.arange(n), 0.0, 20.0) * (1.0 - step(np.arange(n), 0.53 * n, n - 1.0))
    wave = raw * envelope
    return wave / np.sqrt(uniform_filter1d(wave * wave, 47).max() + 1.0e-18)


def clip101(y, ix):
    import numpy as np

    addr = np.arange(-6528, 4212) + ix
    cut = addr.clip(0, len(y) - 1)
    wave = np.where((addr >= 0) & (addr < len(y)), y[cut], 0.0)
    ratio = 0.142 / np.sqrt(np.mean(wave[6528:8990] ** 2)).clip(0.002)
    return wave * ratio, ratio, addr


def restore103(bank, r, x, ix, delay, amount, tail):
    ph, h = type92(r)
    ini, v = key(r)
    code0 = cond98(ph, h, v[0], r["coda"], r["voice"], "ʷ" in ini or "w" in ini)
    raw, gain, ids = clip101(x, ix)
    rng = np.random.default_rng(code(r) + 325103)
    cast = lambda t: torch.as_tensor(t, dtype=torch.float)[None]
    z = (
        bank.repair(
            cast(raw), cast(code0), cast(delay), cast(rng.normal(size=raw.shape)), amount, tail
        )[0]
        .numpy()
        .astype(float)
    )
    use = (ids >= ix - int(delay * 24) - 6) & (ids >= 0) & (ids < min(len(x), ix + round(tail * 24)))
    y = x.copy()
    y[ids[use]] = np.clip(z[use] / gain, -0.815, 0.815)
    return y


def prepare104(bank, r):
    # Native syllable with the requested onset and the first vocoid, plus the
    # second vocoid except when the token is not part of this inventory.
    t = tokenize(r)
    ph = native102(r)
    if len(t["body"]) > 1 and t["body"][1] in "iu":
        ph = ph[:-2] + "→" + t["body"][1] + "."
    if ph.startswith("tu"):
        ph = "to→."
    if ph.startswith("ki") and len(t["body"]) == 1:
        ph = "ki→."
    v = bank.native
    z = sequence(bank.net, labels(bank.net, ph), v)
    duration = z[-1].round().clip(1, 24).cpu().numpy().astype(int)
    ac, f, n = timed(bank.net, z, v, duration)
    f = f[0].cpu().numpy().astype(float)
    n = n[0].cpu().numpy().astype(float)
    valid = (f > (93 if r["voice"] == "female" else 66)) & (n > np.max(n) - 4.83)
    earliest = np.flatnonzero(valid)
    if not len(earliest):
        raise ValueError(("voicing", r["ipa"]))
    lead = int(earliest[0])
    return ac, f, n, lead


def merge104(bank, r, blend=1.0, loud=0.92):
    ac, f, n, start = prepare104(bank, r)
    state = steady63(bank, r)
    origin = state[-2][0]
    pos = np.arange(len(state[1]))
    axis = start + (pos - origin) * 1.08
    a, _, p = interpolate(ac, f, n, axis)
    full = 1.0 - step(pos, origin + 1.8, origin + 8.4)

    def insert(mod, args):
        raw, freq, level, voice = args
        assert len(pos) == freq.shape[1]
        face = torch.as_tensor(full, device=raw.device, dtype=raw.dtype)[None]
        strength = 0.5 * (face[:, ::2] + face[:, 1::2]) * blend
        out = raw + (a - raw) * strength[:, None]
        pressure = torch.as_tensor(p, dtype=raw.dtype, device=raw.device)[None]
        use = level + loud * face * (pressure - level)
        # Keep the target lexical F0, but stop the early voicing before the oral release.
        silent = torch.as_tensor(
            step(pos, origin - 2.4, origin - 0.2), device=raw.device, dtype=raw.dtype
        )[None]
        return out, freq * silent, use, voice

    hook = bank.net.decoder.register_forward_pre_hook(insert)
    try:
        y, s, _ = make90(bank, r)
    finally:
        hook.remove()
    return y, s


def seal104(bank, r, y, s):
    q = analyze92(y)
    if not q or q["voice"] > s[0] * 1000.0 + 49.0:
        return y, s
    ph = type92(r)[0]
    goal = dict(p=7.0, t=8.0, k=12.0, q=14.0)[ph]
    a = round(q["voice"] * 24)
    src = sosfiltfilt(butter(3, 1350.0, fs=24000, output="sos"), y)
    # Locate mouth opening using energy above the first harmonic. Low-frequency
    # closure vibration alone does not qualify as an oral release.
    m = sosfiltfilt(butter(3, [540.0, 3900.0], btype="bandpass", fs=24000, output="sos"), y)
    e = uniform_filter1d(m * m, 64)
    lo = uniform_filter1d(src * src, 88)
    ref = np.sqrt(np.percentile(uniform_filter1d(y[a : a + 2600] ** 2, 182), 72).clip(1.0e-9))
    good = (lo > ref * ref * 0.156) & (e > ref * ref * 0.007)
    j = np.flatnonzero(good[a - 60 : a + 740])
    if len(j):
        a += max(-36, int(j[0]) - 60)
    ix = np.arange(len(y)) - a
    n = round(24 * goal)
    # Preserve an existing transient when it is close. Otherwise compact the
    # initial transient at its original speed and smooth the short closing region.
    s0 = round(q["release"] * 24)
    if s0 >= a - n - 75 and s0 < a - 73:
        x = y * step(ix, s0 - a - 30.0, s0 - a + 18.0)
    else:
        b = pulse103(y, q, ph, n)
        b *= ref * 10.0 ** (dict(p=-23.0, t=-15.0, k=-14.0, q=-14.5)[ph] / 20.0)
        x = y * step(ix, -39.0, 41.0)
        x[a - n : a] += b
    x = restore103(bank, r, x, a, goal, 0.55, 25.0)
    return x, s


@torch.inference_mode()
def make104(bank, r):
    if not plain102(r):
        return make96(bank, r)
    y, s = merge104(bank, r)
    z, s = seal104(bank, r, y, s)
    return z, s, "native-transition"


class Unit106(nn.Module):
    def __init__(self, width, k):
        super().__init__()
        self.pre = nn.GroupNorm(8, width)
        self.net = nn.Sequential(
            nn.Conv1d(width, width * 2, 3, padding=k, dilation=k),
            nn.GLU(dim=1),
            nn.Conv1d(width, width, 1),
        )
        self.add = nn.Linear(width, 2 * width)

    def forward(self, x, u):
        a, b = self.add(u)[:, :, None].chunk(2, 1)
        return x + 0.62 * self.net(self.pre(x) * (1.0 + 0.34 * a) + 0.34 * b)


class Reed106(nn.Module):
    # 240 frames of 36 samples. Local time -270..90 ms, 24 kHz.
    def __init__(self, width=112):
        super().__init__()
        self.register_buffer("clock", (torch.arange(241) - 180.0) * 1.5)
        self.register_buffer("points", (torch.arange(8640) - 6480.0) / 24.0)
        self.register_buffer("w", torch.hann_window(192))
        self.register_buffer("freq", torch.fft.rfftfreq(192, 1.0 / 24000))
        self.speaker = nn.Sequential(nn.Linear(15 + 48 + 1, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Conv1d(22, width, 1)
        self.layers = nn.ModuleList(Unit106(width, k) for k in [1, 2, 4, 8, 15, 6, 2, 1])
        self.out = nn.Sequential(
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1),
            nn.SiLU(),
            nn.Conv1d(width, 97 * 2 + 2, 1),
        )
        nn.init.normal_(self.out[-1].weight, std=0.012)
        nn.init.zeros_(self.out[-1].bias)

    def stft(self, y):
        return torch.stft(
            y, 192, hop_length=36, window=self.w, return_complex=True, pad_mode="constant"
        )

    def unstft(self, x):
        return torch.istft(x, 192, hop_length=36, window=self.w, length=8640)

    def anchor(self, y):
        z = self.stft(y)
        # Read only voiced energy at 13.5 to 84 milliseconds; never copy recording phases.
        m = z[:, 1:, 189:237].abs().square().mean(2).reshape(len(y), 48, 2).mean(-1)
        return 0.5 * torch.log(m + 2.0e-6)

    def parameters106(self, code, lag, prior, z):
        t = self.clock[None, :].expand(len(code), -1)
        p = t + lag[:, None]
        r = p / lag[:, None].clip(4.0, 225.0)
        cond = torch.cat([code, (prior + 3.3) * 0.41, (lag[:, None] - 55.0) / 86.0], 1)
        h = self.speaker(cond)
        local = torch.stack(
            [
                t / 110.0,
                p / 90.0,
                (p / 2.0).tanh(),
                (p / 8.0).tanh(),
                (t / 3.0).tanh(),
                (t / 13.0).tanh(),
                r.clip(-0.3, 1.3),
                torch.exp(-0.5 * ((p - 2.1) / 2.4) ** 2),
                torch.exp(-0.5 * ((p - 3.0) / 7.0) ** 2),
                torch.exp(-0.5 * (t / 8.0) ** 2),
                torch.exp(-0.5 * ((t + 9.0) / 19.0) ** 2),
                r.sin(),
                r.clip(0.0, 1.0).square(),
                (-p.clip(0.0, 68.0) / 23.0).exp(),
            ],
            1,
        )
        x = self.input(torch.cat([local, z], 1)) + h[:, :, None]
        for d in self.layers:
            x = d(x, h)
        q = self.out(x)
        return q[:, :97], q[:, 97:194], q[:, 194:]

    def forward(self, body, code, lag, noise, z, power=1.0, spread=1.0):
        prior = self.anchor(body)
        shape, tilt, pressure = self.parameters106(code, lag, prior, z)
        n = self.stft(noise) / 8.48528
        # The release has structure finer than one frame. The impulse is a unit
        # source filtered by this syllable's time-varying transfer function.
        t = self.points[None, :]
        q = t + lag[:, None]
        strike = torch.exp(-0.5 * ((q - 1.8) / 0.071) ** 2) - 0.54 * torch.exp(
            -0.5 * ((q - 2.0) / 0.125) ** 2
        )
        impulse = self.stft(strike)
        low = ((self.freq - 95.0) / 225.0).clip(0.0, 1.0)
        top = ((9650.0 - self.freq) / 1840.0).clip(0.0, 1.0)
        gain = (-3.36 + 3.71 * torch.tanh(shape * 0.52)).exp()
        jitter = pressure[:, :1].tanh()
        drive = (n + 0.97 * impulse * jitter) * gain * (low * top)[None, :, None]
        pressure = self.unstft(drive)

        def clip(u):
            v = u.clip(0.0, 1.0)
            return v * v * (3.0 - 2.0 * v)

        early = clip((q + 1.1) / 1.82)
        fade = 1.0 - clip((t + 1.36) / 6.45)
        air = pressure * early * fade
        # Only a short spectral correction applies once the nucleus starts.
        # The nucleus has its own excitation, F0 and timing throughout.
        coloured = self.unstft(self.stft(body) * ((0.55 * torch.tanh(tilt)).exp() - 1.0))
        join = clip((t + 2.0) / 3.7)
        voice = body + spread * coloured * (1.0 - clip((t - 2.0) / 27.0))
        return voice * join + power * air


class Bank106(Bank103):
    def __init__(self, g):
        super().__init__(g)
        f = PACK106 / "model.safetensors"
        meta = json.loads((PACK106 / "done.json").read_bytes())
        if sha(f.read_bytes()) != meta["checksum"] or not meta["step"]:
            raise ValueError("onset network integrity")
        self.reed = Reed106()
        self.reed.load_state_dict(load_file(str(f)))
        self.reed.eval().requires_grad_(False)


def neural106(bank, r, y, s, where, lag, power=1.0, spread=1.0):
    ph, h = type92(r)
    ini, v = key(r)
    desc = cond98(ph, h, v[0], r["coda"], r["voice"], "ʷ" in ini or "w" in ini)
    ids = where + np.arange(-6480, 2160)
    clip = np.where((ids >= where - 36) & (ids < len(y)), y[ids.clip(0, len(y) - 1)], 0.0)
    level = 0.142 / np.sqrt(np.mean(clip[6480:] ** 2)).clip(0.002)
    rnd = np.random.default_rng(code(r) + 346106)
    cast = lambda n: torch.as_tensor(n, dtype=torch.float)[None]
    out = bank.reed(
        cast(clip * level),
        cast(desc),
        cast(float(lag)),
        cast(rnd.standard_normal(8640)),
        cast(rnd.standard_normal((8, 241))),
        power,
        spread,
    )[0]
    data = out.numpy().astype(float) / level
    # A mathematically compact window guarantees silence before the planned release.
    t = np.arange(len(y))
    u = t - where
    wet = np.interp(t, ids, data, left=0.0, right=0.0)
    mix = 1.0 - step(u, 614.0, 716.0)
    x = y + mix * (wet - y)
    x[u < -(lag + 1.1) * 24] = 0.0
    x[u < 716] = np.clip(x[u < 716], -0.813, 0.813)
    return x, s


def position106(r, y, s):
    # Anchor to periodic movement, protecting against closure energy alone.
    q = analyze92(y)
    if q is None or q["voice"] > s[0] * 1000.0 + 45:
        return None
    v = round(q["voice"] * 24)
    base = sosfiltfilt(butter(3, 1540.0, fs=24000, output="sos"), y)
    mid = sosfiltfilt(butter(2, [540.0, 3460.0], btype="bandpass", fs=24000, output="sos"), y)
    le = uniform_filter1d(base**2, 89)
    me = uniform_filter1d(mid**2, 93)
    norm = np.percentile(uniform_filter1d(y[v : v + 2400] ** 2, 181), 77).clip(1.0e-9)
    voiced = (le >= 0.155 * norm) & (me >= 0.009 * norm)
    ok = np.flatnonzero(voiced[v - 58 : v + 624])
    if len(ok):
        v += int(ok[0]) - 58
    if v < 360 or v + 2160 >= len(y):
        return None
    return v


def merge107(bank, r, blend=1.0, loud=0.85):
    ac, f, n, start = prepare104(bank, r)
    state = steady63(bank, r)
    origin = state[-2][0]
    pos = np.arange(len(state[1]))
    axis = start + (pos - origin) * 1.05 + 0.18
    a, _, p = interpolate(ac, f, n, axis)
    m = type92(r)[0]
    lead, tail = {"t": (0.28, 4.3), "k": (0.74, 5.6), "q": (0.54, 5.1), "p": (1.8, 8.4)}[m]
    full = 1.0 - step(pos, origin + lead, origin + tail)

    def insert(mod, args):
        raw, freq, level, voice = args
        assert len(pos) == freq.shape[1]
        face = torch.as_tensor(full, device=raw.device, dtype=raw.dtype)[None]
        strength = 0.5 * (face[:, ::2] + face[:, 1::2]) * blend
        out = raw + (a - raw) * strength[:, None]
        pressure = torch.as_tensor(p, dtype=raw.dtype, device=raw.device)[None]
        use = level + loud * face * (pressure - level)
        # Keep the target lexical F0, but stop the early voicing before the oral release.
        silent = torch.as_tensor(
            step(pos, origin - 2.4, origin - 0.2), device=raw.device, dtype=raw.dtype
        )[None]
        return out, freq * silent, use, voice

    hook = bank.net.decoder.register_forward_pre_hook(insert)
    try:
        y, s, _ = make90(bank, r)
    finally:
        hook.remove()
    return y, s


def pressure107(bank, r, y, s, v):
    c = type92(r)[0]
    delay = dict(t=10.0, k=16.0, q=17.0)[c]
    x, s = neural106(bank, r, y, s, v, delay, 1.12, 0.78)
    n = round(24 * delay)
    ref = np.sqrt(np.percentile(uniform_filter1d(y[v : v + 2700] ** 2, 171), 80).clip(1.0e-9))
    burst = pulse103(y, analyze92(y), c, n)
    # The compact burst is dominated by the place of articulation.
    # Disable low-band closure voicing. Preserve high-frequency coronal energy.
    freq = 2680.0 if c == "t" else 1170.0 if c == "k" else 880.0
    band = sosfiltfilt(butter(3, [freq, 8240.0], btype="bandpass", fs=24000, output="sos"), burst)
    ramp = step(np.arange(n), 0.0, 23.0) * (1.0 - step(np.arange(n), 0.36 * n, n - 11.0))
    part = band * ramp
    power = 10.0 ** (dict(t=-11.0, k=-10.0, q=-11.0)[c] / 20.0)
    part *= ref * power / np.sqrt(uniform_filter1d(part * part, 61).max().clip(1.0e-10))
    ix = np.arange(len(y)) - v
    low = sosfiltfilt(butter(3, 970.0, fs=24000, output="sos"), x)
    x -= (0.95 * low) * (1.0 - step(ix, -68.0, 6.0)) * step(ix, -n - 27.0, -n + 8.0)
    x[v - n : v] = np.clip(x[v - n : v] + part, -0.809, 0.809)
    z = restore103(bank, r, x, v, delay, 0.31, 21.0)
    return z, s


@torch.inference_mode()
def make107(bank, r):
    if not plain102(r):
        return make96(bank, r)
    if type92(r)[0] == "p":
        return make104(bank, r)
    y, s = merge107(bank, r)
    v = position106(r, y, s)
    if v is None or v < 500:
        return make104(bank, r)
    z, s = pressure107(bank, r, y, s, v)
    return z, s, "place-compact"


def aspire108(bank, r, y, s, weight=0.72, air=0.29):
    c, h = type92(r)
    if not h:
        return y, s
    q = analyze92(y)
    if not q or q["lag"] < 48.0 or q["lag"] > 218.0 or q["voice"] * 1.0e-3 > s[0] + 0.046:
        return y, s
    v = int(q["voice"] * 24)
    # A Korean-style pitch cue or a universal F0 inflation would override lexical contrasts.
    # The delay model controls pressure only. Keep the same phonation and lexical contour.
    t = np.arange(len(y)) - v
    if len(c) == 1:
        lag = q["lag"]
        z, _ = neural106(bank, r, y, s, v, lag, 1.31, 0.0)
        amt = (
            weight
            * step(t, -24.0 * lag + 49.0, -24.0 * lag + 430.0)
            * (1.0 - step(t, -4.8 * 24.0, -0.6 * 24.0))
        )
        x = y + amt * (z - y)
        amount = 0.124
    else:
        x = y.copy()
        amount = air
    n = round(min(q["lag"] * (0.46 if len(c) > 1 else 0.61), 56.0) * 24.0)
    pressure = air92(r, y, v, n)
    a = np.arange(n)
    envelope = step(a, 0.0, 0.33 * n) * (1.0 - step(a, 0.82 * n, n - 1.0))
    x[v - n : v] += amount * pressure * envelope
    x[:v] = np.clip(x[:v], -0.804, 0.804)
    return x, s


@torch.inference_mode()
def make108(bank, r):
    y, s, route = make107(bank, r)
    if (t := type92(r)) and t[1]:
        y, s = aspire108(bank, r, y, s)
        return y, s, "following-wind"
    return y, s, route


def need110(r):
    u = type92(r)
    if not u or not u[1] or len(r["tone"]) >= 3:
        return False
    # Plain alveolar frication is followed by its own timed breath.
    # Palatal frication and true aspirated stops need more turbulent carryover.
    return len(u[0]) == 1 or u[0] == "tɕ"


@torch.inference_mode()
def make110(bank, r):
    guard(DEVICE)
    if need110(r):
        return make108(bank, r)
    return make107(bank, r)


class Bank116(Bank106):
    def __init__(self, g):
        super().__init__(g)

        def weights(net, p):
            f = p / "model.safetensors"
            data = json.loads((p / "done.json").read_bytes())
            if data["checksum"] != sha(f.read_bytes()) or not data["step"]:
                raise ValueError("central vowel integrity")
            net.load_state_dict(load_file(str(f)))
            return net.to(self.net.device).requires_grad_(False).eval()

        self.anchor = weights(Anchor91(), PACK91)
        self.middle = weights(Schwa86(), PACK86)
        self.phasekeys = candidates91(self)


def adjust116(bank, r, high=0.94, mid=0.87, reach=1.07):
    ac, f, n, src, ab = steady63(bank, r)
    cast = lambda x: torch.as_tensor(x, dtype=ac.dtype, device=ac.device)[None]
    if high91(r):
        led = (ab[0] - 0.13, ab[0] + reach * (ab[1] - ab[0]))
        g = cast(gates91(r, led, ac.shape[-1]))
        sex = torch.tensor([int(r["voice"] == "female")], device=ac.device)

        def change(mod, args):
            x, *tail = args
            return (x + high * bank.anchor(x, bank.phasekeys, sex, g), *tail)

        return bank.net.decoder.register_forward_pre_hook(change)
    if "ə" in r["ipa"]:
        u, w = condition86(r, ab, len(f))
        strength = mid * (
            0.61
            if any(q in r["ipa"] for q in ("iə", "jə", "wə", "uə", "əi", "əj", "əu", "əw"))
            else 1.0
        )

        def change(mod, args):
            x, *tail = args
            return (x + strength * bank.middle(x, cast(u), cast(w)), *tail)

        return bank.net.decoder.generator.register_forward_pre_hook(change)
    return None


@torch.inference_mode()
def make116(bank, r):
    if not high91(r) and "ə" not in r["ipa"]:
        return make110(bank, r)
    reg = adjust116(bank, r)
    try:
        y, s, k = make110(bank, r)
    finally:
        reg.remove()
    return y, s, "central-" + k


@torch.inference_mode()
def make124(bank, r):
    # Same optional extension for every aspirated affricate. Do not change plain stops.
    t = type92(r)
    if not t or not t[1] or len(t[0]) == 1:
        return make110(bank, r)
    guard(DEVICE)
    y, s, _ = make90(bank, r)
    y, s = aff96(bank, r, y, s, extension=12.0)
    if need110(r):
        y, s = aspire108(bank, r, y, s)
    return y, s, "extended-affricate"


SYNTH = {"R110": make110, "R116": make116, "R124": make124}
BANK = {"R110": Bank106, "R116": Bank116, "R124": Bank106}
