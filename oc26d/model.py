# ShokouP · SkTTS v0.7 · original contributions LicenseRef-MITNC-1.0
# See ../LICENSE, ../LICENSE-MIT.txt and SOURCES.md for separate rights and provenance.
"""OC23C whole-syllable acoustic model and registered OC26D correction."""

import math

import torch
from torch import nn
from torch.nn import functional as F

ONSET = (
    "",
    "b",
    "c",
    "d",
    "f",
    "g",
    "gw",
    "h",
    "j",
    "k",
    "kw",
    "l",
    "m",
    "n",
    "ng",
    "p",
    "s",
    "t",
    "w",
    "z",
)
NUC = ("a", "aa", "e", "eo", "i", "o", "oe", "u", "yu")
LAB = ("m", "n", "ng", "p", "t", "k")
ARMS = ("pair",)


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.head = nn.LayerNorm(c)
        self.conv = nn.Conv1d(c, 2 * c, 3, padding=d, dilation=d)
        self.out = nn.Sequential(nn.Linear(c, c), nn.Dropout(0.085))
        self.scale = nn.Parameter(torch.full((c,), 0.32))

    def forward(self, x):
        a, b = self.conv(self.head(x).transpose(1, 2)).transpose(1, 2).chunk(2, dim=-1)
        return x + self.scale * self.out(F.silu(a) * torch.sigmoid(b))


class RimeNet(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.emb = nn.ModuleList(
            [
                nn.Embedding(n, w)
                for n, w in [
                    (len(ONSET), 32),
                    (len(NUC), 24),
                    (6, 24),
                    (6, 16),
                    (2, 8),
                    (3, 8),
                    (len(NUC) * 6, 20),
                ]
            ]
        )
        self.prefix = nn.Sequential(
            nn.Linear(56, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.centre = nn.Sequential(
            nn.Linear(88, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.prosody = nn.Linear(16, width)
        self.duration = nn.Sequential(
            nn.Linear(132, 128),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )
        self.pos = nn.Parameter(torch.randn(96, width) * 0.055)
        grid = torch.arange(96) + 0.5
        pos = torch.stack(
            [
                q(grid * (math.pi * j / 96.0))
                for j in range(1, 13)
                for q in (torch.cos, torch.sin)
            ],
            -1,
        )
        self.clock = nn.Linear(24, width)
        self.register_buffer("coords", pos)
        self.register_buffer("left", torch.sigmoid((34.0 - grid) / 6.5)[:, None])
        self.register_buffer("right", torch.sigmoid((grid - 16.0) / 4.0)[:, None])
        self.register_buffer("base", torch.tensor([[8.0, 30.0, 17.0, 7.0]]))
        self.body = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 8, 4, 2, 1)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 105))
        self.register_buffer(
            "means", torch.tensor([-5.3] * 100 + [-18.0, -10.0, -4.0, 0.0, 0.5])
        )
        self.register_buffer(
            "scales", torch.tensor([2.65] * 100 + [18.0, 14.0, 10.0, 0.29, 0.5])
        )

    def forward(self, x):
        onset, vowel, end, tone = x.T
        lab = [onset, vowel, end, tone, end // 3, end % 3, vowel * 6 + end]
        features = [e(y) for e, y in zip(self.emb, lab)]
        a, v, c, t, m, p, w = features
        start = self.prefix(torch.cat((a, v), dim=1))
        rhyme = self.centre(torch.cat((v, c, m, p, w, t[:, :4]), dim=1))
        melody = self.prosody(t)
        h = (
            self.pos[None]
            + self.clock(self.coords)[None]
            + self.left * start[:, None]
            + self.right * rhyme[:, None]
            + melody[:, None]
        )
        loglen = self.duration(torch.cat(features, dim=1)) + self.base.log()
        return self.head(self.body(h)), loglen

    def normalize(self, y):
        return (y - self.means) / self.scales

    def physical(self, z):
        return z * self.scales + self.means


class PhoneModel(RimeNet):
    def __init__(self, arm):
        super().__init__()
        assert arm in ARMS
        self.arm = arm
        # No new trainable parameter is added. Plain and other branches share seed.
        self.register_buffer("centroid", torch.zeros(54, 96, 100))
        self.register_buffer("factor", torch.ones(54, 96, 1))
        self.register_buffer("support", torch.zeros(54, dtype=torch.long))

    def forward(self, x):
        z, lg = super().forward(x)
        if self.arm == "plain":
            return z, lg
        j = 6 * x[:, 1] + x[:, 2]
        h = self.centroid[j] + self.factor[j] * z[:, :, :100]
        return torch.cat((h, z[:, :, 100:]), -1), lg


def inverse(x, aligned, clock):
    # Piecewise linear resampling. It has no dependence on timing of any human reference.
    phase = torch.arange(96, device=x.device)[None, :]
    mark = torch.where(x[:, 2, None] < 3, 66.0, 78.0)
    time = clock[:, None]
    loc = torch.where(
        phase < time,
        20 + (phase - 20) * (mark - 20) / (time - 20),
        mark + (phase - time) * (86 - mark) / (86 - time),
    )
    loc = torch.where((phase < 20) | (phase >= 86), phase.float(), loc)
    i = loc.long().clamp(0, 94)
    w = (loc - i).clamp(0.0, 1.0)
    n = torch.arange(len(clock), device=x.device)[:, None]
    return aligned[n, i] + w[:, :, None] * (aligned[n, i + 1] - aligned[n, i])


class Closure(nn.Module):
    def __init__(self, arm, width=80):
        super().__init__()
        self.arm = arm
        self.register_buffer("prior", torch.zeros(54, 96, 100))
        self.register_buffer("land", torch.full((54,), 72.0))
        self.register_buffer("support", torch.zeros(54))
        self.emb = nn.ModuleList(
            [
                nn.Embedding(len(ONSET), 10),
                nn.Embedding(len(NUC), 10),
                nn.Embedding(6, 12),
                nn.Embedding(6, 8),
            ]
        )
        self.context = nn.Sequential(
            nn.Linear(40, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.encode = nn.Sequential(nn.Linear(105, width), nn.LayerNorm(width))
        self.pos = nn.Parameter(torch.randn(96, width) * 0.055)
        self.body = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 8, 4, 2)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 100))
        self.time = nn.Sequential(
            nn.Linear(40 + width, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 1)
        )
        self.register_buffer(
            "blend", torch.sigmoid((torch.arange(96) - 51.0) / 3.6)[None, :, None]
        )
        nn.init.zeros_(self.time[-1].weight)
        nn.init.zeros_(self.time[-1].bias)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, old):
        j = x[:, 1] * 6 + x[:, 2]
        lab = torch.cat([e(y) for e, y in zip(self.emb, x.T)], 1)
        encoded = self.encode(old)
        cond = self.context(lab)[:, None] + self.pos[None]
        hidden = self.body(cond + encoded)
        res = self.head(hidden)
        # Predict the end of the vowel. Bound maximum timing excursion for the pooled arm.
        ratio = 0.45 if self.arm == "pooled" else 1.0
        shift = (
            torch.tanh(self.time(torch.cat([lab, encoded[:, 50:84].mean(1)], 1))[:, 0])
            * ratio
        )
        late = torch.where(x[:, 2] < 3, 9.0, 2.5)
        t = (self.land[j] + shift * late).clamp(47.0, 85.0)
        aligned = self.prior[j] + 0.55 * ratio * res
        gate = self.blend * (self.support[j, None, None] >= 24)
        return aligned, t, gate, res

    def decoded(self, x, old, parts):
        aligned, t, gate, res = parts
        z = inverse(x, aligned, t) if self.arm != "uniform" else aligned
        return torch.cat(
            [old[:, :, :100] + gate * (z - old[:, :, :100]), old[:, :, 100:]], 2
        )


class Composite(nn.Module):
    def __init__(self, parent, head):
        super().__init__()
        self.parent = parent
        self.head = head

    def forward(self, x):
        q, t = self.parent(x)
        return self.head.decoded(x, q, self.head(x, q)), t

    def physical(self, p):
        return self.parent.physical(p)

    def normalize(self, q):
        return self.parent.normalize(q)
