# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Conditional rhythm predictor for five-syllable groups. No speaker ID or text vocabulary."""

import torch
from torch import nn


class Meter122(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(26, 48), nn.SiLU(), nn.Dropout(0.12))
        self.timing = nn.GRU(48, 36, batch_first=True, bidirectional=True)
        self.predict = nn.Sequential(nn.Linear(120, 48), nn.SiLU(), nn.Dropout(0.12), nn.Linear(48, 5))

    def forward(self, x):
        x = self.project(x)
        z, _ = self.timing(x)
        return self.predict(torch.cat([z, x], dim=-1))
