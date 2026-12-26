# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Fit weakly aligned 5-syllable rhythm. No raw audio or prompt text expected in the model."""

import json, hashlib, sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file, load_file
from phase122 import Meter122


def train(d, seed=122):
    if any((d / name).exists() for name in ("model.safetensors", "done.json", "log.json")):
        raise FileExistsError("existing training artifacts: choose a new directory")
    torch.set_num_threads(2)
    torch.manual_seed(seed)

    def batch(name):
        info = json.loads((d / (name + ".json")).read_bytes())
        path = d / (name + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha"]:
            raise ValueError(name)
        with np.load(path, allow_pickle=False) as arrays:
            data = [
                torch.as_tensor(arrays[q], dtype=torch.float32) for q in ("cond", "target", "weight")
            ]
        return info, data

    meta, (x, y, w) = batch("train")
    hold, (a, b, c) = batch("dev")
    for key in ("text", "sample"):
        if {k[key] for k in meta["files"]} & {k[key] for k in hold["files"]}:
            raise ValueError("split leak " + key)

    def loss(pred, target, mask):
        return ((pred - target).square() * mask).sum(dim=(0, 1)) / mask.sum(dim=(0, 1))

    net = Meter122()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.025)
    hist = []
    best = float("inf")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1600, eta_min=0.0001)
    for step in range(1601):
        if step % 40 == 0:
            net.eval()
            with torch.inference_mode():
                err = loss(net(a), b, c)
                dev = float(err.mean())
                hist.append(
                    dict(
                        step=step,
                        train=float(loss(net(x), y, w).mean()),
                        dev=dev,
                        component=err.tolist(),
                    )
                )
                if dev < best:
                    keep = step
                    best = dev
                    save_file(net.state_dict(), str(d / "model.safetensors"))
                if step % 200 == 0:
                    print(step, "dev", round(dev, 5), "best step", keep, flush=True)
                if step >= keep + 360:
                    break
        if step == 1600:
            break
        net.train()
        idx = torch.randint(len(x), (96,))
        optimizer.zero_grad(set_to_none=True)
        tr = loss(net(x[idx]), y[idx], w[idx]).mean()
        tr.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    net.load_state_dict(load_file(str(d / "model.safetensors")))
    net.eval()
    with torch.inference_mode():
        base = loss(b * 0, b, c)
        # Conditional ablation keeps the same boundary flags and position.
        alt = a.clone()
        alt[:, :, :19] = torch.roll(a[:, :, :19], 1, 0)
        shifted = loss(net(alt), b, c)
        err = loss(net(a), b, c)
        unmarked = a.clone()
        unmarked[:, :, 24:] = 0.0
        unmarked[:, -1, 24] = 1.0
        neutral = loss(net(unmarked), b, c)
    report = dict(
        seed=seed,
        train=meta["summary"],
        dev=hold["summary"],
        steps=step,
        best_step=keep,
        params=sum(v.numel() for v in net.parameters()),
        order=["spacing", "voiced width", "prominence", "register", "valley"],
        zero=base.tolist(),
        shuffled_features=shifted.tolist(),
        no_phrase_marks=neutral.tolist(),
        best=err.tolist(),
        loss=float(err.mean()),
        baseline=float(base.mean()),
        shifted=float(shifted.mean()),
        sha256=hashlib.sha256((d / "model.safetensors").read_bytes()).hexdigest(),
    )
    print(report)
    for name, item in [("log", hist), ("done", report)]:
        (d / (name + ".json")).write_text(json.dumps(item, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train(Path(sys.argv[1]))
