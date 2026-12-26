# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Local research reproducibility check. Fixed readings only, individual or grouped."""

from pathlib import Path
import argparse, sys, json, hashlib, io, wave, os

HERE = Path(__file__).resolve().parent
PANEL = "bff1b28711898600c7c9bff691c8163fb6e9bcd7716377a3d4491799e968b12d"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="SkTTS 1.0 Beta | local 300-reading reproducibility check")
    parser.add_argument("--ids", nargs="+", type=int, default=[97, 98, 99, 100])
    parser.add_argument("--model", default="R110", choices=["R110", "R116", "R124"])
    parser.add_argument("--panel", action="store_true", help="use exactly the 300 registered readings")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="fail if any PCM or planned interval differs from reference",
    )
    parser.add_argument("--save", type=Path, help="new output folder only. Omit to compare in memory")
    parser.add_argument(
        "--backbone", type=Path, help="parent of v1 and pkg, outside the experimental package"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = parser.parse_args()
    ids = list(range(1, 301)) if args.panel else args.ids
    if len(ids) != len(set(ids)) or not all(1 <= k <= 300 for k in ids):
        parser.error("choose distinct IDs in 1..300")
    if args.model == "R124" and args.device != "cpu":
        parser.error("R124 has a CPU reference only")
    raw = (HERE / "data/panel.json").read_bytes()
    if sha(raw) != PANEL:
        raise ValueError("panel changed")
    rows = json.loads(raw)
    if args.backbone:
        os.environ["SKTTS_BACKBONE"] = str(args.backbone.resolve())
    if args.device:
        os.environ["SKTTS_DEVICE"] = args.device
    if args.save and args.save.exists():
        parser.error("choose a new output directory")
    import synthesis as m

    record = HERE / "checks" / (args.model + ("-cpu" if m.DEVICE == "cpu" else "") + ".json")
    if not record.exists():
        parser.error("reference absent for " + args.model + " on " + args.device)
    audit = json.loads(record.read_bytes())
    if audit["panel"] != PANEL or audit["version"] != args.model or len(rows) != 300:
        raise ValueError("record mismatch")
    import numpy as np

    m.torch.set_num_threads(1)
    if args.save:
        args.save.mkdir(exist_ok=False, parents=True)
    report = []
    for g in ("male", "female"):
        selected = [rows[i - 1] for i in ids if rows[i - 1]["voice"] == g]
        if not selected:
            continue
        bank = m.BANK[args.model](g)
        for r in selected:
            idx = r["number"]
            assert rows[idx - 1] is r
            x, s, lab = m.SYNTH[args.model](bank, r)
            if not (
                np.isfinite(x).all()
                and 0.1 < len(x) / m.SR < 1.6
                and np.max(abs(x)) < 1.0
                and 0 <= s[0] < s[1] <= len(x) / m.SR
            ):
                raise ValueError(f"invalid audio {idx}")
            stream = io.BytesIO()
            with wave.open(stream, "wb") as p:
                p.setparams((1, 2, 24000, 0, "NONE", "NONE"))
                p.writeframes(np.rint(np.asarray(x, "d") * 32767).astype("<i2").tobytes())
            blob = stream.getvalue()
            equal = sha(blob) == audit["sha256"][idx - 1]
            interval = np.max(np.abs(np.subtract(s, audit["span"][idx - 1]))) < 1e-9
            report.append(
                dict(
                    number=idx,
                    voice=g,
                    sha256=sha(blob),
                    match=equal,
                    span=list(s),
                    interval=bool(interval),
                    route=lab,
                )
            )
            if args.save:
                with (args.save / f"{idx:03d}.wav").open("xb") as f:
                    f.write(blob)
            if len(ids) <= 24:
                print(
                    idx, r["char"], r["ipa"], r["tone"] or "–", g, "WAV", equal, "span", bool(interval)
                )
    report.sort(key=lambda r: r["number"])
    if args.save:
        with (args.save / "run.json").open("x", encoding="utf8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
    match = sum(r["match"] for r in report)
    window = sum(r["interval"] for r in report)
    print(args.model, m.DEVICE, "readings", len(ids), "bit-identical", match, "intervals", window)
    if args.verify and min(match, window) != len(ids):
        sys.exit(2)


if __name__ == "__main__":
    main()
