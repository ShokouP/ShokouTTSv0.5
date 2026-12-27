# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Re-synthesize selected historical readings with the frozen SkTTS beta."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import wave

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "sktts"
PLANS = "894d216b5dba157ea188293580cd99ddfd40aca223931a86aacdd9ef786fc021"
VOICES = ("male", "female")


def plans():
    content = (HERE / "plans.jsonl").read_bytes()
    if hashlib.sha256(content).hexdigest() != PLANS:
        raise ValueError("Wrong reading plans. Check the release manifest.")
    for line in content.splitlines():
        yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    q = parser.add_mutually_exclusive_group(required=True)
    q.add_argument("--ipa", help="Exact IPA; omit --tone to list all its tones")
    q.add_argument("--numbers", type=int, nargs="+", help="One or more atlas IDs")
    q.add_argument("--panel", type=int, nargs="+", help="One or more beta panel IDs")
    parser.add_argument("--tone", help="Digits, or - for no preset tone")
    parser.add_argument("--voice", choices=(*VOICES, "both"), default="both")
    parser.add_argument("--save", type=Path, help="New folder for PCM and metadata. Omit to list only.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    opt = parser.parse_args()
    if opt.tone is not None and not opt.ipa:
        parser.error("--tone is a filter for --ipa")
    if opt.save and opt.save.exists():
        parser.error("Choose a new folder")
    wanted = opt.panel or opt.numbers
    field = "panel" if opt.panel else "number"
    if wanted and len(set(wanted)) != len(wanted):
        parser.error("Each number should appear once")
    selected = []
    for item in plans():
        if wanted and item[field] not in wanted:
            continue
        if opt.ipa and item["ipa"] != opt.ipa.replace("g", "ɡ"):
            continue
        if opt.tone is not None and item["tone"] != ("" if opt.tone == "-" else opt.tone):
            continue
        selected.append(item)
    if not selected or (wanted and len(selected) != len(wanted)) or opt.ipa == "":
        parser.error("No exact match, or invalid number. List available tones by omitting --tone.")
    if wanted:
        order = {key: i for i, key in enumerate(wanted)}
        selected.sort(key=lambda item: order[item[field]])
    for item in selected:
        print(item["number"], item["ipa"], item["tone"] or "-", "panel", item["panel"] or "-")
    if not opt.save:
        return
    os.environ["SKTTS_DEVICE"] = opt.device
    sys.path.insert(0, str(CORE))
    import numpy as np
    import synthesis as m
    import frontend as f

    m.torch.set_num_threads(1)
    panel = json.loads((CORE / "data/panel.json").read_bytes())
    f.install_front(m)
    f.install_lengths(m)
    opt.save.mkdir(exist_ok=False, parents=True)
    report = []
    for voice in VOICES if opt.voice == "both" else (opt.voice,):
        bank = m.BANK["R110"](voice)
        for item in selected:
            number = item["number"]
            ref = item["panel"]
            row = dict(panel[ref - 1], voice=voice) if ref else f.pronouncer(item, voice)
            controls = item["controls"].get(voice, {})
            observed = "locator" in controls
            with f.gesture(m, {} if observed else controls), f.observed(m, controls):
                if observed:
                    with m.torch.inference_mode():
                        y, span, route = m.SYNTH["R110"](bank, row)
                else:
                    y, span, route = m.SYNTH["R110"](bank, row)
            if not (np.isfinite(y).all() and .1 < len(y) / m.SR < 1.6
                    and np.max(abs(y)) < 1 and 0 <= span[0] < span[1] <= len(y) / m.SR):
                raise ValueError("Invalid audio for " + str(number))
            stream = io.BytesIO()
            with wave.open(stream, "wb") as f_out:
                f_out.setparams((1, 2, 24000, 0, "NONE", "NONE"))
                f_out.writeframes(np.rint(np.asarray(y, "d") * 32767).astype("<i2").tobytes())
            wav = stream.getvalue()
            name = f"{number:05d}-{voice}.wav"
            with (opt.save / name).open("xb") as out:
                out.write(wav)
            report.append(dict(number=number, ipa=item["ipa"], tone=item["tone"], voice=voice,
                               path=name, device=str(m.DEVICE), span=list(map(float, span)),
                               route=str(route), controls=controls, sha256=hashlib.sha256(wav).hexdigest()))
            print(name, str(m.DEVICE), str(route), flush=True)
        del bank
    with (opt.save / "run.json").open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
