"""Command line access. This tool is not shipped inside the HanZang reader."""

import argparse
import json
from pathlib import Path

import torch

from . import __version__
from .synthesis import REFERENCE, Speaker, wav


def main():
    p = argparse.ArgumentParser(description="SkTTS 0.7 • OC26D, local 24 kHz audio")
    p.add_argument(
        "--version", action="version", version="SkTTS " + __version__ + " (OC26D)"
    )
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument(
        "--ipa", help="One simple IPA syllable. Uses the v0.7 hybrid renderer."
    )
    a.add_argument("--form", help="One exact spelling in --list, e.g. naŋ")
    a.add_argument(
        "--list", action="store_true", help="list the 101 reference spellings"
    )
    a.add_argument(
        "--verify", action="store_true", help="re-create and verify 102 reference files"
    )
    a.add_argument(
        "--plans",
        type=Path,
        help="Offline batch job containing pronunciation plans, in JSON",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="a new WAV file for --form or a new directory for --plans or --verify",
    )
    p.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    args = p.parse_args()
    if args.list:
        print(" ".join(REFERENCE["forms"]))
        return
    if args.output and args.output.exists():
        p.error("Output path already exists.")
    if not args.verify and not args.output:
        p.error("--output is required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.ipa is not None:
        import subprocess

        import numpy as np

        from .hybrid import Renderer
        from .synthesis import HERE

        if not 1 <= len(args.ipa) <= 80 or args.ipa.strip() != args.ipa:
            p.error("Expected a single IPA syllable.")
        proc = subprocess.run(
            ["node", str(HERE / "parse.js")],
            input=args.ipa.encode(),
            capture_output=True,
        )
        if proc.returncode:
            p.error(proc.stderr.decode("utf-8", "replace")[:300])
        plan = json.loads(proc.stdout)
        method, signal = next(Renderer().batch([{"plan": plan, "tone": ""}]))
        data = wav(np.frombuffer(signal, dtype="<i2").astype(float) / 32767)
        with args.output.open("xb") as w:
            w.write(data)
        print(method, len(data), "bytes")
    elif args.form is not None:
        if args.form not in REFERENCE["forms"]:
            p.error("Unsupported form. See --list.")
        data = wav(Speaker().word(args.form))
        with args.output.open("xb") as w:
            w.write(data)
        print(args.form, len(data), "bytes")
    elif args.verify:
        print(Speaker().verify(args.output), "OC26D files reproduced.")
    else:
        from .batch import export

        data = json.loads(args.plans.read_bytes())
        export(data["scores"], args.output, args.workers)


if __name__ == "__main__":
    main()
