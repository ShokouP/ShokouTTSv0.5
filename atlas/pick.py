# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Read one paired SkTTS master or audit the whole bank. Python 3.10+, no third-party modules."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import wave
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path(__file__).resolve().parent,
                        help="Path to the voices ZIP or its unpacked directory")
    q = parser.add_mutually_exclusive_group(required=True)
    q.add_argument("--ipa", help="Exact IPA, e.g. tˤoŋ (Latin g is also accepted)")
    q.add_argument("--number", type=int, help="Pair number in index.csv (1..31203)")
    q.add_argument("--panel", type=int, help="Original R110 panel number (1..300)")
    q.add_argument("--verify", action="store_true", help="Check all masters, poems and sidecars")
    parser.add_argument("--tone", help="Exact tone digits. Use - for no preset tone.")
    parser.add_argument("--voice", choices=("male", "female", "both"), default="both")
    parser.add_argument("--save", type=Path, help="New output directory. Omit to list matches.")
    args = parser.parse_args()
    if args.verify and (args.save or args.tone is not None or args.voice != "both"):
        parser.error("Use --verify by itself, optionally with --bank")
    archive = None
    root = args.bank.resolve()
    if root.is_file():
        archive = zipfile.ZipFile(root)
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate archive member")
    elif not root.is_dir():
        parser.error("Missing bank")

    def fetch(name):
        if not re.fullmatch(r"[a-zA-Z0-9_./-]+", name) or ".." in name or name.startswith("/"):
            raise ValueError("Invalid bank member")
        if archive:
            return archive.read(name)
        f = (root / name).resolve()
        if root not in f.parents:
            raise ValueError("Path outside bank")
        return f.read_bytes()

    def checked(name, digest):
        b = fetch(name)
        if hashlib.sha256(b).hexdigest() != digest:
            raise ValueError("Wrong SHA-256 " + name)
        return b

    try:
        if args.verify:
            checked_files = set()
            for line in fetch("SHA256SUMS.txt").decode().splitlines():
                digest, name = line.split("  ", 1)
                if name in checked_files:
                    raise ValueError("Duplicate digest " + name)
                checked(name, digest)
                checked_files.add(name)
            if "index.csv" not in checked_files or len([n for n in checked_files if n.startswith("poems/")]) != 30:
                raise ValueError("Missing index or poem")
        content = io.StringIO(fetch("index.csv").decode("utf-8-sig"))
        found, identities, paths, selected = 0, {}, set(), []
        for row in csv.DictReader(content):
            num, ipa, tone = int(row["number"]), row["ipa"], row["tone"]
            v, p = row["voice"], row["path"]
            if not args.verify:
                if args.ipa is not None and ipa != args.ipa.replace("g", "ɡ"):
                    continue
                if args.panel is not None and row["panel"] != str(args.panel):
                    continue
                if args.number is not None and num != args.number:
                    continue
                if args.tone is not None and tone != ("" if args.tone == "-" else args.tone):
                    continue
                if args.voice != "both" and args.voice != v:
                    continue
            if not 1 <= num <= 31203 or v not in ("male", "female"):
                raise ValueError("Invalid voice or pair number")
            if p != f"audio/{num // 1000:02d}/{num:05d}-{v}.wav" or p in paths:
                raise ValueError("Invalid or duplicate path " + p)
            if identities.setdefault(num, (ipa, tone)) != (ipa, tone):
                raise ValueError("Unpaired number " + str(num))
            paths.add(p)
            data = checked(p, row["sha256"])
            with wave.open(io.BytesIO(data)) as sample:
                frames = int(row["frames"])
                if sample.getparams()[:4] != (1, 2, 24000, frames) or len(sample.readframes(frames)) != frames * 2:
                    raise ValueError("Unexpected PCM " + p)
            found += 1
            if not args.verify:
                print(f"{num:05d}  {ipa}  {tone or '-'}  {v}  {frames / 24000:.3f} s  {p}")
                selected.append((Path(p).name, data))
        if not found:
            parser.error("No matching pair. Try omitting --tone to list available tones.")
        if args.verify:
            if found != 62406 or len(identities) != 31203 or len(set(identities.values())) != 31203:
                raise ValueError("Unexpected inventory size")
            if archive and set(names) != paths | checked_files | {"SHA256SUMS.txt"}:
                raise ValueError("Unexpected ZIP members")
            print("OK | 31,203 pairs | 62,406 mono WAV masters | 30 poem tracks | SHA-256")
        elif args.save:
            args.save.mkdir(exist_ok=False, parents=True)
            for name, data in selected:
                with (args.save / name).open("xb") as f:
                    f.write(data)
    finally:
        if archive:
            archive.close()


if __name__ == "__main__":
    main()
