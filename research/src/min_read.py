"""Read the anonymous indexes; no original client, text, path, or training IDs.

Use the context manager in a single CPU worker. Create a separate reader per
worker. The indexed tar member is read directly, never extracted to disk.
"""
from pathlib import Path
import argparse
import csv
import json
import re

from min_audit import check, decode, digest, read_archives, REV
from min_labels import FIELDS, SPLITS
import numpy as np
from scipy.signal import resample_poly


class MinReader:
    def __init__(self, source=Path("data/hokkien"), folder=Path("results/min/balanced")):
        self.folder = Path(folder)
        self.source = Path(source)
        self.summary = json.loads((self.folder / "audit.json").read_bytes())
        check(self.summary["revision"] == REV, "Index version mismatch")
        self.handles = {}

    def __enter__(self):
        # Hash the whole training set once, before opening any member by offset.
        self.archives = dict(read_archives(self.source))
        return self

    def __exit__(self, *args):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()

    def rows(self, kind="single", split="train"):
        check(kind in ("single", "phrase") and split in SPLITS, "Unknown kind or split")
        path = self.folder / (kind + ".csv")
        check(self.summary["index_sha256"][path.name] == digest(path), "Index checksum mismatch")
        with path.open(encoding="utf-8", newline="") as f:
            rows = csv.DictReader(f)
            check(rows.fieldnames == FIELDS, "Unexpected index schema")
            for row in rows:
                if row["split"] != split:
                    continue
                for key in FIELDS:
                    if key not in ("tailo", "split", "lang", "top_db"):
                        row[key] = int(row[key])
                row["top_db"] = float(row["top_db"])
                units = re.split("[- ]", row["tailo"])
                check(row["lang"] == "nan-tw" and all(re.fullmatch("[a-z]+[1234578]", t) for t in units),
                      "Bad label")
                check(len(units) == row["n_syllables"] and (kind == "single") == (len(units) == 1),
                      "Wrong number of units")
                check(0 <= row["onset"] < row["stop"] <= row["samples"], "Bad energy bounds")
                yield row

    def audio(self, row, *, trim=False, resample=False):
        """Return a float32 mono array and sample rate. Trim is optional, not alignment."""
        i = row["shard"]
        if i not in self.handles:
            self.handles[i] = self.archives[i].open("rb")
        handle = self.handles[i]
        handle.seek(row["offset"])
        raw = handle.read(row["nbytes"])
        check(len(raw) == row["nbytes"], "Incomplete member")
        wave, sr = decode(raw)
        check(sr == row["sr"] == 32000 and wave.size == row["samples"], "MP3 format mismatch")
        if trim:
            # Add 120 ms of context on each side, keeping weak initial/final segments.
            pad = round(.12 * sr)
            wave = wave[max(0, row["onset"]-pad):min(wave.size, row["stop"]+pad)]
        if resample:
            wave = resample_poly(wave, 3, 4, window=("kaiser", 8.0))
            sr = 24000
        check(wave.size and np.isfinite(wave).all(), "Empty or nonfinite waveform")
        return wave.astype(np.float32, copy=False), sr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("data/hokkien"))
    p.add_argument("--folder", type=Path, default=Path("results/min/balanced"))
    p.add_argument("--all", action="store_true", help="Decode every selected member, not just three per bucket")
    args = p.parse_args()
    seen = set()
    with MinReader(args.source, args.folder) as index:
        for kind in ("single", "phrase"):
            for split in SPLITS:
                rows = list(index.rows(kind, split))
                check(len(rows) == index.summary["selection"][kind][split]["rows"], "Row count mismatch")
                for row in rows:
                    key = (row["shard"], row["offset"])
                    check(key not in seen, "Repeated offset")
                    seen.add(key)
                sample = rows if args.all else [rows[0], rows[len(rows)//2], rows[-1]]
                for row in sample:
                    index.audio(row, trim=True, resample=True)
                print(kind, split, "indexed", len(rows), "checked", len(sample), flush=True)


if __name__ == "__main__":
    main()
